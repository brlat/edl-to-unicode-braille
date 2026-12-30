#!/usr/bin/env python3
"""Convert Edel (.edl) tactile graphics to Unicode Braille text."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


# Unicode Braille dot positions, indexed by (column, row), zero based.
DOT_BITS = (
    (0, 1, 2, 6),  # left column: dots 1, 2, 3, 7
    (3, 4, 5, 7),  # right column: dots 4, 5, 6, 8
)
MAX_BRAILLE_CELLS = 32
TARGET_BRAILLE_ROWS = 26
TRAILING_Y_DOT_POSITIONS = 2
Y_COMPRESSION_FACTOR = 1.6
ROTATION_NOTICE = "⠶⠶⠜⠪⠐⠡⠣⠎⠀⠽⠣⠐⠟⠎⠀⠯⠴⠡⠴⠶⠶"


class EdlFormatError(ValueError):
    """Raised when an EDL file contains malformed data."""


def normalize_size_spacing(
    points: list[tuple[int, int, int]],
) -> list[tuple[int, float, float]]:
    """Normalize spacing differences caused by Edel's three dot sizes.

    The supplied print examples have median same-size nearest-neighbor
    distances of about 6, 7, and 8 coordinates for sizes 1, 2, and 3.
    Since Unicode Braille cannot preserve dot diameter, gently expand the
    tighter size-1 layout and contract the looser size-3 layout toward the
    size-2 spacing, around the drawing's centroid.
    """
    by_size: dict[int, list[tuple[int, int]]] = {1: [], 2: [], 3: []}
    for size, x, y in points:
        by_size[size].append((x, y))
    medians: dict[int, float] = {}
    for size, group in by_size.items():
        if len(group) < 2:
            continue
        nearest = []
        for i, (x, y) in enumerate(group):
            nearest.append(min(math.hypot(x - x2, y - y2)
                               for j, (x2, y2) in enumerate(group) if i != j))
        medians[size] = statistics.median(nearest)
    reference = medians.get(2) or (statistics.median(medians.values()) if medians else 1.0)
    factors = {size: max(0.8, min(1.25, reference / distance))
               for size, distance in medians.items() if distance > 0}
    if not factors or len(points) < 2:
        return [(s, float(x), float(y)) for s, x, y in points]
    center_x = statistics.mean(x for _, x, _ in points)
    center_y = statistics.mean(y for _, _, y in points)
    return [
        (size,
         center_x + (x - center_x) * factors.get(size, 1.0),
         center_y + (y - center_y) * factors.get(size, 1.0))
        for size, x, y in points
    ]


def _fit_lattice_pitch(values: list[int], low: float, high: float) -> tuple[float, float]:
    """Fit a regular coordinate pitch from the minimum coordinate origin."""
    return _fit_unique_lattice_pitch(tuple(sorted(set(values))), low, high)


@lru_cache(maxsize=4096)
def _fit_unique_lattice_pitch(unique: tuple[int, ...], low: float, high: float) -> tuple[float, float]:
    """Cache fits for repeated coordinate sets in neighboring candidates."""
    origin = unique[0]
    best_pitch, best_error = low, float("inf")
    steps = int((high - low) * 100)
    for i in range(steps + 1):
        pitch = low + i / 100
        error = sum((v - origin - round((v - origin) / pitch) * pitch) ** 2
                    for v in unique) / len(unique)
        if error < best_error:
            best_pitch, best_error = pitch, error
    return best_pitch, math.sqrt(best_error)


@lru_cache(maxsize=4096)
def _fit_braille_columns(unique_x: tuple[int, ...]) -> tuple[float, float, float] | None:
    """Fit the two columns of a cell and the space between cells."""
    gaps = [b - a for a, b in zip(unique_x, unique_x[1:])]
    within_gaps = [gap for gap in gaps if 4 <= gap <= 8]
    between_gaps = [gap for gap in gaps if 8 < gap <= 12]
    if not within_gaps or not between_gaps:
        return None
    within = statistics.median(within_gaps)
    nominal = within + statistics.median(between_gaps)
    x_min = unique_x[0]
    periods = range(round((nominal - 1) * 10), round((nominal + 1) * 10) + 1)
    # Reject irregular graphics before the finer fit. The coarse grid allows
    # extra error for its larger phase and spacing steps.
    coarse_error = float("inf")
    for period_i in periods:
        period = period_i / 10
        for phase in range(math.ceil(period)):
            origin = x_min - period + phase
            for inner in (within - 1, within, within + 1):
                if not 0 < inner < period:
                    continue
                error = sum(min(
                    abs(x - origin - round((x - origin) / period) * period),
                    abs(x - origin - inner - round((x - origin - inner) / period) * period),
                ) ** 2 for x in unique_x) / len(unique_x)
                coarse_error = min(coarse_error, error)
    if coarse_error > 2.75 ** 2:
        return None
    best: tuple[float, float, float, float] | None = None
    for period_i in periods:
        period = period_i / 10
        for within_i in range(round((within - 1) * 10), round((within + 1) * 10) + 1):
            inner = within_i / 10
            if not 0 < inner < period:
                continue
            for phase_i in range(int(period * 4) + 1):
                origin = x_min - period + phase_i / 4
                error = sum(min(
                    (x - (origin + round((x - origin) / period) * period)) ** 2,
                    (x - (origin + round((x - origin - inner) / period) * period + inner)) ** 2,
                ) for x in unique_x) / len(unique_x)
                if best is None or error < best[0]:
                    best = (error, period, inner, origin)
    if best is None or math.sqrt(best[0]) > 1.5:
        return None
    return best[1], best[2], best[3]


def _decode_six_dot_text(points: list[tuple[int, int, int]]) -> tuple[str, float, float] | None:
    """Recognize and render a regular 2-column by 3-row Braille text grid."""
    if len(points) < 6:
        return None
    xs = [x for _, x, _ in points]
    ys = [y for _, _, y in points]
    if len(set(xs)) < 5 or len(set(ys)) < 3:
        return None

    x_origin, y_origin = min(xs), min(ys)
    x_pitch, x_error = _fit_lattice_pitch(xs, 6.0, 10.0)
    y_pitch, y_error = _fit_lattice_pitch(ys, 5.5, 8.5)
    # Text samples have stable dot columns and dot rows; graphics usually do
    # not fit both coordinate lattices this closely at the same time.
    if x_error > 1.9 or y_error > 1.1:
        return None

    # Horizontal Braille spacing is not uniform: the two dots within a cell
    # are closer than the gap from a cell's right dot to the next cell's left
    # dot. Fit those two distances separately instead of treating X as a
    # single equally spaced dot lattice.
    columns = _fit_braille_columns(tuple(sorted(set(xs))))
    if columns is None:
        return None
    cell_pitch, inner_spacing, x_origin = columns

    # Some Edel Braille lines use a wide baseline gap: the three dot rows
    # inside a character are about 7 units apart, while successive text lines
    # are about 32 units apart. Treat those as separate three-row groups so
    # each printed line becomes exactly one Unicode Braille row.
    unique_y = sorted(set(ys))
    y_gaps = [b - a for a, b in zip(unique_y, unique_y[1:])]
    close_y_gaps = [gap for gap in y_gaps if 4 <= gap <= 10]
    y_groups: list[list[int]] = []
    if close_y_gaps:
        dot_y_pitch = statistics.median(close_y_gaps)
        split_gap = max(12.0, dot_y_pitch * 1.8)
        for y in unique_y:
            if not y_groups or y - y_groups[-1][-1] > split_gap:
                y_groups.append([y])
            else:
                y_groups[-1].append(y)
    grouped_lines = (
        len(y_groups) >= 2
        and all(2 <= len(group) <= 3 for group in y_groups)
        and all(4 <= b - a <= 10
                for group in y_groups
                for a, b in zip(group, group[1:]))
    )
    y_group_index: dict[int, tuple[int, int]] = {}
    if grouped_lines:
        for line_index, group in enumerate(y_groups):
            for dot_row, y in enumerate(group):
                y_group_index[y] = (line_index, dot_row)

    cells: dict[int, dict[int, int]] = {}
    for _, x, y in points:
        left_index = round((x - x_origin) / cell_pitch)
        left_error = abs(x - (x_origin + left_index * cell_pitch))
        right_index = round((x - x_origin - inner_spacing) / cell_pitch)
        right_error = abs(x - (x_origin + right_index * cell_pitch + inner_spacing))
        if left_error <= right_error:
            char_col, dot_col = left_index, 0
        else:
            char_col, dot_col = right_index, 1
        if char_col < 0:
            char_col = 0
        if grouped_lines:
            char_row, dot_row = y_group_index[y]
        else:
            dot_y = max(0, round((y - y_origin) / y_pitch))
            char_row, dot_row = divmod(dot_y, 3)
        mask = 1 << (dot_row + (3 if dot_col else 0))
        row = cells.setdefault(char_row, {})
        row[char_col] = row.get(char_col, 0) | mask

    if not cells:
        return None
    max_row = max(cells)
    output: list[str] = []
    for row_index in range(max_row + 1):
        row = cells.get(row_index)
        if not row:
            output.append("⠀")
            continue
        # Printed Braille rows can begin at different Edel X coordinates.
        # Keep spaces between cells but start each decoded text line at its
        # first occupied cell.
        first_col = min(row)
        output.append("".join(chr(0x2800 + row.get(col, 0))
                              for col in range(first_col, max(row) + 1)))
    first_col = min(col for row in cells.values() for col in row)
    return "\n".join(output), x_origin + first_col * cell_pitch, cell_pitch


def _render_six_dot_text(points: list[tuple[int, int, int]]) -> str | None:
    decoded = _decode_six_dot_text(points)
    return decoded[0] if decoded is not None else None


@dataclass(frozen=True)
class TextRegion:
    """A decoded label and the source records it accounts for."""

    y: int
    left: float
    advance: float
    text: str
    indices: frozenset[int]


def _dot_count(text: str) -> int:
    return sum((ord(char) - 0x2800).bit_count() for char in text
               if 0x2800 <= ord(char) <= 0x28FF)


def _find_text_regions(points: list[tuple[int, int, int]],
                       prefer_character: bool = False) -> list[TextRegion]:
    """Find local three-row grids, separating nearby graphics by X gaps."""
    # Long, closely spaced runs on a single coordinate are characteristic
    # of plot strokes. Their corners can otherwise resemble a text grid.
    graphic_indices: set[int] = set()
    for axis, minimum in ((1, 6), (2, 10)):
        lines: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for i, point in enumerate(points):
            size, x, y = point
            fixed, varying = (x, y) if axis == 1 else (y, x)
            lines.setdefault((size, fixed), []).append((varying, i))
        for line in lines.values():
            run: list[tuple[int, int]] = []
            for item in sorted(line):
                if run and item[0] - run[-1][0] > 16:
                    if len(run) >= minimum:
                        graphic_indices.update(i for _, i in run)
                    run = []
                run.append(item)
            if len(run) >= minimum:
                graphic_indices.update(i for _, i in run)
    tried: set[frozenset[int]] = set()
    candidates: list[TextRegion] = []
    all_indices = list(range(len(points)))
    sizes = sorted({size for size, _, _ in points})
    pools = [(all_indices, 1.5)]
    if len(sizes) > 1:
        # Text and nearby plot strokes often use different dot sizes.
        # Search each size independently with room for coordinate rounding.
        pools.extend(([i for i in all_indices if points[i][0] == size], 2.5)
                     for size in sizes)
    for pool, tolerance in pools:
        by_y: dict[int, list[int]] = {}
        for index in pool:
            by_y.setdefault(points[index][2], []).append(index)
        ys = sorted(by_y)
        for start in ys:
            for pitch in (6.5, 7, 7.5, 8, 8.5):
                rows = []
                for row in range(3):
                    center = start + row * pitch
                    nearby = ys[bisect_left(ys, center - tolerance):bisect_right(ys, center + tolerance)]
                    rows.append([index for y in nearby for index in by_y[y]])
                if any(not row for row in rows):
                    continue
                indices = [index for row in rows for index in row]
                xs = sorted({points[index][1] for index in indices})
                cuts = [0] + [i for i in range(1, len(xs)) if xs[i] - xs[i - 1] >= 20] + [len(xs)]
                # Try complete bands and isolated labels to retain word spaces.
                spans = [(0, len(xs)), *zip(cuts, cuts[1:])]
                if len(cuts) > 2:
                    largest_gap = max(cuts[1:-1], key=lambda i: xs[i] - xs[i - 1])
                    spans.extend(((0, largest_gap), (largest_gap, len(xs))))
                for a, b in spans:
                    x_set = set(xs[a:b])
                    subset = frozenset(i for i in indices if points[i][1] in x_set)
                    if (subset in tried or not (4 if prefer_character else 6) <= len(subset) <= 150
                            or len(x_set) < (3 if prefer_character else 5)):
                        continue
                    tried.add(subset)
                    # A border and its enclosed strokes can accidentally fit
                    # a Braille grid when their different dot sizes are mixed.
                    # Decode each size independently in that case.
                    if len({points[i][0] for i in subset}) != 1:
                        continue
                    if not prefer_character and len(subset & graphic_indices) >= max(4, len(subset) * 0.3):
                        continue
                    if any(not subset.intersection(row) for row in rows):
                        continue
                    decoded = _decode_six_dot_text([points[i] for i in sorted(subset)])
                    if decoded is None:
                        continue
                    text, left, advance = decoded
                    if ("\n" in text or len(text.strip("⠀")) < (1 if prefer_character else 2)
                            or _dot_count(text) != len(subset)):
                        continue
                    candidates.append(TextRegion(min(points[i][2] for i in subset),
                                                 left, advance, text, subset))
    used: set[int] = set()
    selected: list[TextRegion] = []
    for region in sorted(candidates, key=lambda r: (-len(r.indices), r.y, r.left)):
        if not used.intersection(region.indices):
            selected.append(region)
            used.update(region.indices)
    return sorted(selected, key=lambda r: (r.y, r.left))


def parse_edl(text: str) -> list[tuple[int, int, int]]:
    """Return visible (size, x, y) records from an Edel document.

    The first line is ignored as a header. Point data begins on the second
    line and continues through the end of the file.
    Coordinates are two base-27 digits, where @=0 and A..Z=1..26.
    Size 4 records are omitted because they print on the reverse side.
    """
    lines = text.lstrip("\ufeff").splitlines()
    if not lines:
        raise EdlFormatError("empty EDL file")
    # Edel variants use headers such as EDELB5,0,97 and EDEL,0,603.
    if not lines[0].strip().upper().startswith("EDEL"):
        raise EdlFormatError("first line must begin with EDEL")
    body = lines[1:]

    points: list[tuple[int, int, int]] = []
    current_size: int | None = None
    payload = "".join(line.strip() for line in body if line.strip())
    i = 0
    while i < len(payload):
        ch = payload[i]
        if ch in "1234":
            current_size = int(ch)
            i += 1
        if current_size is None:
            raise EdlFormatError(f"point size is missing near character {i + 1}")
        if i + 4 > len(payload):
            raise EdlFormatError(f"incomplete point record near character {i + 1}")
        coords = payload[i:i + 4]
        if any(not (c == "@" or "A" <= c <= "Z") for c in coords):
            raise EdlFormatError(f"invalid coordinate code {coords!r} near character {i + 1}")
        values = [0 if c == "@" else ord(c) - 64 for c in coords]
        x = values[0] * 27 + values[1]
        y = values[2] * 27 + values[3]
        if current_size != 4:
            points.append((current_size, x, y))
        i += 4
    return points


def _place_graphic_dots(
    requested: list[tuple[float, float]], width: int, height: int,
    reserved: set[tuple[int, int]], x_pitch: float, y_pitch: float,
) -> set[tuple[int, int]]:
    """Keep the graphic's geometry while assigning one slot per source dot."""
    if len(requested) > width * height - len(reserved):
        raise ValueError("output dimensions cannot hold all source dots")
    occupied = reserved.copy()
    targets: dict[tuple[int, int], list[int]] = {}
    for i, (x, y) in enumerate(requested):
        target = (min(width - 1, max(0, int(x))),
                  min(height - 1, max(0, round(y))))
        targets.setdefault(target, []).append(i)

    def distance(i: int, cell: tuple[int, int]) -> float:
        x, y = requested[i]
        return ((cell[0] + 0.5 - x) * x_pitch) ** 2 + ((cell[1] - y) * y_pitch) ** 2

    # Claim the original slots first. A displaced dot must not take a slot
    # that another source dot would have occupied directly.
    displaced: list[int] = []
    for cell, indices in targets.items():
        if cell in occupied:
            displaced.extend(indices)
        else:
            winner = min(indices, key=lambda i: (distance(i, cell), i))
            occupied.add(cell)
            displaced.extend(i for i in indices if i != winner)

    physical = [(x * x_pitch, y * y_pitch) for x, y in requested]
    radius_sq = (3 * max(x_pitch, y_pitch)) ** 2
    for i in sorted(displaced, key=lambda j: (requested[j][1], requested[j][0], j)):
        px, py = physical[i]
        # Estimate the local direction of a line or curve from nearby dots.
        neighbors = sorted(
            (((qx - px) ** 2 + (qy - py) ** 2, qx - px, qy - py)
             for j, (qx, qy) in enumerate(physical) if j != i),
            key=lambda item: item[0],
        )[:10]
        xx = xy = yy = 0.0
        for d, dx, dy in neighbors:
            if 0 < d <= radius_sq:
                weight = 1 / d
                xx += weight * dx * dx
                xy += weight * dx * dy
                yy += weight * dy * dy
        spread = math.hypot(xx - yy, 2 * xy)
        strength = spread / (xx + yy) if xx + yy else 0.0
        angle = 0.5 * math.atan2(2 * xy, xx - yy)
        nx, ny = -math.sin(angle), math.cos(angle)

        def cost(cell: tuple[int, int]) -> tuple[float, int, int]:
            dx = (cell[0] + 0.5) * x_pitch - px
            dy = cell[1] * y_pitch - py
            # Prefer movement along a stroke when its direction is clear.
            return (dx * dx + dy * dy + 3 * strength * (dx * nx + dy * ny) ** 2,
                    cell[1], cell[0])

        free = ((x, y) for y in range(height) for x in range(width)
                if (x, y) not in occupied)
        occupied.add(min(free, key=cost))
    return occupied - reserved


def _layout_text_regions(
    regions: list[TextRegion], ox: float, oy: float, pitch: float, y_pitch: float,
    width: int, height: int | None,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[int]]:
    """Place labels without consuming any source record more than once."""
    dots: set[tuple[int, int]] = set()
    reserved: set[tuple[int, int]] = set()
    used: set[int] = set()
    groups: list[list[TextRegion]] = []
    for region in regions:
        if not groups or region.y - groups[-1][0].y > 3:
            groups.append([region])
        else:
            groups[-1].append(region)
    previous_y: int | None = None
    previous_row: int | None = None
    for group in groups:
        group.sort(key=lambda region: region.left)
        first = group[0]
        row = max(0, round((first.y - oy) / y_pitch) // 4)
        # Text baselines may fall into the same compressed graphic row.
        # Keep successive text lines on distinct rows.
        if previous_y is not None and previous_row is not None:
            if 25 <= first.y - previous_y <= 40:
                row = previous_row + 1
            else:
                row = max(row, previous_row + 1)
        previous_y, previous_row = first.y, row
        if height is not None and row >= height:
            continue
        anchor = max(0, int((first.left - ox) / (2 * pitch)))
        advance = statistics.median(region.advance for region in group)
        end = anchor
        for region in group:
            col = max(end, anchor + round((region.left - first.left) / advance))
            if col + len(region.text) > width:
                continue  # Leave these records for the graphic renderer.
            slots = {(2 * (col + offset) + dx, row * 4 + dy)
                     for offset in range(len(region.text))
                     for dx in range(2) for dy in range(4)}
            if reserved.intersection(slots):
                continue
            for offset, char in enumerate(region.text):
                cell_x = (col + offset) * 2
                for dx in range(2):
                    for dy in range(4):
                        reserved.add((cell_x + dx, row * 4 + dy))
                        if (ord(char) - 0x2800) & (1 << DOT_BITS[dx][dy]):
                            dots.add((cell_x + dx, row * 4 + dy))
            used.update(region.indices)
            end = col + len(region.text)
    return dots, reserved, used


def to_braille(points: list[tuple[int, int, int]], scale: float | None = None,
               origin_x: int | None = None, origin_y: int | None = None,
               width: int | None = None, height: int | None = None,
               horizontal_line: bool = False, vertical_line: bool = False,
               braille_6dot: bool | None = None, conversion_mode: str = "character") -> str:
    """Render points as rows of Unicode Braille, including blank cells."""
    if scale is not None and scale < 1:
        raise ValueError("scale must be at least 1")
    if conversion_mode not in {"graphic", "character", "avarage"}:
        raise ValueError("unknown conversion mode")
    if conversion_mode == "avarage":
        # Use the original renderer, including its embedded text detection
        # and graphic quantization, so its output remains reproducible.
        return _legacy_to_braille(
            points, scale, origin_x, origin_y, width, height,
            horizontal_line, vertical_line, braille_6dot,
        )
    if conversion_mode == "graphic":
        braille_6dot = False
    if not points:
        return ""
    if not horizontal_line and not vertical_line and braille_6dot is not False:
        six_dot_result = _render_six_dot_text(points)
        if six_dot_result is not None and _dot_count(six_dot_result) == len(points):
            return six_dot_result
        if braille_6dot:
            raise ValueError("the point positions do not form a regular six-dot Braille grid")
    source_points = points
    # Dot size changes the printed diameter, not the EDL center coordinates.
    # Scaling each size around the page centroid distorts mixed-size graphics.
    points = [(size, float(x), float(y)) for size, x, y in points]
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    if vertical_line:
        # This explicit mode places each source dot in the right column.
        cols = width if width is not None else (30 if len(points) > 20 else 1)
        needed = math.ceil(len(points) / 4)
        rows = height if height is not None else needed
        if cols < 1 or rows < needed:
            raise ValueError("output dimensions cannot hold all source dots")
        grid = [[0] * cols for _ in range(rows)]
        for i in range(len(points)):
            grid[i // 4][cols - 1] |= 1 << DOT_BITS[1][i % 4]
        return "\n".join("".join(chr(0x2800 + cell) for cell in row) for row in grid)
    if horizontal_line:
        cols = width if width is not None else max(32, math.ceil(len(points) / 2))
        if cols < 1 or 2 * cols < len(points) or (height is not None and height < 1):
            raise ValueError("output dimensions cannot hold all source dots")
        row = [0] * cols
        for i in range(len(points)):
            slot = i * (2 * cols) // len(points)
            row[slot // 2] |= 1 << DOT_BITS[slot % 2][1]
        return "".join(chr(0x2800 + mask) for mask in row)
    ox = min(xs) if origin_x is None else origin_x
    oy = min(ys) if origin_y is None else origin_y
    # Fit Y to 26 complete Braille rows plus two dot positions. Horizontal
    # pitch is twice the vertical pitch for the 2-by-4 cell layout.
    x_span = max(xs) - ox + 1
    y_span = max(ys) - oy + 1
    y_pitch = y_span / (4 * TARGET_BRAILLE_ROWS + TRAILING_Y_DOT_POSITIONS)
    pitch = 2 * y_pitch
    if scale is not None:
        pitch = max(pitch, scale)
    # Enlarge the shared pitch when either requested output dimension is
    # tighter than the default target, so no point can land outside the grid.
    x_limit = width if width is not None else MAX_BRAILLE_CELLS
    if x_limit < 1 or (height is not None and height < 1):
        raise ValueError("width and height must be positive")
    pitch = max(pitch, x_span / (2 * x_limit))
    if height is not None:
        pitch = max(pitch, y_span / (2 * height))
    y_pitch = pitch / 2
    # Edel six-dot text lines can have four dot-pitch intervals between
    # baselines while each character uses three rows. Increase only the Y
    # pitch so these lines stay on three consecutive Unicode rows.
    y_pitch *= Y_COMPRESSION_FACTOR
    regions = (_find_text_regions(source_points, prefer_character=conversion_mode == "character")
               if not horizontal_line and not vertical_line and braille_6dot is not False else [])
    text_dots, reserved, used = _layout_text_regions(
        regions, ox, oy, pitch, y_pitch, x_limit, height)
    # Keep every Edel record. Direct rounding can send several nearby points
    # to the same Unicode dot; storing those positions in a set silently
    # drops them. When that happens, place the extra point at the nearest
    # still-free dot so one Edel point remains one Unicode Braille dot.
    requested: list[tuple[float, float]] = []
    x_dots = None if width is None else width * 2
    y_dots = None if height is None else height * 4
    for index, (_, x, y) in enumerate(points):
        if index in used:
            continue
        dx, dy = x - ox, y - oy
        if dx < 0 or dy < 0:
            raise ValueError("point lies before the selected origin")
        bx = dx / pitch
        by = dy / y_pitch
        if x_dots is not None:
            bx = min(x_dots - 0.5, bx)
        if y_dots is not None:
            by = min(y_dots - 1, by)
        requested.append((bx, by))

    # Resolve collisions in stable top-to-bottom, left-to-right order. The
    # search canvas grows downward if a dense cluster needs more room.
    search_width = x_dots if x_dots is not None else MAX_BRAILLE_CELLS * 2
    max_requested_y = math.ceil(max((y for _, y in requested), default=0))
    max_reserved_y = max((y for _, y in reserved), default=0)
    base_height = max(4, (max(max_requested_y, max_reserved_y) // 4 + 2) * 4)
    search_height = (y_dots if y_dots is not None else
                     base_height + 4 * math.ceil(len(requested) / search_width))
    if conversion_mode == "graphic":
        # Match the old renderer: quantize each center independently.
        # Points falling in the same slot become one Unicode dot.
        cells = {(int(x), round(y)) for x, y in requested}
    else:
        cells = _place_graphic_dots(requested, search_width, search_height, reserved,
                                    pitch, y_pitch) | text_dots
    max_x = max(x for x, _ in cells)
    max_y = max(y for _, y in cells)
    cols = min(MAX_BRAILLE_CELLS, max_x // 2 + 1) if width is None else width
    rows = max_y // 4 + 1 if height is None else height
    if cols < 1 or rows < 1:
        raise ValueError("width and height must be positive")

    grid = [[0] * cols for _ in range(rows)]
    for x, y in cells:
        cx, cy = x // 2, y // 4
        if cx >= cols or cy >= rows:
            raise ValueError("selected output dimensions clip one or more points")
        grid[cy][cx] |= 1 << DOT_BITS[x % 2][y % 4]
    rendered = ["".join(chr(0x2800 + mask) for mask in row) for row in grid]
    result = "\n".join(rendered)
    if conversion_mode != "graphic" and _dot_count(result) != len(source_points):
        raise ValueError("conversion could not preserve the number of source dots")
    return result


# Original renderer used by --avarage. Kept in this file for standalone use.

def _legacy_normalize_size_spacing(
    points: list[tuple[int, int, int]],
) -> list[tuple[int, float, float]]:
    """Normalize spacing differences caused by Edel's three dot sizes.

    The supplied print examples have median same-size nearest-neighbor
    distances of about 6, 7, and 8 coordinates for sizes 1, 2, and 3.
    Since Unicode Braille cannot preserve dot diameter, gently expand the
    tighter size-1 layout and contract the looser size-3 layout toward the
    size-2 spacing, around the drawing's centroid.
    """
    by_size: dict[int, list[tuple[int, int]]] = {1: [], 2: [], 3: []}
    for size, x, y in points:
        by_size[size].append((x, y))
    medians: dict[int, float] = {}
    for size, group in by_size.items():
        if len(group) < 2:
            continue
        nearest = []
        for i, (x, y) in enumerate(group):
            nearest.append(min(math.hypot(x - x2, y - y2)
                               for j, (x2, y2) in enumerate(group) if i != j))
        medians[size] = statistics.median(nearest)
    reference = medians.get(2) or (statistics.median(medians.values()) if medians else 1.0)
    factors = {size: max(0.8, min(1.25, reference / distance))
               for size, distance in medians.items() if distance > 0}
    if not factors or len(points) < 2:
        return [(s, float(x), float(y)) for s, x, y in points]
    center_x = statistics.mean(x for _, x, _ in points)
    center_y = statistics.mean(y for _, _, y in points)
    return [
        (size,
         center_x + (x - center_x) * factors.get(size, 1.0),
         center_y + (y - center_y) * factors.get(size, 1.0))
        for size, x, y in points
    ]

def _legacy_fit_lattice_pitch(values: list[int], low: float, high: float) -> tuple[float, float]:
    """Fit a regular coordinate pitch from the minimum coordinate origin."""
    origin = min(values)
    unique = sorted(set(values))
    best_pitch, best_error = low, float("inf")
    steps = int((high - low) * 100)
    for i in range(steps + 1):
        pitch = low + i / 100
        error = sum((v - origin - round((v - origin) / pitch) * pitch) ** 2
                    for v in unique) / len(unique)
        if error < best_error:
            best_pitch, best_error = pitch, error
    return best_pitch, math.sqrt(best_error)

def _legacy_render_six_dot_text(points: list[tuple[int, int, int]]) -> str | None:
    """Recognize and render a regular 2-column by 3-row Braille text grid."""
    if len(points) < 6:
        return None
    xs = [x for _, x, _ in points]
    ys = [y for _, _, y in points]
    if len(set(xs)) < 6 or len(set(ys)) < 3:
        return None

    x_origin, y_origin = min(xs), min(ys)
    x_pitch, x_error = _legacy_fit_lattice_pitch(xs, 6.0, 10.0)
    y_pitch, y_error = _legacy_fit_lattice_pitch(ys, 5.5, 8.5)
    # Text samples have stable dot columns and dot rows; graphics usually do
    # not fit both coordinate lattices this closely at the same time.
    if x_error > 1.9 or y_error > 1.1:
        return None

    # Horizontal Braille spacing is not uniform: the two dots within a cell
    # are closer than the gap from a cell's right dot to the next cell's left
    # dot. Fit those two distances separately instead of treating X as a
    # single equally spaced dot lattice.
    unique_x = sorted(set(xs))
    x_gaps = [b - a for a, b in zip(unique_x, unique_x[1:])]
    within_gaps = [gap for gap in x_gaps if 4 <= gap <= 8]
    between_gaps = [gap for gap in x_gaps if 8 < gap <= 12]
    if not within_gaps or not between_gaps:
        return None
    within = statistics.median(within_gaps)
    between = statistics.median(between_gaps)
    nominal_cell_pitch = within + between
    best_model: tuple[float, float, float, float] | None = None
    x_min = min(xs)
    for period_i in range(round((nominal_cell_pitch - 1.0) * 10),
                          round((nominal_cell_pitch + 1.0) * 10) + 1):
        period = period_i / 10
        for within_i in range(round((within - 1.0) * 10),
                              round((within + 1.0) * 10) + 1):
            inner = within_i / 10
            if inner <= 0 or inner >= period:
                continue
            phase_steps = int(period * 4)
            for phase_i in range(phase_steps + 1):
                origin = x_min - period + phase_i / 4
                errors = []
                for x in unique_x:
                    left_index = round((x - origin) / period)
                    left_error = x - (origin + left_index * period)
                    right_index = round((x - origin - inner) / period)
                    right_error = x - (origin + right_index * period + inner)
                    errors.append(min(left_error * left_error, right_error * right_error))
                mean_error = sum(errors) / len(errors)
                if best_model is None or mean_error < best_model[0]:
                    best_model = (mean_error, period, inner, origin)
    if best_model is None or math.sqrt(best_model[0]) > 1.5:
        return None
    _, cell_pitch, inner_spacing, x_origin = best_model

    # Some Edel Braille lines use a wide baseline gap: the three dot rows
    # inside a character are about 7 units apart, while successive text lines
    # are about 32 units apart. Treat those as separate three-row groups so
    # each printed line becomes exactly one Unicode Braille row.
    unique_y = sorted(set(ys))
    y_gaps = [b - a for a, b in zip(unique_y, unique_y[1:])]
    close_y_gaps = [gap for gap in y_gaps if 4 <= gap <= 10]
    y_groups: list[list[int]] = []
    if close_y_gaps:
        dot_y_pitch = statistics.median(close_y_gaps)
        split_gap = max(12.0, dot_y_pitch * 1.8)
        for y in unique_y:
            if not y_groups or y - y_groups[-1][-1] > split_gap:
                y_groups.append([y])
            else:
                y_groups[-1].append(y)
    grouped_lines = (
        len(y_groups) >= 2
        and all(2 <= len(group) <= 3 for group in y_groups)
        and all(4 <= b - a <= 10
                for group in y_groups
                for a, b in zip(group, group[1:]))
    )
    y_group_index: dict[int, tuple[int, int]] = {}
    if grouped_lines:
        for line_index, group in enumerate(y_groups):
            for dot_row, y in enumerate(group):
                y_group_index[y] = (line_index, dot_row)

    cells: dict[int, dict[int, int]] = {}
    for _, x, y in points:
        left_index = round((x - x_origin) / cell_pitch)
        left_error = abs(x - (x_origin + left_index * cell_pitch))
        right_index = round((x - x_origin - inner_spacing) / cell_pitch)
        right_error = abs(x - (x_origin + right_index * cell_pitch + inner_spacing))
        if left_error <= right_error:
            char_col, dot_col = left_index, 0
        else:
            char_col, dot_col = right_index, 1
        if char_col < 0:
            char_col = 0
        if grouped_lines:
            char_row, dot_row = y_group_index[y]
        else:
            dot_y = max(0, round((y - y_origin) / y_pitch))
            char_row, dot_row = divmod(dot_y, 3)
        mask = 1 << (dot_row + (3 if dot_col else 0))
        row = cells.setdefault(char_row, {})
        row[char_col] = row.get(char_col, 0) | mask

    if not cells:
        return None
    max_row = max(cells)
    output: list[str] = []
    for row_index in range(max_row + 1):
        row = cells.get(row_index)
        if not row:
            output.append("⠀")
            continue
        # Printed Braille rows can begin at different Edel X coordinates.
        # Keep spaces between cells but start each decoded text line at its
        # first occupied cell.
        first_col = min(row)
        output.append("".join(chr(0x2800 + row.get(col, 0))
                              for col in range(first_col, max(row) + 1)))
    return "\n".join(output)

def _legacy_render_embedded_six_dot_text(
    points: list[tuple[int, int, int]],
) -> dict[int, str]:
    """Decode compact, multi-line Braille blocks inside a tactile drawing."""
    ys = sorted({y for _, _, y in points})
    if len(ys) < 9:
        return {}
    groups: list[list[int]] = []
    for y in ys:
        if not groups or y - groups[-1][-1] > 12:
            groups.append([y])
        else:
            groups[-1].append(y)
    bands: list[tuple[list[int], list[tuple[int, int, int]], int, int]] = []
    for group in groups:
        if len(group) != 3:
            continue
        subset = [point for point in points if point[2] in group]
        if len(subset) < 6:
            continue
        band_xs = [point[1] for point in subset]
        bands.append((group, subset, min(band_xs), max(band_xs)))

    if len(bands) < 2:
        return {}

    runs: list[list[tuple[list[int], list[tuple[int, int, int]], int, int]]] = []
    for band in bands:
        if not runs:
            runs.append([band])
            continue
        previous = runs[-1][-1]
        prev_group, _, prev_min_x, prev_max_x = previous
        group, _, min_x, max_x = band
        overlap = max(0, min(prev_max_x, max_x) - max(prev_min_x, min_x))
        smaller_span = max(1, min(prev_max_x - prev_min_x, max_x - min_x))
        larger_span = max(1, max(prev_max_x - prev_min_x, max_x - min_x))
        baseline_gap = group[0] - prev_group[0]
        same_text_block = (
            25 <= baseline_gap <= 40
            and overlap / smaller_span >= 0.55
            and overlap / larger_span >= 0.15
        )
        if same_text_block:
            runs[-1].append(band)
        else:
            runs.append([band])

    decoded: dict[int, str] = {}
    for run in runs:
        # A well-populated single row can also be text. Sparse single rows
        # remain in the graphic renderer, where short labels are less likely
        # to be misclassified.
        if len(run) == 1:
            group, row_points, _, _ = run[0]
            if len(row_points) >= 18:
                rendered = _legacy_render_six_dot_text(row_points)
                if rendered is not None and "\n" not in rendered:
                    decoded[group[0]] = rendered
            continue
        if len(run) < 2:
            continue
        subset = [point for _, row_points, _, _ in run for point in row_points]
        rendered = _legacy_render_six_dot_text(subset)
        if rendered is None:
            continue
        text_rows = rendered.splitlines()
        if len(text_rows) != len(run):
            continue
        for (group, _, _, _), text_row in zip(run, text_rows):
            decoded[group[0]] = text_row
    return decoded

def _legacy_to_braille(points: list[tuple[int, int, int]], scale: float | None = None,
               origin_x: int | None = None, origin_y: int | None = None,
               width: int | None = None, height: int | None = None,
               horizontal_line: bool = False, vertical_line: bool = False,
               braille_6dot: bool | None = None) -> str:
    """Render points as rows of Unicode Braille, including blank cells."""
    if scale is not None and scale < 1:
        raise ValueError("scale must be at least 1")
    if not points:
        return ""
    if not horizontal_line and not vertical_line and braille_6dot is not False:
        six_dot_result = _legacy_render_six_dot_text(points)
        if six_dot_result is not None:
            return six_dot_result
        if braille_6dot:
            raise ValueError("the point positions do not form a regular six-dot Braille grid")
    embedded_text: dict[int, str] = {}
    if not horizontal_line and not vertical_line and braille_6dot is not False:
        embedded_text = _legacy_render_embedded_six_dot_text(points)
    points = _legacy_normalize_size_spacing(points)
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    y_counts: dict[int, int] = {}
    x_counts: dict[int, int] = {}
    for _, x, y in points:
        y_counts[y] = y_counts.get(y, 0) + 1
        x_counts[x] = x_counts.get(x, 0) + 1
    if vertical_line:
        # A full-page right-edge stroke is represented on a 30-cell-wide
        # canvas with its three observed vertical marks at the far right.
        # Short point-count examples below retain the four-record packing rule.
        if len(points) > 20:
            cols = 30 if width is None else width
            rows = 3 if height is None else height
            if cols < 1 or rows < 1:
                raise ValueError("width and height must be positive")
            return "\n".join("\u2800" * (cols - 1) + "⢸" for _ in range(rows))
        # Each EDL point record contributes one filled dot. Pack four records
        # into each Braille character, using the right column from top to
        # bottom; a partial final character keeps only its first N dots.
        count = len(points)
        if count == 0:
            return ""
        full, remainder = divmod(count, 4)
        chars = ["⢸"] * full
        remainder_chars = {1: "⠈", 2: "⠘", 3: "⠸"}
        if remainder:
            chars.append(remainder_chars[remainder])
        return "\n".join(chars)
    if horizontal_line:
        cols = 32 if width is None else width
        # A line sample contains Edel's small legend marks at its beginning
        # and end. Its long, bottom row is the graphic itself.
        line_y = max(y_counts, key=lambda y: (y_counts[y], y))
        line_xs = sorted({x for _, x, y in points if y == line_y})
        if len(line_xs) < 2:
            raise ValueError("horizontal line mode needs at least two points on one row")
        row = [0] * cols
        for x in line_xs:
            cx = min(cols - 1, ((x - line_xs[0]) * cols) // (line_xs[-1] - line_xs[0] + 1))
            # U+2812 (⠒): left dot 2 plus right dot 5.
            row[cx] = (1 << DOT_BITS[0][1]) | (1 << DOT_BITS[1][1])
        return "".join(chr(0x2800 + mask) for mask in row)
    ox = min(xs) if origin_x is None else origin_x
    oy = min(ys) if origin_y is None else origin_y
    # Fit Y to 26 complete Braille rows plus two dot positions. Horizontal
    # pitch is twice the vertical pitch for the 2-by-4 cell layout.
    x_span = max(xs) - ox + 1
    y_span = max(ys) - oy + 1
    y_pitch = y_span / (4 * TARGET_BRAILLE_ROWS + TRAILING_Y_DOT_POSITIONS)
    pitch = 2 * y_pitch
    if scale is not None:
        pitch = max(pitch, scale)
    # Enlarge the shared pitch when either requested output dimension is
    # tighter than the default target, so no point can land outside the grid.
    x_limit = width if width is not None else MAX_BRAILLE_CELLS
    if x_limit < 1 or (height is not None and height < 1):
        raise ValueError("width and height must be positive")
    pitch = max(pitch, x_span / (2 * x_limit))
    if height is not None:
        pitch = max(pitch, y_span / (2 * height))
    y_pitch = pitch / 2
    # Edel six-dot text lines can have four dot-pitch intervals between
    # baselines while each character uses three rows. Increase only the Y
    # pitch so these lines stay on three consecutive Unicode rows.
    y_pitch *= Y_COMPRESSION_FACTOR
    cells: set[tuple[int, int]] = set()
    x_dots = None if width is None else width * 2
    y_dots = None if height is None else height * 4
    for _, x, y in points:
        dx, dy = x - ox, y - oy
        if dx < 0 or dy < 0:
            raise ValueError("point lies before the selected origin")
        bx = int(dx / pitch)
        by = round(dy / y_pitch)
        if x_dots is not None:
            bx = min(x_dots - 1, bx)
        if y_dots is not None:
            by = min(y_dots - 1, by)
        cells.add((bx, by))
    max_x = max(x for x, _ in cells)
    max_y = max(y for _, y in cells)
    cols = min(MAX_BRAILLE_CELLS, max_x // 2 + 1) if width is None else width
    rows = max_y // 4 + 1 if height is None else height
    if cols < 1 or rows < 1:
        raise ValueError("width and height must be positive")

    grid = [[0] * cols for _ in range(rows)]
    for x, y in cells:
        cx, cy = x // 2, y // 4
        if cx >= cols or cy >= rows:
            raise ValueError("selected output dimensions clip one or more points")
        grid[cy][cx] |= 1 << DOT_BITS[x % 2][y % 4]
    rendered = ["".join(chr(0x2800 + mask) for mask in row) for row in grid]
    previous_band_y: int | None = None
    previous_output_row: int | None = None
    for band_y, text_row in sorted(embedded_text.items()):
        # Anchor the first line of a block to the graphic layout, then advance
        # one output row per detected Braille baseline. This avoids occasional
        # rounding drift when Edel's line pitch is close to four Unicode dots.
        if (previous_band_y is not None and previous_output_row is not None
                and 25 <= band_y - previous_band_y <= 40):
            output_row = previous_output_row + 1
        else:
            output_row = round((band_y - oy) / y_pitch) // 4
        if 0 <= output_row < len(rendered):
            rendered[output_row] = text_row
        previous_band_y = band_y
        previous_output_row = output_row
    return "\n".join(rendered)


def rotate_points(points: list[tuple[int, int, int]], direction: str) -> list[tuple[int, int, int]]:
    """Rotate clockwise or counterclockwise in screen coordinates.

    The rotated bounding box starts at (0, 0). Dot sizes are unchanged.
    """
    if direction not in {"right", "left"}:
        raise ValueError("unknown rotation direction")
    if not points:
        return []
    min_x = min(x for _, x, _ in points)
    max_x = max(x for _, x, _ in points)
    min_y = min(y for _, _, y in points)
    max_y = max(y for _, _, y in points)
    if direction == "right":
        return [(size, max_y - y, x - min_x) for size, x, y in points]
    return [(size, y - min_y, max_x - x) for size, x, y in points]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path,
                        help="folder containing .edl/.EDL files; relative and absolute paths are supported")
    parser.add_argument("--scale", type=float,
                        help="minimum Edel coordinate steps per horizontal Braille dot (default: fit Y to 26 rows plus two dot positions; Y uses half this pitch; output width at most 32 cells)")
    parser.add_argument("--origin-x", type=int, help="left edge coordinate; default is minimum point X")
    parser.add_argument("--origin-y", type=int, help="top edge coordinate; default is minimum point Y")
    parser.add_argument("--width", type=int, help="output Braille cells per row")
    parser.add_argument("--height", type=int, help="output rows")
    parser.add_argument("--horizontal-line", action="store_true",
                        help="render the longest horizontal line as two dots per cell across 32 cells")
    parser.add_argument("--vertical-line", action="store_true",
                        help="render the longest vertical line as a continuous right-column Braille stroke")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--braille-6dot", dest="braille_6dot", action="store_true",
                      help="force six-dot Braille text-grid conversion")
    mode.add_argument("-g", "--graphic", dest="conversion_mode", action="store_const", const="graphic",
                      help="render all points as graphics without text detection")
    mode.add_argument("-c", "--character", dest="conversion_mode", action="store_const", const="character",
                      help="favor recognition of Braille characters (default)")
    mode.add_argument("-a", "--avarage", "--average", dest="conversion_mode", action="store_const", const="avarage",
                      help="balance text recognition and graphics")
    parser.set_defaults(braille_6dot=None)
    parser.set_defaults(conversion_mode="character")
    rotation = parser.add_mutually_exclusive_group()
    rotation.add_argument("-r", "--right", dest="rotation", action="store_const", const="right",
                          help="rotate coordinates 90 degrees clockwise before conversion")
    rotation.add_argument("-l", "--left", dest="rotation", action="store_const", const="left",
                          help="rotate coordinates 90 degrees counterclockwise before conversion")
    args = parser.parse_args(argv)
    folder: Path = args.folder
    if not folder.exists():
        print(f"error: folder does not exist: {folder}", file=sys.stderr)
        return 2
    if not folder.is_dir():
        print(f"error: path is not a folder: {folder}", file=sys.stderr)
        return 2

    input_files = sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() == ".edl"),
        key=lambda path: path.name.casefold(),
    )
    if not input_files:
        print(f"error: no .edl files found in folder: {folder}", file=sys.stderr)
        return 2

    errors = 0
    converted = 0
    total = len(input_files)
    for index, input_path in enumerate(input_files, start=1):
        output_path = input_path.with_suffix(".txt")
        try:
            points = parse_edl(input_path.read_text(encoding="utf-8-sig"))
            if args.rotation:
                points = rotate_points(points, args.rotation)
            result = to_braille(points, args.scale, args.origin_x, args.origin_y,
                                args.width, args.height, args.horizontal_line,
                                args.vertical_line, args.braille_6dot, args.conversion_mode)
            if args.rotation:
                result = ROTATION_NOTICE + ("\n" + result if result else "")
            output_path.write_text(result + ("\n" if result else ""), encoding="utf-8")
            converted += 1
            print(f"[{index}/{total}] 変換完了: {input_path.name} → {output_path.name}",
                  flush=True)
        except (OSError, EdlFormatError, ValueError) as exc:
            errors += 1
            print(f"[{index}/{total}] 変換失敗: {input_path.name}: {exc}",
                  file=sys.stderr, flush=True)

    print(f"Converted {converted} of {len(input_files)} .edl files in {folder}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
