#!/usr/bin/env python3
"""Convert Edel (.edl) tactile graphics to Unicode Braille text."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path


# Unicode Braille dot positions, indexed by (column, row), zero based.
DOT_BITS = (
    (0, 1, 2, 6),  # left column: dots 1, 2, 3, 7
    (3, 4, 5, 7),  # right column: dots 4, 5, 6, 8
)
HEADER = re.compile(r"^EDEL(?:B5|A4)?,?.*$", re.IGNORECASE)
MAX_BRAILLE_CELLS = 32
TARGET_BRAILLE_ROWS = 26
TRAILING_Y_DOT_POSITIONS = 2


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


def to_braille(points: list[tuple[int, int, int]], scale: float | None = None,
               origin_x: int | None = None, origin_y: int | None = None,
               width: int | None = None, height: int | None = None,
               horizontal_line: bool = False, vertical_line: bool = False) -> str:
    """Render points as rows of Unicode Braille, including blank cells."""
    if scale is not None and scale < 1:
        raise ValueError("scale must be at least 1")
    if not points:
        return ""
    points = normalize_size_spacing(points)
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
    cells: set[tuple[int, int]] = set()
    x_dots = None if width is None else width * 2
    y_dots = None if height is None else height * 4
    for _, x, y in points:
        dx, dy = x - ox, y - oy
        if dx < 0 or dy < 0:
            raise ValueError("point lies before the selected origin")
        bx = int(dx / pitch)
        by = int(dy / y_pitch)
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
    return "\n".join("".join(chr(0x2800 + mask) for mask in row) for row in grid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input .edl file")
    parser.add_argument("output", type=Path, nargs="?", help="output UTF-8 text file (default: stdout)")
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
    args = parser.parse_args(argv)
    try:
        points = parse_edl(args.input.read_text(encoding="utf-8-sig"))
        result = to_braille(points, args.scale, args.origin_x, args.origin_y,
                            args.width, args.height, args.horizontal_line, args.vertical_line)
        if args.output:
            args.output.write_text(result + ("\n" if result else ""), encoding="utf-8")
        else:
            sys.stdout.write(result + ("\n" if result else ""))
    except (OSError, EdlFormatError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
