"""Independent pixel evidence for small quantities on the 1280x720 UI.

Compare a proposed reading only. Never turn a nearest glyph into a number
when the text and the domain checks provide no candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


def _strokes(tiles: np.ndarray) -> np.ndarray:
    """Normalize local contrast, suppressing the underlying card artwork."""
    data = tiles.astype(np.float32)
    pad = np.pad(data, ((0, 0), (1, 1), (1, 1)), mode="edge")
    diff = data - .25 * (pad[:, 2:, 1:-1] + pad[:, :-2, 1:-1]
                         + pad[:, 1:-1, 2:] + pad[:, 1:-1, :-2])
    flat = diff.reshape(len(tiles), -1)
    return flat / np.maximum(1, np.linalg.norm(flat, axis=1, keepdims=True))


def _half_pixel_tiles(tiles: np.ndarray) -> np.ndarray:
    """Bilinear samples at a fixed 3x3 grid, including the original centre."""
    data = tiles.astype(np.float32)
    _, h, w = data.shape
    padded = np.pad(data, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return np.concatenate([
        (data + padded[:, 1:h+1, x:x+w] + padded[:, y:y+h, 1:w+1] + padded[:, y:y+h, x:x+w]) * .25
        for y in range(3) for x in range(3)
    ])


@dataclass(frozen=True)
class DigitTemplates:
    """Use samples from the same UI field. Scores are correlations, not OCR confidence."""
    labels: np.ndarray
    features: np.ndarray

    @classmethod
    def load(cls, path: Path, size: tuple[int, int], *, half_pixel: bool = False) -> DigitTemplates:
        with np.load(path, allow_pickle=False) as data:
            tiles, labels = data["glyphs"], data["labels"]
        if (labels.ndim != 1 or tiles.shape != (len(labels), *size)
                or tiles.dtype != np.uint8 or labels.dtype != np.uint8
                or set(labels.tolist()) != set(range(10))):
            raise ValueError("Invalid digit template set")
        if half_pixel:
            tiles = _half_pixel_tiles(tiles)
            labels = np.tile(labels, 9)
        return cls(labels, _strokes(tiles))

    def similarities(self, cells: np.ndarray) -> np.ndarray:
        """One score per digit per cell. Allow one pixel of vertical alignment error."""
        padded = np.pad(cells, ((0, 0), (1, 1), (0, 0)), mode="edge")
        scores = np.maximum.reduce([
            _strokes(padded[:, shift:shift + cells.shape[1]]) @ self.features.T
            for shift in range(3)
        ])
        return np.stack([scores[:, self.labels == d].max(axis=1) for d in range(10)], axis=1)


# Row bitmaps for bright foreground on the dark cart and slider. Width is
# encoded by the highest set bit. Keep small glyphs such as '-' at native size.
_ROWS = {
    "0": (60, 126, 102, 99, 227, 195, 195, 227, 102, 102, 62),
    "1": (3, 7, 15, 27, 3, 3, 3, 3, 3, 3, 3),
    "2": (60, 103, 67, 3, 2, 6, 12, 24, 48, 112, 127),
    "3": (60, 102, 2, 6, 14, 14, 2, 3, 67, 103, 62),
    "4": (12, 28, 28, 60, 108, 76, 204, 510, 511, 12, 12),
    "5": (63, 63, 48, 48, 62, 63, 3, 3, 99, 99, 62),
    "6": (30, 51, 96, 96, 126, 115, 99, 97, 97, 51, 62),
    "7": (127, 63, 6, 4, 12, 8, 24, 16, 16, 48, 48),
    "8": (60, 102, 102, 102, 126, 62, 102, 195, 195, 102, 126),
    "9": (60, 102, 66, 195, 67, 103, 63, 3, 3, 102, 60),
    "+": (8, 8, 28, 127, 60, 8, 8),
    "-": (14, 15),
    "/": (1, 1, 3, 3, 2, 2, 2, 6, 4, 4, 4),
}


@lru_cache(maxsize=128)
def _reference(char: str, height: int, width: int) -> np.ndarray:
    rows = _ROWS[char]
    bits = max(rows).bit_length()
    ys = ((np.arange(height) + 0.5) * len(rows) / height).astype(int)
    xs = ((np.arange(width) + 0.5) * bits / width).astype(int)
    return (np.asarray(rows)[ys, None] >> (bits - 1 - xs)) & 1


def matches_numeric_strip(strip: np.ndarray, expected: str) -> bool:
    """Check the complete sequence, separate components and slash geometry."""
    if not isinstance(strip, np.ndarray) or strip.ndim != 3 or strip.shape[2] < 3 or not expected:
        return False
    if any(c not in _ROWS for c in expected):
        return False
    for threshold in (165, 178, 152):
        mask = (strip[:, :, 2] > threshold) & (strip[:, :, 1] > 130)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.any(axis=0), 0]))
        if len(edges) != 2 * len(expected):
            continue
        errors = []
        for char, (left, right) in zip(expected, edges.reshape(-1, 2)):
            glyph = mask[:, left:right]
            glyph = glyph[glyph.any(axis=1)]
            h, w = glyph.shape
            if not 2 <= w <= 13 or not 1 <= h <= 18 or (char.isdigit() and h < 8):
                break
            if char == "/" and (h < 8 or w > h * 0.55 or
                                glyph[:3].nonzero()[1].mean() <= glyph[-3:].nonzero()[1].mean()):
                break
            if (char == "-" and h >= w) or (char == "+" and h < 5):
                break
            errors.append(float(np.mean(glyph != _reference(char, h, w))))
        if len(errors) == len(expected) and max(errors) < 0.39 and np.mean(errors) < 0.22:
            return True
    return False


def _two_closed_loops(glyph: np.ndarray) -> bool:
    """Require two distinct interior spaces, with the upper one above the lower one."""
    h, w = glyph.shape
    if not 8 <= h <= 16 or not 5 <= w <= 11:
        return False
    dark = set(zip(*np.nonzero(~glyph)))
    holes = []
    while dark:
        queue = [dark.pop()]
        touches_edge = False
        for y, x in queue:
            if y in (0, h - 1) or x in (0, w - 1):
                touches_edge = True
            for point in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if point in dark:
                    dark.remove(point)
                    queue.append(point)
        if not touches_edge:
            holes.append(queue)
    if len(holes) != 2 or any(len(hole) < 4 for hole in holes):
        return False
    upper, lower = sorted(holes, key=min)
    return max(y for y, _ in upper) < h / 2 <= min(y for y, _ in lower)


def matches_cart_overlap(
    image: np.ndarray, operand: str, overlap: tuple[int, int], *, disputed_eight: bool,
) -> bool:
    """Check the disputed position against the whole operand and the visible slash."""
    if (not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3)
            or image.dtype != np.uint8 or not operand or not operand[-1].isdigit()
            or (disputed_eight and not operand.endswith("8"))):
        return False
    strip = image[382:410, 1095:1206]
    if not matches_numeric_strip(strip, operand + "/"):
        return False
    # Do not infer a number. A genuine extra digit before the slash, or a
    # different digit under the two OCR boxes, must veto a repeated suffix.
    # A threshold can move one edge of a glyph by a pixel (half a pixel
    # at its centre). Keep the stricter 8 vs 3 geometry and closed loops.
    tolerance = 0 if disputed_eight else .5
    for threshold in (165, 178, 152):
        mask = (strip[:, :, 2] > threshold) & (strip[:, :, 1] > 130)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.any(axis=0), 0]))
        if len(edges) != 2 * (len(operand) + 1):
            return False
        left, right, slash, _ = edges[-4:]
        if not overlap[0] - tolerance <= 1095 + (left + right) / 2 < overlap[1] <= 1095 + slash:
            return False
        glyph = mask[:, left:right]
        rows = np.flatnonzero(glyph.any(axis=1))
        glyph = glyph[rows[0]:rows[-1] + 1]
        if disputed_eight:
            if not _two_closed_loops(glyph):
                return False
        else:
            h, w = glyph.shape
            if not 8 <= h <= 16 or not 2 <= w <= 13:
                return False
            error = np.count_nonzero(glyph != _reference(operand[-1], h, w))
            if any(np.count_nonzero(glyph != _reference(d, h, w)) <= error
                   for d in "0123456789" if d != operand[-1]):
                return False
    return True


def matches_total_coin(
    image: np.ndarray, row_top: int, mark: dict[str, int], amount: dict[str, int], digits: str,
    *, native_sale: bool = False,
) -> bool:
    """Check the icon and *all* glyphs of the unsigned checkout total on the same BGR frame."""
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        return False
    if not all(isinstance(box.get(key), int) for box in (mark, amount) for key in ("x", "y", "w", "h")):
        return False
    if row_top not in (532, 565):
        return False
    origin = row_top - 2
    row = image[origin:origin + 35, 1135:1271]
    b, g, r = row.astype(np.int16).transpose(2, 0, 1)
    gold = (r > 100) & (r - b > 55) & (g - b > 35) & (r - g > 5)
    # The sale panel has a vertical gold border beyond the amount.
    # Only exclude it from the icon and glyph masks. Check white strokes
    # across the original full width below, including the border.
    end = 1260 - 1135 if row_top == 565 else row.shape[1]
    ys, xs = np.nonzero(gold[:, :end])
    if not xs.size:
        return False
    left, right = xs.min(), xs.max() + 1
    top, bottom = ys.min(), ys.max() + 1
    # Both controllers show one rounded, roughly 20px coin. It moves with
    # the length of the amount. A few yellow pixels are not an icon.
    icon = gold[top:bottom, left:right]
    h, w = icon.shape
    if (not 16 <= h <= 23 or abs(h - w) > 2 or left == 0 or abs(top + h / 2 - 18) > 3
            or not .75 <= icon.mean() <= .97 or not icon[3:-3, 3:-3].all()):
        return False

    x, y = mark["x"] - 1135, mark["y"] - origin
    width, height = mark["w"], mark["h"]
    if (not 0 < width <= w or not 0 < height <= h + 2
            or not 0 <= x < x + width <= right or not 0 <= y < y + height <= len(row)
            or gold[y:y + height, x:x + width].mean() < .65):
        return False

    # A white stroke on/before the coin or outside the amount box could
    # be a sign or a missing leading digit. Check the whole suffix, not a
    # crop derived from the OCR text, so a truncated box cannot hide one.
    white = (b > 130) & (g > 130) & (r > 150)
    # On scaled frames the bright bevel of a verified coin can also pass
    # the white threshold. Exclude only gold-tinted pixels on its outer
    # two pixels. Keep neutral strokes, the centre and both gaps intact.
    rim = ((r - b >= 45) & (g - b >= 30) & (r - g > 5))[top:bottom, left:right]
    rim[2:-2, 2:-2] = False
    white[top:bottom, left:right] &= ~rim
    ys, xs = np.nonzero(white)
    x, y = amount["x"] - 1135, amount["y"] - origin
    if (not xs.size or not right < x <= xs.min() <= xs.max() < x + amount["w"] <= end
            or not 0 <= y <= ys.min() <= ys.max() < y + amount["h"] <= row.shape[0]):
        return False
    if row_top == 565 and len(digits) == 6:
        from .sale_amount import sale_amount_agrees

        # Two OCR passes can make the same error on these pixels.
        # Even the ordinary route must honour a clear contradiction.
        agreement = sale_amount_agrees(row[y:y+amount["h"], x:x+amount["w"]], digits)
        if native_sale:
            return agreement is True
        if agreement is False:
            return False
    elif native_sale:
        return False
    return matches_numeric_strip(row[:, right:end], digits)


def verify_drink_counter(image: np.ndarray, observed: int) -> int | None:
    """Check the gold N/6 in the rest tooltip against its own denominator.

    The OCR field to the left is an ingredient count. A zero in this field
    can otherwise suppress all free drinks until the next daily reset.
    """
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return None
    b, g, r = image[215:278, 933:1022].astype(np.int16).transpose(2, 0, 1)
    mask = (r > 170) & (g > 108) & (b < 100) & (r - g > 22) & (g - b > 70)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.any(axis=0), 0]))
    if len(edges) != 6:
        return None
    glyphs = []
    for pos, (left, right) in enumerate(edges.reshape(-1, 2)):
        strip = mask[:, left:right]
        top, bottom = np.flatnonzero(strip.any(axis=1))[[0, -1]]
        h, w = bottom - top + 1, right - left
        if (not 36 <= h <= 47 or not 8 <= w <= 24 or abs(top - 11) > 5
                or abs((left + right) / 2 - (20, 45, 69)[pos]) > 5):
            return None
        crop = strip[top:bottom+1]
        glyphs.append(crop[((np.arange(41) + .5) * h / 41).astype(int)[:, None],
                           ((np.arange(18) + .5) * w / 18).astype(int)])
    digit, slash, six = glyphs
    if (not .13 < slash.mean() < .34 or slash[:6, 12:].mean() < .32
            or slash[-6:, :6].mean() < .32 or slash[:6, :6].any() or slash[-6:, 12:].any()):
        return None

    def loop_and_stem(a: np.ndarray) -> bool:
        return (a[1:5, 5:13].mean() > .62 and a[11:28, :5].mean() > .66
                and a[25:32, 13:].mean() > .66 and a[24:32, 7:11].mean() < .19
                and a[36:40, 5:13].mean() > .66)

    def is_six(a: np.ndarray) -> bool:
        return (loop_and_stem(a) and a[11:16, 13:].mean() < .19
                and a[17:22, 7:12].mean() > .54)

    if not is_six(six):
        return None
    if loop_and_stem(digit) and digit[11:16, 13:].mean() > .68 and digit[12:28, 7:11].mean() < .19:
        return 0
    if observed in (0, 6):
        # Require the whole title digit, including the open upper right,
        # crossbar and lower hole. A clipped 0 or a 5 cannot become a 6.
        return 6 if is_six(digit) and (digit != six).mean() <= .13 else None
    return observed
