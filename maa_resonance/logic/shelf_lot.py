"""Geometry of the small white stock field on a 720p product card."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np


# Bright cores of right-aligned shelf digits, 8x10 pixels on PC and MuMu.
# The shelf font differs from the cart (notably the descending tail of 9).
# Compare only an observed reading. Never predict a quantity from a bitmap.
_DIGITS = {
    1: (8, 56, 72, 8, 8, 8, 8, 8, 8, 8),
    2: (60, 70, 2, 2, 4, 8, 16, 48, 112, 126),
    3: (124, 68, 6, 4, 28, 12, 2, 2, 70, 124),
    4: (8, 16, 16, 32, 32, 64, 127, 6, 4, 4),
    5: (60, 64, 64, 96, 124, 6, 2, 2, 68, 56),
    6: (8, 16, 48, 32, 124, 70, 66, 66, 70, 60),
    7: (126, 6, 4, 12, 8, 8, 24, 16, 48, 32),
    8: (60, 34, 98, 36, 60, 34, 66, 66, 102, 60),
    9: (60, 66, 66, 66, 102, 60, 4, 8, 16, 16),
}


@dataclass(frozen=True)
class ShelfLot:
    bottom: int
    ends: tuple[int, ...]
    bitmap: tuple[int, ...]

    def clipped_suffixes(self, value: int, entries: list[dict[str, Any]]) -> set[str]:
        """Require a complete extra glyph entirely to the left of every OCR box."""
        if len(str(value)) >= len(self.ends):
            return set()
        digits = [e for e in entries if re.search(r"\d", e["text"])]
        if not digits or any(e["box"][0] < self.ends[0] for e in digits):
            return set()
        # Preserve a leading zero in e.g. "08" when checking the full lot.
        return {str(value), *(re.sub(r"\D", "", e["text"]) for e in digits)}

    def covers_suffixes(self, value: int, truncated: set[str]) -> bool:
        digits = str(value)
        return len(digits) == len(self.ends) and all(digits.endswith(n) for n in truncated)

    def matches(self, digit: int) -> bool:
        if len(self.ends) != 1 or digit not in _DIGITS:
            return False
        return sum((a ^ b).bit_count() for a, b in zip(self.bitmap, _DIGITS[digit])) <= 6


def shelf_lot(image: Any, top: int) -> ShelfLot | None:
    """Find the white footer, then check all stems and gaps across the full icon."""
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        return None
    if not 180 <= top <= 654:
        return None
    # Allow a few pixels of title jitter, but require a continuous footer
    # ending at the dark gutter. A cropped corner is not a field boundary.
    strip = image[top:top+28, 560:615]
    white = strip[:, :53].min(axis=2) >= 220
    footer = (white.sum(axis=1) >= 50) & (strip[:, -1].max(axis=1) < 100)
    rows = np.flatnonzero(footer[:-1] & footer[1:])
    if not rows.size or not 20 <= rows[0] <= 25:
        return None
    end = int(rows[0])
    ink = white[end-13:end]
    edges = np.flatnonzero(np.diff(np.r_[0, ink.any(axis=0), 0]))
    if not 2 <= len(edges) <= 10 or not 47 <= edges[-1] <= 51:
        return None
    ends = []
    for left, right in edges.reshape(-1, 2):
        glyph = ink[:, left:right]
        if (not 3 <= right - left <= 8 or not 9 <= glyph.any(axis=1).sum() <= 11
                or glyph.sum() < 11 or (ends and not 6 <= 560 + right - ends[-1] <= 11)):
            return None
        ends.append(560 + int(right))
    bits = np.packbits(ink[2:12, 42:50], axis=1).ravel()
    return ShelfLot(top + end, tuple(ends), tuple(map(int, bits)))


def has_stock_digits(entries: list[dict[str, Any]], center_y: float) -> bool:
    """Weak and conflicting numerals in the named card still veto a fallback."""
    return any(555 <= e["center_x"] <= 640 and 40 <= e["center_y"] - center_y <= 84
               and re.search(r"\d", e["text"]) for e in entries)
