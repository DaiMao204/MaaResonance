"""Independent pixel evidence for small quantities on the 1280x720 UI.

Compare a proposed reading only. Never turn a nearest glyph into a number
when the text and the domain checks provide no candidate.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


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
