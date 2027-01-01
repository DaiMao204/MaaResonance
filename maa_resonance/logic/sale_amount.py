"""Independent native-size check of an OCR-proposed, six-digit sale total."""
from __future__ import annotations

import numpy as np

from .sale_digit_rows import AMOUNT_ROWS


def _bits(rows) -> int:
    # Each row uses at most 13 of 16 bits. Padding keeps all ink, even
    # when comparing masks shifted by one pixel in opposite directions.
    return sum(int(row) << (16 * y) for y, row in enumerate(rows))


_SAMPLES = {char: tuple({_bits(rows) for rows in variants}) for char, variants in AMOUNT_ROWS.items()}


def _digit_agrees(glyph: np.ndarray, expected: str) -> bool | None:
    height, width = glyph.shape
    if not 8 <= height <= 18 or not 2 <= width <= 13:
        return None
    bits = _bits(glyph @ (1 << np.arange(width)))
    # Put the reference at (1, 1), and the observation at (0..2, 0..2).
    # Count the union over both complete masks, never crop to their overlap.
    shifts = [bits << (16 * y + x) for y in range(3) for x in range(3)]
    scores = {}
    for char, samples in _SAMPLES.items():
        best = 0.0
        for reference in samples:
            overlap = max((other & (reference << 17)).bit_count() for other in shifts)
            union = bits.bit_count() + reference.bit_count() - overlap
            best = max(best, overlap / union)
        scores[char] = best
    winner = max(scores, key=scores.get)
    match = scores.pop(winner)
    if match < .72 or match - max(scores.values()) < .08:
        return None
    return winner == expected


def sale_amount_agrees(area: np.ndarray, digits: str) -> bool | None:
    """Return False only on a clear contradiction from a complete six-digit row.

    An uncertain row cannot qualify for a new read or veto an ordinary
    confirmation. Never split touching strokes to construct a reading.
    """
    if len(digits) != 6 or any(c not in _SAMPLES for c in digits) or digits[0] == "0":
        return None
    confirmed = False
    uncertain = False
    for threshold in (165, 178, 152):
        mask = (area[:, :, 2] > threshold) & (area[:, :, 1] > 130)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.any(axis=0), 0]))
        if len(edges) < 2 * len(digits):
            continue
        if len(edges) != 2 * len(digits):
            uncertain = True
            continue
        comparisons = []
        for digit, (left, right) in zip(digits, edges.reshape(-1, 2), strict=True):
            segment = mask[:, left:right]
            rows = np.flatnonzero(segment.any(axis=1))
            comparisons.append(_digit_agrees(segment[rows[0]:rows[-1]+1], digit))
        if None in comparisons:
            uncertain = True
        elif not all(comparisons):
            return False
        else:
            confirmed = True
    return True if confirmed and not uncertain else None
