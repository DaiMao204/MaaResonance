"""Geometry of the small white stock field on a 720p product card."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import numpy as np

from .numeric_glyphs import DigitTemplates
from .numeric_ocr import NumericReading, entry_score
from .trade_parser import initial_stock_depleted, visible_product_unlock_status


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


def _footer(image: Any, top: int) -> int | None:
    """Locate the full white footer and its dark right gutter without using OCR boxes."""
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
    return top + int(rows[0])


def shelf_lot(image: Any, top: int) -> ShelfLot | None:
    bottom = _footer(image, top)
    if bottom is None:
        return None
    ink = image[bottom-13:bottom, 560:613].min(axis=2) >= 220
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
    return ShelfLot(bottom, tuple(ends), tuple(map(int, bits)))


@dataclass(frozen=True)
class StockLine:
    """A visual cross-check. Only a complete OCR result can supply the quantity."""
    bottom: int
    digits: str

    def rois(self) -> tuple[list[int], ...]:
        return tuple([x, self.bottom - 13, 615 - x, 13] for x in (560, 569))

    def matches_card(self, entries: list[dict[str, Any]], good: str, center_y: float) -> bool:
        row = visible_product_unlock_status(entries, [good]).get(good)
        return bool(row and row["unlocked"] and abs(row["center_y"] - center_y) <= 4
                    and not initial_stock_depleted(entries) and not self.conflicts(entries, center_y))

    def check(self, entries: list[dict[str, Any]], roi: list[int]) -> NumericReading[int]:
        texts = tuple(e.get("text", "") for e in entries)
        if not entries:
            return NumericReading("missing")
        if texts != (self.digits,):
            return NumericReading("conflict", texts=texts)
        if roi not in self.rois() or [entries[0].get(k) for k in ("x", "y", "w", "h")] != roi:
            return NumericReading("invalid", texts=texts)
        score = entry_score(entries[0], require_score=True)
        if score is None or score < .9:
            return NumericReading("weak", texts=texts)
        return NumericReading("ok", int(self.digits), texts)

    def _aligned_box(self, entry: dict[str, Any]) -> bool:
        """A text detector can include padding, but its centre must stay on the right cells."""
        text = entry["text"]
        if not text or text not in self.digits:
            return False
        x, y, w, h = (entry.get(k) for k in ("x", "y", "w", "h"))
        if not all(isinstance(v, int) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            return False
        # OCR padding may approach a cell but may not add or omit a whole digit.
        if (abs(y + h/2 - (self.bottom - 6.5)) > 4 or not 6 <= h <= 19
                or w < 5 * len(text) or abs(w - 9 * len(text)) >= 9):
            return False
        for offset in range(len(self.digits) - len(text) + 1):
            left = 610 - 9 * (len(self.digits) - offset)
            if self.digits.startswith(text, offset) and abs(x + w/2 - (left + 4.5 * len(text))) < 4.5:
                return True
        return False

    def detector_score(self, entries: list[dict[str, Any]]) -> float | None:
        """Only a single aligned detection of the complete amount can be confirmed."""
        if len(entries) != 1 or entries[0]["text"] != self.digits or not self._aligned_box(entries[0]):
            return None
        return entry_score(entries[0], require_score=True)

    def conflicts(self, entries: list[dict[str, Any]], center_y: float) -> bool:
        for entry in entries:
            if not has_stock_digits([entry], center_y):
                continue
            score = entry_score(entry, require_score=True)
            if score is None or (score >= .7 and entry["text"] != self.digits
                                 and not self._aligned_box(entry)):
                return True
        return False


@lru_cache(maxsize=1)
def _shelf_templates() -> DigitTemplates:
    return DigitTemplates.load(Path(__file__).with_name("shelf_digits.npz"), (13, 9))


def verified_stock_line(image: Any, top: int) -> StockLine | None:
    """Check the complete row of right-aligned 9 px cells, including unused leading cells."""
    bottom = _footer(image, top)
    if bottom is None:
        return None
    strip = image[bottom-13:bottom, 560:615].min(axis=2)
    cells = strip[:, 5:50].reshape(13, 5, 9).transpose(1, 0, 2)
    scores = _shelf_templates().similarities(cells)
    order = np.argsort(scores, axis=1)
    best = order[:, -1]
    peak = scores[np.arange(5), best]
    gap = peak - scores[np.arange(5), order[:, -2]]
    # The two controls measure different failure modes: a weak shape and
    # two near-identical shapes. Never skip an ambiguous middle digit.
    active = np.flatnonzero(peak >= .72)
    if len(active) < 2 or not np.array_equal(active, np.arange(active[0], 5)):
        return None
    if best[active[0]] == 0 or (gap[active] < .10).any():
        return None
    # Check both margins. A bright sign, an unrecognized leading stroke
    # or part of another group cannot disappear when the OCR crop changes.
    first = int(active[0])
    if ((peak[:first] >= .48).any() or (strip[2:11, :5 + 9*first] >= 230).any()
            or (strip[2:11, 50:53] >= 230).any()):
        return None
    return StockLine(bottom, "".join(str(d) for d in best[first:]))


def has_stock_digits(entries: list[dict[str, Any]], center_y: float) -> bool:
    """Weak and conflicting numerals in the named card still veto a fallback."""
    return any(555 <= e["center_x"] <= 640 and 40 <= e["center_y"] - center_y <= 84
               and re.search(r"\d", e["text"]) for e in entries)


def unresolved_stock_conflicts(pages: list[dict[str, Any]]) -> set[str]:
    """Only a later verified named row can resolve a disputed lot in this scan."""
    pending = set()
    for page in pages:
        for row in page.get("records") or []:
            good = row.get("good")
            if not good:
                continue
            selection = (row.get("row_lot_ocr") or {}).get("candidate_selection") or {}
            if selection.get("digit_conflict"):
                pending.add(good)
            elif row.get("buy_lot_trusted") and selection.get("verified_digits") == str(row.get("buy_lot")):
                pending.discard(good)
    return pending
