"""Geometry of the small white stock field on a 720p product card."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import numpy as np

from .numeric_glyphs import DigitTemplates
from .numeric_ocr import NumericReading, entry_score, normalize_number
from .trade_parser import initial_stock_depleted, trade_good_clipped_below, visible_product_unlock_status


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


def same_stock_card(row: dict[str, Any] | None, center_y: float) -> bool:
    """A moving list can lose its footer before the title leaves the page."""
    return bool(row and row["unlocked"] and abs(row["center_y"] - center_y) <= 4)


def shifted_stock_page(previous: dict[str, dict[str, Any]], current: dict[str, dict[str, Any]]) -> bool:
    """Two or more named rows must agree on a short scroll of the same shelf."""
    if len(previous) < 2 or not previous.keys() <= current.keys():
        return False
    shifts = []
    revealed_lock = False
    for good, old in previous.items():
        new = current[good]
        if old["unlocked"] != new["unlocked"]:
            # A title can enter the list before its investment requirement.
            # Only a newly exposed lock on the last row is conclusive. Never
            # use that row as one of the two anchors, or infer an unlock.
            if (revealed_lock or not old["unlocked"] or not new.get("locked")
                    or not trade_good_clipped_below(old["center_y"], 690)
                    or trade_good_clipped_below(new["center_y"], 690)
                    or any(row["center_y"] > new["center_y"] for row in current.values())):
                return False
            revealed_lock = True
        shifts.append(new["center_y"] - old["center_y"])
    if revealed_lock and len(shifts) < 3:
        return False
    # Cards are 119px tall. A shift reaching half a card, a single
    # drifting title, or opposing directions cannot establish continuity.
    if (max(shifts) - min(shifts) > 4 or max(map(abs, shifts)) >= 59.5
            or not (min(shifts) > 4 or max(shifts) < -4)):
        return False
    appeared = current.keys() - previous.keys()
    if not appeared:
        return True
    if len(appeared) != 1 or max(shifts) >= 0:
        return False
    # The new bottom title may enter the OCR region before its stock
    # field does. It cannot establish the shift or contribute a quantity.
    last = current[next(iter(appeared))]
    y = last["center_y"]
    gap = y - max(current[good]["center_y"] for good in previous)
    return (last["unlocked"] and trade_good_clipped_below(y, 690)
            and y - max(shifts) > 671 and 108 <= gap <= 130)


@dataclass(frozen=True)
class StockLine:
    """A visual cross-check. Only a complete OCR result can supply the quantity."""
    bottom: int
    digits: str

    def detector_roi(self, *, taller: bool = False) -> list[int]:
        """Leave room above and below the complete field for text detection."""
        if taller:
            return [560, self.bottom - 32, 92, 40]
        return [560, self.bottom - 23, 92, 32]

    @staticmethod
    def detector_has_no_number(entries: list[dict[str, Any]], labels: list[str]) -> bool:
        """Only an empty result or a lone letter can warrant another detector view."""
        if len(entries) > 1:
            return False
        text = entries[0]["text"].strip() if entries else ""
        # A label without a corresponding box or a sign is not an empty field.
        return labels == ([text] if text else []) and (not text or bool(re.fullmatch("[A-Za-z]", text)))

    def rois(self, *, fitted: bool = False) -> tuple[list[int], ...]:
        # Keep the fixed margins for the ordinary read. On a disputed row
        # with a separate detector match, leave one cell and one third of a
        # cell before the first glyph, without ever cropping a leading digit.
        left = 610 - 9 * len(self.digits)
        starts = (max(560, left - 9), left - 3) if fitted else (560, min(569, left - 3))
        return tuple([x, self.bottom - 13, 615 - x, 13] for x in starts)

    def matches_card(self, entries: list[dict[str, Any]], good: str, center_y: float) -> bool:
        row = visible_product_unlock_status(entries, [good]).get(good)
        return (same_stock_card(row, center_y) and not initial_stock_depleted(entries)
                and not self.conflicts(entries, center_y))

    def check(self, entries: list[dict[str, Any]], roi: list[int], *, fitted: bool = False) -> NumericReading[int]:
        texts = tuple(e.get("text", "") for e in entries)
        if not entries:
            return NumericReading("missing")
        if texts != (self.digits,):
            return NumericReading("conflict", texts=texts)
        if roi not in self.rois(fitted=fitted) or [entries[0].get(k) for k in ("x", "y", "w", "h")] != roi:
            return NumericReading("invalid", texts=texts)
        score = entry_score(entries[0], require_score=True)
        if score is None or score < .9:
            return NumericReading("weak", texts=texts)
        return NumericReading("ok", int(self.digits), texts)

    def _aligned_box(self, entry: dict[str, Any]) -> bool:
        return self._box_offset(entry) is not None

    def _box_offset(self, entry: dict[str, Any]) -> int | None:
        """Index of the first matched cell, using both the text and the box centre."""
        text = entry["text"]
        if not text or text not in self.digits:
            return None
        x, y, w, h = (entry.get(k) for k in ("x", "y", "w", "h"))
        if not all(isinstance(v, int) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            return None
        # OCR padding may approach a cell but may not add or omit a whole digit.
        if (abs(y + h/2 - (self.bottom - 6.5)) > 4 or not 6 <= h <= 19
                or w < 5 * len(text) or abs(w - 9 * len(text)) >= 9):
            return None
        for offset in range(len(self.digits) - len(text) + 1):
            left = 610 - 9 * (len(self.digits) - offset)
            if self.digits.startswith(text, offset) and abs(x + w/2 - (left + 4.5 * len(text))) < 4.5:
                return offset
        return None

    def detector_score(self, entries: list[dict[str, Any]]) -> float | None:
        """Only a single aligned detection of the complete amount can be confirmed."""
        if len(entries) != 1 or entries[0]["text"] != self.digits or not self._aligned_box(entries[0]):
            return None
        return entry_score(entries[0], require_score=True)

    def has_rebuilt_prefix(self, titles: list[dict[str, Any]], icons: list[dict[str, Any]],
                           center_y: float) -> bool:
        """On one moving card the list may omit the trailing cells seen by the icon reader."""
        parts = [e for e in titles if has_stock_digits([e], center_y)]
        full = [e for e in icons if has_stock_digits([e], center_y)]
        if len(parts) != 1 or (self.detector_score(full) or 0) < .9:
            return False
        part = parts[0]
        left = 610 - 9 * len(self.digits)
        length = len(part["text"])
        # A right-aligned remainder or a box covering the next cell is
        # ambiguous even when the text happens to be a prefix.
        return (0 < length < len(self.digits) and self._box_offset(part) == 0
                and (entry_score(part, require_score=True) or 0) >= .9
                and part["x"] > left - 4.5 and part["x"] + part["w"] < left + 9 * length + 4.5)

    def needs_fragment_read(self, earlier: int | None, current: int | None) -> bool:
        """Only request a full read. Geometry and any old pixels still have to agree."""
        return bool(earlier and str(earlier) in self.digits[:-1]
                    and (not current or str(current) == self.digits))

    def conflicts(self, entries: list[dict[str, Any]], center_y: float) -> bool:
        for entry in entries:
            if not has_stock_digits([entry], center_y):
                continue
            score = entry_score(entry, require_score=True)
            if score is None or (score >= .7 and entry["text"] != self.digits
                                 and not self._aligned_box(entry)):
                return True
        return False


@lru_cache(maxsize=2)
def _shelf_templates(*, half_pixel: bool = False) -> DigitTemplates:
    return DigitTemplates.load(Path(__file__).with_name("shelf_digits.npz"), (13, 9), half_pixel=half_pixel)


def verified_stock_line(image: Any, top: int, *, half_pixel: bool = False) -> StockLine | None:
    """Only a multi-digit field can support a complete OCR recheck."""
    line = _stock_pixels(image, top, half_pixel=half_pixel)
    return line if line and len(line.digits) >= 2 else None


def _stock_pixels(image: Any, top: int, *, half_pixel: bool, icon_digits: str | None = None) -> StockLine | None:
    """Check the complete row of right-aligned 9 px cells, including unused leading cells."""
    bottom = _footer(image, top)
    if bottom is None:
        return None
    strip = image[bottom-13:bottom, 560:615].min(axis=2)
    cells = strip[:, 5:50].reshape(13, 5, 9).transpose(1, 0, 2)
    original = _shelf_templates().similarities(cells)
    scores = _shelf_templates(half_pixel=True).similarities(cells) if half_pixel else original
    order = np.argsort(scores, axis=1)
    best = order[:, -1]
    peak = scores[np.arange(5), best]
    gap = peak - scores[np.arange(5), order[:, -2]]
    # The two controls measure different failure modes: a weak shape and
    # two near-identical shapes. Never skip an ambiguous middle digit.
    active = np.flatnonzero(peak >= .72)
    if not active.size or not np.array_equal(active, np.arange(active[0], 5)):
        return None
    if (len(active) > 1 and best[active[0]] == 0) or (gap[active] < .10).any():
        return None
    # Interpolation can reinforce an existing reading. It cannot change
    # any winning digit or promote an originally blank leading cell.
    if half_pixel and (not np.array_equal(original[active].argmax(axis=1), best[active])
                       or (original[active].max(axis=1) < .48).any()):
        return None
    # Check both margins. A bright sign, an unrecognized leading stroke
    # or part of another group cannot disappear when the OCR crop changes.
    first = int(active[0])
    digits = "".join(str(d) for d in best[first:])
    left = strip[2:11, :5 + 9*first] >= 230
    if (peak[:first] >= .48).any() or (strip[2:11, 50:53] >= 230).any():
        return None
    if icon_digits is None:
        if left.any():
            return None
    elif (not first or digits != icon_digits or left[:, :5].any() or left[:, -9:].any()):
        # Direct crops may have distant highlights on the artwork. The
        # entire cell before the icon text and both gutters must be clear.
        return None
    return StockLine(bottom, digits)


def repeated_stock_icon(image: Any, top: int, center_y: float, icons: list[dict[str, Any]],
                        lot: int, old_image: Any, old_top: int, old_entries: list[dict[str, Any]],
                        old_y: float) -> StockLine | None:
    """Only request fresh direct OCR when the complete icon fits both frames."""
    boxes = [e for e in icons if has_stock_digits([e], center_y)]
    if len(boxes) != 1 or boxes[0]["text"] != str(lot) or not 2 <= len(str(lot)) <= 4:
        return None

    def match(frame: Any, y: int) -> StockLine | None:
        digits = boxes[0]["text"]
        return (_stock_pixels(frame, y, half_pixel=False, icon_digits=digits)
                or _stock_pixels(frame, y, half_pixel=True, icon_digits=digits))

    icon = match(image, top)
    if not icon or (icon.detector_score(boxes) or 0) < .7:
        return None
    old_boxes = [e for e in old_entries if has_stock_digits([e], old_y)]
    if _missing_page_image(old_image):
        if not all((StockLine(old_top + d, icon.digits).detector_score(old_boxes) or 0) >= .9 for d in (20, 25)):
            return None
    else:
        old = match(old_image, old_top)
        if not old or (old.detector_score(old_boxes) or 0) < .9:
            return None
    if prior_stock_conflict(image, top, lot):
        return None
    return icon


def has_stock_digits(entries: list[dict[str, Any]], center_y: float) -> bool:
    """Weak and conflicting numerals in the named card still veto a fallback."""
    return any(555 <= e["center_x"] <= 640 and 40 <= e["center_y"] - center_y <= 84
               and re.search(r"\d", e["text"]) for e in entries)


def conflicting_stock_readings(entries: list[dict[str, Any]], center_y: float) -> bool:
    """Keep disagreements across regions, ignoring only equivalent stock notation."""
    return len({
        re.sub(r"^[×xX]", "", normalize_number(e["text"]))
        for e in entries if has_stock_digits([e], center_y)
        and (entry_score(e, require_score=True) or 0) >= .7
    }) > 1


def stock_box_evidence(entries: list[dict[str, Any]], center_y: float) -> list[dict[str, Any]]:
    """Retain only bounded, local quantity boxes for a rejected scroll."""
    return [
        {"text": e["text"], "box": [e[k] for k in ("x", "y", "w", "h")],
         "score": entry_score(e, require_score=True)}
        for e in entries if has_stock_digits([e], center_y)
        and all(isinstance(e.get(k), int) for k in ("x", "y", "w", "h"))
        and re.fullmatch(r"[×xX+−-]?[0-9]{1,5}", e["text"])
    ][:4]


def _missing_page_image(image: Any) -> bool:
    # MaaFramework can expose a missing raw_image as an empty BGR array.
    # Do not let a damaged non-empty capture use the missing-image path.
    return image is None or (isinstance(image, np.ndarray) and image.dtype == np.uint8
                             and image.shape == (0, 0, 3))


def stock_suffix_to_recheck(
    entries: list[dict[str, Any]], center_y: float, image: Any, top: int, old_lot: int,
    icons: list[dict[str, Any]], current_y: float, line: StockLine | None,
) -> bool:
    """A right-aligned suffix may be a real smaller lot. Only request another observation."""
    suffix = str(old_lot)
    if (not line or len(suffix) < 2 or len(line.digits) != len(suffix) + 1
            or not line.digits.endswith(suffix)):
        return False
    current = [e for e in icons if has_stock_digits([e], current_y)]
    if (line.detector_score(current) or 0) < .9:
        return False
    old = [e for e in entries if has_stock_digits([e], center_y)]
    if (len(old) != 1 or old[0]["text"] != suffix
            or (entry_score(old[0], require_score=True) or 0) < .9
            or abs(old[0]["center_x"] - (610 - 4.5 * len(suffix))) >= 4.5):
        return False
    if _missing_page_image(image):
        return all(StockLine(top + offset, line.digits)._aligned_box(old[0]) for offset in (20, 25))
    previous = verified_stock_line(image, top)
    return bool(previous and previous.digits == line.digits and previous._aligned_box(old[0]))


def stock_fragment_offset(
    entries: list[dict[str, Any]], center_y: float, image: Any, top: int,
    old_lot: int, verified: str, *, full_detection: bool, new_conflict: bool = False,
    current_half_pixel: bool = False,
) -> int | None:
    """Locate a clipped old reading within a separately verified new stock line."""
    fragment = str(old_lot)
    if len(fragment) >= len(verified):
        return None
    boxes = [e for e in entries if has_stock_digits([e], center_y)]
    if len(boxes) != 1 or boxes[0]["text"] != fragment:
        return None
    box = boxes[0]
    score = entry_score(box, require_score=True) or 0
    missing = _missing_page_image(image)
    if score < .7:
        return None
    aligned_prefix = False
    if missing:
        bottom = top + 20
    else:
        # A visible footer with a single digit or an unreadable quantity
        # is not evidence that a short OCR box was clipped.
        previous = verified_stock_line(image, top)
        # When only the last digit was clipped, the first two or more
        # observed digits can be checked against both complete images.
        # Never use the extra alignment on both sides of the comparison.
        if (previous is None and full_detection and not current_half_pixel and score >= .9
                and len(fragment) >= 2 and fragment == verified[:-1]):
            previous = verified_stock_line(image, top, half_pixel=True)
            aligned_prefix = True
        if not previous or previous.digits != verified:
            return None
        bottom = previous.bottom
    offset = StockLine(bottom, verified)._box_offset(box)
    # A right-aligned reading could be the actual remaining quantity.
    if offset is None or offset + len(fragment) == len(verified):
        return None
    if offset or new_conflict or aligned_prefix or len(fragment) == 1:
        # A new disagreement needs the same independent detection as an
        # interior fragment. No neighbouring cell centre may be inside.
        left = 610 - 9 * (len(verified) - offset)
        if (not full_detection or score < .9 or box["x"] <= left - 4.5
                or box["x"] + box["w"] >= left + 9 * len(fragment) + 4.5):
            return None
    if missing:
        # The lower endpoint was checked above. Require the upper one too.
        return offset if StockLine(top + 25, verified)._aligned_box(box) else None
    return offset


def prior_stock_conflict(image: Any, top: int, proposed: int) -> bool:
    """Either frame's pixels can veto a named row even when OCR missed it."""
    if _missing_page_image(image):
        return False
    # A genuine single remainder can have disconnected bright strokes.
    # Compare the whole cell before falling back to connected ink. Even
    # a lone zero may contradict a proposed lot, never supply one.
    earlier = _stock_pixels(image, top, half_pixel=False)
    if earlier is None:
        # Use a second alignment only as a veto. It cannot supply a lot
        # or qualify the old box as a fragment of the new reading.
        earlier = _stock_pixels(image, top, half_pixel=True)
    if earlier:
        return earlier.digits != str(proposed)
    field = shelf_lot(image, top)
    return bool(field and len(field.ends) == 1 and proposed >= 10)


def last_stock_detection(pages: list[dict[str, Any]], good: str, lot: int) -> bool:
    """A prior full detection can request a new check, never supply its value."""
    for page in reversed(pages):
        for row in page.get("records") or []:
            if row.get("good") != good:
                continue
            choice = (row.get("row_lot_ocr") or {}).get("candidate_selection") or {}
            return bool(row.get("buy_lot_trusted") and row.get("buy_lot") == lot
                        and not row.get("locked") and not row.get("out_of_stock")
                        and not row.get("prior_digit_conflict") and not row.get("current_digit_conflict")
                        and not choice.get("digit_conflict")
                        and choice.get("verified_detection_roi") and choice.get("verified_digits") == str(lot))
    return False


def unresolved_stock_conflicts(pages: list[dict[str, Any]]) -> set[str]:
    """Only a later verified named row can resolve a disputed lot in this scan."""
    pending = set()
    for page in pages:
        for row in page.get("records") or []:
            good = row.get("good")
            if not good:
                continue
            selection = (row.get("row_lot_ocr") or {}).get("candidate_selection") or {}
            if row.get("prior_digit_conflict") or row.get("current_digit_conflict") or selection.get("digit_conflict"):
                pending.add(good)
            elif row.get("buy_lot_trusted") and selection.get("verified_digits") == str(row.get("buy_lot")):
                pending.discard(good)
    return pending
