"""Evidence for a UID on a settled drawer frame, independent of account caches."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .daily_routine import DRAWER_UID_ROI, _drawer_boxes_touch, _entry_box, parse_drawer_uid
from .numeric_ocr import entry_score
from .profile_parser import MAIN_MAP_UID_MIN_CONFIDENT_SCORE


@dataclass(frozen=True)
class DrawerUidRead:
    confirmed: str = ""
    candidate: str = ""
    line_roi: tuple[int, int, int, int] | None = None

    def confirm_line(self, entries: list[dict[str, Any]]) -> str:
        """One recognizer pass covering label, full number and disputed tail."""
        if self.line_roi is None or len(entries) != 1:
            return ""
        row = entries[0]
        score = entry_score(row, require_score=True)
        if _entry_box(row) != self.line_roi or score is None or score < MAIN_MAP_UID_MIN_CONFIDENT_SCORE:
            return ""
        match = re.fullmatch(r"UID\s*[:：]?\s*([0-9]{6,14})", str(row.get("text", "")).strip(), re.I)
        return self.candidate if match and match[1] == self.candidate else ""


def inspect_drawer_uid(entries: list[dict[str, Any]]) -> DrawerUidRead:
    """Never silently drop weak digits. Only an isolated weak suffix can be rechecked."""
    full = parse_drawer_uid(entries)
    trusted = [row for row in entries
               if (entry_score(row, require_score=True) or 0) >= MAIN_MAP_UID_MIN_CONFIDENT_SCORE]
    candidate = parse_drawer_uid(trusted)
    if not candidate:
        return DrawerUidRead()
    if full:
        return DrawerUidRead(confirmed=full if full == candidate else "")

    # The label and value may share a box. Require a complete, labeled prefix
    # and one weak, touching digit to its right. Keep all other conflicts fatal.
    if len(entries) not in (2, 3) or len(trusted) != len(entries) - 1:
        return DrawerUidRead()
    rows = sorted(entries, key=lambda row: (_entry_box(row) or (0,))[0])
    tail = rows[-1]
    tail_score = entry_score(tail, require_score=True)
    if tail_score is None or tail_score >= .5 or not re.fullmatch(r"[0-9]", str(tail["text"])):
        return DrawerUidRead()
    prefix = "".join(str(row["text"]).strip() for row in rows[:-1])
    if not re.fullmatch(r"UID\s*[:：]?\s*" + candidate, prefix, re.I):
        return DrawerUidRead()
    x, y, w, h = DRAWER_UID_ROI
    boxes = []
    for row in rows:
        box = _entry_box(row)
        if not box:
            return DrawerUidRead()
        left, top, width, height = box
        if (width <= 0 or height <= 0 or left < x or top < y
                or left + width > x + w or top + height > y + h):
            return DrawerUidRead()
        if boxes and not _drawer_boxes_touch(boxes[-1], box):
            return DrawerUidRead()
        boxes.append(box)
    # Keep a quarter glyph of context on all sides, including past the weak tail.
    pad = max(1, round(max(b[3] for b in boxes) / 4))
    left = max(x, boxes[0][0] - pad)
    top = max(y, min(b[1] for b in boxes) - pad)
    right = min(x + w, max(b[0] + b[2] for b in boxes) + pad)
    bottom = min(y + h, max(b[1] + b[3] for b in boxes) + pad)
    return DrawerUidRead(candidate=candidate, line_roi=(left, top, right - left, bottom - top))
