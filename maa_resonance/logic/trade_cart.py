"""Evidence for a single exchange load field, never for an unselected inventory."""
from __future__ import annotations

import re
from typing import Any

from .numeric_glyphs import matches_numeric_strip
from .numeric_ocr import entry_score, normalize_number, normalize_ratio, parse_cart
from .profile_parser import clean_text

Cart = tuple[int, int, int]


def cart_parts(row: list[dict[str, Any]]) -> list[str]:
    """The caller supplies the isolated row in reading order."""
    return [normalize_number(clean_text(e["text"])).replace("U", "0") for e in row]


def split_operand(parts: list[str]) -> bool:
    return len(parts) == 2 and bool(re.fullmatch(r"[0-9]{1,5}[+-][0-9]{1,5}", parts[0]))


def has_split_suffix(parts: list[str]) -> bool:
    """A complete signed left operand and another digit before a visible slash."""
    return split_operand(parts) and bool(re.fullmatch(r"[0-9]/[0-9]{3,4}", normalize_ratio(parts[1])))


def explicit_cart(parts: list[str], *, buying: bool) -> Cart | None:
    """Do not manufacture digits by appending a free fragment to a complete field."""
    if len(parts) == 1:
        return parse_cart(parts[0], buying=buying)
    if not 2 <= len(parts) <= 3:
        return None
    # Require the split to be at the separator, not in a number.
    joined = normalize_ratio("".join(parts))
    if len(parts) == 3 and (len(parts[1]) != 1 or joined.find("/") != len(parts[0])):
        return None
    if any(p == "" for p in parts) or joined.find("/") not in (len(parts[0]), len(parts[0]) - 1):
        return None
    return parse_cart(joined, buying=buying)


def repeated_digit_cart(parts: list[str], *, buying: bool) -> Cart | None:
    """A possible interpretation for selection. Never sufficient for a payment."""
    if not has_split_suffix(parts) or parts[0][-1] != parts[1][0]:
        return None
    return parse_cart(parts[0] + normalize_ratio(parts[1])[1:], buying=buying)


def cart_row_conflict(parts: list[str], *, buying: bool) -> bool:
    """Veto competing operands before ranking older compact OCR formats."""
    if len(parts) < 2 or not any("+" in part or "-" in part for part in parts):
        return False
    if explicit_cart(parts, buying=buying) is not None:
        return False
    if has_split_suffix(parts):
        return repeated_digit_cart(parts, buying=buying) is None
    # Preserve the legacy split at a missing slash, including a lone "1"
    # mistaken for the slash. Do not concatenate distinct equations or
    # choose a capacity by looking at which one fits the plan.
    return (len(parts) > 3 or (len(parts) == 3 and parts[1] != "1")
            or sum(part.count("+") + part.count("-") for part in parts) != 1
            or "/" in normalize_ratio("".join(parts)))


def _strong_line(row: list[dict[str, Any]]) -> bool:
    if len(row) not in (1, 2, 3):
        return False
    for e in row:
        if (entry_score(e, require_score=True) or 0) < .9 or e.get("h", 0) < 8 or e.get("w", 0) < 2:
            return False
        if not (1070 <= e["x"] < e["x"] + e["w"] <= 1280 and 376 <= e["center_y"] < 420):
            return False
    return all(abs(a["center_y"] - b["center_y"]) <= min(a["h"], b["h"]) / 2
               and -min(a["h"], b["h"]) <= b["x"] - a["x"] - a["w"] <= min(a["h"], b["h"])
               for a, b in zip(row, row[1:]))


def overlapping_cart(
    row: list[dict[str, Any]], image: Any, *, buying: bool, initial: int | None,
    capacity: int | None, selected: int | None,
) -> Cart | None:
    """Require a physical overlap, the actual left-side glyphs and the known load.

    The right box may include the final digit of the left box. Even when
    the operands balance, the caller must obtain another explicit reading.
    """
    if not _strong_line(row) or getattr(image, "shape", ())[:2] != (720, 1280):
        return None
    parts = [normalize_number(e["text"]) for e in row]
    candidate = repeated_digit_cart(parts, buying=buying)
    if not candidate or candidate[0] != initial or candidate[2] != capacity:
        return None
    left, right = row
    overlap = left["x"] + left["w"] - right["x"]
    if not 0 < overlap <= 1.5 * left["w"] / len(parts[0]):
        return None
    if buying and initial + candidate[1] != selected:
        return None
    if not matches_numeric_strip(image[382:410, 1095:1206], parts[0] + "/"):
        return None
    return candidate


def confirm_cart_probe(row: list[dict[str, Any]], candidate: Cart, *, buying: bool) -> bool:
    """Only a separately detected, fully delimited counter can confirm the candidate."""
    if not _strong_line(row):
        return False
    parts = [normalize_number(e["text"]) for e in row]
    return explicit_cart(parts, buying=buying) == candidate
