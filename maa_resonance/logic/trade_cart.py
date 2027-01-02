"""Evidence for a single exchange load field, never for an unselected inventory."""
from __future__ import annotations

import re
from typing import Any

from .numeric_glyphs import matches_cart_overlap, matches_numeric_strip
from .numeric_ocr import entry_score, normalize_number, normalize_ratio, parse_cart
from .profile_parser import clean_text

Cart = tuple[int, int, int]
BUY_CART_LINE_ROI = (1119, 381, 132, 30)
SALE_CART_LINE_ROI = (1124, 382, 126, 28)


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


def _strong_line(row: list[dict[str, Any]], *, min_score: float = .9) -> bool:
    if len(row) not in (1, 2, 3):
        return False
    for e in row:
        if (entry_score(e, require_score=True) or 0) < min_score or e.get("h", 0) < 8 or e.get("w", 0) < 2:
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


def _supported_overlap(operand: str, suffix: str) -> bool:
    return (bool(re.fullmatch(r"[0-9]{1,4}\+[0-9]{1,4}", operand))
            and bool(re.fullmatch(r"[0-9]/[0-9]{3,4}", suffix))
            and (operand[-1] == suffix[0] or (operand[-1], suffix[0]) == ("8", "3")))


def weak_buy_overlap(row: list[dict[str, Any]], image: Any) -> bool:
    """A reason to re-read the cart, never permission to discard a digit."""
    if len(row) != 2:
        return False
    left, right = row
    operand, suffix = (normalize_number(e["text"]) for e in row)
    if (not _supported_overlap(operand, suffix)
            or not _strong_line([left]) or not .7 <= (entry_score(right, require_score=True) or 0) < .9):
        return False
    end = left["x"] + left["w"]
    unit = left["w"] / len(operand)
    if (not .5 * unit <= end - right["x"] <= 1.5 * unit
            or abs(left["center_y"] - right["center_y"]) > 3
            or any(not 8 <= e["h"] <= 24 or e["y"] < 381 or e["y"] + e["h"] > 411
                   or e["x"] < 1119 or e["x"] + e["w"] > 1251 for e in row)):
        return False
    return matches_cart_overlap(image, operand, (right["x"], end), disputed_eight=operand[-1] != suffix[0])


def confirmed_buy_line(
    row: list[dict[str, Any]], probe: list[dict[str, Any]], line: list[dict[str, Any]],
    *, initial: int | None, capacity: int | None, selected: int | None,
) -> bool:
    """After checking the overlap, require two explicit same-frame equations."""
    if (len(row) != 2 or len(probe) != 2 or not _strong_line(probe)
            or len(line) != 1 or not _strong_line(line)
            or tuple(line[0][key] for key in ("x", "y", "w", "h")) != BUY_CART_LINE_ROI):
        return False
    if any(abs(a["x"] - b["x"]) > 4 or abs(a["center_y"] - b["center_y"]) > 3
           or abs((a["x"] + a["w"]) - (b["x"] + b["w"])) > 4 for a, b in zip(row, probe)):
        return False
    raw = normalize_number(line[0]["text"])
    cart = parse_cart(raw, buying=True)
    if not cart:
        return False
    base, delta, cap = cart
    operand = f"{base}+{delta}"
    left, right = (normalize_number(e["text"]) for e in row)
    return (base == initial and base + delta == selected and cap == capacity
            and raw == f"{operand}/{cap}" and left == operand and _supported_overlap(left, right)
            and right[1:] == f"/{cap}"
            and [normalize_number(e["text"]) for e in probe] == [operand, f"/{cap}"])


def split_sale_separator(parts: list[str]) -> bool:
    """A-B1 and C can request a reread only if selling B1 is impossible."""
    if len(parts) != 2 or not re.fullmatch(r"[1-9][0-9]{2,3}", parts[1]):
        return False
    match = re.fullmatch(r"([1-9][0-9]{0,3})-([1-9][0-9]{0,3}1)", parts[0])
    return bool(match and int(match[2]) > int(match[1]))


def cleanup_cargo_signature(index: int | None, city: str, cargo: dict[str, Any]) -> str:
    return f"{index}|{city}|{cargo['used']}|{cargo['capacity']}"


def verified_cleanup_key(state: dict[str, Any]) -> tuple[str, str] | None:
    """Bind both unselected inventories to the current account, city and leg."""
    city = state.get("pre_buy_cleanup_city")
    uid = state.get("account_identity_uid")
    index = state.get("active_leg_index")
    buy = state.get("pre_buy_cleanup_cargo") or {}
    sell = state.get("sell_page_cargo") or {}
    if (not state.get("pre_buy_cleanup") or not city or city != state.get("current_city")
            or type(index) is not int or index < 0
            or not isinstance(uid, str) or not uid or state.get("account_identity_confirmed") is not True
            or state.get("account_identity_failed") or state.get("account_identity_pending")
            or state.get("initial_transfer_in_progress") or state.get("initial_transfer_pending")
            or state.get("pre_buy_cleanup_preview") or state.get("last_verified_purchase")
            or state.get("buy_cargo_verification_pending")
            or any(type(buy.get(k)) is not int or type(sell.get(k)) is not int or buy[k] <= 0 or sell[k] != buy[k]
                   for k in ("used", "capacity"))):
        return None
    signature = cleanup_cargo_signature(index, city, buy)
    return (uid, signature) if state.get("pre_buy_cleanup_signature") == signature else None


def confirmed_sale_line(
    row: list[dict[str, Any]], probe: list[dict[str, Any]], line: list[dict[str, Any]],
    image: Any, *, initial: int | None, capacity: int | None,
) -> str | None:
    """Return only a new, slash-delimited detection corroborated by the same frame."""
    if (len(row) != 2 or not _strong_line(row)
            or len(probe) not in (1, 2) or not _strong_line(probe, min_score=.95)
            or len(line) != 1 or not _strong_line(line, min_score=.95)
            or tuple(line[0][key] for key in ("x", "y", "w", "h")) != SALE_CART_LINE_ROI
            or getattr(image, "shape", ()) != (720, 1280, 3)):
        return None
    x, y, w, h = SALE_CART_LINE_ROI
    if any(e["x"] < x or e["x"] + e["w"] > x + w or e["y"] < y or e["y"] + e["h"] > y + h
           or abs(e["center_y"] - row[0]["center_y"]) > 3 for e in row + probe):
        return None
    if (abs(row[0]["x"] - probe[0]["x"]) > 4
            or abs(row[-1]["x"] + row[-1]["w"] - probe[-1]["x"] - probe[-1]["w"]) > 4):
        return None
    detected = [normalize_number(e["text"]) for e in probe]
    cart = explicit_cart(detected, buying=False)
    if not cart:
        return None
    base, delta, cap = cart
    operand = f"{base}-{delta}"
    equation = f"{operand}/{cap}"
    original = [normalize_number(e["text"]) for e in row]
    if (base != initial or cap != capacity or not split_sale_separator(original)
            or original != [operand + "1", str(cap)]
            or detected not in ([equation], [operand, f"/{cap}"])):
        return None
    # The line reader can see a vertical separator. Neither it nor a
    # numeric '1' can replace the literal slash required from the detector.
    raw = normalize_number(line[0]["text"])
    if raw not in (operand + sep + str(cap) for sep in "/|｜丨∣"):
        return None
    strip = image[382:410, 1095:1206]
    if (not matches_numeric_strip(strip, operand + "/")
            or matches_numeric_strip(strip, operand + "1/")
            or matches_numeric_strip(strip, operand + "1")):
        return None
    return equation
