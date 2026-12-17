"""Parsing for localized, already isolated numeric OCR fields.

Preserve separators. A missing slash is not a digit we can safely delete.
Only the caller knows whether a quantity may exceed its nominal capacity.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, TypeVar

_T = TypeVar("_T")
_WIDTH = str.maketrans("０１２３４５６７８９，／＋－−．％", "0123456789,/+--.%")


def trusted_entry(entry: Mapping[str, Any], *, min_score: float = 0.5) -> bool:
    """Legacy normalized entries have no score. Runtime unknown scores are explicit None."""
    if not isinstance(entry, Mapping):
        return False
    raw = entry.get("score", 1)
    if isinstance(raw, bool):
        return False
    try:
        return 0 <= min_score <= float(raw) <= 1
    except (TypeError, ValueError, OverflowError):
        return False


def accepted_entries(
    entries: Iterable[Mapping[str, Any]], *, min_score: float = 0.5,
) -> list[dict[str, Any]]:
    return [dict(e) for e in entries if trusted_entry(e, min_score=min_score)]


def normalize_number(raw: str) -> str:
    return re.sub(r"\s+", "", raw.translate(_WIDTH)) if isinstance(raw, str) else ""


def normalize_ratio(raw: str) -> str:
    """Normalize a separator between digits only in a known ratio field."""
    return re.sub(r"(?<=[0-9])[|｜丨∣Il⁄∕](?=[0-9])", "/", normalize_number(raw))


def parse_integer(raw: str, *, max_digits: int = 12) -> int | None:
    text = normalize_number(raw)
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text):
        return None
    digits = text.replace(",", "")
    return int(digits) if len(digits) <= max_digits else None


def parse_fraction(raw: str, *, max_digits: int = 8) -> tuple[int, int] | None:
    left, slash, right = normalize_ratio(raw).partition("/")
    if not slash:
        return None
    current = parse_integer(left, max_digits=max_digits)
    total = parse_integer(right, max_digits=max_digits)
    return (current, total) if current is not None and total else None


def parse_amount(raw: str) -> int | None:
    """Read a signed integer including grouped prices and an optional tax label."""
    text = normalize_number(raw)
    match = re.fullmatch(r"([+-]?)([\d,.]+)(?:[(（][^()（）]*%[^()（）]*[)）])?", text)
    if not match:
        return None
    digits = match[2]
    if "." in digits:
        if "," in digits:
            return None
        digits = digits.replace(".", ",")
    value = parse_integer(digits, max_digits=18)
    return -value if value is not None and match[1] == "-" else value


def parse_percentage(raw: str) -> float | None:
    """Parse percentages in the closed 0–100 range as proportions."""
    text = normalize_number(raw)
    if not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,2})?%", text):
        return None
    value = float(text[:-1])
    return value / 100 if value <= 100 else None


def tax_rate_units(raw: str) -> int | None:
    """Return basis points from a settlement tax label, excluding haggle rates."""
    found = re.search(r"[(（]([0-9]{1,3}(?:\.[0-9]{1,2})?%)税率[)）]$", normalize_number(raw))
    rate = parse_percentage(found[1] if found else raw)
    return round(rate * 10000) if rate is not None else None


def parse_cart(raw: str, *, buying: bool) -> tuple[int, int, int] | None:
    """Return (initial, change magnitude, capacity) for a feasible cart."""
    match = re.fullmatch(r"([0-9]{1,5})([+-])([0-9]{1,5})/([0-9]{3,4})", normalize_ratio(raw))
    if not match or (match[2] == "+") != buying:
        return None
    initial, delta, capacity = int(match[1]), int(match[3]), int(match[4])
    # Drops en route can put the arriving train over the limit.
    after = initial + delta if buying else initial - delta
    if not delta or capacity < 100 or not 0 <= after <= capacity:
        return None
    return initial, delta, capacity


def selection_count(raw: str, inventory: int, *, corroborated: str = "",
                    before: int | None = None, after: int | None = None, unit: int = 0) -> int | None:
    """Read the slider. Recover a merged separator only with independent evidence."""
    text = normalize_number(raw)
    if inventory <= 0:
        return None
    explicit = parse_fraction(text)
    other = parse_fraction(corroborated)
    if explicit and other and explicit != other:
        return None
    pair = explicit or other
    if pair:
        count, maximum = pair
        if not 0 < count <= maximum <= inventory:
            return None
        if not explicit and text not in {str(count), f"{count}1{maximum}", f"{count}{maximum}"}:
            return None
    else:
        count = parse_integer(text, max_digits=4)
    if before is not None and after is not None and unit > 0:
        if not pair and before > after > 0 and (before - after) % unit == 0:
            restored = (before - after) // unit
            if text == f"{restored}1{inventory}":
                count = restored
        if not count or max(0, before - unit * count) != after:
            return None
    return count if count and 0 < count <= inventory else None


def unique_value(values: Iterable[_T | None]) -> _T | None:
    """Reject conflicting valid readings instead of choosing by OCR order."""
    result = None
    for value in values:
        if value is not None:
            if result is not None and value != result:
                return None
            result = value
    return result
