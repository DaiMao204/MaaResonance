"""Parsing for localized, already isolated numeric OCR fields.

Preserve separators. A missing slash is not a digit we can safely delete.
Only the caller knows whether a quantity may exceed its nominal capacity.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Generic, Iterable, Literal, Mapping, TypeVar

_T = TypeVar("_T")
_WIDTH = str.maketrans("０１２３４５６７８９，／＋－−．％", "0123456789,/+--.%")
_RATIO_MARKS = "/|｜丨∣Il⁄∕"
_SCALES = {"": 1, "k": 1_000, "m": 1_000_000, "w": 10_000, "万": 10_000, "亿": 100_000_000, "b": 1_000_000_000}


def entry_score(entry: Mapping[str, Any], *, require_score: bool = False) -> float | None:
    """Absent scores are only valid in legacy offline inputs. Invalid is distinct from 0."""
    if not isinstance(entry, Mapping):
        return None
    raw = entry.get("score", None if require_score else 1)
    if isinstance(raw, bool):
        return None
    try:
        score = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if 0 <= score <= 1 else None


def trusted_entry(entry: Mapping[str, Any], *, min_score: float = 0.5) -> bool:
    """Legacy normalized entries have no score. Runtime unknown scores are explicit None."""
    score = entry_score(entry)
    return score is not None and 0 <= min_score <= score


def accepted_entries(
    entries: Iterable[Mapping[str, Any]], *, min_score: float = 0.5,
) -> list[dict[str, Any]]:
    return [dict(e) for e in entries if trusted_entry(e, min_score=min_score)]


def normalize_number_width(raw: str) -> str:
    """Preserve spacing so amount parsers can validate thousands grouping."""
    return raw.translate(_WIDTH) if isinstance(raw, str) else ""


def normalize_number(raw: str) -> str:
    return re.sub(r"\s+", "", normalize_number_width(raw))


def normalize_ratio(raw: str) -> str:
    """Normalize a separator between digits only in a known ratio field."""
    return re.sub(rf"(?<=[0-9])[{_RATIO_MARKS}](?=[0-9])", "/", normalize_number(raw))


def parse_integer(raw: str, *, max_digits: int = 12) -> int | None:
    text = normalize_number(raw)
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text):
        return None
    digits = text.replace(",", "")
    return int(digits) if len(digits) <= max_digits else None


def parse_fraction(raw: str, *, max_digits: int = 8, allow_zero_total: bool = False) -> tuple[int, int] | None:
    left, slash, right = normalize_ratio(raw).partition("/")
    if not slash:
        return None
    current = parse_integer(left, max_digits=max_digits)
    total = parse_integer(right, max_digits=max_digits)
    if current is None or total is None or (not total and not allow_zero_total):
        return None
    return current, total


@dataclass(frozen=True)
class NumericReading(Generic[_T]):
    """One local field on one frame. Only 'ok' supplies a usable value."""
    status: Literal["ok", "missing", "weak", "invalid", "conflict"]
    value: _T | None = None
    texts: tuple[str, ...] = ()


def read_number(
    entries: Iterable[Mapping[str, Any]], parse: Callable[[str], _T | None], *, min_score: float = .7,
) -> NumericReading[_T]:
    """Check a complete isolated amount or rate, including all rejected numeric boxes.

    The caller separates icons, labels and any detached sign. A wrong prefix
    must not disappear just because the remaining suffix has a better score.
    """
    rows = list(entries)
    texts = tuple(e["text"] for e in rows)
    if not rows:
        return NumericReading("missing")
    if any(not trusted_entry(e, min_score=min_score) for e in rows):
        return NumericReading("weak", texts=texts)
    values = {parse(text) for text in texts}
    if len(values) != 1:
        return NumericReading("conflict", texts=texts)
    value = values.pop()
    if value is None:
        return NumericReading("invalid", texts=texts)
    return NumericReading("ok", value, texts)


def _field_box(entry: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    box = entry.get("box")
    if isinstance(box, Mapping) or box is None:
        source = entry if box is None else box
        box = [source.get(k) for k in ("x", "y", "w", "h")]
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x, y, w, h = map(int, box)
    except (ValueError, TypeError, OverflowError):
        return None
    return (x, y, w, h) if x >= 0 and y >= 0 and w > 0 and h > 0 else None


def _split_fraction_text(entries: list[Mapping[str, Any]]) -> str:
    # Only join "1" + "/4", "1/" + "4" or "1" + "/" + "4".
    # A free digit next to a complete fraction must never extend either side.
    if len(entries) not in (2, 3):
        return ""
    parts = []
    for entry in entries:
        box = _field_box(entry)
        if box is None:
            return ""
        parts.append((box, normalize_number(entry["text"])))
    parts.sort()
    for ((x, y, w, h), left), ((xx, yy, _, hh), right) in zip(parts, parts[1:]):
        if (not -3 <= xx - (x + w) <= 14 or abs((y + h / 2) - (yy + hh / 2)) > min(10, min(h, hh) / 2)
                or (left[-1] not in _RATIO_MARKS and right[0] not in _RATIO_MARKS)):
            return ""
    return "".join(text for _, text in parts)


def read_fraction(
    entries: Iterable[Mapping[str, Any]], *, min_score: float = 0.5, max_digits: int = 8,
    require_score: bool = True, allow_split: bool = False, allow_zero_total: bool = False,
) -> NumericReading[tuple[int, int]]:
    """Read one isolated fraction, including rejected boxes for conflict detection.

    Pass only the numeric field, not labels or adjacent controls. A distinct
    fragment cannot be discarded to make a partial number actionable. Apply
    bounds such as current <= total in the task, not in the reader.
    """
    rows = [e for e in entries if isinstance(e, Mapping) and normalize_number(e.get("text"))]
    texts = tuple(e["text"] for e in rows)
    if not rows:
        return NumericReading("missing")
    values = {parse_fraction(text, max_digits=max_digits, allow_zero_total=allow_zero_total) for text in texts}
    if len(values - {None}) > 1:
        return NumericReading("conflict", texts=texts)
    if any((score := entry_score(e, require_score=require_score)) is None
           or not 0 <= min_score <= score for e in rows):
        return NumericReading("weak", texts=texts)
    if None not in values:
        return NumericReading("ok", values.pop(), texts)
    if len(values) > 1:
        return NumericReading("conflict", texts=texts)
    if allow_split:
        pair = parse_fraction(_split_fraction_text(rows), max_digits=max_digits, allow_zero_total=allow_zero_total)
        if pair is not None:
            return NumericReading("ok", pair, texts)
    return NumericReading("invalid", texts=texts)


def parse_compact_amount(
    raw: str, *, allow_billions: bool = False, balance_floor: bool = False, allow_yi: bool = True,
) -> int | None:
    """Parse a complete unsigned amount. A rounded balance is not an exact debit."""
    if not isinstance(raw, str):
        return None
    text = normalize_number_width(raw).strip()
    match = re.fullmatch(
        r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,3}(?:\s+[0-9]{3})+|[0-9]+)(?:(?:\.([0-9]+))?\s*([kKmMwW万亿bB]))?",
        text,
    )
    if not match:
        return None
    number, decimal, unit = match.groups("")
    unit = unit.lower()
    digits = re.sub(r"[,\s]", "", number) + decimal
    if len(digits) > 20 or (unit == "亿" and not allow_yi) or (unit == "b" and not allow_billions):
        return None
    scale = _SCALES[unit]
    precision = 10 ** len(decimal)
    value, rest = divmod(int(digits) * scale, precision)
    if rest:
        return None
    # 12.3k can represent 12,251. Use a conservative lower bound for budget checks only.
    return max(0, value - scale // (2 * precision)) if balance_floor and unit else value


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
