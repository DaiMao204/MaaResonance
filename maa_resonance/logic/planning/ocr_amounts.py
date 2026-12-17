"""经营扣费字段必须完整匹配，避免把千分位或小数的一部分当成价格。"""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Any, Callable, Literal, Mapping, Sequence

_AMOUNT = re.compile(r"([0-9]{1,3}(?:[,，][0-9]{3})+|[0-9]+)(?:(\.[0-9]+)?([kKmMwW万亿]))?")
_UNITS = {"": 1, "k": 1_000, "m": 1_000_000, "w": 10_000, "万": 10_000, "亿": 100_000_000}
_FRAGMENT = re.compile(r"[0-9.,，kKmMwWbB万亿]+")


def entry_score(entry: Mapping[str, Any]) -> float:
    """兼容无分数的离线记录。实机的消费入口会把漏报的分数显式设为零。"""
    try:
        score = float(entry.get("score", 1.0))
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return score if 0 <= score <= 1 else 0.0


def parse_amount(text: str) -> int | None:
    match = _AMOUNT.fullmatch(text.strip())
    if not match:
        return None
    number, fraction, unit = match.groups("")
    value = Decimal(number.replace(",", "").replace("，", "") + fraction) * _UNITS[unit.lower()]
    return int(value) if value == value.to_integral_value() else None


def parse_amount_pair(text: str) -> tuple[int, int] | None:
    """保留斜线两侧的原始顺序。建造面板的价格在左，机台升级和海岛扩建在右。"""
    left, _, right = text.partition("/")
    first, second = parse_amount(left), parse_amount(right)
    return None if first is None or second is None else (first, second)


def parse_quoted_pair(
    entry: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
    center: Callable[[Mapping[str, Any]], tuple[int, int] | None],
    *,
    billion_balance_side: Literal["left", "right"] | None = None,
) -> tuple[int, int] | None:
    """同一报价行有未合并的数字、分隔符或单位时，不能只按带斜线的框扣款。"""
    if entry_score(entry) < 0.5:
        return None
    point = center(entry)
    for other in entries:
        if not isinstance(other, Mapping) or other is entry:
            continue
        if not _FRAGMENT.fullmatch(re.sub(r"\s+", "", str(other.get("text") or ""))):
            continue
        nearby = center(other)
        if point is None or nearby is None or abs(point[1] - nearby[1]) <= 16:
            return None
    text = re.sub(r"\s+", "", str(entry.get("text") or ""))
    if billion_balance_side and text.count("/") == 1:
        # 海岛扩建显示 15B/700K，整顿商店显示 15.2b/180k，建设页则为 1.8m/15.2b。
        # 仅按页面约定的余额位置解析 B，不放宽扣款价格。
        fields = text.split("/")
        index = 0 if billion_balance_side == "left" else 1
        if re.fullmatch(r"[0-9]+(?:\.[0-9]{1,3})?[bB]", fields[index]):
            fields[index] = str(int(Decimal(fields[index][:-1]) * 1_000_000_000))
            text = "/".join(fields)
    return parse_amount_pair(text)
