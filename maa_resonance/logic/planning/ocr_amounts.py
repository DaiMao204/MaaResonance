"""经营扣费字段必须完整匹配，避免把千分位或小数的一部分当成价格。"""
from __future__ import annotations

import re
from typing import Any, Callable, Literal, Mapping, Sequence

from ..numeric_ocr import entry_score as numeric_entry_score, normalize_number_width, parse_compact_amount

_UNITS = str.maketrans("ｋＫｍＭｗＷｂＢ", "kKmMwWbB")
_FRAGMENT = re.compile(r"[\d.,+kKmMwWbB万亿-]+")


def amount_text(raw: str) -> str:
    """Use the same alphabet for quotes, separators and candidate fragments."""
    return normalize_number_width(raw).translate(_UNITS).strip()


def amount_fragment(raw: str) -> bool:
    return bool(_FRAGMENT.fullmatch(re.sub(r"\s+", "", amount_text(raw))))


def entry_score(entry: Mapping[str, Any]) -> float:
    """兼容无分数的离线记录。实机的消费入口会把漏报的分数显式设为零。"""
    return numeric_entry_score(entry) or 0.0


def parse_amount(text: str) -> int | None:
    return parse_compact_amount(amount_text(text))


def parse_amount_pair(text: str) -> tuple[int, int] | None:
    """保留斜线两侧的原始顺序。建造面板的价格在左，机台升级和海岛扩建在右。"""
    left, _, right = amount_text(text).partition("/")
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
        raw = amount_text(other.get("text"))
        if not amount_fragment(raw):
            continue
        nearby = center(other)
        # A dash beside the recipe name is not a minus sign on the price.
        if raw in ("-", "+") and point and nearby and abs(point[0] - nearby[0]) > 110:
            continue
        if point is None or nearby is None or abs(point[1] - nearby[1]) <= 16:
            return None
    text = amount_text(entry.get("text"))
    if billion_balance_side and text.count("/") == 1:
        # 海岛扩建显示 15B/700K，整顿商店显示 15.2b/180k，建设页则为 1.8m/15.2b。
        # 仅按页面约定的余额位置解析 B，不放宽扣款价格。
        fields = [field.strip() for field in text.split("/")]
        index = 0 if billion_balance_side == "left" else 1
        if re.fullmatch(r"[0-9]+(?:\.[0-9]{1,3})?[bB]", fields[index]):
            amount = parse_compact_amount(fields[index], allow_billions=True)
            if amount is None:
                return None
            fields[index] = str(amount)
            text = "/".join(fields)
    return parse_amount_pair(text)
