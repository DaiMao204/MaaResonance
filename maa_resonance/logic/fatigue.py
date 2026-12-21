from __future__ import annotations

import re
from typing import Any

from .numeric_ocr import normalize_ratio, unique_value
from .profile_parser import clean_text


def strength_status_from_texts(texts: list[str]) -> dict[str, int] | None:
    """Parse current/total fatigue from OCR texts."""
    cleaned = [normalize_ratio(clean_text(text)) for text in texts if str(text).strip()]

    def result(current: int, total: int) -> dict[str, int] | None:
        if total <= 0 or current < 0:
            return None
        # The game can show over-fatigue values such as 923/920 after the train
        # has already exceeded the safe limit. Treat them as valid with zero
        # remaining fatigue, but still reject obvious OCR outliers.
        if current > total * 2:
            return None
        return {
            "current": current,
            "total": total,
            "remaining": max(0, total - current),
        }

    def parse_plain_number(text: str) -> int | None:
        if ":" in text or "：" in text or "-" in text:
            return None
        normalized = text.strip().replace("O", "0").replace("o", "0")
        normalized = re.sub(r"[\s,+]+", "", normalized)
        if re.fullmatch(r"\d{1,4}", normalized):
            return int(normalized)
        return None

    def parse_lost_slash_total(text: str) -> int | None:
        if ":" in text or "：" in text or "-" in text:
            return None
        normalized = text.strip().replace("O", "0").replace("o", "0")
        normalized = re.sub(r"[\s,+/]+", "", normalized)
        if not re.fullmatch(r"1\d{3,4}", normalized):
            return None
        total = int(normalized[1:])
        if 100 <= total <= 2000:
            return total
        return None

    pairs = set()
    totals = set()
    for text in cleaned:
        normalized = text.replace("O", "0").replace("o", "0")
        totals.update(int(value) for value in re.findall(r"/(\d{2,4})(?!\d)", normalized))
        for current, total in re.findall(r"(?<!\d)(\d{1,4})\s*[/／]\s*(\d{2,4})(?!\d)", normalized):
            pairs.add((int(current), int(total)))
    # Never pick whichever balance OCR happened to return first.
    if len(totals) > 1:
        return None
    if pairs:
        return result(*next(iter(pairs))) if len(pairs) == 1 else None

    total_index: int | None = None
    total: int | None = None
    for index, text in enumerate(cleaned):
        normalized = text.replace("O", "0").replace("o", "0")
        match = re.search(r"/\s*(\d{2,4})", normalized)
        if match:
            total_index = index
            total = int(match.group(1))
            break
        lost_slash_total = parse_lost_slash_total(normalized)
        if lost_slash_total is not None:
            total_index = index
            total = lost_slash_total
            break
    if total_index is None or total is None:
        return None

    label_indices = [index for index, text in enumerate(cleaned) if "列车长疲劳值" in text or "疲劳值" == text]
    search_indices: list[int] = []
    for label_index in label_indices:
        search_indices.extend(range(max(0, label_index - 8), min(len(cleaned), label_index + 3)))
    search_indices.extend(range(max(0, total_index - 12), total_index))
    seen: set[int] = set()
    candidates: list[int] = []
    for index in search_indices:
        if index in seen or index == total_index:
            continue
        seen.add(index)
        current = parse_plain_number(cleaned[index])
        if current is None:
            continue
        parsed = result(current, total)
        if parsed:
            candidates.append(current)
    current = unique_value(candidates)
    return result(current, total) if current is not None else None


def medicine_inventory_count(texts: list[str]) -> int | None:
    """Parse medicine inventory count from the fatigue medicine popup."""
    # Keep box boundaries, allowing a label and its number in adjacent boxes.
    # Never use the first four digits or a nearby unrelated fatigue value.
    joined = " ".join(clean_text(text) for text in texts)
    counts = {
        int(value) for value in re.findall(
            r"(?:持有|拥有)(?:数量|数)?\s*[:：]?\s*(\d{1,6})(?![\d./／])", joined,
        )
    }
    return next(iter(counts)) if len(counts) == 1 else None


def medicine_no_inventory_seen(texts: list[str]) -> bool:
    joined = "".join(clean_text(text) for text in texts)
    return any(keyword in joined for keyword in ("无库存", "数量不足", "库存不足", "已用完", "没有可用"))


def _huashi_daily_counts(texts: list[str]) -> set[int]:
    # The refill sheet can split 今日还能 and 消除N次 into separate boxes.
    # Other numbers (balance, price, restore amount) are not daily quotas.
    joined = normalize_ratio("".join(clean_text(text) for text in texts))
    counts = {
        int(match[1]) if match[2] == "8" else -1
        for match in re.finditer(r"限购:?(\d+)/(\d+)", joined)
    }
    for match in re.finditer(r"(?:剩余次数|剩余可用|剩余|还可|可用|还能):?(?:消除|补充|购买|使用)?(\d+)次", joined):
        counts.add(int(match[1]))
    return counts


def huashi_daily_evidence(trusted: list[str], raw: list[str]) -> tuple[int | None, bool]:
    """Return the verified count and whether inconsistent evidence vetoes payment."""
    counts = _huashi_daily_counts(trusted)
    if counts != _huashi_daily_counts(raw) or len(counts) > 1:
        return None, True
    if not counts:
        return None, False
    count = next(iter(counts))
    return (count, False) if 0 <= count <= 8 else (None, True)


def huashi_daily_remaining(texts: list[str]) -> int | None:
    return huashi_daily_evidence(texts, texts)[0]


def huashi_notice_from_texts(texts: list[str]) -> dict[str, Any] | None:
    # The picker itself contains both 桦石 and 疲劳. Require a complete,
    # unambiguous quote, including both amounts, before considering payment.
    joined = re.sub(r"\s+", "", "".join(texts))
    quotes = re.findall(
        r"消耗[:：]?([1-9]\d{0,3})个?桦石[，,。]?(?:可|将|来)?(?:消除|恢复)[:：]?([1-9]\d{0,3})点?疲劳",
        joined,
    )
    if len(quotes) != 1:
        return None
    cost, restore = map(int, quotes[0])
    # Partial candidates can contradict the complete quote. In particular,
    # retain a weak alternative amount as a veto even without its restore text.
    costs = re.findall(r"(?:消耗|花费|支付)[:：]?([\d,.，]+)个?桦石", joined)
    restores = re.findall(r"(?:消除|恢复)[:：]?([\d,.，]+)点?疲劳", joined)
    if any(value != str(cost) for value in costs) or any(value != str(restore) for value in restores):
        return None
    return {"cost": cost, "restore": restore, "text": f"本次消耗 {cost} 桦石，恢复 {restore} 疲劳", "exact": True}


def huashi_exhausted_seen(texts: list[str]) -> bool:
    joined = "".join(clean_text(text) for text in texts)
    if huashi_daily_remaining(texts) == 0:
        return True
    return any(keyword in joined for keyword in ("购买次数不足", "次数不足", "今日已达上限", "今日次数已用完", "限购0/8"))
