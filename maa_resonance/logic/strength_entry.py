"""Evidence for navigation between exchange tabs and the fatigue picker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from .fatigue import strength_status_from_texts
from .profile_parser import clean_text


@dataclass(frozen=True)
class EntryFrame:
    page: Literal["picker", "trade", "unknown"]
    source: tuple[str, int, int] | None = None


_BLOCKERS = ("确认", "确定", "取消", "支付", "是否", "结算报告", "正在加载", "重新连接", "提示", "不再提醒")
_PICKER = ("FATIGUE", "疲劳值", "前往便当柜", "前往休息区")
_TRADE = ("预计买入", "预计卖出", "全部买入", "全部卖出", "买入总价", "卖出总价", "砍价幅度", "抬价幅度")


def _contains(texts: list[str], words: tuple[str, ...]) -> bool:
    return any(word in text for text in texts for word in words)


def _region(entries: list[dict[str, Any]], left: int, top: int, right: int, bottom: int) -> list[str]:
    return [clean_text(e["text"]).upper() for e in entries
            if left <= e["center_x"] <= right and top <= e["center_y"] <= bottom]


def picker_ready(verified: list[dict[str, Any]], raw: list[str]) -> bool:
    """Raw OCR can veto a transition. Only verified, spatially distinct controls can authorize it."""
    if _contains([clean_text(t).upper() for t in raw], _BLOCKERS + _TRADE):
        return False
    title = _region(verified, 60, 85, 430, 300)
    prompt = _region(verified, 480, 70, 970, 175)
    shortcuts = _region(verified, 1000, 165, 1240, 675)
    return sum((
        "FATIGUE" in title or "列车长疲劳值" in title,
        "请选择恢复疲劳值方式" in prompt,
        "前往便当柜" in shortcuts or "前往休息区" in shortcuts,
    )) >= 2


def classify_entry(
    verified: list[dict[str, Any]], raw: list[str], phase: str, city: str,
    detect_city: Callable[[list[str]], str],
) -> EntryFrame:
    if picker_ready(verified, raw):
        return EntryFrame("picker")
    if not city or phase not in ("buy", "sell") or _contains(
        [clean_text(t).upper() for t in raw], _BLOCKERS + _PICKER,
    ):
        return EntryFrame("unknown")
    tab, haggle = ("卖出", "抬价幅度") if phase == "sell" else ("买入", "砍价幅度")
    if not (_contains(_region(verified, 850, 65, 1265, 160), ("预计" + tab, "全部" + tab))
            and _contains(_region(verified, 830, 430, 1265, 595), (tab + "总价", haggle))
            and detect_city(_region(verified, 90, 540, 360, 640)) == city):
        return EntryFrame("unknown")
    gauges = [t.rstrip("+＋") for t in _region(verified, 935, 0, 1070, 58) if "/" in t]
    status = strength_status_from_texts(gauges) if len(gauges) == 1 else None
    if not status:
        return EntryFrame("unknown")
    return EntryFrame("trade", (city, status["current"], status["total"]))
