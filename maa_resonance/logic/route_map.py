"""Evidence shared by route-map navigation and the first zoom click."""
from __future__ import annotations

from typing import Any

from .daily_routine import is_lobby_entries
from .page_evidence import landmarks


def daily_checkin_ocr() -> dict[str, Any]:
    """Only the calendar titles identify the popup. Other rewards share its status labels."""
    return {
        "roi": [120, 40, 1040, 640],
        "expected": [r"^每日签到奖励$", r"^DAILY\s*CHECK-IN\s*CALENDAR$", r"^本月累计签到$"],
        "threshold": 0.65,
    }


def has_route_map_controls(entries: list[dict[str, Any]]) -> bool:
    """Require a map-only control at its expected location, never a station name."""
    legend = landmarks(entries, (285, 0, 210, 95), (("图示", "路线图"),))
    navigation = landmarks(entries, (840, 610, 440, 110), (("导航至", "主线任务车站"),))
    if not (legend or navigation) or is_lobby_entries(entries, entries):
        return False
    # Parts of the map may remain visible behind a station detail or a dialog.
    station = landmarks(entries, (680, 80, 580, 590), (
        ("发展度", "声望", "推荐等级", "交易品", "路程", "前往目的地", "获取途径"),
    ))
    blocked = landmarks(entries, (120, 40, 1100, 660), (
        ("近期营收统计", "营收总和", "每日签到奖励", "DAILYCHECK-INCALENDAR", "本月累计签到",
         "获得奖励", "领取奖励", "当前网络不佳", "重新连接", "确认", "确定", "取消", "正在加载"),
    ))
    return not (station or blocked)
