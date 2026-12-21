"""海岛（蜃息岛）页面识别、OCR/像素解析、硬护栏校验与红叹号野怪检测（720p 逻辑坐标基准）。"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

from maa_resonance.logic.numeric_ocr import accepted_entries, parse_fraction, parse_integer, unique_value
from maa_resonance.logic.planning.ocr_amounts import entry_score as _entry_score
from maa_resonance.logic.planning.ocr_amounts import (
    amount_fragment, amount_text, parse_amount, parse_amount_pair, parse_quoted_pair,
)

# ==============================================================================
# 1280x720 逻辑分辨率实机标定 ROI 与关键坐标（2026-11-24 MuMu 1920x1080 ÷ 1.5）
# ==============================================================================

ISLAND_BANNER_ENTRY_ROI: tuple[int, int, int, int] = (840, 520, 260, 160)
ISLAND_BANNER_ENTRY_POINT: tuple[int, int] = (987, 607)

ISLAND_TOP_BAR_ROI: tuple[int, int, int, int] = (770, 20, 500, 120)
ISLAND_TICKETS_ROI: tuple[int, int, int, int] = (848, 58, 115, 34)
ISLAND_SHELLS_ROI: tuple[int, int, int, int] = (1020, 55, 140, 40)
ISLAND_BOTTOM_DOCK_ROI: tuple[int, int, int, int] = (590, 580, 680, 120)
ISLAND_LEFT_HUD_ROI: tuple[int, int, int, int] = (10, 600, 250, 110)
ISLAND_COUNTS_HUD_ROI: tuple[int, int, int, int] = (265, 605, 220, 100)

ISLAND_BACK_POINT: tuple[int, int] = (77, 39)
ISLAND_LOBBY_POINT: tuple[int, int] = (195, 39)
ISLAND_SKY_DISMISS_POINT: tuple[int, int] = (640, 140)
ISLAND_REVENUE_BUBBLE_POINT: tuple[int, int] = (183, 533)
ISLAND_REPORT_BTN_POINT: tuple[int, int] = (1210, 64)
ISLAND_TODO_BTN_POINT: tuple[int, int] = (1183, 152)
ISLAND_FRIENDS_BTN_POINT: tuple[int, int] = (28, 360)
ISLAND_BROOM_BTN_POINT: tuple[int, int] = (417, 637)
ISLAND_RACCOON_BTN_POINT: tuple[int, int] = (357, 637)

# 海岛经营报表（总览弹窗）
ISLAND_REPORT_MODAL_ROI: tuple[int, int, int, int] = (140, 105, 1000, 515)
ISLAND_REPORT_LEFT_ROI: tuple[int, int, int, int] = (170, 360, 330, 230)
ISLAND_REPORT_SCORES_ROI: tuple[int, int, int, int] = (615, 210, 495, 115)
ISLAND_REPORT_BASIC_ROI: tuple[int, int, int, int] = (505, 350, 600, 225)
ISLAND_REPORT_CLOSE_POINT: tuple[int, int] = (640, 680)

ISLAND_OPS_COINS_ROI: tuple[int, int, int, int] = (1070, 10, 200, 50)
ISLAND_OPS_TABS_ROI: tuple[int, int, int, int] = (590, 65, 670, 75)
ISLAND_OPS_OVERVIEW_TAB_POINT: tuple[int, int] = (767, 103)
ISLAND_OPS_INVEST_TAB_POINT: tuple[int, int] = (1093, 103)
ISLAND_OPS_STAY_DAYS_ROI: tuple[int, int, int, int] = (1160, 145, 95, 65)
ISLAND_OPS_METRICS_ROI: tuple[int, int, int, int] = (600, 210, 660, 190)
ISLAND_OPS_FOOTER_ROI: tuple[int, int, int, int] = (600, 610, 660, 95)
ISLAND_OPS_COLLECT_POINT: tuple[int, int] = (1167, 647)

ISLAND_INVEST_REMAINING_ROI: tuple[int, int, int, int] = (1040, 148, 220, 45)
ISLAND_INVEST_SUMMARY_ROI: tuple[int, int, int, int] = (610, 190, 650, 80)
ISLAND_INVEST_CARDS_ROI: tuple[int, int, int, int] = (610, 280, 650, 390)
ISLAND_INVEST_CONFIRM_MODAL_ROI: tuple[int, int, int, int] = (350, 160, 580, 420)

# 海岛扩建弹窗
ISLAND_EXPAND_BTN_POINT: tuple[int, int] = (1023, 662)
ISLAND_EXPAND_MODAL_ROI: tuple[int, int, int, int] = (350, 120, 580, 360)
ISLAND_EXPAND_BUTTONS_ROI: tuple[int, int, int, int] = (10, 500, 1260, 100)
ISLAND_EXPAND_CANCEL_FALLBACK: tuple[int, int] = (320, 545)

# 海岛兑换处（只读扫描）
ISLAND_EXCHANGE_BTN_POINT: tuple[int, int] = (1080, 64)
ISLAND_EXCHANGE_CURRENCIES_ROI: tuple[int, int, int, int] = (650, 10, 620, 55)
ISLAND_EXCHANGE_HEADER_ROI: tuple[int, int, int, int] = (750, 75, 350, 65)
ISLAND_EXCHANGE_LIST_ROI: tuple[int, int, int, int] = (580, 145, 680, 560)

# 海岛垃圾产出总览
ISLAND_TRASH_HEADER_ROI: tuple[int, int, int, int] = (500, 0, 760, 150)
ISLAND_TRASH_COLUMNS_ROI: tuple[int, int, int, int] = (540, 60, 650, 83)
ISLAND_TRASH_FEEDBACK_ROI: tuple[int, int, int, int] = (210, 310, 860, 100)
ISLAND_TRASH_PENDING_ROI: tuple[int, int, int, int] = (480, 140, 460, 60)
ISLAND_TRASH_MACHINE_ROI: tuple[int, int, int, int] = (40, 575, 420, 95)
ISLAND_TRASH_STORAGE_ROI: tuple[int, int, int, int] = (920, 165, 340, 55)
ISLAND_TRASH_ACTIONS_ROI: tuple[int, int, int, int] = (930, 605, 330, 80)
ISLAND_TRASH_COLLECT_FALLBACK: tuple[int, int] = (1160, 643)

# 事项一览 & 卡包奖励弹窗
ISLAND_TODO_LEVEL_ROI: tuple[int, int, int, int] = (50, 635, 330, 65)
ISLAND_TODO_TITLES_ROI: tuple[int, int, int, int] = (670, 40, 450, 650)
ISLAND_TODO_BUTTONS_ROI: tuple[int, int, int, int] = (1115, 40, 155, 670)
ISLAND_TODO_HEADER_ROI: tuple[int, int, int, int] = (500, 10, 760, 130)
ISLAND_CARD_PACK_PROMPT_ROI: tuple[int, int, int, int] = (480, 100, 320, 75)
ISLAND_CARD_PACK_SWIPE_START: tuple[int, int] = (500, 182)
ISLAND_CARD_PACK_SWIPE_END: tuple[int, int] = (800, 182)

# 战利品寄存柜（点左下浣熊图标触发好友助战遗留战利品弹窗）
ISLAND_LOOT_LOCKER_TITLE_ROI: tuple[int, int, int, int] = (460, 70, 360, 140)
ISLAND_LOOT_LOCKER_BTN_ROI: tuple[int, int, int, int] = (480, 540, 340, 95)
ISLAND_LOOT_LOCKER_CLAIM_FALLBACK: tuple[int, int] = (640, 591)

# 好友抽屉 & 好友海岛
ISLAND_FRIENDS_HEADER_ROI: tuple[int, int, int, int] = (120, 50, 520, 135)
ISLAND_FRIENDS_CLEAN_TAB_POINT: tuple[int, int] = (310, 148)
ISLAND_FRIENDS_SECURITY_TAB_POINT: tuple[int, int] = (407, 148)
ISLAND_FRIENDS_LIST_ROI: tuple[int, int, int, int] = (155, 185, 470, 515)
ISLAND_FRIENDS_CLOSE_POINT: tuple[int, int] = (1000, 330)
ISLAND_FRIENDS_FIRST_VISIT_FALLBACK: tuple[int, int] = (507, 237)

FRIEND_ISLAND_DASHBOARD_ROI: tuple[int, int, int, int] = (790, 35, 450, 110)
FRIEND_ISLAND_BOTTOM_ROI: tuple[int, int, int, int] = (560, 595, 700, 100)
FRIEND_ISLAND_INFO_ROI: tuple[int, int, int, int] = (10, 570, 260, 130)
FRIEND_ISLAND_COUNTS_ROI: tuple[int, int, int, int] = (265, 600, 150, 95)
FRIEND_ISLAND_CLEAN_POINT: tuple[int, int] = (740, 640)
FRIEND_ISLAND_LIKE_POINT: tuple[int, int] = (860, 640)
FRIEND_ISLAND_NEXT_POINT: tuple[int, int] = (1153, 640)
FRIEND_ISLAND_RACCOON_POINT: tuple[int, int] = (302, 654)

# 0 体力编队核验
ISLAND_FORMATION_BTN_ROI: tuple[int, int, int, int] = (1080, 240, 190, 260)
ISLAND_FORMATION_COST_ROI: tuple[int, int, int, int] = (1140, 418, 120, 42)
ISLAND_FORMATION_START_POINT: tuple[int, int] = (1188, 360)

# 红叹号野怪排除区域（顶栏、左边好友标签、右上管理中心/事项一览、沙滩排球气泡、左下头像/HUD图标行、底栏5按钮）
ISLAND_MONSTER_EXCLUDED_ZONES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 1280, 95),
    (0, 180, 80, 480),
    (220, 105, 150, 150),
    (835, 95, 210, 175),
    (1100, 95, 180, 130),
    (0, 470, 255, 250),
    (255, 595, 260, 125),
    (580, 565, 700, 155),
)

# 从句子中取出完整数字后再校验分组。句读不能单独充当数字。
_NUMBER = r"([0-9](?:[0-9.,，]*[0-9])?\s*[kKmMwW万亿]?)"
_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_RATE_RE = re.compile(r"(\d+)\s*/\s*[hH小时]")
_LV_RE = re.compile(r"L[Vv]\.?\s*(\d+)")
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _clean_text(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _entry_box(entry: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    box = entry.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return int(box[0]), int(box[1]), int(box[2]), int(box[3])
        except (TypeError, ValueError):
            return None
    if all(k in entry for k in ("x", "y", "w", "h")):
        try:
            return int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])
        except (TypeError, ValueError):
            return None
    return None


def _entry_center(entry: Mapping[str, Any]) -> tuple[int, int] | None:
    if "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = _entry_box(entry)
    if box is None:
        return None
    x, y, w, h = box
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def parse_compact_number(raw: Any, default: int = 0) -> int:
    """解析 1,234 / 46M / 70.1k / 2k / 140万 等紧凑数字。"""
    matched = re.search(_NUMBER, _clean_text(raw))
    value = parse_amount(matched.group(1)) if matched else None
    return value if value is not None else default


def _texts(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping) and _clean_text(e.get("text"))]


def _joined(entries: Sequence[Mapping[str, Any]]) -> str:
    return " ".join(_texts(entries))


def _payment_entries(
    entries: Sequence[Mapping[str, Any]], *, join_amounts: bool = False,
) -> list[Mapping[str, Any]]:
    """先按行再按列还原读序，合并拆开的千分位时沿用最低置信度。"""
    placed = []
    unplaced = []
    for entry in entries:
        if not isinstance(entry, Mapping) or not _clean_text(entry.get("text")):
            continue
        entry = dict(entry, text=amount_text(entry.get("text")))
        point = _entry_center(entry)
        if point is None:
            unplaced.append(entry)
        else:
            placed.append((point[1], point[0], entry))
    rows: list[list[tuple[int, int, Mapping[str, Any]]]] = []
    for item in sorted(placed, key=lambda item: item[:2]):
        if not rows or item[0] - rows[-1][0][0] > 12:
            rows.append([])
        rows[-1].append(item)

    ordered: list[Mapping[str, Any]] = []
    for row in rows:
        previous_x = None
        for _, x, entry in sorted(row, key=lambda item: item[1]):
            if join_amounts and previous_x is not None and x - previous_x <= 115:
                left = _clean_text(ordered[-1].get("text"))
                right = _clean_text(entry.get("text"))
                # 只跨框拼接有明确分隔符或单位的数值，避免把相邻的独立数字当成同一金额。
                if (re.search(r"[0-9][.,，]$", left) and re.fullmatch(r"[0-9][0-9.,，]*[kKmMwW万亿]?\+?", right)
                        or left[-1].isdigit() and re.fullmatch(r"(?:[.,，][0-9.,，]*[kKmMwW万亿]?|[kKmMwW万亿])\+?", right)):
                    ordered[-1] = dict(ordered[-1], text=left + right,
                                       score=min(_entry_score(ordered[-1]), _entry_score(entry)))
                    previous_x = x
                    continue
            ordered.append(entry)
            previous_x = x
    ordered.extend(unplaced)
    return ordered


# ==============================================================================
# 页面判别器
# ==============================================================================


def is_island_banner_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = _joined(entries)
    return "海岛入口" in joined or ("开拓" in joined and "海岛" in joined)


def is_island_main_entries(
    top_entries: Sequence[Mapping[str, Any]],
    dock_entries: Sequence[Mapping[str, Any]],
) -> bool:
    top_txt = _joined(top_entries)
    dock_txt = _joined(dock_entries)
    top_hits = sum(1 for kw in ("装修商店", "海岛兑换", "营收报表", "事项一览", "管理中心") if kw in top_txt)
    dock_hits = sum(1 for kw in ("巡逻", "导航", "装修", "扩建", "宣传") if kw in dock_txt)
    return (top_hits >= 2 and dock_hits >= 2) or dock_hits >= 3


def is_island_report_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = _joined(entries)
    return "海岛经营报表" in joined or ("海岛评分" in joined and "稳定指数" in joined)


def is_island_ops_overview_entries(
    tab_entries: Sequence[Mapping[str, Any]],
    body_entries: Sequence[Mapping[str, Any]],
) -> bool:
    tab_txt = _joined(tab_entries)
    body_txt = _joined(body_entries)
    return ("营收概览" in tab_txt or "当前营业概况" in body_txt) and ("当前分成比例" in body_txt or "收钱" in body_txt)


def is_island_ops_invest_entries(
    tab_entries: Sequence[Mapping[str, Any]],
    body_entries: Sequence[Mapping[str, Any]],
) -> bool:
    tab_txt = _joined(tab_entries)
    body_txt = _joined(body_entries)
    return "投资增益" in body_txt or ("剩余投资次数" in body_txt) or ("已投资金额" in body_txt and "投资" in tab_txt)


def is_island_invest_result_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """只识别居中的「投资成功」结算层，避免在付款确认框或立牌上误点。"""
    text = _joined(entries)
    if any(word in text for word in ("确认", "确定", "取消", "桦石", "消耗", "铁盟币")):
        return False
    title = benefit = False
    for entry in entries:
        point = _entry_center(entry)
        if not point or "score" not in entry or _entry_score(entry) < 0.8:
            continue
        x, y = point
        label = _clean_text(entry.get("text"))
        if label == "投资成功" and 580 <= x <= 700 and 350 <= y <= 405:
            title = True
        if label in ("票价", "分成", "税率") and 390 <= x <= 900 and 405 <= y <= 458:
            benefit = True
    return title and benefit


def is_island_trash_screen_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = _joined(entries)
    return "海岛垃圾产出总览" in joined or ("压缩垃圾暂存区" in joined) or ("待压缩垃圾数量" in joined)


def is_island_todo_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = _joined(entries)
    return "海岛管理局" in joined or "海岛等级" in joined or ("剧情任务" in joined and "建设任务" in joined)


def is_island_card_pack_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出需要右划撕开的「海岛纪念卡包」提示界面。"""
    joined = _joined(entries)
    return "请用手指滑动" in joined or "滑动屏幕" in joined


def is_island_loot_locker_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出海岛「战利品寄存柜」（好友助战遗留战利品收取弹窗）。"""
    compact = "".join(_texts(entries))
    return (
        "战利品寄存柜" in compact
        or ("战利品" in compact and "寄存柜" in compact)
        or "好友帮助数量" in compact
    )


def island_visitor_bonus(entries: Sequence[Mapping[str, Any]]) -> int | None:
    """只认战斗结果中央的游客增量层，海岛报表和普通提示不能作点击依据。"""
    for row in entries:
        point = _entry_center(row)
        if not point or not (550 <= point[0] <= 740 and 220 <= point[1] <= 290):
            continue
        match = re.fullmatch(r"游客数量[+＋]([1-9]\d?)", _clean_text(row.get("text")).replace(" ", ""))
        if match and _entry_score(row) >= 0.8:
            return int(match[1])
    return None


def is_island_friends_drawer_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = _joined(entries)
    return ("FRIEND" in joined.upper() or "今日访客" in joined or "好友" in joined) and (
        "清扫" in joined or "治安" in joined or "访问记录" in joined
    )


def is_friend_island_entries(
    dash_entries: Sequence[Mapping[str, Any]],
    bottom_entries: Sequence[Mapping[str, Any]],
) -> bool:
    dash_txt = _joined(dash_entries)
    bot_txt = _joined(bottom_entries)
    return (
        "帮助次数" in dash_txt
        or "可被清理" in dash_txt
        or "可被洁理" in dash_txt
        or "获得垃圾概率" in dash_txt
    ) and ("清扫" in bot_txt or "下一位" in bot_txt)


def is_island_exchange_shop_entries(
    header_entries: Sequence[Mapping[str, Any]],
    list_entries: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """判定是否已进入「海岛兑换处」界面。"""
    hdr_txt = _joined(header_entries).translate(str.maketrans("島兌換", "岛兑换"))
    if "海岛兑换" in hdr_txt:
        return True
    list_txt = _joined(list_entries)
    if "EXCHANGE" in list_txt.upper() and any(
        kw in list_txt for kw in ("剩余", "拉普拉斯", "喧闹摇滚", "沙滩比赛用球", "祖父反应装甲")
    ):
        return True
    return False


def is_island_expand_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出「海岛扩建」确认弹窗。"""
    joined = _joined(entries)
    return "海岛扩建" in joined or ("解锁" in joined and "需求" in joined)


def is_island_expand_limit(entries: Sequence[Mapping[str, Any]]) -> bool:
    """只有扩建按钮触发的居中上限提示可确认开满，弹窗缺失本身不算。"""
    for entry in entries:
        if _entry_score(entry) < 0.8 or _clean_text(entry.get("text")) != "海岛规模已达上限":
            continue
        center = _entry_center(entry)
        if center and 500 <= center[0] <= 780 and 310 <= center[1] <= 410:
            return True
    return False


def is_island_formation_entries(btn_entries: Sequence[Mapping[str, Any]]) -> bool:
    """校验当前是否处于「开始作战」编队界面。"""
    compact = "".join(
        _clean_text(e.get("text"))
        for e in btn_entries
        if isinstance(e, Mapping) and _entry_score(e) >= 0.45
    )
    return ("开始" in compact and "作战" in compact) or "START" in compact.upper()


def is_free_island_formation_entries(
    btn_entries: Sequence[Mapping[str, Any]],
    cost_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """仅在编队页读到明确的零体力报价时放行。"""
    if not is_island_formation_entries(btn_entries):
        return False

    zero_seen = False
    for e in cost_entries:
        if not isinstance(e, Mapping):
            continue
        try:
            score = float(e["score"])
        except (KeyError, TypeError, ValueError):
            score = 0.0
        txt = _clean_text(e.get("text"))
        if not txt or not re.search(r"\d", txt):
            continue
        center = _entry_center(e)
        # 澄明度图标位于报价左侧，曾被识成低分的单个数字。
        if center and center[0] < 1198 and score < 0.75 and re.fullmatch(r"\d", txt):
            continue
        if any(int(n) for n in re.findall(r"\d+", txt)):
            return False
        if 0.75 <= score <= 1 and re.fullmatch(r"[-－—−]?0", txt):
            if txt != "0" or (center and center[0] >= 1202):
                zero_seen = True
    return zero_seen


# ==============================================================================
# 数据提取器
# ==============================================================================

_PURE_INT_RE = re.compile(r"^\d+(?:,\d{3})*$")
_LENIENT_LV_RE = re.compile(r"(?<![A-Za-z])[Vv]\.?\s*(\d+)")


def _extract_level_value(text: str) -> int | None:
    """提取等级数字，兼容 `LV14` / `LV 14` 及左缘 L 被遮挡时的 `v14`。"""
    m_lv = _LV_RE.search(text) or _LENIENT_LV_RE.search(text)
    return int(m_lv.group(1)) if m_lv else None


def _pick_compact_number_entry(
    entries: Sequence[Mapping[str, Any]],
    *,
    min_score: float = 0.5,
    min_cx: int | None = None,
    max_cx: int | None = None,
) -> int | None:
    """在 OCR 候选列表中过滤低置信度噪声后提取最优紧凑数字。"""
    best_key: tuple[float, int, int] | None = None
    best_val: int | None = None
    for entry in _payment_entries(entries, join_amounts=True):
        score = _entry_score(entry)
        if score < min_score:
            continue
        txt = _clean_text(entry.get("text")).rstrip("+")
        if not txt or not re.search(r"\d", txt):
            continue
        center = _entry_center(entry)
        cx_val = center[0] if center is not None else 0
        if min_cx is not None or max_cx is not None:
            if center is None:
                continue
            if min_cx is not None and cx_val < min_cx:
                continue
            if max_cx is not None and cx_val > max_cx:
                continue
        val = parse_amount(re.sub(r"^(?:资材券|贝壳币?)[:：]?", "", txt))
        if val is None:
            continue
        if min_cx is None and max_cx is None and best_val is not None and val != best_val:
            # 票券专用小框内出现两个不同读数时，不能用较高分的半截金额确认扣款。
            return None
        digit_count = sum(1 for ch in txt if ch.isdigit())
        key = (score, digit_count, cx_val)
        if best_key is None or key > best_key:
            best_key = key
            best_val = val
    return best_val


def _observed_island_count(text: str) -> int | None:
    matched = re.search(r"(?:已解锁(?:岛屿|海岛)?|已开放岛屿)\s*[:：]?\s*([1-6])\s*(?:/\s*6|个岛|座岛)", text)
    if matched:
        return int(matched.group(1))
    if re.search(r"(?:全部|所有)(?:六个|6个)?(?:岛屿|海岛)已解锁|(?:岛屿|海岛)已全部解锁", text):
        return 6
    return None


def _hud_pending_zero(entries: Sequence[Mapping[str, Any]]) -> bool:
    """Only the small field below today's revenue can corroborate a missing zero."""
    title = False
    zeros = 0
    for e in entries:
        pt = _entry_center(e)
        if not pt or not 130 <= pt[0] <= 256:
            continue
        text = amount_text(_clean_text(e.get("text")))
        if 628 <= pt[1] <= 650 and text.startswith("今日收益") and "score" in e and _entry_score(e) >= .8:
            title = True
        elif 652 <= pt[1] <= 686:
            if text == "0" and 155 <= pt[0] <= 182 and "score" in e and _entry_score(e) >= .8:
                zeros += 1
            elif text and (pt[0] >= 160 or _entry_score(e) >= .5 or amount_fragment(text)):
                return False
    return title and zeros == 1


def parse_island_main_hud(
    top_entries: Sequence[Mapping[str, Any]],
    left_entries: Sequence[Mapping[str, Any]],
    counts_entries: Sequence[Mapping[str, Any]],
    *,
    ticket_entries: Sequence[Mapping[str, Any]] = (),
    shell_entries: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """解析海岛主界面顶栏代币、左下等级/今日收益与人数/怪数/清洁度。"""
    result: dict[str, Any] = {}
    if ticket_entries:
        tkt_val = _pick_compact_number_entry(ticket_entries)
        if tkt_val is not None:
            result["material_tickets"] = tkt_val
    if shell_entries:
        shl_val = _pick_compact_number_entry(shell_entries)
        if shl_val is not None:
            result["shell_coins"] = shl_val

    if "material_tickets" not in result:
        tkt_val = _pick_compact_number_entry(top_entries, min_cx=780, max_cx=975)
        if tkt_val is not None:
            result["material_tickets"] = tkt_val
    if "shell_coins" not in result:
        shl_val = _pick_compact_number_entry(top_entries, min_cx=985, max_cx=1165)
        if shl_val is not None:
            result["shell_coins"] = shl_val

    if _hud_pending_zero(left_entries):
        result["hud_pending_zero"] = True
    count = _observed_island_count(_joined(top_entries) + " " + _joined(left_entries))
    if count is not None:
        result["unlocked_islands"] = count
    left_txt = _joined(left_entries)
    lv_val = _extract_level_value(left_txt)
    if lv_val is None:
        best_lv_score = -1.0
        for entry in left_entries:
            if not isinstance(entry, Mapping):
                continue
            score = _entry_score(entry)
            if score < 0.5:
                continue
            txt = _clean_text(entry.get("text"))
            if not _PURE_INT_RE.fullmatch(txt):
                continue
            center = _entry_center(entry)
            if center is None:
                continue
            cx, cy = center
            if cx < 75 and 615 <= cy <= 665:
                cand = int(txt.replace(",", ""))
                if 1 <= cand <= 99 and score > best_lv_score:
                    best_lv_score = score
                    lv_val = cand
    if lv_val is not None:
        result["level"] = lv_val

    rev_val: int | None = None
    rev_center: tuple[int, int] | None = None
    for entry in left_entries:
        if not isinstance(entry, Mapping):
            continue
        txt = _clean_text(entry.get("text"))
        if "今日收益" not in txt:
            continue
        rev_center = _entry_center(entry)
        m_inline = re.search(r"今日收益\s*[:：]?\s*" + _NUMBER, txt)
        if m_inline:
            rev_val = parse_amount(_clean_text(m_inline.group(1)))
            break
    if rev_val is None and rev_center is not None:
        rev_cx, rev_cy = rev_center
        best_row: tuple[int, int] | None = None
        for entry in left_entries:
            if not isinstance(entry, Mapping):
                continue
            txt = _clean_text(entry.get("text"))
            value = parse_amount(txt)
            if value is None:
                continue
            center = _entry_center(entry)
            if center is None:
                continue
            cx, cy = center
            if abs(cy - rev_cy) <= 18 and cx > rev_cx:
                dist = (abs(cy - rev_cy), cx)
                if best_row is None or dist < best_row:
                    best_row = dist
                    rev_val = value
    if rev_val is None and not any(
        isinstance(e, Mapping) and _entry_center(e) is not None for e in left_entries
    ):
        m_rev = re.search(r"今日收益[^\d]*" + _NUMBER, left_txt)
        if m_rev:
            rev_val = parse_amount(_clean_text(m_rev.group(1)))
    if rev_val is not None:
        result["today_revenue_coins"] = rev_val

    # The icons above these three counters can themselves be read as digits.
    # A missing visitor or monster label must not shift another counter left.
    counters: dict[str, set[int]] = {}
    for entry in counts_entries:
        if not isinstance(entry, Mapping) or _entry_score(entry) < 0.5:
            continue
        center = _entry_center(entry)
        if not center or not 650 <= center[1] <= 693:
            continue
        x = center[0]
        text = _clean_text(entry.get("text"))
        if x >= 385 and (pct := _PCT_RE.search(text)):
            counters.setdefault("cleanliness_pct", set()).add(min(100, max(0, round(float(pct[1])))))
        elif 265 <= x < 385 and (number := re.fullmatch(r"[xX×]?\s*(\d+)", text)):
            key = "visitors_current" if x < 328 else "active_monsters"
            counters.setdefault(key, set()).add(int(number[1]))
    result.update({key: next(iter(values)) for key, values in counters.items() if len(values) == 1})
    return result


def parse_island_report_overview(
    left_entries: Sequence[Mapping[str, Any]],
    scores_entries: Sequence[Mapping[str, Any]],
    basic_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析海岛经营报表（总览页）：等级、垃圾产出/数量、7 维+清洁度、稳定指数、木屋等级等。"""
    out: dict[str, Any] = {"scores": {}}
    left_txt = _joined(left_entries)
    lv_val = _extract_level_value(left_txt)
    if lv_val is not None:
        out["level"] = lv_val
    m_rate = _RATE_RE.search(left_txt)
    if m_rate:
        out["trash_rate_per_hour"] = int(m_rate.group(1))

    # 压缩垃圾数量优先按单框行内或左下角坐标槽匹配，避免 OCR 按 X 排序将 LV14 误匹配为数量
    comp_val: int | None = None
    comp_label_cy: int | None = None
    has_left_coords = False
    for entry in left_entries:
        if not isinstance(entry, Mapping):
            continue
        txt = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if center is not None:
            has_left_coords = True
        m_inline = re.search(r"压缩垃圾数量\s*[:：]?\s*(\d+)", txt)
        if m_inline:
            comp_val = int(m_inline.group(1))
            break
        if "压缩垃圾" in txt and center is not None:
            comp_label_cy = center[1]
    if comp_val is None and has_left_coords:
        best_comp_key: tuple[int, int] | None = None
        for entry in left_entries:
            if not isinstance(entry, Mapping):
                continue
            txt = _clean_text(entry.get("text"))
            if not _PURE_INT_RE.fullmatch(txt):
                continue
            center = _entry_center(entry)
            if center is None:
                continue
            cx, cy = center
            if cx < 360:
                continue
            if comp_label_cy is not None:
                if not (comp_label_cy - 10 <= cy <= comp_label_cy + 55):
                    continue
                dist_key = (abs(cy - comp_label_cy), -cy)
            else:
                if cy < 520:
                    continue
                dist_key = (-cy, -cx)
            if best_comp_key is None or dist_key < best_comp_key:
                best_comp_key = dist_key
                comp_val = int(txt.replace(",", ""))
    if comp_val is None and not has_left_coords:
        m_comp = re.search(r"压缩垃圾数量[^\d]*(\d+)", left_txt)
        if m_comp:
            comp_val = int(m_comp.group(1))
    if comp_val is not None:
        out["trash_blocks_stored"] = comp_val

    # 8 格顶牌：按 4 列 × 2 行网格归位（ROI 起点 (615, 210, 495, 115)）
    grid_cells: list[tuple[int, int, int]] = []
    for e in scores_entries:
        if not isinstance(e, Mapping) or _entry_score(e) < 0.5:
            continue
        center = _entry_center(e)
        txt = _clean_text(e.get("text"))
        if center is None or not txt:
            continue
        cx, cy = center
        col = min(3, max(0, int((cx - 615) / (495 / 4))))
        row = 0 if cy < 268 else 1
        m_pct = _PCT_RE.search(txt)
        if row == 1 and col == 3 and m_pct:
            out["cleanliness_pct"] = min(100, max(0, int(round(float(m_pct.group(1))))))
            continue
        val = parse_compact_number(txt, -1)
        if val >= 0:
            grid_cells.append((row, col, val))

    slot_names = {
        (0, 0): "舒适",
        (0, 1): "娱乐",
        (0, 2): "绿植",
        (0, 3): "宠物",
        (1, 0): "水族",
        (1, 1): "美食",
        (1, 2): "医疗",
    }
    for r, c, val in grid_cells:
        if (r, c) in slot_names:
            out["scores"][slot_names[(r, c)]] = val

    # 基本信息 3 列 × 2 行网格（ROI (505, 350, 600, 225)）
    basic_txt = _joined(basic_entries)
    count = _observed_island_count(left_txt + " " + basic_txt)
    if count is not None:
        out["unlocked_islands"] = count
    m_stab = _RATIO_RE.search(basic_txt)
    if m_stab:
        out["stability_current"] = int(m_stab.group(1))
        out["stability_max"] = max(1, int(m_stab.group(2)))
    visitor_counts: set[int] = set()
    for e in basic_entries:
        if not isinstance(e, Mapping) or _entry_score(e) < 0.5:
            continue
        center = _entry_center(e)
        txt = _clean_text(e.get("text"))
        if center is None or not txt or not re.search(r"\d", txt):
            continue
        if any(k in txt for k in ("经营天数", "游客人数", "稳定指数", "设施数量", "木屋等级", "装饰数量", "INFORMATION")):
            continue
        cx, cy = center
        if 410 <= cy <= 465:
            row = 0
        elif 520 <= cy <= 575:
            row = 1
        else:
            continue
        col = min(2, max(0, int((cx - 505) / 200)))
        if row == 0 and col == 2 and "/" in txt:
            continue
        val = parse_compact_number(txt, -1)
        if val < 0:
            continue
        if (row, col) == (0, 0):
            out["operating_days"] = val
        elif (row, col) == (0, 1) and 428 <= cy <= 460 and cx <= 830:
            count = parse_amount(txt)
            if count is not None:
                visitor_counts.add(count)
        elif (row, col) == (1, 0):
            out["facilities_count"] = val
        elif (row, col) == (1, 1):
            out["cabin_level"] = val
        elif (row, col) == (1, 2):
            out["decorations_count"] = val
    if len(visitor_counts) == 1:
        out["total_visitors"] = next(iter(visitor_counts))
    return out


def reconcile_island_visitors(report: int | None, ops: Sequence[int]) -> tuple[int | None, str]:
    """经营报表先于营运页读取。存在分歧时，仅采信连续两帧一致且未倒退的营运值。"""
    if not ops:
        return report, ""
    if len(set(ops)) == 1 and (report is None or report == ops[0]):
        return ops[0], ""
    report_text = f"经营报表 {report:,}，" if report is not None else ""
    readings = " → ".join(f"{n:,}" for n in ops)
    detail = f"累计游客读数不一致，{report_text}营运页 {readings}。"
    if len(ops) >= 2 and ops[-1] == ops[-2] and (report is None or ops[-1] >= report):
        return ops[-1], detail + f"营运页连续两次核实为 {ops[-1]:,}，采用该值。"
    return None, detail + "累计游客待核实。"


def island_footer_zero_candidate(footer: Sequence[Mapping[str, Any]]) -> bool:
    """A noisy coin beside a missing amount is inconclusive without both HUD reads."""
    anchors = {"当前收益": (723, 644), "税后分成": (1033, 660), "收钱": (1169, 646)}
    for row in footer:
        label = _clean_text(row.get("text")).strip("()（）")
        center, box = _entry_center(row), _entry_box(row)
        target = anchors.pop(label, None)
        if not center or "score" not in row:
            return False
        x, y = center
        if target:
            if _entry_score(row) < .8 or abs(x - target[0]) > 15 or abs(y - target[1]) > 8:
                return False
            continue
        if not box or not (0 < _entry_score(row) < .4 and 0 < box[2] <= 15 and 0 < box[3] <= 13
                            and 631 <= y <= 649):
            return False
        if not (1027 <= x <= 1047 or (1053 <= x <= 1070 and label in {"-", "一"})):
            return False
    return not anchors


def has_visible_island_zero_revenue(image: Any, footer_entries: Sequence[Mapping[str, Any]]) -> bool:
    """营运页单个金色 0 偶尔整框漏检。只用于收取前的显示，不能核销领取回执。"""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.dtype != np.uint8:
        return False
    h, w, channels = image.shape
    if h < 720 or w * 9 != h * 16 or channels < 3:
        return False

    # 只接受三个定位标签，任何额外读数（含低分、冲突或残缺数字）都不能被覆盖。
    anchors = {"当前收益": (723, 644), "税后分成": (1033, 660), "收钱": (1169, 646)}
    for entry in footer_entries:
        label = _clean_text(entry.get("text")).strip("()（）")
        center = _entry_center(entry)
        target = anchors.pop(label, None)
        if not target or not center or "score" not in entry or _entry_score(entry) < 0.8:
            return False
        if abs(center[0] - target[0]) > 15 or abs(center[1] - target[1]) > 8:
            return False
    if anchors:
        return False

    # 归一到 1280×720 的收益栏。单个 0 时币标紧邻个位，左侧没有其他金色字符。
    rows = np.arange(626, 654) * h // 720
    cols = np.arange(850, 1090) * w // 1280
    b, g, r = image[rows[:, None], cols, :3].astype(np.int16).transpose(2, 0, 1)
    gold = (r > 180) & (g > 124) & (b < 100) & (r - b > 105)
    if gold[:, :175].any() or gold[:, 200:203].any() or gold[:, 220:].any():
        return False
    coin = gold[:, 175:200]
    if not 80 <= coin.sum() <= 150 or coin[8:19, 7:18].sum() < 32:
        return False

    # 0 要有上下封口、连续的左右笔画和中间完整的空腔，排除 6/8/9、断笔及空白。
    digit = gold[:, 203:220]
    y, x = np.nonzero(digit)
    if not x.size or not (2 <= x.min() <= 3 and 13 <= x.max() <= 15
                          and 4 <= y.min() <= 6 and 22 <= y.max() <= 24):
        return False
    glyph = digit[y.min():y.max() + 1, x.min():x.max() + 1]
    middle = glyph[4:-4]
    return bool(
        not middle[:, 4:-4].any()
        and middle[:, :4].any(axis=1).all() and middle[:, -4:].any(axis=1).all()
        and glyph[:4, 3:-3].any(axis=0).all() and glyph[-4:, 3:-3].any(axis=0).all()
    )


def parse_island_ops_overview(
    stay_entries: Sequence[Mapping[str, Any]],
    metrics_entries: Sequence[Mapping[str, Any]],
    footer_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析营运概览（平均游玩天数、分成/票价/税率、累计游客、待领收益）。"""
    out: dict[str, Any] = {}
    stay_txt = _joined(stay_entries)
    m_stay = re.search(r"(\d+(?:\.\d+)?)", stay_txt)
    if m_stay:
        out["avg_stay_days"] = float(m_stay.group(1))

    # 投资上限依赖这三个指标。保留冲突读数来否决投资，但低分不能单独确认指标。
    observations: dict[str, set[float | int]] = {}
    trusted: set[str] = set()

    def record(name: str, value: float | int | None, entry: Mapping[str, Any]) -> None:
        if value is not None:
            observations.setdefault(name, set()).add(value)
            if _entry_score(entry) >= 0.5:
                trusted.add(name)

    metrics_entries = _payment_entries(metrics_entries, join_amounts=True)
    has_metric_coords = False
    for entry in metrics_entries:
        if not isinstance(entry, Mapping):
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        has_metric_coords = True
        cx, cy = center
        txt = _clean_text(entry.get("text"))
        if 205 <= cy <= 262:
            m_pct = _PCT_RE.search(txt)
            if 720 <= cx <= 845 and m_pct:
                record("share_ratio_pct", float(m_pct.group(1)), entry)
            elif 935 <= cx <= 1050:
                record("ticket_price", parse_amount(txt), entry)
            elif 1130 <= cx <= 1255 and m_pct:
                record("tax_rate_pct", float(m_pct.group(1)), entry)
        elif 262 < cy <= 325 and cx >= 1060:
            record("total_visitors", parse_amount(txt), entry)
    for name, values in observations.items():
        if name in trusted and len(values) == 1:
            out[name] = next(iter(values))

    if not has_metric_coords:
        m_txt = _joined([e for e in metrics_entries if isinstance(e, Mapping) and _entry_score(e) >= 0.5])
        for label, key in (("当前分成比例", "share_ratio_pct"), ("税率", "tax_rate_pct")):
            percent = re.search(label + r"[^\d]*(\d+(?:\.\d+)?)\s*%", m_txt)
            if percent:
                out[key] = float(percent.group(1))
        for label, key in (("当前票价", "ticket_price"), ("累计", "total_visitors")):
            matched = re.search(label + r"[^\d]*" + _NUMBER, m_txt)
            if matched and (amount := parse_amount(_clean_text(matched.group(1)))) is not None:
                out[key] = amount

    footer_entries = _payment_entries(footer_entries, join_amounts=True)
    pending_values: set[int] = set()
    pending_trusted = False
    for e in footer_entries:
        text = _clean_text(e.get("text"))
        pt = _entry_center(e)
        amounts = re.findall(r"(?:当前收益|税后分成)[）)：:]*([0-9][0-9.,，]*[kKmMwW万亿]?)", text)
        if not amounts and (pt is None or 900 <= pt[0] <= 1085):
            amounts = [text]
        for raw in amounts:
            if (pending := parse_amount(raw)) is not None:
                pending_values.add(pending)
                pending_trusted |= _entry_score(e) >= 0.5
        if "收钱" in text and pt is not None and pt[0] >= 1060 and _entry_score(e) >= 0.5:
            out["collect_point"] = pt
    if pending_trusted and len(pending_values) == 1:
        out["pending_revenue_coins"] = pending_values.pop()
    return out


def parse_island_ops_invest(
    remaining_entries: Sequence[Mapping[str, Any]],
    summary_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析海岛投资页剩余投资次数与累计已投资金额。"""
    rem_txt = _joined([e for e in remaining_entries if isinstance(e, Mapping) and _entry_score(e) >= 0.5])
    m_rem = re.search(r"剩余投资次数[^\d]*(\d+)", rem_txt)
    out = {"invest_remaining": int(m_rem.group(1))} if m_rem else {}
    # 右侧「票价提升」也是纯数字。已投资金额只在第一列，按标题对齐取值。
    reliable = [e for e in summary_entries if isinstance(e, Mapping) and _entry_score(e) >= 0.5]
    label = next((_entry_center(e) for e in reliable if "已投资金额" in _clean_text(e.get("text"))), None)
    totals = {
        amount for e in reliable
        if not label or ((center := _entry_center(e)) and abs(center[0] - label[0]) < 90)
        if (amount := parse_amount(_clean_text(e.get("text")).removesuffix("已投资金额"))) is not None
    }
    if len(totals) == 1:
        out["invested_total"] = totals.pop()
    return out


def parse_island_ops_coins(entries: Sequence[Mapping[str, Any]]) -> int | None:
    """解析运营投资界面右上角实时铁盟币余额（如 46991972+ -> 46991972）。"""
    amounts: set[int] = set()
    for entry in _payment_entries(entries, join_amounts=True):
        text = _clean_text(entry.get("text")).removesuffix("+")
        if not amount_fragment(text) and not re.search(r"\d", text):
            continue
        # This value authorizes a payment and later proves its exact delta.
        # A weak leading digit must not turn the suffix into a valid balance.
        amount = parse_integer(text)
        if amount is None or _entry_score(entry) < .5:
            return None
        amounts.add(amount)
    return amounts.pop() if len(amounts) == 1 else None


def _has_huashi(text: str) -> bool:
    # OCR 框的返回顺序未必是阅读顺序。只在同一立牌或同一付款弹窗内核对拆字。
    return "桦" in text and "石" in text


def _coin_quotes(text: str) -> list[int | None]:
    # 拆开的数字或币种仍是一份报价，不能只匹配最靠近币种的一截。
    text = re.sub(r"(?<=[0-9.,，])\s+(?=[0-9.,，])", "", amount_text(text))
    currency = r"铁\s*盟\s*币"
    numbers = re.findall(r"(?<![0-9A-Za-z.])" + _NUMBER + r"\s*" + currency, text)
    numbers += re.findall(currency + r"\s*[:：×x]?\s*" + _NUMBER + r"(?![0-9A-Za-z]|[.,，][0-9])", text)
    return [parse_amount(_clean_text(value)) for value in numbers]


def island_invest_confirm_point(entries: Sequence[Mapping[str, Any]], cost: int) -> tuple[int, int] | None:
    """核对付款对象和实际金额，只返回同一弹窗内独立的确定按钮。"""
    entries = _payment_entries(entries)
    text = _joined(entries)
    if _has_huashi(text) or cost <= 0:
        return None
    trusted = [e for e in entries if isinstance(e, Mapping) and _entry_score(e) >= 0.5]
    # 至少有一份可靠报价，所有报价（包括被阈值过滤的候选）都必须一致。
    if cost not in _coin_quotes(_joined(trusted)) or any(value != cost for value in _coin_quotes(text)):
        return None
    for entry in trusted:
        if _clean_text(entry.get("text")) in ("确认", "确定"):
            return _entry_center(entry)
    return None


def parse_island_invest_cards(cards_entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """解析海岛运营投资页 3 张立牌的类型、加成值、所需铁盟币与点击按钮坐标。"""
    cols: dict[int, list[tuple[int, int, str, float]]] = {0: [], 1: [], 2: []}
    for e in _payment_entries(cards_entries):
        if not isinstance(e, Mapping):
            continue
        score = _entry_score(e)
        txt = _clean_text(e.get("text"))
        if not txt:
            continue
        center = _entry_center(e)
        if center is None:
            continue
        cx, cy = center
        col = 0 if cx < 825 else (1 if cx < 1042 else 2)
        cols[col].append((cx, cy, txt, score))

    cards: list[dict[str, Any]] = []
    for col in (0, 1, 2):
        all_items = cols[col]
        items = [item for item in all_items if item[3] >= 0.5]
        if not items:
            continue
        all_text = " ".join(it[2] for it in all_items)
        joined = " ".join(it[2] for it in items)
        if "分成" in joined:
            kind = "share_ratio"
        elif "票价" in joined:
            kind = "ticket_price"
        elif "纳税" in joined or "税率" in joined or "税" in joined:
            kind = "tax_reduce"
        else:
            kind = "unknown"

        has_huashi = _has_huashi(all_text)
        is_maxed = any(kw in all_text.replace(" ", "") for kw in ("已满", "已达上限", "售罄"))

        benefit_value = 0.0
        # 组合卡可同时写「获得30票价」「获得0.8%分成」，数值必须对应当前所选收益类型。
        benefit_label = {"share_ratio": "分成", "ticket_price": "票价", "tax_reduce": "(?:纳税|税率|税)"}
        m_gain = re.search(
            r"(?:获得|提高|提升|减少)\s*[+-]?\s*(\d+(?:\.\d+)?)\s*%?\s*"
            + benefit_label.get(kind, "奖励"),
            joined,
        )
        if m_gain:
            benefit_value = abs(float(m_gain.group(1)))
        else:
            upper_nums = sorted(
                (
                    (0 if ("%" in txt or txt.startswith(("+", "-"))) else 1, cy, txt)
                    for _, cy, txt, _ in items
                    if cy < 540 and "铁盟币" not in txt and not txt.startswith("投资") and re.search(r"\d", txt)
                ),
                key=lambda item: (item[0], item[1]),
            )
            for _, _, txt in upper_nums:
                m_num = re.search(r"[+-]?\s*(\d+(?:\.\d+)?)", txt)
                if m_num:
                    benefit_value = abs(float(m_num.group(1)))
                    break

        description = [item for item in all_items if item[1] < 590 or "铁盟币" in item[2]]
        quotes = _coin_quotes(" ".join(item[2] for item in description))
        confirmed_prices = _coin_quotes(" ".join(txt for _, _, txt, score in description if score >= .5))
        cost_coins = 0
        tap_point = None
        for cx, cy, txt, score in all_items:
            if cy < 590:
                continue
            price = parse_amount(txt)
            # A coin icon can look like a single digit. Ignore it only when
            # a separate, trusted description establishes the complete price.
            if len(txt) == 1 and txt.isdigit() and confirmed_prices:
                quotes.extend(confirmed_prices)
                continue
            # A button decoration can look like "K" on the row above the
            # amount. A detached suffix on the price row is still evidence.
            if price is not None or (amount_fragment(txt) and (
                re.search(r"\d", txt) or any(abs(cy - y) <= 16 and re.search(r"\d", other)
                                            for _, y, other, _ in all_items if y >= 590)
            )):
                quotes.append(price)
            if score >= 0.5 and price is not None and price >= 100:
                cost_coins, tap_point = price, (cx, cy)
        if any(value != cost_coins for value in quotes):
            cost_coins, tap_point = 0, None
        if tap_point:
            # 新版卡片价格在按钮下方，点击数字不会提交。只有同列同价才使用上面的按钮。
            buttons = [(cx, cy) for cx, cy, txt, _ in items
                       if txt == "投资" and 575 <= cy <= tap_point[1] and abs(cx - tap_point[0]) < 70]
            if len(buttons) == 1:
                tap_point = buttons[0]
            elif len(buttons) > 1:
                tap_point = None

        cards.append(
            {
                "col": col,
                "kind": kind,
                "benefit_value": benefit_value,
                "cost_coins": cost_coins,
                "tap_point": tap_point,
                "has_huashi": has_huashi,
                "is_maxed": is_maxed,
                "raw_text": joined,
            }
        )
    return cards


def choose_best_island_invest_card(
    cards: Sequence[Mapping[str, Any]],
    *,
    spendable_coins: int,
    share_ratio_pct: float = 0.0,
    ticket_price: int = 0,
    tax_rate_pct: float = 5.0,
) -> tuple[dict[str, Any] | None, str]:
    """按 分成比例(>票价>纳税减少) 与可动用余额优先级挑出最优投资卡。"""
    if int(spendable_coins) <= 0:
        return None, "no_spendable_coins"

    priority_map = {
        "share_ratio": 3,
        "ticket_price": 2,
        "tax_reduce": 1,
    }
    has_uncapped_candidate = False
    has_non_huashi_candidate = False
    best_card: dict[str, Any] | None = None
    best_key: tuple[int, float, int] | None = None

    for card in cards:
        if not isinstance(card, Mapping):
            continue
        kind = str(card.get("kind") or "unknown")
        if kind not in priority_map:
            continue
        if bool(card.get("has_huashi")) or bool(card.get("is_maxed")):
            continue
        has_non_huashi_candidate = True
        if kind == "share_ratio" and float(share_ratio_pct) >= 35.0:
            continue
        if kind == "ticket_price" and int(ticket_price) >= 2000:
            continue
        if kind == "tax_reduce" and float(tax_rate_pct) <= 0.0:
            continue
        cost = int(card.get("cost_coins") or 0)
        if cost <= 0:
            continue
        has_uncapped_candidate = True
        if cost > int(spendable_coins):
            continue
        key = (priority_map[kind], float(card.get("benefit_value") or 0.0), -cost)
        if best_key is None or key > best_key:
            best_key = key
            best_card = dict(card)

    if best_card is not None:
        return best_card, "ok"
    if has_uncapped_candidate:
        return None, "exceeds_reserve"
    if has_non_huashi_candidate:
        return None, "all_capped"
    return None, "no_eligible_card"


def parse_island_expand_modal(
    modal_entries: Sequence[Mapping[str, Any]],
    button_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析海岛扩建确认弹窗的铁盟币/资材券需求、海岛等级要求及取消/确认按钮坐标。"""
    modal_txt = _joined(modal_entries)
    btn_txt = _joined(button_entries)
    out: dict[str, Any] = {
        "is_expand_modal": is_island_expand_modal_entries(modal_entries),
        "has_huashi": _has_huashi(modal_txt + btn_txt),
        "required_level": 0,
        "have_coins": 0,
        "cost_coins": 0,
        "have_tickets": 0,
        "cost_tickets": 0,
        "cancel_point": ISLAND_EXPAND_CANCEL_FALLBACK,
        "confirm_point": None,
    }
    next_island = re.search(r"解锁\s*(?:第\s*)?0?([2-6])\s*(?:号岛|岛)", modal_txt)
    if next_island and out["is_expand_modal"]:
        out["unlocked_islands"] = int(next_island.group(1)) - 1
    m_req = re.search(r"需求[^\d]*L[Vv]\.?\s*(\d+)", modal_txt)
    if m_req:
        out["required_level"] = int(m_req.group(1))
    else:
        lv_val = _extract_level_value(modal_txt)
        if lv_val is not None:
            out["required_level"] = lv_val

    # 斜线两侧必须是完整金额。同一栏出现冲突或残缺读数时不允许提交。
    quotes: dict[str, tuple[int, int]] = {}
    unplaced: list[tuple[int, int]] = []
    for e in modal_entries:
        if not isinstance(e, Mapping):
            continue
        txt = amount_text(e.get("text"))
        if "/" not in txt:
            continue
        center = _entry_center(e)
        coins_column = center is not None and center[0] < 640
        pair = parse_quoted_pair(e, modal_entries, _entry_center, billion_balance_side="left" if coins_column else None)
        if pair is None:
            break
        if "B" in txt.partition("/")[0].upper():
            out["compact_billion_balance"] = True
        if center is None:
            unplaced.append(pair)
            continue
        key = "coins" if center[0] < 640 else "tickets"
        if key in quotes and quotes[key] != pair:
            break
        quotes[key] = pair
    else:
        if not quotes and len(unplaced) == 2:
            out["have_coins"], out["cost_coins"] = unplaced[0]
            out["have_tickets"], out["cost_tickets"] = unplaced[1]
        elif not unplaced:
            for key, pair in quotes.items():
                out[f"have_{key}"], out[f"cost_{key}"] = pair

    for e in button_entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        pt = _entry_center(e)
        if pt is None or not txt:
            continue
        if "取消" in txt and pt[0] < 640:
            out["cancel_point"] = pt
        elif txt in ("确认", "确定") and pt[0] >= 640 and _entry_score(e) >= 0.5:
            out["confirm_point"] = pt
    return out


def evaluate_island_expand_safe(
    modal_data: Mapping[str, Any],
    *,
    current_level: int,
    live_coins: int | None,
    live_tickets: int | None,
    reserve_coins: int,
) -> tuple[bool, str]:
    """海岛扩建执行前硬护栏校验：等级、扣费后铁盟币底线、资材券余额、零桦石、确认按钮齐全。"""
    if not bool(modal_data.get("is_expand_modal")):
        return False, "未识别到海岛扩建确认弹窗"
    if bool(modal_data.get("has_huashi")):
        return False, "检测到桦石消耗词，硬护栏已中止扩建"
    cost_coins = int(modal_data.get("cost_coins") or 0)
    cost_tickets = int(modal_data.get("cost_tickets") or 0)
    if cost_coins <= 0 or cost_tickets <= 0:
        return False, "未能完整解析扩建所需铁盟币/资材券，已安全取消"
    if modal_data.get("confirm_point") is None:
        return False, "未安全识别到确认按钮，已安全取消"
    req_lv = int(modal_data.get("required_level") or 0)
    if req_lv > 0 and int(current_level) < req_lv:
        return False, f"海岛等级不足（当前 LV{current_level} < 需求 LV{req_lv}）"
    effective_coins = int(modal_data.get("have_coins") or 0)
    if modal_data.get("compact_billion_balance") and live_coins is None:
        return False, "铁盟币仅有缩写，精确余额未知，已取消扩建"
    if live_coins is not None:
        effective_coins = min(effective_coins, live_coins)
    if effective_coins <= 0:
        return False, "铁盟币余额未知，无法校验留存底线"
    if effective_coins - cost_coins < int(reserve_coins):
        return (
            False,
            f"扩建后铁盟币将低于底线（{effective_coins:,} - {cost_coins:,} < {int(reserve_coins):,}）",
        )
    effective_tickets = int(modal_data.get("have_tickets") or 0)
    if live_tickets is not None:
        effective_tickets = min(effective_tickets, live_tickets)
    if effective_tickets < cost_tickets:
        return False, f"资材券不足（{effective_tickets:,} < {cost_tickets:,}）"
    return True, "ok"


def parse_island_exchange_shop(
    currency_entries: Sequence[Mapping[str, Any]],
    list_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """只读解析海岛兑换处顶栏货币（含排球奖币/贝币）与商品库存/可兑状态。"""
    coins = _pick_compact_number_entry(currency_entries, min_score=0.4, min_cx=650, max_cx=860)
    volleyball = _pick_compact_number_entry(currency_entries, min_score=0.4, min_cx=860, max_cx=1070)
    shells = _pick_compact_number_entry(currency_entries, min_score=0.4, min_cx=1070, max_cx=1275)

    _EXCHANGE_BADGE_NOISE = {"福礼", "特惠", "限购", "热卖", "折扣", "新品", "EXCHANGE"}
    positioned: list[tuple[int, int, str]] = []
    for e in list_entries:
        if not isinstance(e, Mapping) or _entry_score(e) < 0.45:
            continue
        txt = _clean_text(e.get("text"))
        if not txt or txt in _EXCHANGE_BADGE_NOISE:
            continue
        center = _entry_center(e)
        if center is None:
            continue
        positioned.append((center[1], center[0], txt))
    positioned.sort(key=lambda item: (item[0], item[1]))

    def _has_ratio(row_items: Sequence[tuple[int, int, str]]) -> bool:
        return any(parse_amount_pair(r[2]) for r in row_items)

    def _has_rem(row_items: Sequence[tuple[int, int, str]]) -> bool:
        return any(
            re.search(r"剩余\s*\d+\s*次?", r[2]) or "售罄" in r[2] or "已兑完" in r[2]
            for r in row_items
        )

    rows: list[list[tuple[int, int, str]]] = []
    for item in positioned:
        cy, _, txt = item
        if not rows:
            rows.append([item])
            continue
        cur_row = rows[-1]
        dy = abs(cy - cur_row[0][0])
        is_ratio_item = bool(parse_amount_pair(txt))
        is_rem_item = bool(re.search(r"剩余\s*\d+\s*次?", txt) or "售罄" in txt or "已兑完" in txt)
        conflict = (is_ratio_item and _has_ratio(cur_row)) or (is_rem_item and _has_rem(cur_row))
        if dy <= 80 and not conflict:
            cur_row.append(item)
        else:
            rows.append([item])

    items: list[dict[str, Any]] = []
    for row in rows:
        row_txt = " ".join(r[2] for r in row)
        name_candidates = [
            r[2]
            for r in row
            if re.search(r"[\u4e00-\u9fff]", r[2])
            and not parse_amount_pair(r[2])
            and "剩余" not in r[2]
            and "兑换" not in r[2]
            and "售罄" not in r[2]
            and "已兑完" not in r[2]
        ]
        name = max(name_candidates, key=len) if name_candidates else ""

        remaining = -1
        if "售罄" in row_txt or "已兑完" in row_txt:
            remaining = 0
        else:
            m_rem = re.search(r"剩余\s*(\d+)\s*次?", row_txt)
            if m_rem:
                remaining = int(m_rem.group(1))

        have = 0
        cost = 0
        for _, _, txt in row:
            pair = parse_amount_pair(txt)
            if pair:
                have, cost = pair
                break

        if cost <= 0:
            continue
        items.append(
            {
                "name": name or "未知商品",
                "remaining": remaining,
                "have": have,
                "cost": cost,
                "affordable": bool(cost > 0 and have >= cost and remaining != 0),
            }
        )

    balances = {"coins": coins, "volleyball_coins": volleyball, "shell_coins": shells}
    return {"items": items, **{key: value for key, value in balances.items() if value is not None}}


def _islands_with_production(header: Sequence[Mapping[str, Any]], total: int) -> int | None:
    """在总览中按列配对编号和产率。未解锁的岛也显示编号，不能直接计数。"""
    labels: set[int] = set()
    rates: dict[int, int] = {}
    for entry in header:
        center = _entry_center(entry)
        if center is None:
            continue
        x, y = center
        # In a 720p frame the six columns run from 06 at x620 to 01 at x1120.
        island = round((1220 - x) / 100)
        if not 1 <= island <= 6 or abs(x - (1220 - 100 * island)) > 28:
            continue
        text = _clean_text(entry.get("text"))
        if 90 <= y < 111 and text == f"{island:02d}" and _entry_score(entry) >= 0.8:
            labels.add(island)
        elif 111 <= y <= 135:
            rate = _RATE_RE.fullmatch(text)
            if not rate or _entry_score(entry) < 0.8 or int(rate[1]) <= 0 or island in rates:
                return None
            rates[island] = int(rate[1])
    if (len(labels) == 6 and rates and set(rates) == set(range(1, len(rates) + 1))
            and sum(rates.values()) == total):
        return len(rates)
    return None


def _trash_pending_count(entries: Sequence[Mapping[str, Any]]) -> int | None:
    """只读“待压缩垃圾数量”本行，防止图标噪声或多个候选被拼成新数字。"""
    field = "待压缩垃圾数量"
    left, top, width, height = ISLAND_TRASH_PENDING_ROI
    rows = []
    for entry in accepted_entries(entries):
        point = _entry_center(entry)
        if point and not (left <= point[0] < left + width and top <= point[1] < top + height):
            continue
        rows.append((_clean_text(entry.get("text")), point))

    values = []
    for label, anchor in rows:
        if not label.startswith(field):
            continue
        inline = label[len(field):].lstrip(":：")
        if inline:
            values.append(parse_integer(inline))
        for text, point in rows:
            if anchor and point and (point[0] <= anchor[0] or abs(point[1] - anchor[1]) > 14):
                continue
            values.append(parse_integer(text))
    return unique_value(values)


def parse_island_trash_screen(
    header_entries: Sequence[Mapping[str, Any]],
    pending_entries: Sequence[Mapping[str, Any]],
    machine_entries: Sequence[Mapping[str, Any]],
    storage_entries: Sequence[Mapping[str, Any]],
    *,
    column_entries: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """解析海岛垃圾产出总览：产率、待压缩数、压缩机等级、暂存区 used/cap。"""
    out: dict[str, int] = {}
    hdr_txt = _joined(header_entries)
    total = re.search(r"(?:总计|合计|總計)[:：]?(\d+)\s*/\s*[hH小时]", hdr_txt)
    rates = [match for text in _texts(header_entries) for match in _RATE_RE.finditer(text)]
    m_rate = total or (rates[0] if len(rates) == 1 else None)
    if m_rate:
        out["trash_rate_per_hour"] = int(m_rate.group(1))
    if total and any(_entry_score(entry) >= 0.8 and total[0] in _clean_text(entry.get("text"))
                     for entry in header_entries):
        count = _islands_with_production(header_entries, int(total.group(1)))
        if count is None and column_entries:
            count = _islands_with_production(column_entries, int(total.group(1)))
        if count is not None:
            out["producing_islands"] = count
    pending = _trash_pending_count(pending_entries)
    if pending is not None:
        out["trash_pending_raw"] = pending
    mac_txt = _joined(machine_entries)
    m_lv = _LV_RE.search(mac_txt)
    if m_lv:
        out["trash_station_level"] = int(m_lv.group(1))
    # The game permits over-cap storage. A substring match would turn
    # "1,000/500" into "000/500" and could falsely confirm a transfer.
    amounts: set[tuple[int, int]] = set()
    for entry in _payment_entries(storage_entries, join_amounts=True):
        text = _clean_text(entry.get("text")).removeprefix("压缩垃圾暂存区").lstrip(":：")
        if not any(c.isdigit() for c in text):
            continue
        pair = parse_fraction(text)
        if pair is None or _entry_score(entry) < 0.5:
            return out
        amounts.add(pair)
    if len(amounts) == 1:
        out["trash_blocks_stored"], out["trash_blocks_cap"] = amounts.pop()
    return out


def island_trash_blocked_notice(entries: Sequence[Mapping[str, Any]]) -> str:
    """区分收取时的容量提示与垃圾站常驻的「停止压缩」说明。"""
    for entry in entries:
        if _entry_score(entry) < 0.5:
            continue
        text = _clean_text(entry.get("text"))
        # The game appends an error code to the toast. OCR can drop 足 at the
        # Chinese/Latin boundary even when the whole toast fits in the crop.
        if "垃圾暂存区容量不足" in text or "垃圾暂存区容量不method=playground.clean" in text:
            return "压缩垃圾暂存区容量不足"
        if any(k in text for k in ("列车", "背包", "车厢", "仓库", "压缩区")) and any(
            k in text for k in ("不足", "已满", "上限", "无法")
        ):
            return text.split("method=")[0]
    return ""


def find_island_trash_collect_point(action_entries: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    """硬护栏：仅定位右侧「一键收取」，严禁误触左侧「一键处理」。"""
    for e in action_entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        if not txt or "处理" in txt or "收取" not in txt:
            continue
        pt = _entry_center(e)
        if pt is not None and pt[0] >= 1070:
            return pt
    return None


_TODO_CLAIM_LABELS = ("领取", "领奖", "可领取")
_TODO_SAME_ROW = 24


def island_todo_has_pending(entries: Sequence[Mapping[str, Any]], y: int | None = None) -> bool:
    """Even weak text contradicts a receipt. It cannot authorize a tap."""
    for entry in entries:
        if _clean_text(entry.get("text")) not in _TODO_CLAIM_LABELS:
            continue
        point = _entry_center(entry)
        if y is None or not point or abs(point[1] - y) <= _TODO_SAME_ROW:
            return True
    return False


def island_todo_resolved_rows(entries: Sequence[Mapping[str, Any]]) -> list[int]:
    """Rows with explicit completed or tracking labels. Do not infer unseen rows."""
    resolved = []
    for e in entries:
        point = _entry_center(e)
        if not point or point[0] < 1160:
            continue
        text = _clean_text(e.get("text"))
        if text in ("已领取", "追踪") and _entry_score(e) >= .7:
            if not island_todo_has_pending(entries, point[1]):
                resolved.append(point[1])
        elif text not in _TODO_CLAIM_LABELS and any(word in text for word in ("领", "奖", "追", "踪")):
            return []
    return resolved


def find_island_todo_claim_points(button_entries: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    """硬护栏：在事项一览右列仅返回「领取/领奖」文字框中心，绝不点击「追踪」。"""
    points: list[tuple[int, int]] = []
    for e in button_entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        if not txt or "追踪" in txt:
            continue
        if txt in _TODO_CLAIM_LABELS and _entry_score(e) >= 0.5:
            pt = _entry_center(e)
            if pt is not None and pt[0] >= 1080 and not any(
                (other_pt := _entry_center(other)) and other_pt[0] >= 1160
                and abs(pt[1] - other_pt[1]) <= _TODO_SAME_ROW
                and any(word in _clean_text(other.get("text")) for word in ("已", "追", "踪"))
                for other in button_entries if isinstance(other, Mapping)
            ):
                points.append(pt)
    points.sort(key=lambda p: p[1])
    return points


def island_todo_claim_circle_point(label_point: tuple[int, int]) -> tuple[int, int]:
    """根据「领取」文字中心计算上方圆形按钮图标区坐标（实机圆钮位于文字上方约 32px）。"""
    return int(label_point[0]), max(55, int(label_point[1]) - 32)


def find_island_loot_locker_claim_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """在战利品寄存柜底部按钮区定位「一键收取」中心，未命中时返回标定坐标。"""
    for kw in ("一键收取", "键收取", "一键领取"):
        for e in entries:
            if not isinstance(e, Mapping):
                continue
            txt = _clean_text(e.get("text"))
            if kw in txt:
                pt = _entry_center(e)
                if pt is not None:
                    return pt
    for e in entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        if not txt or "退出" in txt or "空白" in txt:
            continue
        if "收取" in txt or "领取" in txt:
            pt = _entry_center(e)
            if pt is not None:
                return pt
    return ISLAND_LOOT_LOCKER_CLAIM_FALLBACK


def find_friend_list_visit_points(list_entries: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    """从好友列表提取每行「访问」按钮坐标（按纵坐标从上到下排序）。"""
    pts: list[tuple[int, int]] = []
    for e in list_entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        if "访问" not in txt or "记录" in txt:
            continue
        pt = _entry_center(e)
        if pt is not None and 430 <= pt[0] <= 600:
            pts.append(pt)
    pts.sort(key=lambda p: p[1])
    return pts


def parse_friend_island_status(
    dash_entries: Sequence[Mapping[str, Any]],
    info_entries: Sequence[Mapping[str, Any]],
    counts_entries: Sequence[Mapping[str, Any]],
    bottom_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析好友海岛右上仪表盘、好友名、怪物数及底部按钮位置。"""
    out: dict[str, Any] = {
        "friend_name": "",
        "help_remaining": 0,
        "help_remaining_known": False,
        "help_max": 5,
        "clean_remaining": 0,
        "clean_remaining_known": False,
        "clean_max": 3,
        "active_monsters": 0,
        "clean_point": None,
        "like_point": None,
        "already_liked": False,
        "next_point": None,
    }
    dash_items = sorted(
        (
            (_entry_center(e)[0], _clean_text(e.get("text")))  # type: ignore[index]
            for e in dash_entries
            if isinstance(e, Mapping) and _entry_center(e) is not None and "/" in _clean_text(e.get("text"))
        ),
        key=lambda item: item[0],
    )
    ratios: list[tuple[int, int]] = []
    for _, txt in dash_items:
        m = _RATIO_RE.search(txt)
        if m:
            ratios.append((int(m.group(1)), int(m.group(2))))
    if len(ratios) >= 1:
        out["help_remaining"], out["help_max"] = ratios[0]
        out["help_remaining_known"] = True
    if len(ratios) >= 2:
        out["clean_remaining"], out["clean_max"] = ratios[1]
        out["clean_remaining_known"] = True

    best_name_key: tuple[float, int] | None = None
    for e in info_entries:
        if not isinstance(e, Mapping):
            continue
        score = _entry_score(e)
        if score < 0.5:
            continue
        txt = _clean_text(e.get("text"))
        if (
            not txt
            or "总点赞" in txt
            or txt.isdigit()
            or _LV_RE.search(txt)
            or _LENIENT_LV_RE.search(txt)
            or not re.search(r"[\w\u4e00-\u9fff]", txt)
        ):
            continue
        pt = _entry_center(e)
        if pt is not None and pt[0] >= 90 and pt[1] >= 645:
            cand_key = (score, len(txt))
            if best_name_key is None or cand_key > best_name_key:
                best_name_key = cand_key
                out["friend_name"] = txt

    cnt_txt = _joined(counts_entries)
    m_mon = re.search(r"[xX×]?\s*(\d+)", cnt_txt)
    if m_mon:
        out["active_monsters"] = int(m_mon.group(1))

    for e in bottom_entries:
        if not isinstance(e, Mapping):
            continue
        txt = _clean_text(e.get("text"))
        pt = _entry_center(e)
        if "已点赞" in txt:
            out["already_liked"] = True
        if pt is None:
            continue
        if "清扫" in txt:
            out["clean_point"] = pt
        elif txt == "点赞":
            out["like_point"] = pt
        elif "下一位" in txt:
            out["next_point"] = pt
    return out


# ==============================================================================
# 纯 NumPy 沙滩红叹号 !! 野怪检出（适配任意 16:9 截图，输出 720p 坐标）
# ==============================================================================


def _in_excluded_zone(cx: int, cy: int, zones: Sequence[tuple[int, int, int, int]]) -> bool:
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in zones)


def detect_island_monster_tap_points(
    image: Any,
    *,
    excluded_zones: Sequence[tuple[int, int, int, int]] = ISLAND_MONSTER_EXCLUDED_ZONES,
) -> list[tuple[int, int]]:
    """检测海岛沙滩上的珊瑚红或蓝紫色 `[!!]` 徽章，返回下方怪物的安全点击点（720p 逻辑坐标）。"""
    if not isinstance(image, np.ndarray) or image.ndim < 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return []
    h_img, w_img = image.shape[:2]
    sx = 1280.0 / float(w_img)
    sy = 720.0 / float(h_img)

    # 下采样至接近 640x360，并换算为 720p 逻辑像素面积以消除 720p/1080p/1440p 尺度偏差
    step = max(1, int(round(w_img / 640.0)))
    cell_area_720 = (step * sx) * (step * sy)
    sub = image[::step, ::step, :3]
    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)

    # 珊瑚粉红 & 淡草莓粉 [!!] 徽章精确色彩掩码，排除西瓜/红木/救生圈与低饱和粉发噪声
    red_mask = (
        (r >= 220)
        & (g >= 90)
        & (g <= 198)
        & (b >= 85)
        & (b <= 208)
        & (np.abs(g - b) <= 28)
        & ((r - g) >= 50)
        & ((r - b) >= 42)
    )
    # 薰衣草蓝紫 [!!] 徽章色彩掩码，排除天空/海水/蓝屋顶(G-R偏高)与白墙灰影
    purple_mask = (
        (b >= 195)
        & (r >= 130)
        & (r <= 210)
        & (g >= 135)
        & (g <= 215)
        & ((b - r) >= 40)
        & ((b - g) >= 32)
        & ((g - r) >= -15)
        & ((g - r) <= 24)
    )
    white_mask = (r >= 230) & (g >= 230) & (b >= 230)

    def _extract_badge_candidates(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
        ys, xs = np.where(mask)
        if ys.size == 0:
            return []

        sh, sw = mask.shape
        visited = np.zeros((sh, sw), dtype=bool)
        found: list[tuple[int, int, int, int]] = []

        for sy0, sx0 in zip(ys.tolist(), xs.tolist()):
            if visited[sy0, sx0]:
                continue
            stack = [(sy0, sx0)]
            visited[sy0, sx0] = True
            pixels = 0
            min_x = max_x = sx0
            min_y = max_y = sy0
            while stack:
                cy_s, cx_s = stack.pop()
                pixels += 1
                if cx_s < min_x:
                    min_x = cx_s
                if cx_s > max_x:
                    max_x = cx_s
                if cy_s < min_y:
                    min_y = cy_s
                if cy_s > max_y:
                    max_y = cy_s
                for ny in range(max(0, cy_s - 1), min(sh, cy_s + 2)):
                    for nx in range(max(0, cx_s - 1), min(sw, cx_s + 2)):
                        if not visited[ny, nx] and mask[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))

            area_720 = pixels * cell_area_720
            if area_720 < 220.0 or area_720 > 12000.0:
                continue
            bw = (max_x - min_x + 1) * step * sx
            bh = (max_y - min_y + 1) * step * sy
            if bw < 18.0 or bh < 18.0 or bw > 140.0 or bh > 140.0:
                continue
            aspect = bw / max(1.0, bh)
            if aspect < 0.55 or aspect > 1.55:
                continue

            # 仅统计徽章内圈白色感叹号，避免外角天空云朵误充数
            ix0 = min_x + max(1, (max_x - min_x) // 6)
            ix1 = max_x - max(1, (max_x - min_x) // 6) + 1
            iy0 = min_y + max(1, (max_y - min_y) // 6)
            iy1 = max_y - max(1, (max_y - min_y) // 5) + 1
            inner_white = int(white_mask[iy0:iy1, ix0:ix1].sum()) if (ix1 > ix0 and iy1 > iy0) else 0
            if inner_white * cell_area_720 < 36.0:
                continue

            total_box_px = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
            fill_ratio = float(pixels + inner_white) / float(total_box_px)
            if fill_ratio < 0.52:
                continue

            badge_cx = int(round(((min_x + max_x) / 2.0) * step * sx))
            badge_cy = int(round(((min_y + max_y) / 2.0) * step * sy))
            if _in_excluded_zone(badge_cx, badge_cy, excluded_zones):
                continue
            tap_x = min(1240, max(40, badge_cx))
            tap_y = min(555, max(120, int(round(badge_cy + bh * 1.25))))
            if _in_excluded_zone(tap_x, tap_y, excluded_zones):
                tap_y = badge_cy
            if 200 <= badge_cx <= 1080:
                is_edge = 0
            elif 110 <= badge_cx <= 1160:
                is_edge = 1
            else:
                is_edge = 2
            found.append((is_edge, abs(badge_cx - 640), tap_x, tap_y))
        return found

    candidates = _extract_badge_candidates(red_mask) + _extract_badge_candidates(purple_mask)
    candidates.sort(key=lambda item: (item[0], item[1]))
    deduped: list[tuple[int, int]] = []
    for _, _, tx, ty in candidates:
        if any(abs(tx - ox) <= 28 and abs(ty - oy) <= 28 for ox, oy in deduped):
            continue
        deduped.append((tx, ty))
    return deduped
