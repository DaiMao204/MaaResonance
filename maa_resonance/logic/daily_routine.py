"""Pure logic and pixel/OCR helpers for Auto Daily (自动日常)."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np

from maa_resonance.logic.consumption_ocr import trusted_entry
from maa_resonance.logic.numeric_ocr import normalize_ratio, read_fraction
from maa_resonance.logic.page_evidence import landmarks

# ---------------------------------------------------------------------------
# 1280x720 ROIs and reference tap coordinates (verified on real screenshots)
# ---------------------------------------------------------------------------

LOBBY_AVATAR_POINT: tuple[int, int] = (155, 675)
# Keep bottom-right lobby ROI strictly x >= 880 so Drawer's '客运管理' (x=576) never false-matches.
LOBBY_BOTTOM_RIGHT_ROI: tuple[int, int, int, int] = (880, 620, 400, 100)
LOBBY_RIGHT_MID_ROI: tuple[int, int, int, int] = (1020, 360, 260, 240)
LOBBY_REVENUE_PILL_ROI: tuple[int, int, int, int] = (1030, 525, 240, 75)
LOBBY_REVENUE_PILL_POINT: tuple[int, int] = (1145, 562)

TOP_BACK_POINT: tuple[int, int] = (83, 36)
TOP_HOME_POINT: tuple[int, int] = (198, 36)

DRAWER_CLOSE_POINT: tuple[int, int] = (960, 360)
DRAWER_IDENT_ROI: tuple[int, int, int, int] = (80, 195, 600, 265)
DRAWER_GRID_ROI: tuple[int, int, int, int] = (100, 390, 560, 290)
DRAWER_UID_ROI: tuple[int, int, int, int] = (85, 8, 260, 45)
DRAWER_SCROLL_UP_SWIPE: tuple[int, int, int, int] = (350, 400, 350, 650)
DRAWER_MAIL_ICON_POINT: tuple[int, int] = (39, 512)

MALL_TOP_BAR_ROI: tuple[int, int, int, int] = (220, 0, 860, 75)
MALL_WIDE_BAR_ROI: tuple[int, int, int, int] = (220, 6, 1040, 58)
MALL_TOP_BAR_SWIPE_LEFT: tuple[int, int, int, int] = (960, 38, 280, 38)
ETERNAL_SUPPLY_HEADER_ROI: tuple[int, int, int, int] = (720, 90, 560, 160)
ETERNAL_SUPPLY_GRID_ROI: tuple[int, int, int, int] = (220, 240, 1040, 330)
ETERNAL_SUPPLY_STATUS_ROI: tuple[int, int, int, int] = (450, 291, 830, 274)
# Day 1 occupies the top right. Days 2–4 and 5–7 use the two rows below.
ETERNAL_SUPPLY_SLOTS = ((1223, 334), (530, 434), (878, 434), (1223, 434),
                        (530, 531), (878, 531), (1223, 531))

REWARD_POPUP_TITLE_ROI: tuple[int, int, int, int] = (480, 60, 340, 200)
REWARD_POPUP_HINT_ROI: tuple[int, int, int, int] = (520, 645, 250, 65)
REWARD_POPUP_DISMISS_POINT: tuple[int, int] = (200, 660)
REWARD_POPUP_TOP_SAFE_POINT: tuple[int, int] = (640, 120)

# Friend Support Coin (好友名片支援奖励)
DRAWER_FRIEND_ICON_POINT: tuple[int, int] = (39, 289)
FRIEND_NAV_ROI: tuple[int, int, int, int] = (1080, 100, 190, 400)
FRIEND_SUPPORT_COIN_ROI: tuple[int, int, int, int] = (400, 185, 220, 185)
FRIEND_SUPPORT_COIN_FALLBACK: tuple[int, int] = (501, 285)

# Event Check-in (限时活动签到：横卡 + 竖条通用模板)
CHECKIN_HEADER_ROI: tuple[int, int, int, int] = (780, 75, 480, 95)
CHECKIN_CARDS_ROI: tuple[int, int, int, int] = (530, 175, 740, 260)
CHECKIN_FIRST_CARD_FALLBACK: tuple[int, int] = (675, 340)
CHECKIN_RIBBON_DAY_ROI: tuple[int, int, int, int] = (260, 260, 1010, 160)
CHECKIN_RIBBON_STATUS_ROI: tuple[int, int, int, int] = (260, 580, 1010, 120)
CHECKIN_RIBBON_SWIPE_LEFT: tuple[int, int, int, int] = (1100, 500, 420, 500)
CHECKIN_GENERIC_BTN_ROI: tuple[int, int, int, int] = (260, 220, 1000, 480)

# Mail
MAIL_BOTTOM_ROI: tuple[int, int, int, int] = (680, 625, 500, 85)
MAIL_CLAIM_ALL_ROI: tuple[int, int, int, int] = (930, 625, 250, 85)
MAIL_STATUS_ROI: tuple[int, int, int, int] = (1045, 75, 174, 540)
_MAIL_CLAIM_LABELS = ("一键领取", "键领取", "全部领取")

# Dispatch (派遣委托)
DISPATCH_HEADER_ROI: tuple[int, int, int, int] = (390, 0, 260, 80)
# Strictly y <= 295 to avoid colliding with the bottom-right progress circle '已完成' at y=498.
DISPATCH_CARD_STRIP_ROI: tuple[int, int, int, int] = (30, 230, 1210, 65)
DISPATCH_CLAIM_BTN_ROI: tuple[int, int, int, int] = (880, 595, 290, 80)
DISPATCH_REPORT_TITLE_ROI: tuple[int, int, int, int] = (500, 20, 280, 90)
DISPATCH_REPORT_BTN_ROI: tuple[int, int, int, int] = (380, 600, 540, 75)

# Revenue Report & Leaderboard (营收报告 / 排行榜)
REVENUE_REPORT_TITLE_ROI: tuple[int, int, int, int] = (420, 195, 260, 65)
REVENUE_BOTTOM_TABS_ROI: tuple[int, int, int, int] = (420, 595, 620, 65)
REVENUE_STAMP_ROI: tuple[int, int, int, int] = (1140, 25, 135, 115)
REVENUE_RANKING_STAMP_POINT: tuple[int, int] = (1228, 68)
REVENUE_RANKING_STAMP_ALT_POINT: tuple[int, int] = (1236, 62)
REVENUE_LIKE_BADGE_ROI: tuple[int, int, int, int] = (640, 205, 135, 48)
REVENUE_LIMIT_TOAST_ROI: tuple[int, int, int, int] = (480, 325, 320, 70)
REVENUE_ALL_PLAYERS_TAB_FALLBACK: tuple[int, int] = (892, 628)
REVENUE_LIKE_ROW_YS: tuple[int, ...] = (294, 356, 419, 481)
REVENUE_LIKE_BTN_X: int = 791
REVENUE_LIST_SWIPE: tuple[int, int, int, int] = (700, 470, 700, 290)

# Daily Activity (每日活跃)
ACTIVITY_TOP_TABS_ROI: tuple[int, int, int, int] = (300, 0, 920, 120)
ACTIVITY_TAB_FALLBACK: tuple[int, int] = (451, 55)
ACTIVITY_SCORE_ROI: tuple[int, int, int, int] = (180, 180, 90, 50)
ACTIVITY_MILESTONE_LABEL_ROI: tuple[int, int, int, int] = (400, 120, 690, 40)
ACTIVITY_CARD_BOTTOM_ROI: tuple[int, int, int, int] = (100, 580, 1060, 80)
ACTIVITY_CHEST_XS: tuple[int, ...] = (441, 562, 683, 806, 927, 1050)
ACTIVITY_CHEST_MILESTONES: tuple[int, ...] = (100, 200, 300, 400, 500, 600)
ACTIVITY_CHEST_Y: int = 173

# Battle Pass (环游手册 / 通行证)
PASS_HEADER_ROI: tuple[int, int, int, int] = (360, 20, 260, 75)
PASS_TITLE_ROI: tuple[int, int, int, int] = (70, 488, 210, 65)
PASS_BOTTOM_TABS_ROI: tuple[int, int, int, int] = (350, 640, 480, 70)
PASS_REWARDS_TAB_FALLBACK: tuple[int, int] = (476, 668)
PASS_TASKS_TAB_FALLBACK: tuple[int, int] = (718, 668)
PASS_TASK_SUBTABS_ROI: tuple[int, int, int, int] = (380, 125, 820, 55)
PASS_DAILY_TAB_FALLBACK: tuple[int, int] = (523, 153)
PASS_WEEKLY_TAB_FALLBACK: tuple[int, int] = (948, 153)
PASS_CLAIM_ALL_ROI: tuple[int, int, int, int] = (1020, 635, 250, 75)
PASS_TASK_CLAIM_BTN_ROI: tuple[int, int, int, int] = (360, 510, 880, 65)
PASS_SLOT_POINTS: tuple[tuple[int, int], ...] = ((110, 242), (110, 318), (110, 394))
PASS_SIDEBAR_ROI: tuple[int, int, int, int] = (10, 100, 220, 360)

_DIGIT_CONFUSIONS = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
})


# ---------------------------------------------------------------------------
# Entry & geometry helpers
# ---------------------------------------------------------------------------

def _clean(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _entry_box(entry: dict[str, Any]) -> tuple[int, int, int, int] | None:
    if not isinstance(entry, dict):
        return None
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


def _entry_center(entry: dict[str, Any]) -> tuple[int, int] | None:
    if isinstance(entry, dict) and "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = _entry_box(entry)
    if box is None:
        return None
    x, y, w, h = box
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def _find_entry_center(
    entries: list[dict[str, Any]],
    keywords: tuple[str, ...],
    *,
    exact: bool = False,
    excluded_keywords: tuple[str, ...] = (),
) -> tuple[int, int] | None:
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text"))
        if not cleaned:
            continue
        if any(bad in cleaned for bad in excluded_keywords):
            continue
        matched = any(cleaned == kw for kw in keywords) if exact else any(kw in cleaned for kw in keywords)
        if matched:
            center = _entry_center(entry)
            if center is not None:
                return center
    return None


def _slice_720(image: Any, x1: int, y1: int, x2: int, y2: int) -> np.ndarray | None:
    """Slice a BGR numpy image using 1280x720 reference coordinates, scaled to image size."""
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None
    h, w = image.shape[:2]
    sx = w / 1280.0
    sy = h / 720.0
    ix1 = max(0, min(w - 1, int(round(x1 * sx))))
    ix2 = max(ix1 + 1, min(w, int(round(x2 * sx))))
    iy1 = max(0, min(h - 1, int(round(y1 * sy))))
    iy2 = max(iy1 + 1, min(h, int(round(y2 * sy))))
    return image[iy1:iy2, ix1:ix2]


# ---------------------------------------------------------------------------
# Pure OCR state & target parsers
# ---------------------------------------------------------------------------

def is_lobby_entries(
    bottom_right_entries: list[dict[str, Any]],
    right_mid_entries: list[dict[str, Any]] | None = None,
    *,
    min_landmarks: int = 1,
) -> bool:
    """One label is a hint. Navigation requires two independent controls."""
    bottom = landmarks(bottom_right_entries, LOBBY_BOTTOM_RIGHT_ROI, (
        ("整备列车",), ("客运管理",), ("STARTENGINE", "STARTENSINE", "启程"),
    ))
    mid = landmarks(right_mid_entries or (), LOBBY_RIGHT_MID_ROI, (
        ("作战终端", "C.R.B.S.E"), ("访问城市", "访问地区"),
    ))
    return len(bottom) + len(mid) >= min_landmarks


def is_drawer_entries(drawer_entries: list[dict[str, Any]]) -> bool:
    """Overlapping recognition regions can return the same tile twice."""
    ident = landmarks(drawer_entries, DRAWER_IDENT_ROI, (("查看更多信息",), ("列车长形象",)))
    grid = landmarks(drawer_entries, DRAWER_GRID_ROI, (
        ("委托",), ("营运总览", "运营总览"), ("导航手册",), ("环游手册",), ("商城",), ("活动",),
    ))
    return len(ident) + len(grid) >= 2 and bool(ident or grid.intersection({0, 1, 2, 3}))


def find_drawer_entry_point(
    drawer_entries: list[dict[str, Any]],
    targets: tuple[str, ...],
) -> tuple[int, int] | None:
    """Only one visible grid tile may own the target. Two OCR crops can overlap."""
    points = []
    x, y, w, h = DRAWER_GRID_ROI
    for entry in drawer_entries:
        if not isinstance(entry, dict) or _clean(entry.get("text")) not in targets:
            continue
        if not trusted_entry(entry, min_score=0.75):
            continue
        pt = _entry_center(entry)
        if pt and x <= pt[0] < x + w and y <= pt[1] < y + h:
            points.append(pt)
    if not points or any(abs(px - points[0][0]) > 12 or abs(py - points[0][1]) > 12 for px, py in points):
        return None
    return points[0]


def find_lobby_revenue_pill_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Detect the TODAY revenue pill on the lobby right side and return its click point."""
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text")).upper()
        if "TODAY" in cleaned:
            center = _entry_center(entry)
            if center is not None:
                return LOBBY_REVENUE_PILL_POINT
    return None


def has_reward_popup_entries(
    title_entries: list[dict[str, Any]],
    hint_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when the '获得物品' reward overlay is visible."""
    for group in (title_entries, hint_entries or []):
        for entry in group:
            if not isinstance(entry, dict):
                continue
            cleaned = _clean(entry.get("text"))
            if "获得物品" in cleaned or "触碰空白区域退出" in cleaned:
                return True
    return False


def reward_overlay_state(title: list[dict[str, Any]], hints: list[dict[str, Any]]) -> str | None:
    """Only a complete receipt proves a reward. A clipped overlay still needs dismissal."""
    labels = {_clean(e.get("text")) for e in title if trusted_entry(e)}
    if "获得物品" in labels:
        return "receipt"
    hint = "".join(_clean(e.get("text")) for e in hints if trusted_entry(e))
    if labels & {"获得物", "得物品"} or re.search(r"空白(?:区域|处|位置)?(?:退出|关闭)", hint):
        return "overlay"
    return None


def is_mail_screen_entries(bottom_entries: list[dict[str, Any]]) -> bool:
    """Return True when the Mail screen bottom bar ('一键领取' / '删除已读') is visible."""
    return any(
        isinstance(e, dict) and trusted_entry(e) and _clean(e.get("text")) in (*_MAIL_CLAIM_LABELS, "删除已读")
        for e in bottom_entries
    )


def find_mail_claim_all_point(bottom_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Only accept a recognized claim control inside the right-hand button."""
    x, y, w, h = MAIL_CLAIM_ALL_ROI
    for entry in bottom_entries:
        if not isinstance(entry, dict) or not trusted_entry(entry) or _clean(entry.get("text")) not in _MAIL_CLAIM_LABELS:
            continue
        center = _entry_center(entry)
        if center and x <= center[0] < x + w and y <= center[1] < y + h:
            return center
    return None


def drawer_mail_badge(image: Any) -> bool | None:
    """A blank or shifted drawer must never count as an envelope without a dot."""
    patch = _slice_720(image, 4, 477, 79, 546)
    if patch is None or patch.ndim != 3 or patch.shape[2] < 3:
        return None
    b, g, r = patch[:, :, :3].astype(np.float32).transpose(2, 0, 1)
    if np.mean((r > 160) & (r - g > 60) & (r - b > 60)) >= 0.003:
        return True
    blue = np.mean((b > 160) & (b - r > 55))
    white = np.mean((r > 205) & (g > 205) & (b > 205))
    return False if blue >= 0.35 and white >= 0.05 else None


def mail_attachment_state(entries: list[dict[str, Any]]) -> str:
    """Classify the four visible attachment slots, without inferring missing rows."""
    claimed = set()
    for entry in entries:
        if not isinstance(entry, dict) or not trusted_entry(entry):
            continue
        text = _clean(entry.get("text"))
        if text in ("未领取", "待领取", "可领取", "领取"):
            return "pending"
        center = _entry_center(entry)
        if text == "已领取" and center and 1060 <= center[0] <= 1200:
            for y in (140, 280, 420, 560):
                if abs(center[1] - y) <= 40:
                    claimed.add(y)
    return "claimed" if len(claimed) == 4 else "unknown"


def is_dispatch_screen_entries(header_entries: list[dict[str, Any]]) -> bool:
    """Return True when the Dispatch (派遣委托) header is visible."""
    texts = [_clean(e.get("text")) for e in header_entries if trusted_entry(e)]
    return (any("派遣委托" in t or "当前委托队伍" in t for t in texts)
            and len(_dispatch_team_counts(header_entries)) <= 1)


def _dispatch_team_counts(header_entries: list[dict[str, Any]]) -> set[tuple[int, int]]:
    """The active count can exceed today's limit after a temporary third slot expires."""
    counts = set()
    for e in header_entries:
        if not trusted_entry(e):
            continue
        match = re.fullmatch(r"(?:当前委托队伍[:：]?)?([0-3])/([1-3])", normalize_ratio(e.get("text")))
        if match:
            counts.add((int(match[1]), int(match[2])))
    return counts


def dispatch_team_count(header_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    counts = _dispatch_team_counts(header_entries)
    return counts.pop() if len(counts) == 1 else None


def dispatch_reassignment_state(
    header: list[dict[str, Any]], buttons: list[dict[str, Any]], cards: list[dict[str, Any]], *, expected: int,
) -> str:
    """Evaluate one post-report list. Returning to the list alone is not evidence of departure."""
    counts = _dispatch_team_counts(header)
    # A timer can substitute for a missing counter, never for conflicting counts.
    if len(counts) > 1:
        return "unknown"
    count = next(iter(counts), None)
    labels = {_clean(e.get("text")) for e in buttons if trusted_entry(e)}
    if count and count[0] == 0:
        return "idle"
    if count and count[0] < expected:
        return "partial"
    if "领取奖励" in labels or any(trusted_entry(e) and "已完成" in _clean(e.get("text")) for e in cards):
        return "unclaimed"
    timers = set()
    for e in cards:
        if not trusted_entry(e):
            continue
        time = _clean(e.get("text")).replace("：", ":")
        if re.fullmatch(r"(?:剩余)?(?:\d{1,2}:)?[0-5]\d:[0-5]\d", time) and re.search("[1-9]", time):
            center = _entry_center(e)
            if center and all(abs(x - center[0]) > 60 for x in timers):
                timers.add(center[0])
    if "派遣" in labels:
        return "unknown" if timers or "召回" in labels else "idle"
    if len(timers) >= expected or (count and "召回" in labels):
        return "active"
    return "unknown"


def is_dispatch_report_entries(report_entries: list[dict[str, Any]]) -> bool:
    """Return True when the Dispatch Settlement Report (委托报告) modal is open."""
    texts = [_clean(e.get("text")).upper() for e in report_entries if isinstance(e, dict)]
    return any("委托报告" in t or "SETTLEMENT" in t for t in texts)


def find_dispatch_claim_button_point(bottom_right_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find ONLY the green '领取奖励' button on Dispatch; never match '立即完成' or '召回'."""
    return _find_entry_center(
        bottom_right_entries,
        ("领取奖励",),
        excluded_keywords=("立即完成", "召回", "加速"),
    )


def find_completed_dispatch_card_point(card_strip_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find a completed dispatch card ('已完成') in the top card strip."""
    return _find_entry_center(card_strip_entries, ("已完成",))


def find_dispatch_report_action_point(
    button_entries: list[dict[str, Any]],
    *,
    reassign: bool,
) -> tuple[int, int] | None:
    """Find '再次委托' (reassign=True) or '关闭' (reassign=False) on the Dispatch report modal."""
    if reassign:
        return _find_entry_center(button_entries, ("再次委托",), excluded_keywords=("关闭",))
    return _find_entry_center(button_entries, ("关闭",), excluded_keywords=("再次",))


def is_revenue_report_entries(
    title_entries: list[dict[str, Any]],
    bottom_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when on the Revenue Report page (not the Leaderboard sub-page)."""
    title_texts = [_clean(e.get("text")) for e in title_entries if isinstance(e, dict)]
    if any("排行榜" in t for t in title_texts):
        return False
    if any("近期营收统计" in t for t in title_texts):
        return True
    if bottom_entries:
        bottom_texts = [_clean(e.get("text")) for e in bottom_entries if isinstance(e, dict)]
        if any("全部玩家" in t or "好友" in t for t in bottom_texts):
            return False
        if any("营收统计" in t or "营收占比" in t for t in bottom_texts):
            return True
    return False


def is_tiger_wealth_ranking_entries(title_entries: list[dict[str, Any]]) -> bool:
    """Return True when on the '虎闰千富榜' sub-leaderboard rather than '营收总和排行榜'."""
    title_texts = [_clean(e.get("text")) for e in title_entries if isinstance(e, dict)]
    return any(
        kw in t
        for t in title_texts
        for kw in ("虎闰", "虎润", "虎闹", "千富")
    )


def is_revenue_ranking_entries(
    title_entries: list[dict[str, Any]],
    bottom_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when on the Revenue Leaderboard (营收总和排行榜) screen, rejecting 虎闰千富榜."""
    if is_tiger_wealth_ranking_entries(title_entries):
        return False
    title_texts = [_clean(e.get("text")) for e in title_entries if isinstance(e, dict)]
    if any("排行榜" in t for t in title_texts):
        return True
    if bottom_entries:
        bottom_texts = [_clean(e.get("text")) for e in bottom_entries if isinstance(e, dict)]
        if any("全部玩家" in t or "好友" in t for t in bottom_texts):
            return True
    return False


def find_revenue_ranking_stamp_point(stamp_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the top-right '排行榜' (or OCR '排行磅') stamp and shift up-right clear of '虎闰千富'."""
    for entry in stamp_entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text"))
        if re.search(r"排行[榜磅]", cleaned) or "排行" in cleaned:
            center = _entry_center(entry)
            if center is not None:
                cx, cy = center
                tx = min(1255, max(1220, cx + 18))
                ty = max(52, min(74, cy - 28))
                return tx, ty
    return None


def parse_like_progress(badge_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Read the whole leaderboard badge, allowing the adjacent help icon."""
    rows = []
    for entry in badge_entries:
        if not isinstance(entry, dict):
            continue
        raw = normalize_ratio(entry.get("text")).translate(_DIGIT_CONFUSIONS)
        rows.append(dict(entry, text=re.sub(r"[?？]$", "", raw)))
    pair = read_fraction(rows, max_digits=1, allow_split=True, min_score=.7, require_score=False).value
    # Three was the original limit. Four was observed on the January MuMu run.
    return pair if pair and pair[1] in (3, 4) and pair[0] <= pair[1] else None


def has_like_limit_toast(toast_entries: list[dict[str, Any]]) -> bool:
    """Return True when '点赞数量已达上限' banner is visible."""
    texts = [_clean(e.get("text")) for e in toast_entries if trusted_entry(e)]
    return any(re.search(r"点赞(?:数量|次数)?已?达到?上限", t) for t in texts)


def like_counter_ready(
    previous: tuple[int, int] | None, current: tuple[int, int], *, pending: bool, limit_seen: bool,
) -> bool:
    """Never click through a stale counter, changed limit or conflicting toast."""
    if limit_seen and current[0] != current[1]:
        return False
    if previous is None:
        return True
    if current[1] != previous[1]:
        return False
    # A single pending tap can account for exactly one additional like.
    return current[0] == previous[0] + 1 if pending else current[0] >= previous[0]


def find_all_players_tab_point(bottom_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the '全部玩家' bottom tab on the Revenue Leaderboard."""
    return _find_entry_center(bottom_entries, ("全部玩家",))


def is_daily_activity_panel_entries(tab_entries: list[dict[str, Any]]) -> bool:
    """Return True when any of the 4 Navigation Manual top tabs is visible."""
    texts = [_clean(e.get("text")) for e in tab_entries if isinstance(e, dict)]
    return any(
        kw in t
        for t in texts
        for kw in ("每日活跃", "导航手册", "行动汇总", "拼单单")
    )


def is_daily_activity_tab_active(
    milestone_entries: list[dict[str, Any]],
    card_bottom_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when currently viewing the 每日活跃 tab contents."""
    milestone_texts = {_clean(e.get("text")).translate(_DIGIT_CONFUSIONS) for e in milestone_entries if isinstance(e, dict)}
    expected_milestones = {"100", "200", "300", "400", "500", "600"}
    if len(milestone_texts & expected_milestones) >= 2:
        return True
    if card_bottom_entries:
        bottom_texts = [_clean(e.get("text")) for e in card_bottom_entries if isinstance(e, dict)]
        if any(kw in t for t in bottom_texts for kw in ("可领取", "未完成", "前往")):
            return True
    return False


def find_daily_activity_tab_point(tab_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the '每日活跃' top tab point."""
    return _find_entry_center(tab_entries, ("每日活跃",))


def find_daily_activity_claim_point(card_bottom_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find a yellow '可领取' card button; never matches '已领取', '前往', or '未完成'."""
    return _find_entry_center(
        card_bottom_entries,
        ("可领取",),
        excluded_keywords=("已领取", "前往", "未完成"),
    )


def parse_daily_activity_score(score_entries: list[dict[str, Any]]) -> int | None:
    """Parse current activity score (e.g. '650') from the top-left score badge."""
    for entry in score_entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text")).translate(_DIGIT_CONFUSIONS)
        match = re.fullmatch(r"\d{1,4}", cleaned)
        if match:
            return int(cleaned)
    return None


def is_battle_pass_screen_entries(
    header_entries: list[dict[str, Any]],
    bottom_tab_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when inside any Battle Pass (环游手册 / 开拓手册) page."""
    header_texts = [_clean(e.get("text")) for e in header_entries if isinstance(e, dict)]
    if any("环游手册等级" in t or "手册等级" in t for t in header_texts):
        return True
    if bottom_tab_entries:
        tab_texts = [_clean(e.get("text")) for e in bottom_tab_entries if isinstance(e, dict)]
        has_tasks = any("任务列表" in t for t in tab_texts)
        has_pass = any("手册" in t for t in tab_texts)
        if has_tasks and has_pass:
            return True
    return False


def parse_battle_pass_title(title_entries: list[dict[str, Any]]) -> str:
    """Leave an uncertain title blank so the caller can read the same page again."""
    ignored = ("环游手册", "进阶无垠手册", "剩余时间")
    parts: list[str] = []
    for entry in title_entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text"))
        if not cleaned or any(kw in cleaned for kw in ignored):
            continue
        # During entry animation the OCR fallback can return the entire crop
        # as its box and confidently read only the visible suffix (尽童话).
        # Wait for localized text before using the name to identify a page.
        if _entry_box(entry) == PASS_TITLE_ROI:
            return ""
        # A single weak fragment can change the page identity. Do not keep a
        # partial name or compare it with the names of previously visited pages.
        if "score" in entry:
            try:
                if not 0.90 <= float(entry["score"]) <= 1.0:
                    return ""
            except (TypeError, ValueError):
                return ""
        parts.append(cleaned)
    return "".join(parts)


def _strip_pass_label(text: Any) -> str:
    return re.sub(r"[·!！|.,:\-_：\s]+", "", str(text or "")).strip()


def is_battle_pass_title_visited(label: str, visited_titles: set[str]) -> bool:
    """Return True if a Battle Pass title or sidebar card label matches any already-visited pass."""
    cleaned = _strip_pass_label(label)
    if not cleaned:
        return False
    cleaned_chars = set(cleaned)
    for raw_seen in visited_titles:
        seen = _strip_pass_label(raw_seen)
        if not seen:
            continue
        if cleaned == seen:
            return True
        if len(cleaned) >= 2 and len(seen) >= 2:
            if cleaned in seen or seen in cleaned:
                return True
            seen_chars = set(seen)
            common = sum(1 for ch in cleaned_chars if ch in seen_chars)
            denom = min(len(cleaned_chars), len(seen_chars))
            if common >= 2 and denom > 0 and (common / denom) >= 0.65:
                return True
    return False


def find_battle_pass_sidebar_cards(sidebar_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse left-sidebar Battle Pass cards (e.g. 自箱庭来, 解惑之旅) from PASS_SIDEBAR_ROI."""
    ignored = ("环游手册", "进阶", "剩余时间", "标准手册", "开拓手册", "任务列表", "购买等级", "返回", "主页")
    candidates: list[dict[str, Any]] = []
    for entry in sidebar_entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _strip_pass_label(entry.get("text"))
        if len(cleaned) < 2 or re.fullmatch(r"[0-9A-Za-z]+", cleaned):
            continue
        if any(kw in cleaned for kw in ignored):
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        cx, cy = center
        if not (110 <= cy <= 455):
            continue
        card_y = max(125, min(425, cy - 18))
        candidates.append(
            {
                "label": cleaned,
                "text_point": (cx, cy),
                "card_point": (110, card_y),
            }
        )

    candidates.sort(key=lambda item: item["text_point"][1])
    deduped: list[dict[str, Any]] = []
    for item in candidates:
        if deduped and abs(item["text_point"][1] - deduped[-1]["text_point"][1]) < 40:
            if len(item["label"]) > len(deduped[-1]["label"]):
                deduped[-1] = item
            continue
        deduped.append(item)
    return deduped


def find_battle_pass_rewards_tab_point(bottom_tab_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the bottom-left '环游手册' / '开拓手册' rewards tab point."""
    return _find_entry_center(
        bottom_tab_entries,
        ("环游手册", "开拓手册", "手册"),
        excluded_keywords=("等级", "进阶", "任务"),
    )


def find_battle_pass_tasks_tab_point(bottom_tab_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the bottom '任务列表' tab point."""
    return _find_entry_center(bottom_tab_entries, ("任务列表",))


def find_battle_pass_daily_tab_point(subtab_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the '每日任务' sub-tab point inside 任务列表."""
    return _find_entry_center(subtab_entries, ("每日任务",))


def find_battle_pass_weekly_tab_point(subtab_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find the '每周任务' sub-tab point inside 任务列表."""
    return _find_entry_center(subtab_entries, ("每周任务",))


@dataclass(frozen=True)
class PassClaim:
    """A readable tab's claim control. A missing point means no active claim."""
    point: tuple[int, int] | None


def battle_pass_claim_state(entries: list[dict[str, Any]]) -> PassClaim | None:
    """An illegible or contradictory claim control cannot prove an empty tab."""
    x, y, w, h = PASS_CLAIM_ALL_ROI
    point = None
    for entry in entries:
        if _clean(entry.get("text")) not in ("一键领取", "键领取", "全部领取", "部领取", "一键领", "键领", "领取"):
            continue
        center = _entry_center(entry)
        if not trusted_entry(entry) or not center or not (x <= center[0] < x + w and y <= center[1] < y + h):
            return None
        if point and (abs(center[0] - point[0]) > 12 or abs(center[1] - point[1]) > 12):
            return None
        point = center
    return PassClaim(point)


def find_battle_pass_claim_all_point(claim_all_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    state = battle_pass_claim_state(claim_all_entries)
    return state.point if state else None


def find_battle_pass_single_claim_point(card_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Find an individual task card's yellow '领取' button as a fallback."""
    return _find_entry_center(
        card_entries,
        ("领取",),
        exact=True,
        excluded_keywords=("已领取", "一键领取", "前往", "购买", "进阶"),
    )


# ---------------------------------------------------------------------------
# Pure numpy/pixel classifiers (BGR image input)
# ---------------------------------------------------------------------------

def is_dimmed_lobby(image: Any) -> bool:
    """Check for a transition mask only after recognizing the lobby landmarks."""
    # The background changes by city and time of day. A mask dims both the
    # white top icons and the train controls while their text stays readable.
    for bounds in ((775, 15, 1265, 80), (918, 638, 1113, 712)):
        patch = _slice_720(image, *bounds)
        if patch is None or patch.ndim != 3 or patch.shape[2] < 3:
            return False
        white = patch[:, :, :3].min(axis=2)
        if np.mean(white >= 210) >= 0.005 or np.mean(white >= 110) < 0.015:
            return False
    return True


def is_top_home_button_visible(image: Any) -> bool:
    """Return True when the white/light-gray top-left train Home button at (198, 36) is visible."""
    patch = _slice_720(image, 175, 22, 220, 50)
    if patch is None:
        return False
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    pill_ratio = float(np.mean((r > 130) & (g > 130) & (b > 130) & (chroma < 30)))
    return pill_ratio >= 0.45


def is_top_back_button_visible(image: Any) -> bool:
    """Return True when the white top-left back pill ('↩' at (83, 36)) is visible."""
    left_flank = _slice_720(image, 26, 22, 56, 50)
    arrow_center = _slice_720(image, 62, 22, 104, 50)
    right_flank = _slice_720(image, 110, 22, 140, 50)
    if left_flank is None or arrow_center is None or right_flank is None:
        return False

    def _pill_ratios(patch: np.ndarray) -> tuple[float, float]:
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        white_ratio = float(np.mean((r > 160) & (g > 160) & (b > 160) & (chroma < 30)))
        dark_ratio = float(np.mean((r < 95) & (g < 95) & (b < 95) & (chroma < 40)))
        return white_ratio, dark_ratio

    left_white, left_dark = _pill_ratios(left_flank)
    center_white, center_dark = _pill_ratios(arrow_center)
    right_white, right_dark = _pill_ratios(right_flank)
    return (
        left_white >= 0.70
        and left_dark <= 0.10
        and right_white >= 0.70
        and right_dark <= 0.10
        and center_white >= 0.45
        and 0.06 <= center_dark <= 0.42
    )


def is_all_players_tab_selected(image: Any) -> bool:
    """Return True when the '全部玩家' leaderboard tab is highlighted in active blue."""
    patch = _slice_720(image, 760, 610, 830, 645)
    if patch is None:
        return False
    b = patch[:, :, 0].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    blue_ratio = float(np.mean((b > 180) & (b - r > 90)))
    return blue_ratio >= 0.45


def classify_leaderboard_like_slot(image: Any, cy: int) -> str:
    """Classify a leaderboard row's like button at y=cy as 'liked', 'unliked', or 'none'."""
    patch = _slice_720(image, 770, cy - 18, 812, cy + 18)
    if patch is None:
        return "none"
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    pink = float(np.mean((r > 195) & (g < 170) & (b > 130) & (r - g > 45)))
    if pink >= 0.30:
        return "liked"
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    gray_thumb = float(np.mean((r > 70) & (r < 165) & (chroma < 25)))
    white_bg = float(np.mean((r > 230) & (g > 230) & (b > 230)))
    if pink < 0.10 and gray_thumb >= 0.08 and white_bg >= 0.35:
        return "unliked"
    return "none"


def find_unliked_leaderboard_points(image: Any) -> list[tuple[int, int]]:
    """Return clickable (x, y) coordinates for all visible unliked leaderboard rows."""
    return [
        (REVENUE_LIKE_BTN_X, cy)
        for cy in REVENUE_LIKE_ROW_YS
        if classify_leaderboard_like_slot(image, cy) == "unliked"
    ]


def classify_activity_chest(image: Any, cx: int) -> str:
    """Classify a milestone chest circle at x=cx as 'claimable', 'locked', 'claimed', or 'unknown'."""
    patch = _slice_720(image, cx - 16, 160, cx + 16, 196)
    if patch is None:
        return "unknown"
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    yellow = float(np.mean((r > 200) & (g > 150) & (b < 80)))
    if yellow >= 0.18:
        return "claimable"
    blue = float(np.mean((b > 200) & (g > 100) & (r < 110)))
    if blue >= 0.25:
        return "locked"
    slate = float(np.mean((r > 50) & (r < 140) & (b > r + 15) & (b < 185)))
    if slate >= 0.45:
        return "claimed"
    return "unknown"


def find_claimable_activity_chests(image: Any) -> list[dict[str, Any]]:
    """Return claimable milestone chests in ascending milestone order."""
    claimable: list[dict[str, Any]] = []
    for milestone, cx in zip(ACTIVITY_CHEST_MILESTONES, ACTIVITY_CHEST_XS):
        if classify_activity_chest(image, cx) == "claimable":
            claimable.append({"milestone": milestone, "x": cx, "y": ACTIVITY_CHEST_Y})
    return claimable


def _white_ratio_in_720(image: Any, x1: int, y1: int, x2: int, y2: int) -> float:
    patch = _slice_720(image, x1, y1, x2, y2)
    if patch is None:
        return 0.0
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    return float(np.mean((r > 200) & (g > 200) & (b > 200)))


def _cream_ratio_in_720(image: Any, x1: int, y1: int, x2: int, y2: int) -> float:
    patch = _slice_720(image, x1, y1, x2, y2)
    if patch is None:
        return 0.0
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    return float(np.mean((r > 200) & (g > 190) & (b > 170)))


def is_battle_pass_rewards_tab_selected(image: Any) -> bool:
    """Return True when the bottom '环游手册' rewards tab is white-highlighted."""
    return _white_ratio_in_720(image, 365, 655, 405, 695) >= 0.60


def is_battle_pass_tasks_tab_selected(image: Any) -> bool:
    """Return True when the bottom '任务列表' tab is white-highlighted."""
    return _white_ratio_in_720(image, 760, 655, 810, 695) >= 0.60


def is_battle_pass_daily_tab_selected(image: Any) -> bool:
    """Return True when the '每日任务' sub-tab is highlighted in light cream."""
    return _cream_ratio_in_720(image, 380, 135, 460, 175) >= 0.50


def is_battle_pass_weekly_tab_selected(image: Any) -> bool:
    """Return True when the '每周任务' sub-tab is highlighted in light cream."""
    return _cream_ratio_in_720(image, 820, 135, 880, 175) >= 0.50


def selected_battle_pass_tab(image: Any) -> str | None:
    """Read both levels of the tab bar. A transition can highlight both or neither."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return None
    tasks = is_battle_pass_tasks_tab_selected(image)
    rewards = is_battle_pass_rewards_tab_selected(image)
    if tasks == rewards:
        return None
    if rewards:
        return "rewards"
    daily = is_battle_pass_daily_tab_selected(image)
    weekly = is_battle_pass_weekly_tab_selected(image)
    if daily == weekly:
        return None
    return "daily" if daily else "weekly"


@dataclass(frozen=True)
class PassTab:
    name: str
    bottom: list[dict[str, Any]]
    content: list[dict[str, Any]]

    def matches(self, target: str) -> bool:
        return self.name in ("daily", "weekly") if target == "tasks" else self.name == target

    def locate(self, target: str) -> tuple[int, int] | None:
        """Use the very same OCR boxes that identified this panel."""
        if target in ("daily", "weekly") and self.name == "rewards":
            return None
        roi, rows, find = {
            "daily": (PASS_TASK_SUBTABS_ROI, self.content, find_battle_pass_daily_tab_point),
            "weekly": (PASS_TASK_SUBTABS_ROI, self.content, find_battle_pass_weekly_tab_point),
            "tasks": (PASS_BOTTOM_TABS_ROI, self.bottom, find_battle_pass_tasks_tab_point),
            "rewards": (PASS_BOTTOM_TABS_ROI, self.bottom, find_battle_pass_rewards_tab_point),
        }[target]
        pos = find([e for e in rows if trusted_entry(e, min_score=.65)])
        x, y, w, h = roi
        return pos if pos and x <= pos[0] < x + w and y <= pos[1] < y + h else None


def read_battle_pass_tab(tab: str, bottom: list[dict[str, Any]], content: list[dict[str, Any]]) -> PassTab | None:
    """The selected highlight alone can appear before the corresponding panel."""
    if len(landmarks(bottom, PASS_BOTTOM_TABS_ROI, (("手册",), ("任务列表",)))) != 2:
        return None
    if tab == "rewards":
        if not landmarks(content, PASS_HEADER_ROI, (("手册等级",),)):
            return None
    elif len(landmarks(content, PASS_TASK_SUBTABS_ROI, (("每日任务",), ("每周任务",)))) != 2:
        return None
    return PassTab(tab, bottom, content)


def images_differ_in_roi(
    img_a: Any,
    img_b: Any,
    roi: tuple[int, int, int, int],
    threshold: float = 15.0,
) -> bool:
    """Return True when mean absolute pixel difference inside a 1280x720 ROI exceeds threshold."""
    x, y, w, h = roi
    patch_a = _slice_720(img_a, x, y, x + w, y + h)
    patch_b = _slice_720(img_b, x, y, x + w, y + h)
    if patch_a is None or patch_b is None or patch_a.shape != patch_b.shape:
        return False
    diff = float(np.mean(np.abs(patch_a.astype(np.float32) - patch_b.astype(np.float32))))
    return diff >= float(threshold)


def is_friend_card_screen_entries(nav_entries: list[dict[str, Any]]) -> bool:
    """Return True when the Friend / Business Card right-hand menu is visible."""
    texts = [_clean(e.get("text")) for e in nav_entries if isinstance(e, dict)]
    hits = sum(1 for kw in ("我的名片", "好友列表", "添加好友", "好友申请") if any(kw in t for t in texts))
    return hits >= 2


def _is_friend_support_coin_entry(entry: dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False
    cleaned = _clean(entry.get("text")).translate(_DIGIT_CONFUSIONS).upper()
    if not cleaned:
        return False
    if any(bad in cleaned for bad in ("LV", "声望", "虚演", "进程", ":", "：", "/")):
        return False
    if not re.fullmatch(r"\+?(?:\d+(?:\.\d+)?[KM]|\d{3,6})", cleaned):
        return False
    center = _entry_center(entry)
    if center is not None:
        cx, cy = center
        if not (440 <= cx <= 580 and 195 <= cy <= 355):
            return False
    return True


def has_friend_support_coin_bubble(
    image: Any,
    coin_entries: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when the white support-reward coin bubble is visible on the Friend Card screen."""
    patch = _slice_720(image, 455, 205, 550, 325)
    if patch is not None and patch.size > 0:
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)
        white_ratio = float(np.mean((r > 220) & (g > 220) & (b > 220)))
        if white_ratio >= 0.16:
            return True
    if coin_entries:
        return any(_is_friend_support_coin_entry(entry) for entry in coin_entries)
    return False


def find_friend_support_coin_point(coin_entries: list[dict[str, Any]]) -> tuple[int, int]:
    """Locate the support-reward coin bubble tap point."""
    for entry in coin_entries:
        if not _is_friend_support_coin_entry(entry):
            continue
        center = _entry_center(entry)
        if center is not None:
            return center[0], max(225, center[1] - 18)
    return FRIEND_SUPPORT_COIN_FALLBACK


def is_event_checkin_screen_entries(
    header_entries: list[dict[str, Any]],
    card_entries: list[dict[str, Any]],
) -> bool:
    """Return True when the horizontal DAY-card check-in panel (e.g. '启程签到') is visible."""
    header_texts = [_clean(e.get("text")) for e in header_entries if isinstance(e, dict)]
    if any("启程签到" in t for t in header_texts):
        return True
    card_texts = [_clean(e.get("text")).upper() for e in card_entries if isinstance(e, dict)]
    day_hits = sum(1 for t in card_texts if re.search(r"\d+\s*DAY", t))
    return day_hits >= 2


def first_checkin_day(card_entries: list[dict[str, Any]]) -> tuple[str, tuple[int, int]] | None:
    """Return a visible day and its target together, so OCR jitter cannot create a new day."""
    candidates = []
    labels = [(_clean(e.get("text")).upper(), _entry_center(e)) for e in card_entries if trusted_entry(e)]
    for text, center in labels:
        if not center:
            continue
        day = re.fullmatch(r"D?(\d{1,2})\.?DAY", text)
        if day:
            candidates.append((center[0], center[1], day[1]))
        elif text == "DAY":
            # PC can split "32." and "DAY" into overlapping, offset boxes.
            for number, point in labels:
                part = re.fullmatch(r"D?(\d{1,2})\.?", number)
                if part and point and 0 < center[0] - point[0] <= 85 and abs(center[1] - point[1]) <= 35:
                    candidates.append((center[0], point[1], part[1]))
    if not candidates:
        return None
    cx, cy, label = min(candidates)
    return label.lstrip("0") or "0", (cx, min(500, cy + 120))


def find_event_checkin_first_card_point(card_entries: list[dict[str, Any]]) -> tuple[int, int]:
    day = first_checkin_day(card_entries)
    return day[1] if day else CHECKIN_FIRST_CARD_FALLBACK


def checkin_claimed_at(entries: list[dict[str, Any]], point: tuple[int, int]) -> bool:
    for row in entries:
        if not trusted_entry(row) or _clean(row.get("text")) not in _RIBBON_CLAIMED_KEYWORDS:
            continue
        center = _entry_center(row)
        if center and abs(center[0] - point[0]) <= 65 and abs(center[1] - point[1]) <= 45:
            return True
    return False


def is_event_checkin_first_card_highlighted(image: Any) -> bool:
    """Return True when the leftmost DAY card top bar shows the bright cyan claimable highlight."""
    patch = _slice_720(image, 580, 178, 820, 200)
    if patch is None or patch.size == 0:
        return False
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    cyan_ratio = float(np.mean((b > 180) & (g > 150) & (b - r > 70)))
    return cyan_ratio >= 0.20


_RIBBON_CLAIMED_KEYWORDS: tuple[str, ...] = ("已签到", "已补签", "已领取", "已完成", "已签", "已领")
_RIBBON_LOCKED_KEYWORDS: tuple[str, ...] = ("未到时间", "未解锁", "未开启", "明日", "敬请期待", "不可", "不能", "无法")
_GENERIC_CHECKIN_BUTTON_EXACT: frozenset[str] = frozenset(
    {
        "签到",
        "可签到",
        "点击签到",
        "立即签到",
        "一键签到",
        "领取",
        "可领取",
        "点击领取",
        "一键领取",
        "每日签到",
    }
)
_RIBBON_CLAIMABLE_EXACT = _GENERIC_CHECKIN_BUTTON_EXACT | {"立即领取", "补签"}


def _classify_ribbon_status_text(raw_text: Any) -> str | None:
    cleaned = _clean(raw_text)
    if not cleaned:
        return None
    if any(kw in cleaned for kw in ("前往", "招募")):
        return None
    if any(kw in cleaned for kw in _RIBBON_CLAIMED_KEYWORDS):
        return "claimed"
    if any(kw in cleaned for kw in _RIBBON_LOCKED_KEYWORDS):
        return "locked"
    if cleaned in _RIBBON_CLAIMABLE_EXACT:
        return "claimable"
    if any(kw in cleaned for kw in ("领取", "签到", "补签")):
        return "locked"
    return None


def is_ribbon_checkin_screen_entries(
    day_entries: list[dict[str, Any]],
    status_entries: list[dict[str, Any]],
) -> bool:
    """Return True when a vertical ribbon check-in page (e.g. '开启箱庭签到') is visible."""
    day_texts = [_clean(e.get("text")).upper() for e in day_entries if isinstance(e, dict)]
    day_hits = sum(1 for t in day_texts if "DAY" in t or "REWARD" in t)
    if day_hits >= 2:
        return True
    status_texts = [_clean(e.get("text")) for e in status_entries if isinstance(e, dict)]
    status_hits = sum(
        1
        for t in status_texts
        if any(kw in t for kw in ("已签到", "未到时间", "可签到", "点击签到", "已领取", "未解锁"))
    )
    return status_hits >= 2


def parse_ribbon_checkin_columns(
    day_entries: list[dict[str, Any]],
    status_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Cluster vertical ribbon check-in columns and bind bottom status badges."""
    day_xs: list[int] = []
    for entry in day_entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text")).upper()
        if "DAY" not in cleaned and "REWARD" not in cleaned:
            continue
        center = _entry_center(entry)
        if center is not None and center[0] >= 250:
            day_xs.append(center[0])
    day_xs.sort()

    clusters: list[list[int]] = []
    for cx in day_xs:
        if clusters and abs(cx - (sum(clusters[-1]) / len(clusters[-1]))) <= 45:
            clusters[-1].append(cx)
        else:
            clusters.append([cx])

    columns: list[dict[str, Any]] = [
        {
            "x": int(round(sum(group) / len(group))),
            "status": "unknown",
            "tap_point": (int(round(sum(group) / len(group))), 540),
        }
        for group in clusters
    ]

    for entry in status_entries:
        if not isinstance(entry, dict):
            continue
        status = _classify_ribbon_status_text(entry.get("text"))
        if status is None:
            continue
        center = _entry_center(entry)
        if center is None or center[0] < 250:
            continue
        sx, sy = center
        tap_pt = (sx, min(645, max(540, sy)))
        matched_col: dict[str, Any] | None = None
        best_dist = 56
        for col in columns:
            dist = abs(sx - int(col["x"]))
            if dist < best_dist:
                best_dist = dist
                matched_col = col
        if matched_col is not None:
            if matched_col["status"] in ("claimed", "locked"):
                continue
            matched_col["status"] = status
            if status == "claimable":
                matched_col["tap_point"] = tap_pt
        else:
            columns.append(
                {
                    "x": sx,
                    "status": status,
                    "tap_point": tap_pt,
                }
            )

    columns.sort(key=lambda col: int(col["x"]))
    return columns


def find_ribbon_checkin_claim_point(
    day_entries: list[dict[str, Any]],
    status_entries: list[dict[str, Any]],
    *,
    allow_unlabeled_fallback: bool = False,
) -> tuple[int, int] | None:
    """Return tap point for the leftmost claimable ribbon column (or leftmost unlabeled if red-dotted)."""
    columns = parse_ribbon_checkin_columns(day_entries, status_entries)
    for col in columns:
        if col["status"] == "claimable":
            pt = col["tap_point"]
            return (int(pt[0]), int(pt[1]))
    if allow_unlabeled_fallback:
        for col in columns:
            if col["status"] == "unknown" and int(col["x"]) <= 1225:
                pt = col["tap_point"]
                return (int(pt[0]), int(pt[1]))
    return None


def should_scroll_ribbon_checkin_right(
    day_entries: list[dict[str, Any]],
    status_entries: list[dict[str, Any]],
) -> bool:
    """Return True when all visible ribbon columns appear claimed and day 8+ may lie off-screen right."""
    columns = parse_ribbon_checkin_columns(day_entries, status_entries)
    claimed_count = sum(1 for col in columns if col["status"] == "claimed")
    claimable_count = sum(1 for col in columns if col["status"] == "claimable")
    locked_count = sum(1 for col in columns if col["status"] == "locked")
    return claimed_count >= 4 and claimable_count == 0 and locked_count == 0


def find_generic_checkin_claim_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Locate a standalone action button ('签到'/'领取') inside the activity content area."""
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cleaned = _clean(entry.get("text"))
        if cleaned not in _GENERIC_CHECKIN_BUTTON_EXACT:
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        cx, cy = center
        if cx < 260 or cy < 240:
            continue
        return (cx, cy)
    return None


def _drawer_boxes_touch(left, right) -> bool:
    if left is None or right is None:
        return False
    x, y, w, h = left
    rx, ry, rw, rh = right
    overlap = min(y + h, ry + rh) - max(y, ry)
    return (rx > x and -min(w, h) < rx - (x + w) <= h
            and overlap > 0 and 2 * overlap >= min(h, rh))


def _drawer_label_prefix_present(tokens, box, suffix: str) -> bool:
    # If the suffix already includes the I, only a U is missing. For D:
    # accept a whole UI prefix or separate U and I boxes on the same line.
    direct = {"U"} if len(suffix) == 2 else {"U", "UI", "U1", "UL", "U|"}
    for word, left in tokens:
        if not _drawer_boxes_touch(left, box):
            continue
        if word.upper() in direct:
            return True
        if len(suffix) == 1 and word.upper() in {"I", "1", "L", "|"}:
            if any(p.upper() == "U" and _drawer_boxes_touch(b, left) for p, b in tokens):
                return True
    return False


def parse_drawer_uid(entries: list[dict[str, Any]]) -> str:
    """Prefer one explicitly labeled UID, or a single unambiguous numeric box."""
    labeled = set()
    label_boxes = []
    colon_values = []
    numbers = []
    tokens = {(str(entry.get("text") or "").strip(), _entry_box(entry))
              for entry in entries if isinstance(entry, dict)}
    for text, box in tokens:
        if re.match(r"^[0０O]\s*[:：]", text, re.I):
            return ""
        # Normalize OCR digit confusions only after separating the label.
        label = re.search(r"(?<![A-Z0-9])U[I1l|]?D\s*[:：]?\s*", text, re.I)
        if not label:
            # The label can itself span several OCR boxes (UI + D: or U + ID:).
            suffix = re.match(r"([I1l|]?D)\s*[:：]?\s*(?=[0-9OIl|]|$)", text, re.I)
            if suffix:
                if not _drawer_label_prefix_present(tokens, box, suffix.group(1)):
                    return ""
                label = suffix
        value = text[label.end():] if label else text
        colon_prefix = not label and text.startswith((":", "：")) and len(text) > 1
        if colon_prefix:
            value = text[1:].strip()
        if label and not value:
            label_boxes.append(box)
            continue
        digits = value.translate(_DIGIT_CONFUSIONS)
        if not re.fullmatch(r"[0-9]+", digits) or not re.search(r"[0-9]", value):
            if label or colon_prefix:
                return ""
            continue
        if label or colon_prefix:
            if not 6 <= len(digits) <= 14:
                return ""
            if colon_prefix:
                colon_values.append((digits, box))
            else:
                labeled.add((digits, box))
        else:
            numbers.append((digits, box))

    bare = {(digits, box) for digits, box in numbers if 6 <= len(digits) <= 14}
    for digits, box in colon_values:
        if not any(b is None or box is None or _drawer_boxes_touch(b, box) for b in label_boxes):
            return ""
        labeled.add((digits, box))
    for label_box in label_boxes:
        if label_box is None:
            labeled.update(bare)
            continue
        labeled.update((digits, box) for digits, box in bare if _drawer_boxes_touch(label_box, box))
    selected = labeled if labeled or label_boxes else bare
    # A second touching digit fragment may continue an otherwise valid-looking
    # UID. Never return just its first or last 6-14 digits.
    for digits, box in selected:
        for other, other_box in numbers:
            if (digits, box) == (other, other_box):
                continue
            if box is not None and box == other_box:
                return ""
            if len(other) >= 6 and (box is None or other_box is None):
                continue
            if (box is None or other_box is None or _drawer_boxes_touch(box, other_box)
                    or _drawer_boxes_touch(other_box, box)):
                return ""
    candidates = {digits for digits, _ in selected}
    return next(iter(candidates)) if len(candidates) == 1 else ""


def is_mall_top_bar_entries(entries: list[dict[str, Any]], *, min_landmarks: int = 1) -> bool:
    """Count independent tabs, keeping clipped aliases in the same group."""
    return len(landmarks(entries, MALL_TOP_BAR_ROI, (
        ("星选推荐",), ("桦石专柜",), ("惠礼包",), ("无垠补给",), ("限定服装",),
        ("外观车间",), ("总部商店",), ("赴命商店",),
    ))) >= min_landmarks


def find_mall_tab_entry(
    entries: list[dict[str, Any]],
    keywords: tuple[str, ...],
) -> dict[str, Any] | None:
    """Find the first Mall top bar entry matching any keyword with valid box/center."""
    for kw in keywords:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            cleaned = _clean(entry.get("text"))
            if not cleaned or kw not in cleaned:
                continue
            if _entry_box(entry) is not None or _entry_center(entry) is not None:
                return entry
    return None


def find_supply_tab_entry(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Join split adjacent tab fragments without guessing the tab's position from its neighbours."""
    parts = []
    for entry in entries:
        if not trusted_entry(entry):
            continue
        pt = _entry_center(entry)
        if pt is None or not (230 <= pt[0] < 1260 and 10 <= pt[1] <= 65):
            continue
        text = _clean(entry.get("text")).strip("!！★").replace("無垠補給", "无垠补给")
        if text == "无垠补给":
            return entry
        if text and text in "无垠补给":
            parts.append((text, *pt))
    for left, x, y in parts:
        for right, x2, y2 in parts:
            if left + right == "无垠补给" and 12 <= x2 - x <= 65 and abs(y2 - y) <= 10:
                return {"text": "无垠补给", "center_x": (x + x2) // 2, "center_y": (y + y2) // 2}
    return None


def supply_tab_absent(entries: list[dict[str, Any]]) -> bool:
    """Verify the two tabs normally separated by 无垠补给 are direct neighbours."""
    anchors = {}
    for entry in entries:
        pt = _entry_center(entry)
        if not pt or not (240 <= pt[0] <= 1040 and 12 <= pt[1] <= 63):
            continue
        text = _clean(entry.get("text")).strip("!！★☆")
        if any(word in text for word in ("无垠", "無垠", "补给", "補給")):
            return False
        if text in ("特惠礼包", "限定服装", "外观车间") and trusted_entry(entry, min_score=0.8):
            if text in anchors:
                return False
            anchors[text] = pt
    if len(anchors) != 3:
        return False
    a, b, c = (anchors[name] for name in ("特惠礼包", "限定服装", "外观车间"))
    return (120 <= b[0] - a[0] <= 170 and 120 <= c[0] - b[0] <= 170
            and max(a[1], b[1], c[1]) - min(a[1], b[1], c[1]) <= 14)


def has_mall_tab_red_dot(image: Any, tab_entry: dict[str, Any] | None) -> bool:
    """Return True when the red notification dot at top-right of a Mall tab is visible."""
    if not isinstance(tab_entry, dict):
        return False
    box = _entry_box(tab_entry)
    if box is None:
        center = _entry_center(tab_entry)
        if center is None:
            return False
        x1, y1, x2, y2 = center[0] + 20, max(0, center[1] - 28), center[0] + 65, center[1] + 8
    else:
        bx, by, bw, _bh = box
        x1 = bx + bw - 8
        x2 = bx + bw + 32
        y1 = max(0, by - 16)
        y2 = by + 20
    patch = _slice_720(image, x1, y1, x2, y2)
    if patch is None or patch.size == 0:
        return False
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    red_ratio = float(np.mean((r > 170) & (g < 80) & (b < 80)))
    return red_ratio >= 0.04


def is_eternal_supply_page_entries(entries: list[dict[str, Any]]) -> bool:
    """Return True when the '无垠补给礼包7日' daily claim screen is visible."""
    texts = [_clean(e.get("text")).upper() for e in entries if trusted_entry(e)]
    return any("无垠补给" in t or "ETERNALSUPPLY" in t or "累计登录7日" in t for t in texts)


def supply_slot(point: tuple[int, int]) -> int | None:
    for day, (x, y) in enumerate(ETERNAL_SUPPLY_SLOTS, 1):
        if abs(point[0] - x) <= 54 and abs(point[1] - y) <= 31:
            return day
    return None


def supply_statuses(grid: list[dict[str, Any]]) -> dict[int, str]:
    statuses: dict[int, str] = {}
    for entry in grid:
        if not trusted_entry(entry):
            continue
        text = _clean(entry.get("text"))
        pt = _entry_center(entry)
        if pt is None or text not in ("领取", "已领取", "未解锁"):
            continue
        day = supply_slot(pt)
        if day is not None:
            statuses[day] = text if statuses.get(day, text) == text else "冲突"
    return statuses


def find_eternal_supply_claim_point(
    image: Any,
    grid_entries: list[dict[str, Any]],
) -> tuple[int, int] | None:
    """Locate an active orange '领取' button inside the 7-day Eternal Supply grid."""
    slots = supply_statuses(grid_entries)
    for entry in grid_entries:
        if not trusted_entry(entry):
            continue
        if _clean(entry.get("text")) != "领取":
            continue
        center = _entry_center(entry)
        if center is None or slots.get(supply_slot(center)) != "领取":
            continue
        cx, cy = center
        # Strictly exclude the bottom-right purchase button area (y >= 585).
        if cy >= 565:
            continue
        patch = _slice_720(image, cx - 35, cy - 35, cx + 35, cy + 25)
        if patch is None or patch.ndim != 3 or patch.shape[2] < 3 or patch.size == 0:
            continue
        b, g, r = patch[:, :, :3].astype(np.float32).transpose(2, 0, 1)
        if np.mean((r > 200) & (g > 110) & (g < 200) & (b < 70)) >= 0.30:
            return cx, cy
    return None
