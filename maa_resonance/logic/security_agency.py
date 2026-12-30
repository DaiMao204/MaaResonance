"""Pure logic helpers for Security Agency (铁安局) auto-farming."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .numeric_ocr import parse_integer, read_fraction, trusted_entry

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

# 1280x720 ROIs verified against real Security Agency screenshots.
SECURITY_REPUTATION_ROI: tuple[int, int, int, int] = (60, 635, 390, 65)
SECURITY_TITLE_ROI: tuple[int, int, int, int] = (140, 520, 210, 110)
SECURITY_FIGHT_BTN_ROI: tuple[int, int, int, int] = (820, 500, 440, 80)
SECURITY_PROGRESS_ROI: tuple[int, int, int, int] = (1110, 175, 155, 105)
SECURITY_TABS_ROI: tuple[int, int, int, int] = (495, 610, 780, 100)
SECURITY_TAB_SWIPE: tuple[int, int, int, int] = (1160, 655, 560, 655)
SECURITY_REMOTE_MARKER_ROI: tuple[int, int, int, int] = (60, 640, 380, 75)
SECURITY_REMOTE_REWARD_ROI: tuple[int, int, int, int] = (840, 10, 260, 50)
SECURITY_CITY_LIST_ROI: tuple[int, int, int, int] = (25, 80, 445, 565)
SECURITY_CITY_SWIPE_DOWN: tuple[int, int, int, int] = (220, 520, 220, 180)
SECURITY_CITY_SWIPE_UP: tuple[int, int, int, int] = (220, 180, 220, 520)

_DIGIT_CONFUSIONS = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "S": "5",
    "s": "5",
    "B": "8",
})


def _entry_box(entry: dict[str, Any]) -> tuple[int, int, int, int] | None:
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


def _sorted_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _sort_key(item: dict[str, Any]) -> tuple[int, int]:
        box = _entry_box(item)
        if box is None:
            return (0, 0)
        return (box[1] // 16, box[0])

    return sorted((e for e in entries if isinstance(e, dict)), key=_sort_key)


def _normalize_digits(raw: str) -> int | None:
    cleaned = raw.translate(_DIGIT_CONFUSIONS)
    digits = re.sub(r"\D", "", cleaned)
    if not digits:
        return None
    value = int(digits)
    if 0 <= value <= 99:
        return value
    return None


def has_security_agency_title(entries: list[dict[str, Any]]) -> bool:
    """Return True when OCR entries contain the 铁安局 badge text."""
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if "铁安局" in text:
            return True
    return False


def find_start_combat_box(entries: list[dict[str, Any]]) -> tuple[int, int, int, int] | None:
    """Return the bounding box of the 前往作战 button if present in OCR entries."""
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").replace(" ", "")
        if "前往作战" in text:
            box = _entry_box(entry)
            if box is not None:
                return box
    return None


def parse_reputation_level(entries: list[dict[str, Any]]) -> int | None:
    """Parse city reputation level (e.g. '声望等级：0级' -> 0) from bottom-left OCR entries."""
    ordered = _sorted_entries(entries)
    texts = [str(e.get("text") or "").strip() for e in ordered if str(e.get("text") or "").strip()]

    candidates = list(texts)
    if len(texts) > 1:
        candidates.append("".join(texts))

    for text in candidates:
        match = re.search(r"声望等级\s*[:：]?\s*([0-9OoIl|SsB]+)\s*级?", text)
        if match:
            level = _normalize_digits(match.group(1))
            if level is not None:
                return level

    # Fallback when '声望等级' and '0级' are separated and other text sits between them.
    has_label = any("声望等级" in t or "声望" in t for t in texts)
    if has_label:
        for text in texts:
            match = re.fullmatch(r"([0-9OoIl|SsB]+)\s*级", text)
            if match:
                level = _normalize_digits(match.group(1))
                if level is not None:
                    return level
    return None


def parse_reputation_progress(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Parse current/total reputation points (e.g. '207/500' -> (207, 500))."""
    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        match = re.search(r"(\d{1,6})\s*/\s*(\d{1,6})", text)
        if match:
            cur = int(match.group(1))
            total = int(match.group(2))
            if total > 0 and 0 <= cur <= total * 2:
                return (cur, total)
    return None


def should_stop_for_reputation(current_level: int | None, target_level: int) -> bool:
    """Return True when target_level > 0 and current_level has reached target_level."""
    if target_level <= 0 or current_level is None:
        return False
    return current_level >= target_level


def _parse_percent_value(text: str) -> int | None:
    match = re.search(r"([0-9OoIl|]{1,3})\s*[%％]", text)
    if not match:
        return None
    cleaned = match.group(1).translate(_DIGIT_CONFUSIONS)
    if not cleaned.isdigit():
        return None
    val = int(cleaned)
    if 0 <= val <= 100:
        return val
    return None


def parse_expulsion_progress(entries: list[dict[str, Any]]) -> int | None:
    """Parse top-right expulsion progress percentage (e.g. '100%' -> 100)."""
    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        pct = _parse_percent_value(text)
        if pct is not None:
            return pct
    return None


def parse_tab_progress_candidates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract bottom mission tab percentage badges and compute safe tap points inside each card."""
    tabs: list[dict[str, Any]] = []
    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        pct = _parse_percent_value(text)
        if pct is None:
            continue
        box = _entry_box(entry)
        if box is None:
            continue
        cx = int(round(box[0] + box[2] / 2.0))
        cy = int(round(box[1] + box[3] / 2.0))
        # Percentage badge sits at the right edge of each ~255px wide tab card; shift left into the card center.
        tap_x = max(525, min(1240, cx - 80))
        tap_y = max(625, min(695, cy))
        tabs.append(
            {
                "percent": pct,
                "box": box,
                "center_x": cx,
                "tap_point": (tap_x, tap_y),
            }
        )
    tabs.sort(key=lambda item: int(item["center_x"]))
    return tabs


def select_unfinished_tab_candidates(
    entries: list[dict[str, Any]],
    *,
    excluded_x_centers: tuple[int, ...] | set[int] = (),
) -> list[dict[str, Any]]:
    """Return bottom mission tabs with expulsion progress < 100%, ordered left-to-right."""
    candidates: list[dict[str, Any]] = []
    for tab in parse_tab_progress_candidates(entries):
        if int(tab["percent"]) >= 100:
            continue
        cx = int(tab["center_x"])
        if any(abs(cx - int(ex)) <= 40 for ex in excluded_x_centers):
            continue
        candidates.append(tab)
    return candidates


def has_remote_security_hub(
    marker_entries: list[dict[str, Any]],
    reward_entries: list[dict[str, Any]] = (),
) -> bool:
    """Return True when OCR entries match the remote Security Agency hub (驱逐任务 / 查看驱逐进度奖励)."""
    for entry in marker_entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").replace(" ", "")
        if "驱逐任务" in text or "悬赏任务" in text:
            return True
    for entry in reward_entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").replace(" ", "")
        if "查看驱逐进度奖励" in text or "驱逐进度奖励" in text:
            return True
    return False


def parse_remote_city_cards(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse complete city cards from the remote Security Agency left city list."""
    left_names: list[tuple[int, int, str]] = []
    pct_items: list[tuple[int, int, int, tuple[int, int, int, int]]] = []

    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").strip()
        box = _entry_box(entry)
        if not text or box is None:
            continue
        x, y, w, h = box
        cx = int(round(x + w / 2.0))
        cy = int(round(y + h / 2.0))

        pct = _parse_percent_value(text) if x >= 230 else None
        if pct is not None:
            # Allow the bottom-most fully visible city card (banner y≈597..630 above the y=642 bottom tab bar),
            # while ignoring clipped fragments overflowing the top header or bottom tab bar.
            if 95 <= cy <= 628 and (y + h) <= 640:
                pct_items.append((cx, cy, pct, box))
            continue

        if x < 230 and not re.fullmatch(r"[A-Za-z0-9~\- ]+", text):
            left_names.append((cx, cy, text))

    cards: list[dict[str, Any]] = []
    for _, pct_cy, pct, box in pct_items:
        best_name = ""
        best_dy = 999
        for _, name_cy, name_txt in left_names:
            dy = abs(name_cy - pct_cy)
            if dy <= 32 and dy < best_dy:
                best_dy = dy
                best_name = name_txt
        city_name = best_name or f"row_{pct_cy}"
        tap_y = max(95, min(585, pct_cy - 15))
        cards.append(
            {
                "city_name": city_name,
                "percent": pct,
                "box": box,
                "center_y": pct_cy,
                "tap_point": (220, tap_y),
            }
        )
    cards.sort(key=lambda item: int(item["center_y"]))
    return cards


def select_unfinished_remote_cities(
    entries: list[dict[str, Any]],
    *,
    excluded_cities: set[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Return remote city cards with expulsion progress < 100%, skipping excluded cities."""
    excluded = {str(name).strip() for name in excluded_cities if str(name).strip()}
    return [
        card
        for card in parse_remote_city_cards(entries)
        if int(card["percent"]) < 100 and str(card["city_name"]).strip() not in excluded
    ]


def find_terminal_security_agency_go_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """On the 作战终端 hub screen, locate the '前往' button belonging to the 铁安局 card."""
    title_candidates: list[tuple[int, tuple[int, int, int, int]]] = []
    has_terminal_context = False
    go_candidates: list[tuple[int, int, int, int]] = []

    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").replace(" ", "")
        box = _entry_box(entry)
        if not text or box is None:
            continue
        if "前往作战" in text or "声望等级" in text or "驱逐任务" in text:
            return None

        cleaned = re.sub(r"[\s·•.,，。!！?？:：;；\-_/|<>《》【】\[\]()（）]+", "", text)
        if cleaned == "铁安局":
            title_candidates.append((0, box))
        elif "铁安局" in cleaned and len(cleaned) <= 5:
            title_candidates.append((1, box))

        if any(kw in text for kw in ("完成全部驱逐进度", "拉普拉斯", "全部驱逐进度", "铁安协同终端")):
            has_terminal_context = True
        if "前往" in text and "前往目的地" not in text:
            go_candidates.append(box)

    if not title_candidates or (not has_terminal_context and not go_candidates):
        return None

    best_score: tuple[int, int, int] | None = None
    best_go_point: tuple[int, int] | None = None
    for prio, tbox in title_candidates:
        tx = int(round(tbox[0] + tbox[2] / 2.0))
        ty = int(round(tbox[1] + tbox[3] / 2.0))
        for gbox in go_candidates:
            gx = int(round(gbox[0] + gbox[2] / 2.0))
            gy = int(round(gbox[1] + gbox[3] / 2.0))
            dx = abs(gx - tx)
            dy = gy - ty
            if 0 < dy <= 220 and dx <= 180:
                score = (prio, dx, dy)
                if best_score is None or score < best_score:
                    best_score = score
                    best_go_point = (gx, gy)

    if best_go_point is not None:
        return best_go_point
    if has_terminal_context:
        title_candidates.sort(key=lambda item: (item[0], -item[1][1]))
        _, tbox = title_candidates[0]
        tx = int(round(tbox[0] + tbox[2] / 2.0))
        ty = int(round(tbox[1] + tbox[3] / 2.0))
        return (tx, min(680, ty + 85))
    return None


# ---------------------------------------------------------------------------
# Daily Bounty (城市悬赏任务) constants & pure logic helpers (1280x720, BGR)
# ---------------------------------------------------------------------------

SECURITY_EXPULSION_TAB_POINT: tuple[int, int] = (154, 670)
SECURITY_BOUNTY_TAB_POINT: tuple[int, int] = (340, 670)

SECURITY_BOUNTY_COUNT_ROI: tuple[int, int, int, int] = (860, 12, 230, 52)
# Keep the full numeric line, excluding the moving background below it.
SECURITY_BOUNTY_CLARITY_ROI: tuple[int, int, int, int] = (1115, 14, 160, 33)
SECURITY_BOUNTY_HEADER_ROI: tuple[int, int, int, int] = (485, 88, 590, 58)
SECURITY_BOUNTY_HEADER_COLOR_ROI: tuple[int, int, int, int] = (680, 100, 160, 35)
SECURITY_BOUNTY_STARS_ROI: tuple[int, int, int, int] = (912, 102, 146, 34)
SECURITY_BOUNTY_REWARD_SLOT_XS: tuple[int, ...] = (498, 588, 678, 768, 858, 948)
SECURITY_BOUNTY_ENEMY_LEVEL_ROI: tuple[int, int, int, int] = (685, 550, 210, 34)
SECURITY_BOUNTY_FIGHT_BTN_ROI: tuple[int, int, int, int] = (660, 570, 260, 80)
SECURITY_BOUNTY_ARREST_BADGE_ROI: tuple[int, int, int, int] = (535, 560, 80, 70)
SECURITY_BOUNTY_SLOTS_ROI: tuple[int, int, int, int] = (1082, 85, 185, 540)

SECURITY_SETTLE_ARREST_BTN_ROI: tuple[int, int, int, int] = (980, 335, 290, 75)
SECURITY_SETTLE_VICTORY_ROI: tuple[int, int, int, int] = (40, 400, 360, 120)
SECURITY_SETTLE_NEXT_ROI: tuple[int, int, int, int] = (1040, 500, 240, 220)
SECURITY_ARREST_MODAL_TEXT_ROI: tuple[int, int, int, int] = (420, 420, 460, 55)
SECURITY_ARREST_MODAL_OWNED_ROI: tuple[int, int, int, int] = (575, 200, 130, 130)
SECURITY_ARREST_AMOUNT_ROI: tuple[int, int, int, int] = (570, 335, 140, 65)
SECURITY_ARREST_PANEL_ROI: tuple[int, int, int, int] = (160, 140, 960, 320)
SECURITY_ARREST_MAX_POINT: tuple[int, int] = (898, 378)
SECURITY_ARREST_CANCEL_POINT: tuple[int, int] = (320, 535)
SECURITY_ARREST_CONFIRM_POINT: tuple[int, int] = (960, 535)
SECURITY_ARREST_DISMISS_POINT: tuple[int, int] = (640, 660)

SECURITY_BOUNTY_CITIES: tuple[str, ...] = (
    "修格里城",
    "曼德矿场",
    "7号自由港",
    "澄明数据中心",
    "海角城",
    "阿妮塔发射中心",
    "贡露城",
    "岚心城",
)

_CITY_ALIASES: tuple[tuple[str, str], ...] = (
    ("修格里", "修格里城"),
    ("曼德", "曼德矿场"),
    ("自由港", "7号自由港"),
    ("7号", "7号自由港"),
    ("澄明", "澄明数据中心"),
    ("数据中心", "澄明数据中心"),
    ("海角", "海角城"),
    ("阿妮塔", "阿妮塔发射中心"),
    ("发射中心", "阿妮塔发射中心"),
    ("贡露", "贡露城"),
    ("岚心", "岚心城"),
)


def canonicalize_bounty_city_name(raw_name: str) -> str:
    """Normalize OCR city variants to one of the 8 canonical city names when possible."""
    cleaned = re.sub(r"[\s·•.,，。!！?？:：;；\-_/|<>《》【】\[\]()（）]+", "", str(raw_name or ""))
    if not cleaned:
        return ""
    for city in SECURITY_BOUNTY_CITIES:
        if cleaned == city:
            return city
    for kw, city in _CITY_ALIASES:
        if kw in cleaned:
            return city
    return cleaned


def parse_bounty_count(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Parse ``悬赏数量 X/Y`` -> ``(X, Y)`` from top-right OCR entries."""
    ordered = _sorted_entries(entries)
    texts = [str(e.get("text") or "").strip() for e in ordered if str(e.get("text") or "").strip()]
    candidates = list(texts)
    if len(texts) > 1:
        candidates.append(" ".join(texts))

    for text in candidates:
        cleaned = text.translate(_DIGIT_CONFUSIONS)
        match = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", cleaned)
        if match:
            cur = int(match.group(1))
            total = int(match.group(2))
            if total > 0 and 0 <= cur <= total:
                return (cur, total)
    return None


def parse_clarity_current(entries: list[dict[str, Any]]) -> int | None:
    """Parse current clarity ``X`` from ``X/Y+`` in top-right clarity ROI."""
    ordered = _sorted_entries(entries)
    texts = [str(e.get("text") or "").strip() for e in ordered if str(e.get("text") or "").strip()]
    candidates = list(texts)
    if len(texts) > 1:
        candidates.append(" ".join(texts))

    for text in candidates:
        cleaned = text.translate(_DIGIT_CONFUSIONS)
        match = re.search(r"(\d{1,4})\s*/\s*(\d{2,4})", cleaned)
        if match:
            cur = int(match.group(1))
            cap = int(match.group(2))
            if cap >= 20 and 0 <= cur <= 9999:
                return cur
    return None


def parse_bounty_enemy_level(entries: list[dict[str, Any]]) -> int | None:
    """Parse enemy level integer from ``敌方等级：69`` OCR entries."""
    ordered = _sorted_entries(entries)
    texts = [str(e.get("text") or "").strip() for e in ordered if str(e.get("text") or "").strip()]
    candidates = list(texts)
    if len(texts) > 1:
        candidates.append("".join(texts))

    for text in candidates:
        cleaned = text.translate(_DIGIT_CONFUSIONS)
        match = re.search(r"敌方等级\s*[:：]?\s*(\d{1,3})", cleaned)
        if match:
            lvl = int(match.group(1))
            if 1 <= lvl <= 200:
                return lvl
    for text in texts:
        cleaned = text.translate(_DIGIT_CONFUSIONS)
        match = re.fullmatch(r"(\d{1,3})", cleaned)
        if match:
            lvl = int(match.group(1))
            if 1 <= lvl <= 200:
                return lvl
    return None


def parse_bounty_slots(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract clickable right-side bounty slots above ``+ 追加悬赏``."""
    slots: list[dict[str, Any]] = []
    # The selected border can be recognized as a weak dash before the
    # title. Reject it before deduplicating OCR boxes on the same row.
    sorted_items = _sorted_entries([e for e in entries if isinstance(e, dict) and trusted_entry(e)])
    add_btn_y: int | None = None
    for entry in sorted_items:
        text = str(entry.get("text") or "").replace(" ", "")
        box = _entry_box(entry)
        if box is None or not text:
            continue
        if "追加悬赏" in text or text.startswith("+追加"):
            add_btn_y = int(round(box[1] + box[3] / 2.0))
            break

    for entry in sorted_items:
        text = str(entry.get("text") or "").strip()
        box = _entry_box(entry)
        if not text or box is None:
            continue
        compact = text.replace(" ", "")
        if "追加悬赏" in compact or compact == "十" or not any(ch.isalnum() for ch in compact):
            continue
        cy = int(round(box[1] + box[3] / 2.0))
        if add_btn_y is not None and cy >= add_btn_y - 18:
            continue
        if not (90 <= cy <= 560):
            continue
        if slots and abs(cy - int(slots[-1]["center_y"])) <= 22:
            continue
        slots.append(
            {
                "title": text,
                "box": box,
                "center_y": cy,
                "tap_point": (1170, cy),
            }
        )
    return slots


def _crop_roi(image_bgr: Any, roi: tuple[int, int, int, int]) -> Any:
    if np is None or image_bgr is None or not hasattr(image_bgr, "shape"):
        return None
    if len(image_bgr.shape) < 3:
        return None
    h, w = image_bgr.shape[:2]
    x, y, rw, rh = roi
    x0 = max(0, min(w, int(x)))
    y0 = max(0, min(h, int(y)))
    x1 = max(x0, min(w, int(x + rw)))
    y1 = max(y0, min(h, int(y + rh)))
    if x1 <= x0 or y1 <= y0:
        return None
    return image_bgr[y0:y1, x0:x1]


def is_bounty_tab_active(
    image_bgr: Any,
    header_entries: list[dict[str, Any]] = (),
    count_entries: list[dict[str, Any]] = (),
) -> bool:
    """Return True when the 悬赏任务 sub-view is currently active."""
    for entry in header_entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").replace(" ", "")
        if "城市悬赏" in text or "难度" in text:
            return True
    for entry in count_entries:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").replace(" ", "")
        if "悬赏数量" in text:
            return True

    bounty_tab = _crop_roi(image_bgr, (265, 655, 150, 40))
    expulsion_tab = _crop_roi(image_bgr, (75, 655, 150, 40))
    if bounty_tab is not None and expulsion_tab is not None:
        if float(bounty_tab.mean()) > 185.0 and float(expulsion_tab.mean()) < 110.0:
            return True
    return False


def _header_star_fallback(image_bgr: Any) -> int | None:
    hdr = _crop_roi(image_bgr, SECURITY_BOUNTY_HEADER_COLOR_ROI)
    if hdr is None:
        return None
    mean_b, mean_g, mean_r = [float(v) for v in hdr.mean(axis=(0, 1))[:3]]
    if mean_r > 200.0 and mean_g > 140.0 and mean_b < 70.0:
        return 5
    if mean_b > 200.0 and mean_r > 140.0 and mean_g < 170.0 and (mean_r - mean_g) >= 15.0:
        return 4
    if mean_b > 200.0 and mean_g > 130.0 and mean_r < 130.0:
        return 3
    if max(mean_b, mean_g, mean_r) - min(mean_b, mean_g, mean_r) < 35.0 and 110.0 <= mean_r <= 210.0:
        return 2
    return None


def detect_bounty_stars(image_bgr: Any) -> int | None:
    """Count star icons (1..5) in the bounty header, with BGR color fallback."""
    roi = _crop_roi(image_bgr, SECURITY_BOUNTY_STARS_ROI)
    if roi is None:
        return None
    dark = roi.max(axis=2) < 60
    col_has = dark.sum(axis=0) >= 6
    segments = 0
    seg_len = 0
    for val in col_has:
        if bool(val):
            seg_len += 1
        elif seg_len > 0:
            if seg_len >= 7:
                segments += 1
            seg_len = 0
    if seg_len >= 7:
        segments += 1
    if 1 <= segments <= 5:
        return segments
    return _header_star_fallback(image_bgr)


def detect_bounty_has_fuming_medal(image_bgr: Any) -> bool:
    """Return True when any reward slot contains the SR 赴命奖章 (royal blue ribbon + SR purple bar)."""
    if np is None or image_bgr is None or not hasattr(image_bgr, "shape") or len(image_bgr.shape) < 3:
        return False
    h, w = image_bgr.shape[:2]
    if h < 545 or w < 1030:
        return False

    for sx in SECURITY_BOUNTY_REWARD_SLOT_XS:
        ribbon = _crop_roi(image_bgr, (sx + 10, 456, 62, 20))
        bottom = _crop_roi(image_bgr, (sx + 8, 530, 64, 10))
        if ribbon is None or bottom is None:
            continue
        rb_b = ribbon[:, :, 0].astype(np.int16)
        rb_g = ribbon[:, :, 1].astype(np.int16)
        rb_r = ribbon[:, :, 2].astype(np.int16)
        blue_px = int(((rb_b > 125) & (rb_r < 85) & (rb_g < 125) & ((rb_b - rb_r) > 70)).sum())

        bt_b = bottom[:, :, 0].astype(np.int16)
        bt_g = bottom[:, :, 1].astype(np.int16)
        bt_r = bottom[:, :, 2].astype(np.int16)
        purple_px = int(((bt_b > 165) & (bt_r > 105) & (bt_g < 120)).sum())
        if blue_px >= 140 and purple_px >= 60:
            return True
    return False


def detect_bounty_arrestable(image_bgr: Any) -> bool:
    """Return True when the bottom-left ``可逮捕囚犯`` blue badge is visible."""
    badge = _crop_roi(image_bgr, SECURITY_BOUNTY_ARREST_BADGE_ROI)
    if badge is None or np is None:
        return False
    b = badge[:, :, 0].astype(np.int16)
    g = badge[:, :, 1].astype(np.int16)
    r = badge[:, :, 2].astype(np.int16)
    blue_px = int(((b > 175) & (r < 95) & (g > 75)).sum())
    return blue_px >= 800


def detect_selected_city_card(
    image_bgr: Any,
    cards: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the city card currently highlighted by bright yellow ``< >`` border arrows."""
    if np is None or image_bgr is None or not cards or not hasattr(image_bgr, "shape"):
        return None
    best_card: dict[str, Any] | None = None
    best_px = 0
    for card in cards:
        cy = int(card.get("center_y", 0))
        y0 = max(80, cy - 42)
        rh = min(90, max(20, 640 - y0))
        strip = _crop_roi(image_bgr, (430, y0, 34, rh))
        if strip is None:
            continue
        b = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        r = strip[:, :, 2].astype(np.int16)
        yellow_px = int(((r > 200) & (g > 180) & (b < 90)).sum())
        if yellow_px > best_px:
            best_px = yellow_px
            best_card = card
    if best_px >= 80:
        return best_card
    return None


def selected_completed_city(image_bgr: Any, entries: list[dict[str, Any]]) -> str | None:
    """Require one highlighted row with a readable name and unambiguous 100% progress."""
    # Check every row independently. Choosing the strongest of two highlights
    # would also hide conflicting progress readings on the very same row.
    selected = [
        card for card in parse_remote_city_cards(entries)
        if detect_selected_city_card(image_bgr, [card]) is not None
    ]
    if len(selected) != 1 or selected[0]["percent"] != 100:
        return None
    card = selected[0]
    trusted = [row for row in entries if "score" in row and trusted_entry(row, min_score=.85)]
    if card["city_name"].startswith("row_") or card not in parse_remote_city_cards(trusted):
        return None
    return card["city_name"]


def matches_bounty_filter(
    *,
    filter_mode: str,
    stars: int | None,
    has_fuming_medal: bool,
    enemy_level: int | None = None,
    max_enemy_level: int = 0,
    city_name: str = "",
    allowed_cities: set[str] | tuple[str, ...] | list[str] | None = None,
) -> bool:
    """Evaluate whether a scanned bounty satisfies filter, enemy level cap, and city allowlist."""
    if allowed_cities:
        allowed_norm = {canonicalize_bounty_city_name(c) for c in allowed_cities if canonicalize_bounty_city_name(c)}
        if allowed_norm and canonicalize_bounty_city_name(city_name) not in allowed_norm:
            return False

    if max_enemy_level > 0 and (enemy_level is None or enemy_level > max_enemy_level):
        return False

    mode = str(filter_mode or "boss_only").strip().lower()
    if mode == "boss_only":
        return bool(has_fuming_medal)
    if mode == "boss_45":
        return bool(has_fuming_medal) and (stars is not None and stars >= 4)
    if mode == "star_5":
        return stars is not None and stars >= 5
    if mode == "star_45":
        return stars is not None and stars >= 4
    if mode == "all":
        return True
    return bool(has_fuming_medal)


def bounty_priority_key(item: dict[str, Any]) -> tuple[int, int, int, int]:
    """Sort matched bounties: 强敌 (has medal) first, higher stars first, then city/slot order."""
    has_medal = 0 if item.get("has_fuming_medal") else 1
    stars = int(item.get("stars") or 0)
    city_idx = int(item.get("city_index", 99))
    slot_idx = int(item.get("slot_index", 99))
    return (has_medal, -stars, city_idx, slot_idx)


@dataclass(frozen=True)
class ArrestPanel:
    visible: bool
    identified: bool
    owned: int | None
    quantity: tuple[int, int] | None
    has_max: bool
    unavailable: bool
    capacity_notice: bool = False
    can_recheck_quantity: bool = False


def parse_arrest_panel(
    entries: list[dict[str, Any]],
    *,
    amount_entries: list[dict[str, Any]] | None = None,
) -> ArrestPanel:
    """Identify the warrant selector and all spending evidence on one frame."""
    def inside(row: dict[str, Any], left: int, top: int, right: int, bottom: int) -> bool:
        x, y, w, h = _entry_box(row) or (0, 0, 0, 0)
        return w > 0 and h > 0 and left <= x + w / 2 < right and top <= y + h / 2 < bottom

    def trusted(row: dict[str, Any]) -> bool:
        return "score" in row and trusted_entry(row, min_score=.8)

    rows = [r for r in _sorted_entries(entries) if str(r.get("text") or "").strip()]
    labels = [(r, "".join(str(r["text"]).split())) for r in rows]
    description = "".join(t for r, t in labels if inside(r, 420, 420, 880, 475) and trusted(r))
    minimum = any(t == "最少" and inside(r, 340, 335, 428, 410) and trusted(r) for r, t in labels)
    maximum = any(t == "最多" and inside(r, 850, 335, 942, 410) and trusted(r) for r, t in labels)
    amount = [r for r in rows if inside(r, 570, 335, 710, 400)]
    reading = read_fraction(amount, min_score=.85, max_digits=2, allow_split=True)
    quantity = reading.value
    # The narrow crop may complete missing or weak text, never discard a
    # conflict, a malformed field or a readable but out-of-range quantity.
    can_recheck = reading.status in ("missing", "weak")
    if can_recheck and amount_entries is not None:
        local = [r for r in _sorted_entries(amount_entries) if inside(r, 570, 335, 710, 400)]
        quantity = read_fraction(local, min_score=.85, max_digits=2, allow_split=True).value
        if quantity and amount:
            # A weak split digit may change, but a complete fraction or the
            # legible half of a split fraction must agree with the crop.
            current, limit = map(str, quantity)
            parts = sorted(amount, key=lambda r: _entry_box(r)[0])
            for index, part in enumerate(parts):
                text = "".join(str(part["text"]).split()).replace("／", "/")
                if len(parts) == 1 and text == f"{current}/{limit}":
                    continue
                expected = (current, current + "/") if index == 0 else (limit, "/" + limit)
                weak_fragment = not trusted_entry(part, min_score=.85) and re.fullmatch(r"\d{1,2}/?|/\d{1,2}", text)
                if text != "/" and text not in expected and not weak_fragment:
                    quantity = None
                    break
    if quantity and not 1 <= quantity[0] <= quantity[1]:
        quantity = None
    badge = [r for r in rows if inside(r, 582, 278, 709, 328)]
    owned = None
    if len(badge) == 1 and "score" in badge[0] and trusted_entry(badge[0], min_score=.85):
        owned = parse_integer(badge[0]["text"], max_digits=5)
    has_warrant_desc = (
        "逮捕令" in description
        or ("每消耗" in description and "捕令" in description and "囚犯" in description)
    )
    identified = has_warrant_desc and "捕捉" in description and (minimum or maximum)
    # A partial or weak frame may veto a click but cannot authorize spending.
    visible = any(("逮捕令" in t or "捕捉" in t or ("消耗" in t and "捕令" in t)) and inside(r, 420, 420, 880, 475)
                  or t in ("最少", "最多") and inside(r, 340, 335, 942, 410) for r, t in labels)
    visible = visible or quantity is not None or any(re.search(r"[/／]", str(r["text"])) for r in amount)
    text = "".join(t for r, t in labels if trusted(r))
    unavailable = any(k in text for k in ("逮捕令不足", "没有逮捕令", "监狱已满", "囚犯已满", "囚犯数量已达上限"))
    # The full-prison toast appears instead of the selector. One centered
    # line is a candidate only. The action checks it again before skipping.
    capacity_notice = any(
        re.fullmatch(r"囚犯已达上限[，,]无法逮捕", t) and inside(r, 585, 335, 695, 385)
        and "score" in r and trusted_entry(r, min_score=.9)
        for r, t in labels
    )
    return ArrestPanel(visible, identified, owned, quantity, maximum, unavailable, capacity_notice,
                       can_recheck_quantity=can_recheck and amount_entries is None)


def parse_arrest_owned_count(entries: list[dict[str, Any]]) -> int | None:
    """Parse integer warrant count (e.g. '289') from the arrest modal icon badge."""
    for entry in _sorted_entries(entries):
        text = str(entry.get("text") or "").strip().translate(_DIGIT_CONFUSIONS)
        if not text:
            continue
        match = re.search(r"(\d{1,5})", text)
        if match:
            val = int(match.group(1))
            if 0 <= val <= 99999:
                return val
    return None


def resolve_bounty_city_allowlist(params: dict[str, Any]) -> set[str]:
    """Resolve enabled city allowlist from attach params; empty set means all cities allowed."""
    explicit = params.get("allowed_cities")
    if isinstance(explicit, (list, tuple, set)):
        return {canonicalize_bounty_city_name(str(c)) for c in explicit if str(c).strip()}

    if not params.get("bounty_cities_configured"):
        return set()

    picked: set[str] = set()
    for idx in range(1, 9):
        raw = params.get(f"city_pick_{idx:02d}")
        if raw:
            canon = canonicalize_bounty_city_name(str(raw))
            if canon:
                picked.add(canon)
    return picked
