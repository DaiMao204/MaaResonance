"""Shared Mall (商城) and City Chamber (商会) navigation helpers."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from maa.context import Context

from agent.utils.action_helpers import ocr_roi, poll_screen, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import has_lobby_overlay, is_drawer, is_stopping, open_drawer, return_to_lobby
from agent.utils.navigation import navigate
from agent.utils.recognition import _ocr_entries
from maa_resonance.logic.auto_shop import EXCHANGE_LIST_ROI
from maa_resonance.logic.drawer_uid import inspect_drawer_uid
from maa_resonance.logic.numeric_ocr import trusted_entry
from maa_resonance.logic.daily_routine import (
    DRAWER_GRID_ROI,
    DRAWER_SCROLL_UP_SWIPE,
    DRAWER_UID_ROI,
    MALL_TOP_BAR_ROI,
    MALL_TOP_BAR_SWIPE_LEFT,
    MALL_WIDE_BAR_ROI,
    find_drawer_entry_point,
    find_mall_tab_entry,
    find_supply_tab_entry,
    is_mall_top_bar_entries,
)

LOBBY_VISIT_CITY_ROI: tuple[int, int, int, int] = (1020, 440, 240, 100)
# At Cape City the chamber label starts near y=37 and overlaps the toolbar.
CITY_LANDMARKS_ROI: tuple[int, int, int, int] = (0, 24, 1280, 656)
CHAMBER_MENU_ROI: tuple[int, int, int, int] = (650, 200, 600, 480)
EXCHANGE_TITLE_ROI: tuple[int, int, int, int] = (580, 40, 695, 130)
_EXCHANGE_LIST_MARKERS: tuple[str, ...] = ("本周剩余", "本月剩余", "当日剩余", "已兑换完", "EXCHANGE")
_EXCHANGE_GLYPHS = str.maketrans("點數兌換當餘週", "点数兑换当余周")


def _clean_text(text: Any) -> str:
    return "".join(str(text or "").split()).strip()


def _exchange_text(text: Any) -> str:
    # The same label can be read as 8里程点数兌换 on the menu and 里程點數兌換 on the shelf.
    return _clean_text(text).translate(_EXCHANGE_GLYPHS).upper()


def _mileage_menu_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """The click effect can hide 程. Only recover that row between both visible neighbours."""
    x, y, w, h = CHAMBER_MENU_ROI
    labels = []
    for entry in entries:
        pt = _entry_center(entry)
        if pt and x <= pt[0] < x + w and y <= pt[1] < y + h and trusted_entry(entry, min_score=.7):
            labels.append((_exchange_text(entry.get("text")), pt))

    candidates = set()
    for text, pt in labels:
        if "里程" in text and "兑换" in text:
            candidates.add(pt)
        elif text.lstrip("0123456789") in ("里点数兑换", "程点数兑换"):
            def neighbour(label: str, direction: int) -> bool:
                return any(other.endswith(label) and abs(cx - pt[0]) <= 85
                           and 60 <= direction * (cy - pt[1]) <= 110 for other, (cx, cy) in labels)

            if neighbour("运输订单", -1) and neighbour("列车家具商店", 1):
                candidates.add(pt)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _mileage_retry_point(
    narrow: list[dict[str, Any]], wide: list[dict[str, Any]],
) -> tuple[int, int] | None:
    """Only the NPC menu can authorize a retry, never a price, shelf title or old point."""
    target = _mileage_menu_point(narrow)
    # The list ROI also covers shelf content. Its fallback needs an intact
    # label between both NPC menu rows, not just a substring in some other UI.
    other = _mileage_menu_point(wide)
    if other is None:
        return target
    if target is not None and (abs(target[0] - other[0]) > 45 or abs(target[1] - other[1]) > 12):
        return None
    if target is not None:
        return target

    x, y = other
    anchors = set()
    for region in (narrow, wide):
        for entry in region:
            pt = _entry_center(entry)
            if not pt or not trusted_entry(entry, min_score=.7):
                continue
            text = _exchange_text(entry.get("text"))
            dx, dy = abs(pt[0] - x), pt[1] - y
            if text.endswith("点数兑换") and (dx > 45 or abs(dy) > 12):
                return None
            if region is wide and dx <= 85:
                if text.endswith("运输订单") and -110 <= dy <= -60:
                    anchors.add("orders")
                if text.endswith("列车家具商店") and 60 <= dy <= 110:
                    anchors.add("furniture")
                if text.endswith("里程点数兑换") and pt == other:
                    anchors.add("mileage")
    return other if len(anchors) == 3 else None


def _entry_center(entry: dict[str, Any]) -> tuple[int, int] | None:
    if not isinstance(entry, dict):
        return None
    if "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = entry.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return int(round(int(box[0]) + int(box[2]) / 2.0)), int(round(int(box[1]) + int(box[3]) / 2.0))
        except (TypeError, ValueError):
            return None
    if all(k in entry for k in ("x", "y", "w", "h")):
        try:
            return int(round(int(entry["x"]) + int(entry["w"]) / 2.0)), int(round(int(entry["y"]) + int(entry["h"]) / 2.0))
        except (TypeError, ValueError):
            return None
    return None


def read_drawer_uid(context: Context, prefix: str, image: Any) -> str:
    """Read account UID from top-left of an already-open navigation drawer."""
    if image is None or is_stopping(context):
        return ""
    entries = ocr_roi(context, image, f"{prefix}Uid", DRAWER_UID_ROI, include_score=True)
    reading = inspect_drawer_uid(entries)
    if is_stopping(context):
        return ""
    if reading.line_roi is None:
        return reading.confirmed
    name = f"{prefix}UidLine"
    detail = context.run_recognition(name, image, {name: {
        "recognition": "OCR", "only_rec": True, "roi": list(reading.line_roi), "action": "DoNothing",
    }})
    if is_stopping(context) or not getattr(detail, "hit", False):
        return ""
    return reading.confirm_line(_ocr_entries(SimpleNamespace(reco_detail=detail), include_score=True))


def enter_mall_from_open_drawer(
    context: Context,
    prefix: str,
    entries: list[dict[str, Any]],
) -> bool:
    """Click '商城' from an already-open left drawer (scrolling up if needed) and wait for Mall top bar."""
    mall_pt = find_drawer_entry_point(entries, ("商城",))
    if mall_pt is None:
        x1, y1, x2, y2 = DRAWER_SCROLL_UP_SWIPE
        for attempt in range(2):
            if not swipe_points(
                context,
                f"{prefix}ScrollDrawerUp{attempt}",
                (x1, y1),
                (x2, y2),
                duration=400,
                end_hold=100,
            ):
                return False
            if not sleep_with_stop(context, 0.7):
                return False
            img = safe_screencap(context)
            if img is None:
                return False
            entries = ocr_roi(context, img, f"{prefix}DrawerGridRetry{attempt}", DRAWER_GRID_ROI, include_score=True)
            mall_pt = find_drawer_entry_point(entries, ("商城",))
            if mall_pt is not None:
                break

    if mall_pt is None:
        return False

    def relocate(frame: Any) -> tuple[int, int] | None:
        opened, fresh = is_drawer(context, f"{prefix}Retry", frame)
        if not opened or has_lobby_overlay(context, f"{prefix}Retry", frame):
            return None
        return find_drawer_entry_point(fresh, ("商城",))

    return navigate(
        context, f"{prefix}Mall", mall_pt,
        send=lambda pt, attempt: tap_point(context, f"{prefix}OpenMall{attempt or ''}", pt),
        detect=lambda frame, attempt, idx: is_mall_top_bar_entries(
            ocr_roi(context, frame, f"{prefix}MallTop{attempt}_{idx}", MALL_TOP_BAR_ROI, include_score=True), min_landmarks=2,
        ),
        retry_point=relocate,
        initial_delay=1.2, interval=0.5, max_checks=4,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    ).confirmed


def open_mall_from_lobby(context: Context, prefix: str) -> tuple[bool, str]:
    """Open the left navigation drawer, read UID, and enter '商城'."""
    img, entries = open_drawer(context, prefix)
    if img is None:
        return False, ""

    uid = read_drawer_uid(context, prefix, img)
    entered = enter_mall_from_open_drawer(context, prefix, entries)
    return entered, uid


def select_mall_tab(
    context: Context,
    prefix: str,
    keywords: tuple[str, ...],
    *,
    drag_left_if_missing: bool = True,
) -> tuple[bool, Any | None, dict[str, Any] | None]:
    """Select a tab along the Mall top bar, swiping left if hidden off-screen."""
    matched_entry: dict[str, Any] | None = None
    supply = keywords == ("无垠补给",)
    # A previous visit can leave the bar at its rightmost end. On a supply
    # lookup also inspect the opposite end without guessing a fixed button.
    moves = ["left", "left", "right", "right"] if supply else ["left", "left"]
    if not drag_left_if_missing:
        moves = []
    for step in range(len(moves) + 1):
        img = safe_screencap(context)
        if img is None:
            return False, None, None
        if supply:
            bar_entries = ocr_roi(context, img, f"{prefix}Bar{step}", MALL_TOP_BAR_ROI, include_score=True)
            matched_entry = find_supply_tab_entry(bar_entries)
            if matched_entry is None:
                matched_entry = find_supply_tab_entry(
                    ocr_roi(context, img, f"{prefix}WideBar{step}", MALL_WIDE_BAR_ROI, include_score=True)
                )
        else:
            bar_entries = ocr_roi(context, img, f"{prefix}Bar{step}", MALL_TOP_BAR_ROI)
            matched_entry = find_mall_tab_entry(bar_entries, keywords)
        if matched_entry is not None:
            break
        if step >= len(moves):
            return False, img, None
        x1, y1, x2, y2 = MALL_TOP_BAR_SWIPE_LEFT
        if moves[step] == "right":
            x1, x2 = x2, x1
        if not swipe_points(
            context,
            f"{prefix}SwipeBar{step}",
            (x1, y1),
            (x2, y2),
            duration=450,
            end_hold=120,
        ):
            return False, None, None
        if not sleep_with_stop(context, 0.65):
            return False, None, None

    if matched_entry is None:
        return False, None, None
    tap_pt = _entry_center(matched_entry)
    if tap_pt is None:
        return False, None, None
    if not tap_point(context, f"{prefix}TapTab", tap_pt):
        return False, None, None
    if not sleep_with_stop(context, 1.1):
        return False, None, None
    fresh_img = safe_screencap(context)
    return fresh_img is not None, fresh_img, matched_entry


def enter_current_city_chamber_exchange(context: Context, prefix: str) -> tuple[bool, str]:
    """Enter '当前城市 -> 商会 -> 里程点数兑换' from the train lobby.

    Returns ``(True, 'ok')`` on success or ``(False, reason)`` when docked outside a city or missing '商会'.
    """
    if not return_to_lobby(context, f"{prefix}ToLobby"):
        return False, "lobby_unverified"

    img = safe_screencap(context)
    if img is None:
        return False, "stopped"

    visit_entries = ocr_roi(context, img, f"{prefix}VisitCity", LOBBY_VISIT_CITY_ROI)
    visit_pt: tuple[int, int] | None = None
    for entry in visit_entries:
        if not isinstance(entry, dict):
            continue
        if "访问城市" in _clean_text(entry.get("text")):
            visit_pt = _entry_center(entry)
            if visit_pt is not None:
                break
    if visit_pt is None:
        return False, "not_at_city"

    if not tap_point(context, f"{prefix}TapVisitCity", visit_pt):
        return False, "stopped"

    city_seen = False

    def _find_chamber(frame: Any, idx: int) -> tuple[int, int] | None:
        nonlocal city_seen
        entries = ocr_roi(context, frame, f"{prefix}City{idx}", CITY_LANDMARKS_ROI, include_score=True)
        landmarks = False
        targets = set()
        for entry in entries:
            if not isinstance(entry, dict) or not trusted_entry(entry, min_score=.75):
                continue
            text = _clean_text(entry.get("text"))
            if any(kw in text for kw in ("交易所", "铁安局", "市政厅")):
                landmarks = True
            if text != "商会":
                continue
            center = _entry_center(entry)
            if center is None or not (0 <= center[0] < 1280 and 24 <= center[1] < 680):
                continue
            target_y = center[1] + 55
            box = entry.get("box")
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                try:
                    target_y = int(box[1]) + int(box[3]) + 55
                except (TypeError, ValueError):
                    continue
            targets.add((center, min(680, target_y)))
        city_seen |= landmarks
        if len(targets) != 1:
            return None
        (x, y), target_y = targets.pop()
        # A label in the newly exposed toolbar band needs a city landmark
        # from this same frame. Never tap a fragment, quest, or old position.
        if y <= 60 and not landmarks:
            return None
        city_seen = True
        return x, target_y

    _city_img, chamber_pt, aborted = poll_screen(
        context,
        _find_chamber,
        initial_delay=1.3,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, "stopped"
    if not city_seen:
        return_to_lobby(context, f"{prefix}CityMissBack")
        return False, "city_unverified"
    if chamber_pt is None:
        return_to_lobby(context, f"{prefix}NoChamberBack")
        return False, "no_chamber"

    if not tap_point(context, f"{prefix}TapChamberNpc", chamber_pt):
        return False, "stopped"

    def _find_exchange_menu(frame: Any, tag: str) -> tuple[int, int] | None:
        menu_entries = ocr_roi(context, frame, tag, CHAMBER_MENU_ROI, include_score=True)
        return _mileage_menu_point(menu_entries)

    # Cold loads can leave the menu completely blank for all four original
    # captures. Only the actual entry authorizes a tap, never the elapsed time.
    _menu_img, exch_pt, aborted = poll_screen(
        context,
        lambda frame, idx: _find_exchange_menu(frame, f"{prefix}ChamberMenu{idx}"),
        initial_delay=1.1,
        interval=0.65,
        max_checks=14,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, "stopped"
    if exch_pt is None:
        print("[AutoShop] 等待商会菜单超时，未确认里程点数兑换入口。", flush=True)
        return_to_lobby(context, f"{prefix}NoExchangeMenuBack")
        return False, "exchange_open_failed"

    if not sleep_with_stop(context, 0.25):
        return False, "stopped"

    # The click effect may obscure only one crop. Keep the list read from
    # the *same* final frame, never a location from an earlier observation.
    wide_frame = None
    wide_entries: list[dict[str, Any]] = []

    def _check_exchange_open(frame: Any, tag: str) -> bool | None:
        nonlocal wide_frame, wide_entries
        wide_frame, wide_entries = None, []
        title_entries = ocr_roi(context, frame, f"{tag}Title", EXCHANGE_TITLE_ROI)
        texts = [_exchange_text(e.get("text")) for e in title_entries if isinstance(e, dict)]
        if any("里程点数兑换" in t or "EXCHANGE" in t for t in texts):
            return True
        list_entries = ocr_roi(context, frame, f"{tag}List", EXCHANGE_LIST_ROI, include_score=True)
        wide_frame, wide_entries = frame, list_entries
        list_texts = [_exchange_text(e.get("text")) for e in list_entries if isinstance(e, dict)]
        if any(marker in t for t in list_texts for marker in _EXCHANGE_LIST_MARKERS):
            return True
        return None

    def retry_menu(frame: Any) -> tuple[int, int] | None:
        narrow = ocr_roi(context, frame, f"{prefix}ChamberMenuRetry", CHAMBER_MENU_ROI, include_score=True)
        return _mileage_retry_point(narrow, wide_entries if frame is wide_frame else [])

    result = navigate(
        context, f"{prefix}Mileage", exch_pt,
        send=lambda pt, attempt: tap_point(context, f"{prefix}TapMileageExchange{attempt or ''}", pt),
        detect=lambda frame, attempt, idx: _check_exchange_open(
            frame, f"{prefix}ExchR1_{idx}" if attempt else f"{prefix}Exch{idx}",
        ),
        retry_point=retry_menu,
        initial_delay=1.0, interval=0.45, max_checks=3,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if result.state == "aborted":
        return False, "stopped"
    if result.confirmed:
        return True, "ok"

    return_to_lobby(context, f"{prefix}ExchTimeoutBack")
    return False, "exchange_open_failed"
