"""Shared Activity Hub (活动中心) navigation helpers."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from maa.context import Context

from agent.utils.action_helpers import ocr_roi, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import can_tap_lobby, open_drawer, return_to_lobby, unobstructed_lobby
from agent.utils.navigation import navigate
from maa_resonance.logic.activity_hub import (
    ACTIVITY_HUB_SCROLL_SWIPE,
    ACTIVITY_HUB_SIDEBAR_ROI,
    LOBBY_ACTIVITY_ICON_POINT,
    find_activity_card,
    find_activity_category_point,
    has_activity_card_red_dot,
    is_activity_hub_entries,
    is_category_expanded,
)
from maa_resonance.logic.daily_routine import find_drawer_entry_point


# The lobby can remain visible until the activity sidebar has fully loaded.
# The emulator first showed two verified categories on observation ten.
_HUB_CHECKS = 10


def open_activity_hub(
    context: Context, prefix: str, *, back_from: Callable[[Context, str, Any], bool] | None = None,
) -> bool:
    """Navigate to the Activity Hub sidebar screen from anywhere."""
    img = safe_screencap(context)
    if img is None:
        return False

    sidebar_entries = ocr_roi(context, img, f"{prefix}HubCheckInit", ACTIVITY_HUB_SIDEBAR_ROI, include_score=True)
    if is_activity_hub_entries(sidebar_entries):
        return True

    if not return_to_lobby(context, f"{prefix}ToLobby", back_from=back_from):
        return False
    if back_from is not None and not can_tap_lobby(context, f"{prefix}BeforeActivity0"):
        return False

    def hub(frame: Any, attempt: int, idx: int) -> bool:
        return is_activity_hub_entries(
            ocr_roi(context, frame, f"{prefix}HubCheck{attempt}_{idx}", ACTIVITY_HUB_SIDEBAR_ROI, include_score=True)
        )

    def source(frame: Any) -> tuple[int, int] | None:
        return LOBBY_ACTIVITY_ICON_POINT if unobstructed_lobby(context, f"{prefix}HubSource", frame) else None

    result = navigate(
        context, f"{prefix}Activity", LOBBY_ACTIVITY_ICON_POINT,
        send=lambda pt, attempt: tap_point(context, f"{prefix}LobbyActivity{attempt}", pt),
        detect=hub, retry_point=source,
        initial_delay=1.1, interval=0.5, max_checks=_HUB_CHECKS,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if result.confirmed:
        return True
    if result.state == "aborted" or source(result.frame) is None:
        return False

    drawer_img, drawer_entries = open_drawer(context, f"{prefix}FallbackDrawer", back_from=back_from)
    if drawer_img is None:
        return False
    act_pt = find_drawer_entry_point(drawer_entries, ("活动",))
    if act_pt is None:
        return False
    return navigate(
        context, f"{prefix}DrawerActivity", act_pt,
        send=lambda pt, _: tap_point(context, f"{prefix}DrawerActivity", pt),
        detect=hub, initial_delay=1.1, interval=0.5, max_checks=_HUB_CHECKS,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    ).confirmed


def select_activity_tab(
    context: Context,
    prefix: str,
    category: str,
    tab_keywords: tuple[str, ...],
    *,
    check_red_dot: bool = False,
) -> tuple[bool, bool]:
    """Open ``category`` in the Activity Hub sidebar and select the matching card.

    Returns ``(entered, had_red_dot)``.
    """
    for attempt in range(3):
        img = safe_screencap(context)
        if img is None:
            return False, False
        sidebar_entries = ocr_roi(context, img, f"{prefix}Sidebar{attempt}", ACTIVITY_HUB_SIDEBAR_ROI, include_score=True)
        if not is_activity_hub_entries(sidebar_entries):
            return False, False

        if not is_category_expanded(sidebar_entries, category):
            cat_pt = find_activity_category_point(sidebar_entries, category)
            if cat_pt is not None:
                if not tap_point(context, f"{prefix}Expand{attempt}", cat_pt):
                    return False, False
                if not sleep_with_stop(context, 0.9):
                    return False, False
                img = safe_screencap(context)
                if img is None:
                    return False, False
                sidebar_entries = ocr_roi(context, img, f"{prefix}SidebarAfterExp{attempt}", ACTIVITY_HUB_SIDEBAR_ROI, include_score=True)

        card = find_activity_card(sidebar_entries, tab_keywords)
        if card is not None:
            had_red_dot = has_activity_card_red_dot(img, card["label_cy"]) if check_red_dot else False
            if not tap_point(context, f"{prefix}SelectCard", card["tap_point"]):
                return False, False
            if not sleep_with_stop(context, 1.15):
                return False, False
            return True, had_red_dot

        if attempt < 2:
            x1, y1, x2, y2 = ACTIVITY_HUB_SCROLL_SWIPE
            if not swipe_points(
                context,
                f"{prefix}Scroll{attempt}",
                (x1, y1),
                (x2, y2),
                duration=360,
                end_hold=150,
            ):
                return False, False
            if not sleep_with_stop(context, 0.55):
                return False, False

    return False, False
