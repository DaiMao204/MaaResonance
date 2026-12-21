"""Shared Lobby, Drawer, and Reward Popup navigation helpers."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from maa.context import Context

from agent.utils.action_helpers import ocr_roi, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.navigation import navigate
from maa_resonance.logic.daily_routine import (
    ACTIVITY_TOP_TABS_ROI,
    DISPATCH_REPORT_BTN_ROI,
    DISPATCH_REPORT_TITLE_ROI,
    DRAWER_CLOSE_POINT,
    DRAWER_GRID_ROI,
    DRAWER_IDENT_ROI,
    LOBBY_AVATAR_POINT,
    LOBBY_BOTTOM_RIGHT_ROI,
    LOBBY_RIGHT_MID_ROI,
    REWARD_POPUP_DISMISS_POINT,
    REWARD_POPUP_HINT_ROI,
    REWARD_POPUP_TITLE_ROI,
    TOP_BACK_POINT,
    TOP_HOME_POINT,
    find_dispatch_report_action_point,
    has_reward_popup_entries,
    images_differ_in_roi,
    is_dimmed_lobby,
    is_dispatch_report_entries,
    is_drawer_entries,
    is_lobby_entries,
    is_top_back_button_visible,
    is_top_home_button_visible,
)
from maa_resonance.logic.numeric_ocr import entry_score
from maa_resonance.logic.page_evidence import landmarks


_RETURN_WAITS = 16


def is_stopping(context: Context) -> bool:
    """Return True when the current MaaFramework tasker is stopping."""
    tasker = getattr(context, "tasker", None)
    return getattr(tasker, "stopping", False) is True


def dismiss_reward_popup_if_present(
    context: Context,
    prefix: str,
    image: Any = None,
    *,
    max_taps: int = 2,
    dismiss_point: tuple[int, int] = REWARD_POPUP_DISMISS_POINT,
) -> bool:
    """Dismiss '获得物品' reward overlay if visible. Require a frame without the overlay."""
    for idx in range(max_taps + 1):
        cur_img = image if (idx == 0 and image is not None) else safe_screencap(context)
        if cur_img is None or is_stopping(context):
            return False
        title_entries = ocr_roi(context, cur_img, f"{prefix}RewardTitle{idx}", REWARD_POPUP_TITLE_ROI)
        hint_entries = ocr_roi(context, cur_img, f"{prefix}RewardHint{idx}", REWARD_POPUP_HINT_ROI)
        if not has_reward_popup_entries(title_entries, hint_entries):
            return True
        if idx == max_taps or not tap_point(context, f"{prefix}RewardDismiss{idx}", dismiss_point):
            return False
        if not sleep_with_stop(context, 0.55):
            return False
    return False


def is_lobby(context: Context, prefix: str, image: Any) -> bool:
    """Return True when the train lobby screen is visible."""
    bottom_entries = ocr_roi(context, image, f"{prefix}LobbyBot", LOBBY_BOTTOM_RIGHT_ROI, include_score=True)
    if is_lobby_entries(bottom_entries, min_landmarks=2):
        return True
    mid_entries = ocr_roi(context, image, f"{prefix}LobbyMid", LOBBY_RIGHT_MID_ROI, include_score=True)
    return is_lobby_entries(bottom_entries, mid_entries, min_landmarks=2)


def is_drawer(context: Context, prefix: str, image: Any) -> tuple[bool, list[dict[str, Any]]]:
    """Return ``(is_open, combined_entries)`` for the left profile/navigation drawer."""
    ident_entries = ocr_roi(context, image, f"{prefix}DrawerIdent", DRAWER_IDENT_ROI, include_score=True)
    grid_entries = ocr_roi(context, image, f"{prefix}DrawerGrid", DRAWER_GRID_ROI, include_score=True)
    combined = ident_entries + grid_entries
    return is_drawer_entries(combined), combined


def unobstructed_lobby(context: Context, prefix: str, frame: Any) -> bool:
    if frame is None or is_drawer(context, prefix, frame)[0] or not is_lobby(context, prefix, frame):
        return False
    return not is_dimmed_lobby(frame) and not has_lobby_overlay(context, prefix, frame)


def has_lobby_overlay(context: Context, prefix: str, frame: Any) -> bool:
    return has_reward_popup_entries(
        ocr_roi(context, frame, f"{prefix}RewardTitle", REWARD_POPUP_TITLE_ROI),
        ocr_roi(context, frame, f"{prefix}RewardHint", REWARD_POPUP_HINT_ROI),
    ) or is_dispatch_report_entries(ocr_roi(context, frame, f"{prefix}Report", DISPATCH_REPORT_TITLE_ROI))


def can_tap_lobby(context: Context, prefix: str) -> bool:
    return unobstructed_lobby(context, prefix, safe_screencap(context))


def _manual_after_transition(context: Context, prefix: str, frame: Any) -> bool:
    """Home shares its location with the lobby shortcut to the manual."""
    if not is_top_back_button_visible(frame) or not is_top_home_button_visible(frame):
        return False
    tabs = ocr_roi(context, frame, f"{prefix}ManualTabs", ACTIVITY_TOP_TABS_ROI, include_score=True)
    trusted = [e for e in tabs if (entry_score(e, require_score=True) or 0) >= 0.75]
    return landmarks(trusted, ACTIVITY_TOP_TABS_ROI, (
        ("导航手册",), ("每日活跃", "行动汇总", "拼单单"),
    )) == {0, 1}


def return_to_lobby(
    context: Context,
    prefix: str,
    max_steps: int = 6,
    *,
    dismiss_point: tuple[int, int] = REWARD_POPUP_DISMISS_POINT,
    back_from: Callable[[Context, str, Any], bool] | None = None,
) -> bool:
    """Return to the lobby, optionally requiring a recognized page for Home or Back."""
    last_action: str | None = None
    transitions = waits = 0
    home_pending = saw_mask = manual_closed = False
    for step in range(max_steps + 2 + _RETURN_WAITS):
        if is_stopping(context):
            return False
        exhausted = step - transitions - waits >= max_steps
        if exhausted and not (home_pending or saw_mask):
            break
        img = safe_screencap(context)
        if img is None or is_stopping(context):
            return False
        if exhausted:
            if unobstructed_lobby(context, f"{prefix}Ret{step}", img):
                return True
            if waits >= _RETURN_WAITS or not sleep_with_stop(context, 0.35):
                return False
            waits += 1
            continue

        reward_title = ocr_roi(context, img, f"{prefix}RetRewardT{step}", REWARD_POPUP_TITLE_ROI)
        reward_hint = ocr_roi(context, img, f"{prefix}RetRewardH{step}", REWARD_POPUP_HINT_ROI)
        if has_reward_popup_entries(reward_title, reward_hint):
            if not tap_point(context, f"{prefix}RetRewardTap{step}", dismiss_point):
                return False
            last_action = "reward"
            if not sleep_with_stop(context, 0.55):
                return False
            continue

        report_title = ocr_roi(context, img, f"{prefix}RetDispRep{step}", DISPATCH_REPORT_TITLE_ROI)
        if is_dispatch_report_entries(report_title):
            btn_entries = ocr_roi(context, img, f"{prefix}RetDispBtn{step}", DISPATCH_REPORT_BTN_ROI)
            close_pt = find_dispatch_report_action_point(btn_entries, reassign=False) or (501, 640)
            if not tap_point(context, f"{prefix}RetDispClose{step}", close_pt):
                return False
            last_action = "dispatch_report"
            if not sleep_with_stop(context, 0.7):
                return False
            continue

        # Both overlays and the drawer leave controls on the underlying page visible.
        drawer_open, drawer_entries = is_drawer(context, f"{prefix}Ret{step}", img)
        if drawer_open:
            if not tap_point(context, f"{prefix}CloseDrawer{step}", DRAWER_CLOSE_POINT):
                return False
            last_action = "drawer"
            if not sleep_with_stop(context, 0.75):
                return False
            continue
        lobby = is_lobby(context, f"{prefix}Ret{step}", img)
        if lobby:
            if not is_dimmed_lobby(img):
                return True
            saw_mask = True
        # Old stage controls can remain visible for several seconds. Never
        # alternate Home and Back while the previous Home is in flight.
        if home_pending or saw_mask:
            if (saw_mask and not manual_closed and not lobby
                    and _manual_after_transition(context, f"{prefix}Ret{step}", img)):
                manual_closed = True
            else:
                if waits >= _RETURN_WAITS or not sleep_with_stop(context, 0.35):
                    return False
                waits += 1
                continue
        # Closing the profile can leave a blank frame before the lobby or
        # an underlying page appears. Never send Back into that transition.
        if last_action in ("drawer", "back") and not (drawer_entries or reward_title or reward_hint or report_title):
            if transitions >= 2 or not sleep_with_stop(context, 0.35):
                return False
            transitions += 1
            continue
        if back_from is not None and not back_from(context, f"{prefix}BackCheck{step}", img):
            return False
        use_home = is_top_home_button_visible(img)
        tap_pt = TOP_HOME_POINT if use_home else TOP_BACK_POINT
        last_action = "home" if use_home else "back"
        if not tap_point(context, f"{prefix}Nav{step}", tap_pt):
            return False
        home_pending = use_home
        if not sleep_with_stop(context, 1.05):
            return False

    return can_tap_lobby(context, f"{prefix}RetFinal")


def _settle_drawer(
    context: Context,
    prefix: str,
    img: Any,
    entries: list[dict[str, Any]],
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Wait until the left drawer finishes sliding in, then re-OCR settled tile coordinates."""
    ever_moved = False
    for _ in range(3):
        if not sleep_with_stop(context, 0.25):
            return None, []
        next_img = safe_screencap(context)
        if next_img is None:
            return None, []
        moved = images_differ_in_roi(img, next_img, DRAWER_GRID_ROI, threshold=4.0)
        ever_moved = ever_moved or moved
        img = next_img
        if not moved:
            break
    if ever_moved:
        drawer_open, fresh_entries = is_drawer(context, f"{prefix}Settled", img)
        if drawer_open:
            return img, fresh_entries
        return None, []
    return img, entries


def _recover_drawer_frame(context: Context, prefix: str, frame: Any) -> Any | None:
    """A daily reset can interrupt the avatar tap. Only close known blank-area overlays."""
    previous = None
    # PC can show calendar -> items -> updated calendar, MuMu items -> calendar.
    for idx in range(4):
        if frame is None or is_stopping(context):
            return None
        tag = f"{prefix}Reset{idx}"
        title = ocr_roi(context, frame, f"{tag}Title", REWARD_POPUP_TITLE_ROI, include_score=True)
        hint = ocr_roi(context, frame, f"{tag}Hint", REWARD_POPUP_HINT_ROI, include_score=True)
        report = ocr_roi(context, frame, f"{tag}Report", DISPATCH_REPORT_TITLE_ROI)
        if is_dispatch_report_entries(report):
            return None
        labels = {"".join(str(e.get("text") or "").split()) for e in title + hint}
        if any(word in text for word in ("购买", "支付", "确认", "取消", "提示") for text in labels):
            return None
        if not any(word in text for word in ("获得物", "得物品", "累计签到", "空白", "奖励") for text in labels):
            return frame
        # An exit hint alone is shared by many dialogs. Both fields must be
        # independently readable on this exact capture before pressing blank space.
        def trusted_labels(rows: list[dict[str, Any]]) -> set[str]:
            return {"".join(str(e.get("text") or "").split()) for e in rows
                    if (entry_score(e, require_score=True) or 0) >= 0.75}

        known = trusted_labels(title) & {"获得物品", "本月累计签到"}
        if idx == 3 or len(known) != 1 or "触碰空白区域退出" not in trusted_labels(hint):
            return None
        kind = known.pop()
        if kind == previous or is_stopping(context) or not tap_point(context, f"{tag}Dismiss", REWARD_POPUP_DISMISS_POINT):
            return None
        previous = kind
        if not sleep_with_stop(context, 0.55):
            return None
        frame = safe_screencap(context)
    return None


def open_drawer(
    context: Context, prefix: str, *, back_from: Callable[[Context, str, Any], bool] | None = None,
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Ensure the left navigation drawer is open and return ``(image, entries)``."""
    img = safe_screencap(context)
    if img is None:
        return None, []

    drawer_open, entries = is_drawer(context, f"{prefix}Init", img)
    if drawer_open:
        return _settle_drawer(context, f"{prefix}Init", img, entries)

    if not return_to_lobby(context, f"{prefix}ToLobby", back_from=back_from):
        return None, []
    if back_from is not None and not can_tap_lobby(context, f"{prefix}BeforeAvatar0"):
        return None, []

    def check(frame: Any, attempt: int, idx: int) -> list[dict[str, Any]] | None:
        tag = f"{prefix}Check{attempt}_{idx}" if idx else f"{prefix}Check{attempt}"
        opened, current = is_drawer(context, tag, frame)
        return current if opened and not has_lobby_overlay(context, tag, frame) else None

    result = navigate(
        context, f"{prefix}Drawer", LOBBY_AVATAR_POINT,
        send=lambda pt, attempt: tap_point(context, f"{prefix}OpenDrawer{attempt}", pt),
        detect=check,
        retry_point=lambda frame: LOBBY_AVATAR_POINT if unobstructed_lobby(context, f"{prefix}BeforeAvatar1", frame) else None,
        recover_frame=lambda frame: _recover_drawer_frame(context, prefix, frame),
        # A slow avatar transition can hide both screens for over five seconds.
        # Stop on the first verified drawer. Only a fresh lobby permits a retry.
        initial_delay=0.95, interval=0.45, max_checks=16,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if not result.confirmed:
        return None, []
    return _settle_drawer(context, f"{prefix}Check{result.attempts - 1}", result.frame, result.value)
