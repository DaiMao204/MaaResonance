"""Custom MaaFramework actions for Auto Daily (自动日常)."""
from __future__ import annotations

import re
from typing import Any, Callable

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.utils.action_helpers import ocr_roi, parse_action_param, poll_screen, swipe_points, tap_point
from agent.utils.activity_hub_nav import open_activity_hub
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.mall_nav import open_mall_from_lobby, select_mall_tab
from agent.utils.navigation import navigate
from agent.utils.network_guard import retry_on_network_restart
from agent.utils.lobby_nav import (
    dismiss_reward_popup_if_present as _shared_dismiss_reward_popup,
    has_lobby_overlay,
    is_drawer as _shared_is_drawer,
    is_lobby as _shared_is_lobby,
    is_stopping as _shared_is_stopping,
    open_drawer as _shared_open_drawer,
    return_to_lobby as _shared_return_to_lobby,
)
from maa_resonance.logic.activity_hub import (
    ACTIVITY_HUB_SCROLL_SWIPE,
    ACTIVITY_HUB_SIDEBAR_ROI,
    find_activity_cards,
    find_activity_category_point,
    has_activity_card_red_dot,
    is_activity_hub_entries,
    is_category_expanded,
    list_category_card_labels,
)
from maa_resonance.logic.consumption_ocr import trusted_entry
from maa_resonance.logic.daily_routine import (
    ACTIVITY_CARD_BOTTOM_ROI,
    ACTIVITY_CHEST_MILESTONES,
    ACTIVITY_CHEST_XS,
    ACTIVITY_MILESTONE_LABEL_ROI,
    ACTIVITY_SCORE_ROI,
    ACTIVITY_TOP_TABS_ROI,
    CHECKIN_CARDS_ROI,
    CHECKIN_GENERIC_BTN_ROI,
    CHECKIN_HEADER_ROI,
    CHECKIN_RIBBON_DAY_ROI,
    CHECKIN_RIBBON_STATUS_ROI,
    CHECKIN_RIBBON_SWIPE_LEFT,
    DISPATCH_CARD_STRIP_ROI,
    DISPATCH_CLAIM_BTN_ROI,
    DISPATCH_HEADER_ROI,
    DISPATCH_REPORT_BTN_ROI,
    DISPATCH_REPORT_TITLE_ROI,
    DRAWER_CLOSE_POINT,
    DRAWER_FRIEND_ICON_POINT,
    DRAWER_GRID_ROI,
    DRAWER_IDENT_ROI,
    DRAWER_MAIL_ICON_POINT,
    ETERNAL_SUPPLY_GRID_ROI,
    ETERNAL_SUPPLY_HEADER_ROI,
    ETERNAL_SUPPLY_STATUS_ROI,
    FRIEND_NAV_ROI,
    FRIEND_SUPPORT_COIN_ROI,
    LOBBY_AVATAR_POINT,
    LOBBY_BOTTOM_RIGHT_ROI,
    LOBBY_REVENUE_PILL_POINT,
    LOBBY_REVENUE_PILL_ROI,
    LOBBY_RIGHT_MID_ROI,
    MAIL_BOTTOM_ROI,
    MAIL_CLAIM_ALL_ROI,
    MAIL_STATUS_ROI,
    PASS_BOTTOM_TABS_ROI,
    PASS_CLAIM_ALL_ROI,
    PASS_HEADER_ROI,
    PASS_SIDEBAR_ROI,
    PASS_SLOT_POINTS,
    PASS_TASK_SUBTABS_ROI,
    PASS_TITLE_ROI,
    REVENUE_ALL_PLAYERS_TAB_FALLBACK,
    REVENUE_BOTTOM_TABS_ROI,
    REVENUE_LIKE_BADGE_ROI,
    REVENUE_LIMIT_TOAST_ROI,
    REVENUE_LIST_SWIPE,
    REVENUE_RANKING_STAMP_ALT_POINT,
    REVENUE_RANKING_STAMP_POINT,
    REVENUE_REPORT_TITLE_ROI,
    REVENUE_STAMP_ROI,
    REWARD_POPUP_DISMISS_POINT,
    REWARD_POPUP_HINT_ROI,
    REWARD_POPUP_TITLE_ROI,
    REWARD_POPUP_TOP_SAFE_POINT,
    TOP_BACK_POINT,
    TOP_HOME_POINT,
    dispatch_reassignment_state,
    dispatch_team_count,
    drawer_mail_badge,
    find_all_players_tab_point,
    PassTab,
    battle_pass_claim_state,
    read_battle_pass_tab,
    find_battle_pass_sidebar_cards,
    classify_activity_chest,
    find_claimable_activity_chests,
    find_completed_dispatch_card_point,
    find_daily_activity_claim_point,
    find_daily_activity_tab_point,
    find_dispatch_claim_button_point,
    find_dispatch_report_action_point,
    find_drawer_entry_point,
    find_eternal_supply_claim_point,
    checkin_claimed_at,
    first_checkin_day,
    find_friend_support_coin_point,
    find_generic_checkin_claim_point,
    find_lobby_revenue_pill_point,
    find_mail_claim_all_point,
    find_revenue_ranking_stamp_point,
    find_ribbon_checkin_claim_point,
    find_unliked_leaderboard_points,
    has_friend_support_coin_bubble,
    has_like_limit_toast,
    has_reward_popup_entries,
    images_differ_in_roi,
    is_all_players_tab_selected,
    is_battle_pass_screen_entries,
    is_battle_pass_title_visited,
    selected_battle_pass_tab,
    is_daily_activity_tab_active,
    is_dispatch_report_entries,
    is_dispatch_screen_entries,
    is_drawer_entries,
    is_eternal_supply_page_entries,
    is_event_checkin_first_card_highlighted,
    is_event_checkin_screen_entries,
    is_friend_card_screen_entries,
    is_lobby_entries,
    is_mail_screen_entries,
    is_revenue_ranking_entries,
    is_revenue_report_entries,
    is_ribbon_checkin_screen_entries,
    is_tiger_wealth_ranking_entries,
    is_top_home_button_visible,
    like_counter_ready,
    mail_attachment_state,
    parse_battle_pass_title,
    parse_daily_activity_score,
    parse_like_progress,
    parse_ribbon_checkin_columns,
    reward_overlay_state,
    should_scroll_ribbon_checkin_right,
    supply_slot,
    supply_tab_absent,
    MALL_WIDE_BAR_ROI,
    supply_statuses,
)


def _is_stopping(context: Context) -> bool:
    return _shared_is_stopping(context)


def _parse_param(raw: Any) -> dict[str, Any]:
    return parse_action_param(raw)


def _ocr_roi(
    context: Context,
    image: Any,
    node_name: str,
    roi: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    if roi in (CHECKIN_HEADER_ROI, CHECKIN_CARDS_ROI, CHECKIN_RIBBON_DAY_ROI, CHECKIN_RIBBON_STATUS_ROI,
               CHECKIN_GENERIC_BTN_ROI, REVENUE_LIMIT_TOAST_ROI):
        return [e for e in ocr_roi(context, image, node_name, roi, include_score=True) if trusted_entry(e)]
    if roi in (REVENUE_LIKE_BADGE_ROI,
               PASS_TITLE_ROI, PASS_BOTTOM_TABS_ROI, PASS_TASK_SUBTABS_ROI, PASS_HEADER_ROI, PASS_CLAIM_ALL_ROI,
               MAIL_BOTTOM_ROI, MAIL_CLAIM_ALL_ROI, MAIL_STATUS_ROI,
               DISPATCH_HEADER_ROI, DISPATCH_CARD_STRIP_ROI, DISPATCH_CLAIM_BTN_ROI, DISPATCH_REPORT_BTN_ROI,
               MALL_WIDE_BAR_ROI, ETERNAL_SUPPLY_HEADER_ROI, ETERNAL_SUPPLY_GRID_ROI, ETERNAL_SUPPLY_STATUS_ROI,
               REWARD_POPUP_TITLE_ROI, REWARD_POPUP_HINT_ROI):
        return ocr_roi(context, image, node_name, roi, include_score=True)
    return ocr_roi(context, image, node_name, roi)


def _tap_point(context: Context, node_name: str, point: tuple[int, int]) -> bool:
    return tap_point(context, node_name, point)


def _poll_screen(
    context: Context,
    check_fn: Any,
    *,
    initial_delay: float = 1.0,
    interval: float = 0.5,
    max_checks: int = 5,
) -> tuple[Any | None, Any, bool]:
    return poll_screen(
        context,
        check_fn,
        initial_delay=initial_delay,
        interval=interval,
        max_checks=max_checks,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )


def _swipe_points(
    context: Context,
    node_name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration: int = 380,
) -> bool:
    return swipe_points(
        context,
        node_name,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        duration=duration,
        end_hold=150,
    )


def _dismiss_reward_popup_if_present(
    context: Context,
    prefix: str,
    image: Any = None,
    *,
    max_taps: int = 2,
    dismiss_point: tuple[int, int] = REWARD_POPUP_DISMISS_POINT,
) -> bool:
    """Dismiss '获得物品' reward overlay if visible. Require a frame without the overlay."""
    return _shared_dismiss_reward_popup(
        context,
        prefix,
        image,
        max_taps=max_taps,
        dismiss_point=dismiss_point,
    )


def _reward_overlay(context: Context, frame: Any, tag: str) -> str | None:
    title = _ocr_roi(context, frame, f"{tag}RewardTitle", REWARD_POPUP_TITLE_ROI)
    hint = _ocr_roi(context, frame, f"{tag}RewardHint", REWARD_POPUP_HINT_ROI)
    return reward_overlay_state(title, hint)


def _close_reward(context: Context, frame: Any, tag: str, kind: str) -> bool:
    if kind == "receipt":
        return _dismiss_reward_popup_if_present(context, tag, frame, dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
    # The shared popup helper requires the complete title. A partial title or
    # explicit exit hint only permits a tap outside the claim / purchase area.
    return _tap_point(context, f"{tag}Dismiss", REWARD_POPUP_TOP_SAFE_POINT) and sleep_with_stop(context, 0.55)


def _is_lobby(context: Context, prefix: str, image: Any) -> bool:
    return _shared_is_lobby(context, prefix, image)


def _is_drawer(context: Context, prefix: str, image: Any) -> tuple[bool, list[dict[str, Any]]]:
    return _shared_is_drawer(context, prefix, image)


def _return_to_lobby(
    context: Context,
    prefix: str,
    max_steps: int = 6,
    *,
    dismiss_point: tuple[int, int] = REWARD_POPUP_DISMISS_POINT,
) -> bool:
    """Navigate back to the train lobby from any subpage/drawer/modal."""
    return _shared_return_to_lobby(context, prefix, max_steps=max_steps, dismiss_point=dismiss_point)


@AgentServer.custom_action("daily_activity_return_to_lobby")
class DailyActivityReturnToLobbyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # This is the failure path. Restoring the lobby does not complete the activity.
        _return_to_lobby(context, argv.node_name, dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
        return False


@AgentServer.custom_action("daily_check_results")
class DailyCheckResultsAction(CustomAction):
    """Run the remaining checks after an error, then report the whole task accurately."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        start = context.get_node_data(argv.node_name.removesuffix("Complete") + "Start")
        if not start or not start.get("next"):
            return False
        # Read only this execution. A previous instance may have run the same step.
        results = {node.name: node.action for node in argv.task_detail.nodes if node.name}
        failed = []
        for ref in start["next"]:
            name = ref["name"] if isinstance(ref, dict) else ref
            if name == argv.node_name:
                continue
            step = context.get_node_data(name)
            if step and not step.get("enabled", True):
                continue
            action = results.get(name)
            if not action or not action.success:
                failed.append(name)
        if failed:
            print(f"[DailyRoutine] 未完成的步骤：{'、'.join(failed)}", flush=True)
            return False
        return not _is_stopping(context)


def _open_drawer(context: Context, prefix: str) -> tuple[Any | None, list[dict[str, Any]]]:
    """Ensure the left navigation drawer is open and return (image, entries)."""
    return _shared_open_drawer(context, prefix)


@AgentServer.custom_action("daily_routine_mail")
class DailyRoutineMailAction(CustomAction):
    """Check attachment state, then claim once if needed and check for a receipt."""

    def _check_claim(self, context: Context, prefix: str) -> bool:
        received = False
        for attempt in range(3):
            def inspect(frame: Any, index: int) -> str | None:
                tag = f"{prefix}After{attempt}_{index}"
                overlay = _reward_overlay(context, frame, tag)
                if overlay:
                    return overlay
                # Give a delayed receipt a chance to cover the old list.
                if attempt == 0 and index < 2:
                    return None
                if not is_mail_screen_entries(_ocr_roi(context, frame, f"{tag}Bottom", MAIL_BOTTOM_ROI)):
                    return None
                state = mail_attachment_state(_ocr_roi(context, frame, f"{tag}Rows", MAIL_STATUS_ROI))
                if state == "claimed" or (index >= 3 and state == "unknown" and received):
                    return state
                return None  # A pending list can remain visible until the receipt arrives.

            img, result, aborted = _poll_screen(
                context, inspect, initial_delay=0.7 if not attempt else 0.15, interval=0.4, max_checks=6,
            )
            if aborted or _is_stopping(context):
                return False
            if result in ("receipt", "overlay"):
                if attempt == 2 or not _close_reward(context, img, f"{prefix}Close{attempt}", result):
                    break
                if result == "receipt":
                    received = True
                    print("[DailyRoutine] 邮箱已确认「获得物品」回执。", flush=True)
                continue  # Always recapture the uncovered list.
            if result == "claimed":
                print("[DailyRoutine] 已复核四封可见邮件均显示已领取。", flush=True)
                return True
            if result == "unknown" and received:
                print("[DailyRoutine] 已检查邮箱，附件状态未能完整读取。", flush=True)
                return True
            break
        print("[DailyRoutine] 领取后未能确认邮箱附件已处理，未重复点击一键领取。", flush=True)
        return False

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Mail"
        img, _ = _open_drawer(context, prefix)
        if img is None:
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 未能打开个人抽屉，跳过邮箱领取。", flush=True)
            _return_to_lobby(context, f"{prefix}Abort")
            return CustomAction.RunResult(success=False)

        # The button stays bright even with all attachments claimed. Require
        # independent evidence from the drawer and all four visible rows to skip.
        badge = drawer_mail_badge(img)
        pending = badge is True
        mail_seen = False
        stable_controls = 0

        def inspect_mail(frame: Any, attempt: int, index: int) -> tuple[str, tuple[int, int] | None] | None:
            nonlocal pending, mail_seen, stable_controls
            tag = f"{attempt}_{index}"
            bottom = _ocr_roi(context, frame, f"{prefix}Bottom{tag}", MAIL_BOTTOM_ROI)
            if not is_mail_screen_entries(bottom):
                stable_controls = 0
                return None
            mail_seen = True
            rows = _ocr_roi(context, frame, f"{prefix}Rows{tag}", MAIL_STATUS_ROI)
            state = mail_attachment_state(rows)
            pending = pending or state == "pending"
            if state == "claimed" and badge is False and not pending:
                return "skip", None
            claim_pt = find_mail_claim_all_point(bottom) or find_mail_claim_all_point(
                _ocr_roi(context, frame, f"{prefix}ClaimBtn{tag}", MAIL_CLAIM_ALL_ROI)
            )
            # Loading frames must not count towards the partial-list fallback.
            # A generic claim button alone does not identify the mailbox.
            mail_evidence = state != "unknown" or any(
                isinstance(e, dict) and trusted_entry(e) and str(e.get("text", "")).strip() == label
                for entries, label in ((bottom, "删除已读"), (rows, "已领取")) for e in entries
            )
            stable_controls = stable_controls + 1 if claim_pt and mail_evidence else 0
            if stable_controls and (pending or state == "claimed" or stable_controls >= 3):
                return "claim", claim_pt
            return None

        def retry_mail(frame: Any) -> tuple[int, int] | None:
            if not mail_seen and _is_drawer(context, f"{prefix}RetryDrawer0", frame)[0]:
                return DRAWER_MAIL_ICON_POINT
            return None

        transition = navigate(
            context, prefix, DRAWER_MAIL_ICON_POINT,
            send=lambda point, attempt: _tap_point(context, f"{prefix}RailMail{attempt}", point),
            detect=inspect_mail, retry_point=retry_mail,
            initial_delay=1.0, interval=0.5, max_checks=6,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        if transition.state == "aborted" or _is_stopping(context):
            return CustomAction.RunResult(success=False)
        if not transition.confirmed:
            print("[DailyRoutine] 未能确认邮箱页面或「一键领取」按钮，未点击领取。", flush=True)
            _return_to_lobby(context, f"{prefix}Back")
            return CustomAction.RunResult(success=False)

        decision, claim_pt = transition.value
        if decision == "skip":
            print("[DailyRoutine] 邮箱无红点，四封可见邮件均已领取，跳过一键领取。", flush=True)
            returned = _return_to_lobby(context, f"{prefix}Done")
            return CustomAction.RunResult(success=returned and not _is_stopping(context))
        if not _tap_point(context, f"{prefix}ClaimAll", claim_pt):
            return CustomAction.RunResult(success=False)
        print("[DailyRoutine] 已点击邮箱「一键领取」，正在核对结果。", flush=True)
        checked = self._check_claim(context, prefix)
        if _is_stopping(context):
            return CustomAction.RunResult(success=False)
        returned = _return_to_lobby(context, f"{prefix}Done")
        return CustomAction.RunResult(success=checked and returned and not _is_stopping(context))



@AgentServer.custom_action("daily_routine_dispatch")
class DailyRoutineDispatchAction(CustomAction):
    """Claim completed Dispatch rewards and optionally click '再次委托'."""

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        params = _parse_param(getattr(argv, "custom_action_param", None))
        reassign = bool(params.get("reassign", True))
        prefix = f"{argv.node_name}_Dispatch"

        img, drawer_entries = _open_drawer(context, prefix)
        if img is None:
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 未能打开个人抽屉，跳过派遣委托。", flush=True)
            _return_to_lobby(context, f"{prefix}Abort")
            return CustomAction.RunResult(success=False)

        dispatch_pt = find_drawer_entry_point(drawer_entries, ("委托",)) or (269, 431)
        if not _tap_point(context, f"{prefix}OpenTile", dispatch_pt):
            return CustomAction.RunResult(success=False)

        last_header: list[dict[str, Any]] = []

        def _check_dispatch_open(frame: Any, idx: int) -> str | None:
            nonlocal last_header
            rep = _ocr_roi(context, frame, f"{prefix}InitReport{idx}", DISPATCH_REPORT_TITLE_ROI)
            if is_dispatch_report_entries(rep):
                return "report"
            hdr = _ocr_roi(context, frame, f"{prefix}InitHeader{idx}", DISPATCH_HEADER_ROI)
            if is_dispatch_screen_entries(hdr):
                last_header = hdr
                return "dispatch"
            return None

        pending_img, open_kind, aborted = _poll_screen(
            context,
            _check_dispatch_open,
            initial_delay=1.1,
            interval=0.5,
            max_checks=5,
        )
        if aborted:
            return CustomAction.RunResult(success=False)
        if not open_kind:
            print("[DailyRoutine] 未进入派遣委托界面，跳过。", flush=True)
            _return_to_lobby(context, f"{prefix}NotDispatch")
            return CustomAction.RunResult(success=False)

        def _unverified(reason: str) -> CustomAction.RunResult:
            print(f"[DailyRoutine] {reason}，未确认派遣处理完成。", flush=True)
            if not _is_stopping(context):
                _return_to_lobby(context, f"{prefix}Unverified")
            return CustomAction.RunResult(success=False)

        def _claim_point(frame: Any, tag: str) -> tuple[int, int] | None:
            entries = _ocr_roi(context, frame, f"{prefix}{tag}", DISPATCH_CLAIM_BTN_ROI)
            return find_dispatch_claim_button_point([e for e in entries if trusted_entry(e)])

        def _after_claim(frame: Any, idx: int) -> str | None:
            kind = _check_dispatch_open(frame, idx)
            if kind == "report":
                return kind
            # 部分领取会直接回列表。等待切页，不能在旧领取按钮上连续点击。
            if kind == "dispatch" and idx > 0 and not _claim_point(frame, f"AfterClaim{team}_{idx}"):
                return kind
            return None

        action_label = "再次委托" if reassign else "关闭"
        start_count = dispatch_team_count(last_header)
        processed = 0

        def _report_point(frame: Any, idx: int) -> tuple[int, int] | None:
            if idx and _check_dispatch_open(frame, idx) != "report":
                return None
            entries = _ocr_roi(context, frame, f"{prefix}ReportBtns{team}_{idx}", DISPATCH_REPORT_BTN_ROI)
            buttons = [e for e in entries if trusted_entry(e)
                       and re.sub(r"\s+", "", str(e.get("text"))) == action_label]
            return find_dispatch_report_action_point(buttons, reassign=reassign)

        # 当前委托队伍上限为三队。选择卡片、领取、处理报告和验证返回属于同一队。
        for team in range(3):
            if open_kind == "dispatch":
                claim_pt = _claim_point(pending_img, f"ClaimBtn{team}")
                if claim_pt is None:
                    strip = _ocr_roi(context, pending_img, f"{prefix}Strip{team}", DISPATCH_CARD_STRIP_ROI)
                    card_pt = find_completed_dispatch_card_point(strip)
                    if card_pt is None:
                        if team == 0:
                            print("[DailyRoutine] 派遣委托当前无可领取项，跳过。", flush=True)
                        break
                    if not _tap_point(context, f"{prefix}SelectCard{team}", card_pt):
                        return CustomAction.RunResult(success=False)
                    _, claim_pt, aborted = _poll_screen(
                        context,
                        lambda frame, idx: _claim_point(frame, f"ClaimRetry{team}_{idx}")
                        if _check_dispatch_open(frame, idx) == "dispatch" else None,
                        initial_delay=0.75, interval=0.4, max_checks=3,
                    )
                    if aborted:
                        return CustomAction.RunResult(success=False)
                    if not claim_pt:
                        return _unverified("已完成的委托卡片未显示领取奖励按钮")
                if not _tap_point(context, f"{prefix}Claim{team}", claim_pt):
                    return CustomAction.RunResult(success=False)
                pending_img, open_kind, aborted = _poll_screen(
                    context, _after_claim, initial_delay=1.15, interval=0.45, max_checks=3,
                )
                if aborted:
                    return CustomAction.RunResult(success=False)
                if not open_kind:
                    return _unverified("领取后仍未看到报告或更新后的派遣列表")
                if open_kind == "dispatch":
                    processed += 1
                    continue

            # 报告标题可能比按钮先出现，只点击实际读出的目标按钮。
            action_pt = _report_point(pending_img, 0)
            if action_pt is None:
                _, action_pt, aborted = _poll_screen(
                    context, lambda frame, idx: _report_point(frame, idx + 1),
                    initial_delay=0.4, interval=0.4, max_checks=2,
                )
                if aborted:
                    return CustomAction.RunResult(success=False)
                if not action_pt:
                    return _unverified("委托报告目标按钮未读清")
            if not _tap_point(context, f"{prefix}ReportAct{team}", action_pt):
                return CustomAction.RunResult(success=False)
            if not sleep_with_stop(context, 1.1):
                return CustomAction.RunResult(success=False)
            if not _dismiss_reward_popup_if_present(context, f"{prefix}ReportDismiss{team}"):
                return CustomAction.RunResult(success=False)
            pending_img, open_kind, aborted = _poll_screen(
                context, lambda frame, idx: "dispatch" if _check_dispatch_open(frame, idx) == "dispatch" else None,
                initial_delay=0, interval=0.45, max_checks=3,
            )
            if aborted:
                return CustomAction.RunResult(success=False)
            if not open_kind:
                return _unverified("委托报告操作后未回到派遣列表")
            processed += 1
            print(f"[DailyRoutine] 已点击「{action_label}」并返回派遣列表。", flush=True)

        if reassign and processed:
            # Another completed team can be selected immediately after a report.
            # Verify all teams together once the claim queue has drained.
            expected = max(processed, start_count[0] if start_count else 0)
            state = "unknown"

            def verify_active(frame: Any, idx: int) -> bool:
                nonlocal state
                if idx and _check_dispatch_open(frame, idx) != "dispatch":
                    return False
                buttons = _ocr_roi(context, frame, f"{prefix}VerifyButtons{idx}", DISPATCH_CLAIM_BTN_ROI)
                cards = _ocr_roi(context, frame, f"{prefix}VerifyCards{idx}", DISPATCH_CARD_STRIP_ROI)
                state = dispatch_reassignment_state(last_header, buttons, cards, expected=expected)
                return state == "active"

            if not verify_active(pending_img, 0):
                _, active, aborted = _poll_screen(
                    context, lambda frame, idx: verify_active(frame, idx + 1),
                    initial_delay=0.45, interval=0.45, max_checks=3,
                )
                if aborted:
                    return CustomAction.RunResult(success=False)
                if not active:
                    end_count = dispatch_team_count(last_header)
                    count_label = f"{end_count[0]}/{end_count[1]}" if end_count else "未读清"
                    reason = {"idle": "领取后重派未生效", "partial": "重派后队伍数不足",
                              "unclaimed": "仍有已完成的委托"}.get(state, "未确认重派后的计时或召回状态")
                    return _unverified(f"{reason}（当前 {count_label}，预期至少 {expected} 队）")
            print("[DailyRoutine] 已核对派遣队伍，确认委托正在进行。", flush=True)

        returned = _return_to_lobby(context, f"{prefix}Done")
        return CustomAction.RunResult(success=returned and not _is_stopping(context))



@AgentServer.custom_action("daily_routine_revenue_like")
class DailyRoutineRevenueLikeAction(CustomAction):
    """Open Revenue Leaderboard, switch to '全部玩家', and verify the displayed limit."""

    def _enter_revenue_screen(self, context: Context, prefix: str) -> Any | None:
        _return_to_lobby(context, f"{prefix}ToLobby")
        img = safe_screencap(context)
        if img is None:
            return None

        pill_entries = _ocr_roi(context, img, f"{prefix}LobbyPill", LOBBY_REVENUE_PILL_ROI)
        pill_pt = find_lobby_revenue_pill_point(pill_entries)
        if pill_pt is not None:
            if not _tap_point(context, f"{prefix}TapPill", pill_pt):
                return None
            img, matched, aborted = _poll_screen(
                context,
                lambda frame, idx: self._is_on_revenue_or_ranking(context, f"{prefix}CheckPill{idx}", frame),
                initial_delay=1.0,
                interval=0.5,
                max_checks=4,
            )
            if aborted:
                return None
            if matched:
                return img

        img, drawer_entries = _open_drawer(context, f"{prefix}FallbackDrawer")
        if img is None:
            return None
        rev_pt = find_drawer_entry_point(drawer_entries, ("营运总览", "运营总览")) or (383, 431)
        if not _tap_point(context, f"{prefix}TapDrawerRev", rev_pt):
            return None
        img, matched, aborted = _poll_screen(
            context,
            lambda frame, idx: self._is_on_revenue_or_ranking(context, f"{prefix}CheckDrawer{idx}", frame),
            initial_delay=1.0,
            interval=0.5,
            max_checks=4,
        )
        if aborted or not matched:
            return None
        return img

    def _is_on_revenue_or_ranking(self, context: Context, prefix: str, image: Any) -> bool:
        title_entries = _ocr_roi(context, image, f"{prefix}Title", REVENUE_REPORT_TITLE_ROI)
        bottom_entries = _ocr_roi(context, image, f"{prefix}Bot", REVENUE_BOTTOM_TABS_ROI)
        return (
            is_revenue_ranking_entries(title_entries, bottom_entries)
            or is_revenue_report_entries(title_entries, bottom_entries)
            or is_tiger_wealth_ranking_entries(title_entries)
        )

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_RevLike"
        img = self._enter_revenue_screen(context, prefix)
        if img is None:
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 未能进入营收报告/排行榜界面，跳过点赞。", flush=True)
            _return_to_lobby(context, f"{prefix}Abort")
            return CustomAction.RunResult(success=False)

        confirmed_ranking = False
        title_entries: list[dict[str, Any]] = []
        bottom_entries: list[dict[str, Any]] = []
        for attempt in range(2):
            title_entries = _ocr_roi(context, img, f"{prefix}RankCheckTitle{attempt}", REVENUE_REPORT_TITLE_ROI)
            bottom_entries = _ocr_roi(context, img, f"{prefix}RankCheckBot{attempt}", REVENUE_BOTTOM_TABS_ROI)
            if is_revenue_ranking_entries(title_entries, bottom_entries):
                confirmed_ranking = True
                break
            if attempt == 0:
                stamp_entries = _ocr_roi(context, img, f"{prefix}Stamp", REVENUE_STAMP_ROI)
                stamp_pt = find_revenue_ranking_stamp_point(stamp_entries) or REVENUE_RANKING_STAMP_POINT
            else:
                stamp_pt = REVENUE_RANKING_STAMP_ALT_POINT
            if not _tap_point(context, f"{prefix}ToRanking{attempt}", stamp_pt):
                return CustomAction.RunResult(success=False)

            def _check_ranking(frame: Any, idx: int, _att: int = attempt) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
                t_e = _ocr_roi(context, frame, f"{prefix}RankTitle{_att}_{idx}", REVENUE_REPORT_TITLE_ROI)
                b_e = _ocr_roi(context, frame, f"{prefix}RankBot{_att}_{idx}", REVENUE_BOTTOM_TABS_ROI)
                return (t_e, b_e) if is_revenue_ranking_entries(t_e, b_e) else None

            polled_img, matched_rank, aborted = _poll_screen(
                context,
                _check_ranking,
                initial_delay=1.0,
                interval=0.5,
                max_checks=4,
            )
            if aborted:
                return CustomAction.RunResult(success=False)
            if matched_rank is not None:
                img = polled_img
                title_entries, bottom_entries = matched_rank
                confirmed_ranking = True
                break
            img = polled_img

        if not confirmed_ranking:
            print("[DailyRoutine] 未确认进入营收排行榜，跳过点赞。", flush=True)
            _return_to_lobby(context, f"{prefix}NotRank")
            return CustomAction.RunResult(success=False)

        badge_entries = _ocr_roi(context, img, f"{prefix}InitBadge", REVENUE_LIKE_BADGE_ROI)
        progress = parse_like_progress(badge_entries)
        if _is_stopping(context):
            return CustomAction.RunResult(success=False)
        if progress is not None and progress[0] >= progress[1]:
            print(f"[DailyRoutine] 营收排行榜今日点赞已满（{progress[0]}/{progress[1]}），跳过。", flush=True)
            returned = _return_to_lobby(context, f"{prefix}AlreadyDone")
            return CustomAction.RunResult(success=returned and not _is_stopping(context))

        if not is_all_players_tab_selected(img):
            all_pt = find_all_players_tab_point(bottom_entries) or REVENUE_ALL_PLAYERS_TAB_FALLBACK
            if not _tap_point(context, f"{prefix}AllTab", all_pt):
                return CustomAction.RunResult(success=False)
            if not sleep_with_stop(context, 0.95):
                return CustomAction.RunResult(success=False)

        attempts_by_row: dict[int, int] = {}
        swipes = 0
        completed = False
        awaiting_like = False
        limit_seen = False
        checks = 4

        def observe(frame: Any, index: int) -> tuple[str, tuple[int, int] | None] | None:
            nonlocal limit_seen, advanced_at, reward_closed
            tag = f"{prefix}Check{step}_{index}"
            if _is_stopping(context):
                return "abort", None
            current = parse_like_progress(_ocr_roi(context, frame, f"{tag}Badge", REVENUE_LIKE_BADGE_ROI))
            if _is_stopping(context):
                return "abort", None
            toast = has_like_limit_toast(_ocr_roi(context, frame, f"{tag}Toast", REVENUE_LIMIT_TOAST_ROI))
            if _is_stopping(context):
                return "abort", None
            limit_seen = limit_seen or toast
            if current is None and toast:
                return "full", None

            # A late reward can cover the buttons while the badge is still legible.
            overlay = _reward_overlay(context, frame, tag) if awaiting_like or current is None else None
            if _is_stopping(context):
                return "abort", None
            if overlay:
                if reward_closed:
                    return None
                if overlay == "receipt":
                    closed = _dismiss_reward_popup_if_present(context, tag, frame, max_taps=1)
                else:
                    closed = _close_reward(context, frame, tag, overlay)
                if not closed or _is_stopping(context):
                    return "abort", None
                reward_closed = True
                return None
            if current is None:
                return None
            if not like_counter_ready(progress, current, pending=awaiting_like, limit_seen=limit_seen):
                if awaiting_like and (advanced_at is not None or current != progress):
                    return "conflict", None
                return None
            title = _ocr_roi(context, frame, f"{tag}Title", REVENUE_REPORT_TITLE_ROI)
            tabs = _ocr_roi(context, frame, f"{tag}Tabs", REVENUE_BOTTOM_TABS_ROI)
            if not is_revenue_ranking_entries(title, tabs):
                return None
            if current[0] == current[1]:
                return "full", current
            if not is_all_players_tab_selected(frame):
                return None
            # An increment can precede the reward by several frames. With no
            # popup, require a valid increment on both final observations.
            if awaiting_like and not reward_closed:
                stable = index == checks - 1 and advanced_at == index - 1
                advanced_at = index
                if not stable:
                    return None
            return "ready", current

        # At most four confirmed likes and two swipes. Keep the last check
        # observation-only, including when the final reward obscures the count.
        for step in range(8):
            advanced_at: int | None = None
            reward_closed = False
            img, status, aborted = _poll_screen(
                context, observe, initial_delay=0, interval=.35, max_checks=checks,
            )
            if aborted or _is_stopping(context) or (status and status[0] == "abort"):
                return CustomAction.RunResult(success=False)
            if not status or status[0] == "conflict":
                break
            result, progress = status
            if result == "full":
                evidence = f"{progress[0]}/{progress[1]}" if progress else "点赞数量已达上限"
                print(f"[DailyRoutine] 营收排行榜点赞完成（{evidence}）。", flush=True)
                completed = True
                break
            if step == 7:
                break
            awaiting_like = False
            candidates = [
                pt for pt in find_unliked_leaderboard_points(img) if attempts_by_row.get(pt[1], 0) < 2
            ]
            if candidates:
                target_pt = candidates[0]
                attempts_by_row[target_pt[1]] = attempts_by_row.get(target_pt[1], 0) + 1
                if not _tap_point(context, f"{prefix}Like{step}", target_pt):
                    return CustomAction.RunResult(success=False)
                if not sleep_with_stop(context, 0.9):
                    return CustomAction.RunResult(success=False)
                awaiting_like = True
                continue

            if swipes < 2:
                x1, y1, x2, y2 = REVENUE_LIST_SWIPE
                if not _swipe_points(context, f"{prefix}Scroll{step}", x1, y1, x2, y2):
                    return CustomAction.RunResult(success=False)
                if not sleep_with_stop(context, 0.65):
                    return CustomAction.RunResult(success=False)
                attempts_by_row.clear()
                swipes += 1
                continue

            break

        if not completed:
            print("[DailyRoutine] 未确认营收排行榜点赞达到上限，停止尝试。", flush=True)
        returned = _return_to_lobby(context, f"{prefix}Done")
        return CustomAction.RunResult(success=bool(completed) and returned and not _is_stopping(context))



@AgentServer.custom_action("daily_routine_activity")
class DailyRoutineActivityAction(CustomAction):
    """Open Navigation Manual -> 每日活跃, claim all completed tasks, then claim 100~600 chests."""

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Act"
        img, drawer_entries = _open_drawer(context, prefix)
        if img is None:
            return CustomAction.RunResult(success=False)

        def locate_manual(frame: Any) -> tuple[int, int] | None:
            opened, entries = _is_drawer(context, f"{prefix}ManualSource", frame)
            if not opened or has_lobby_overlay(context, f"{prefix}ManualSource", frame):
                return None
            return find_drawer_entry_point(entries, ("导航手册",))

        manual_pt = find_drawer_entry_point(drawer_entries, ("导航手册",))
        if manual_pt is None:
            _, manual_pt, aborted = _poll_screen(
                context, lambda frame, idx: locate_manual(frame),
                initial_delay=0.3, interval=0.4, max_checks=3,
            )
            if aborted or manual_pt is None:
                return CustomAction.RunResult(success=False)

        def active(frame: Any, idx: int) -> bool:
            # Generic card captions such as 前往 and 可领取 occur on other pages.
            labels = _ocr_roi(context, frame, f"{prefix}Milestones{idx}", ACTIVITY_MILESTONE_LABEL_ROI)
            return is_daily_activity_tab_active(labels)

        def check_manual(frame: Any, attempt: int, idx: int) -> tuple[bool, tuple[int, int] | None] | None:
            if active(frame, idx):
                return True, None
            tabs = _ocr_roi(context, frame, f"{prefix}TopTabs{idx}", ACTIVITY_TOP_TABS_ROI)
            points = {find_daily_activity_tab_point([e]) for e in tabs
                      if isinstance(e, dict) and "".join(str(e.get("text")).split()) == "每日活跃"}
            if len(points) != 1:
                return None
            point = points.pop()
            x, y, w, h = ACTIVITY_TOP_TABS_ROI
            if point is None or not (x <= point[0] < x + w and y <= point[1] < y + h):
                return None
            return False, point

        # The cold MuMu manual can take over 15 seconds. Cover that even
        # when OCR is fast, but leave on the first confirmed destination.
        # A blank frame never authorizes a second entry tap.
        result = navigate(
            context, f"{prefix}Manual", manual_pt,
            send=lambda point, attempt: _tap_point(context, f"{prefix}OpenManual{attempt or ''}", point),
            detect=check_manual, retry_point=locate_manual,
            initial_delay=1.1, interval=0.65, max_checks=24,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        if not result.confirmed:
            if result.state != "aborted":
                print("[DailyRoutine] 等待导航手册超时，未确认每日活跃页面。", flush=True)
            return CustomAction.RunResult(success=False)

        tab_active, tab_pt = result.value
        if not tab_active:
            if not _tap_point(context, f"{prefix}SelectTab", tab_pt):
                return CustomAction.RunResult(success=False)
            _, ready, aborted = _poll_screen(context, active, initial_delay=0.95, interval=0.5, max_checks=5)
            if aborted or not ready:
                return CustomAction.RunResult(success=False)

        # Sub-step A: claim completed task points (clicking one '可领取' claims all completed tasks).
        claimed_cards = 0
        for step in range(2):
            img = safe_screencap(context)
            if img is None:
                return CustomAction.RunResult(success=False)
            card_bottom = _ocr_roi(context, img, f"{prefix}Cards{step}", ACTIVITY_CARD_BOTTOM_ROI)
            claim_pt = find_daily_activity_claim_point(card_bottom)
            if claim_pt is None:
                break
            if not _tap_point(context, f"{prefix}ClaimCard{step}", claim_pt):
                return CustomAction.RunResult(success=False)
            claimed_cards += 1
            if not sleep_with_stop(context, 1.15):
                return CustomAction.RunResult(success=False)
            if not _dismiss_reward_popup_if_present(context, f"{prefix}CardDismiss{step}"):
                return CustomAction.RunResult(success=False)

        # Sub-step B: claim yellow 100~600 milestone chests left-to-right with retry/skip guards.
        claimed_chests = 0
        empty_retries = 0
        attempts_by_milestone: dict[int, int] = {}
        for step in range(12):
            if not _dismiss_reward_popup_if_present(
                context,
                f"{prefix}ChestPre{step}",
                dismiss_point=REWARD_POPUP_TOP_SAFE_POINT,
            ):
                return CustomAction.RunResult(success=False)
            img = safe_screencap(context)
            if img is None:
                return CustomAction.RunResult(success=False)
            claimable = find_claimable_activity_chests(img)
            active_claimable = [
                chest
                for chest in claimable
                if attempts_by_milestone.get(int(chest["milestone"]), 0) < 2
            ]
            if not active_claimable:
                if not claimable and claimed_cards > 0 and claimed_chests == 0 and empty_retries < 3:
                    empty_retries += 1
                    if not sleep_with_stop(context, 0.75):
                        return CustomAction.RunResult(success=False)
                    continue
                score_entries = _ocr_roi(context, img, f"{prefix}Score", ACTIVITY_SCORE_ROI)
                score = parse_daily_activity_score(score_entries)
                chest_states = ", ".join(
                    f"{m}:{classify_activity_chest(img, cx)}"
                    for m, cx in zip(ACTIVITY_CHEST_MILESTONES, ACTIVITY_CHEST_XS)
                )
                print(
                    f"[DailyRoutine] 每日活跃检查完成（当前活跃度={score if score is not None else '未知'}，"
                    f"本次点击宝箱={claimed_chests}，宝箱状态=[{chest_states}]）。",
                    flush=True,
                )
                break
            target = active_claimable[0]
            milestone = int(target["milestone"])
            attempts_by_milestone[milestone] = attempts_by_milestone.get(milestone, 0) + 1
            if not _tap_point(context, f"{prefix}Chest{step}", (target["x"], target["y"])):
                return CustomAction.RunResult(success=False)
            claimed_chests += 1
            if not sleep_with_stop(context, 1.0):
                return CustomAction.RunResult(success=False)
            if not _dismiss_reward_popup_if_present(
                context,
                f"{prefix}ChestDismiss{step}",
                dismiss_point=REWARD_POPUP_TOP_SAFE_POINT,
            ):
                return CustomAction.RunResult(success=False)

        returned = _return_to_lobby(context, f"{prefix}Done")
        return CustomAction.RunResult(success=returned and not _is_stopping(context))



@AgentServer.custom_action("daily_routine_battle_pass")
class DailyRoutineBattlePassAction(CustomAction):
    """Open Battle Pass (环游手册), claim 每日任务 & 每周任务 + tier rewards across all left passes."""

    def _is_on_pass_screen(self, context: Context, prefix: str, image: Any) -> bool:
        header = _ocr_roi(context, image, f"{prefix}Hdr", PASS_HEADER_ROI)
        bottom = _ocr_roi(context, image, f"{prefix}Bot", PASS_BOTTOM_TABS_ROI)
        return is_battle_pass_screen_entries(header, bottom)

    def _same_pass_after_empty_probe(
        self,
        context: Context,
        tag: str,
        prev_img: Any,
        frame: Any,
        current_title: str,
    ) -> bool:
        """Confirm a speculative empty-slot tap left the verified current pass active."""
        if not images_differ_in_roi(prev_img, frame, PASS_TITLE_ROI, threshold=8.0):
            return True
        if not current_title:
            return False
        observed_title = parse_battle_pass_title(_ocr_roi(context, frame, tag, PASS_TITLE_ROI))
        # Fuzzy sidebar matching also accepts suffixes and similar names.
        # Ending the scan requires the same full title after OCR normalization.
        return observed_title == current_title

    def _read_pass_title(self, context: Context, prefix: str, image: Any) -> tuple[Any, str]:
        """Retry uncertain OCR on fresh frames before touching any tabs or sidebar cards."""
        for attempt in range(3):
            tag = f"{prefix}Retry{attempt}" if attempt else prefix
            if attempt:
                if not sleep_with_stop(context, 0.25):
                    return None, ""
                image = safe_screencap(context)
                if image is None or not self._is_on_pass_screen(context, tag, image):
                    return None, ""
            title = parse_battle_pass_title(_ocr_roi(context, image, tag, PASS_TITLE_ROI))
            if title:
                return image, title
        return image, ""

    def _read_tab(self, context: Context, tag: str, frame: Any, *, overlay_checked: bool = False) -> PassTab | None:
        tab = selected_battle_pass_tab(frame)
        if not tab or _is_stopping(context):
            return None
        if not overlay_checked:
            title = _ocr_roi(context, frame, f"{tag}RewardTitle", REWARD_POPUP_TITLE_ROI)
            hints = _ocr_roi(context, frame, f"{tag}RewardHint", REWARD_POPUP_HINT_ROI)
            if reward_overlay_state(title, hints) or has_reward_popup_entries(title, hints):
                return None
        bottom = _ocr_roi(context, frame, f"{tag}Bot", PASS_BOTTOM_TABS_ROI)
        content_roi = PASS_HEADER_ROI if tab == "rewards" else PASS_TASK_SUBTABS_ROI
        content = _ocr_roi(context, frame, f"{tag}Panel", content_roi)
        return read_battle_pass_tab(tab, bottom, content)

    def _select_tab(self, context: Context, prefix: str, target: str) -> bool:
        """Resolve source and destination independently. Never retry a stale coordinate."""
        def arrived(img, _, i):
            observed = self._read_tab(context, f"{prefix}Check{i}", img)
            return observed and observed.matches(target)

        _, current, aborted = _poll_screen(
            context, lambda img, i: self._read_tab(context, f"{prefix}Source{i}", img),
            initial_delay=0, interval=.3, max_checks=4,
        )
        if aborted or not current or _is_stopping(context):
            return False
        if current.matches(target):
            return True
        point = current.locate(target)
        if point is None:
            return False
        return navigate(
            context, prefix, point,
            send=lambda pt, _: _tap_point(context, f"{prefix}Tap", pt),
            detect=arrived,
            initial_delay=.45, interval=.35, max_checks=7,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        ).confirmed

    def _claim_pass_reward(self, context: Context, prefix: str, tab: str) -> bool:
        """Require a stable target tab before treating a missing button as no work."""
        previous = None

        def observe(frame, idx):
            nonlocal previous
            observed = self._read_tab(context, f"{prefix}Ready{idx}", frame)
            if not observed or observed.name != tab:
                previous = None
                return None
            entries = _ocr_roi(context, frame, f"{prefix}ClaimAll{idx}", PASS_CLAIM_ALL_ROI)
            # Empty, ambiguous and late-appearing buttons are different states.
            state = battle_pass_claim_state(entries)
            stable = state == previous
            previous = state
            return state if stable else None

        _, result, aborted = _poll_screen(context, observe, initial_delay=0, interval=.35, max_checks=6)
        if aborted or not result or _is_stopping(context):
            return False
        point = result.point
        if point is None:
            return True
        if not _tap_point(context, f"{prefix}ClaimAllTap0", point):
            return False

        # MuMu can keep showing the same claim button or even the whole
        # tasks page for over two seconds before the reward appears.
        dismissed = False
        clear_reads = 0
        for idx in range(10):
            if not sleep_with_stop(context, 1.0 if idx == 0 else .4):
                return False
            frame = safe_screencap(context)
            if frame is None or _is_stopping(context):
                return False
            tag = f"{prefix}ClaimAllWait{idx}"
            title = _ocr_roi(context, frame, f"{tag}RewardTitle", REWARD_POPUP_TITLE_ROI)
            hints = _ocr_roi(context, frame, f"{tag}RewardHint", REWARD_POPUP_HINT_ROI)
            if reward_overlay_state(title, hints) or has_reward_popup_entries(title, hints):
                clear_reads = 0
                # A clipped title blocks tab navigation, but only a full
                # reward title or explicit exit hint authorizes dismissal.
                if not dismissed and has_reward_popup_entries(
                    [e for e in title if trusted_entry(e)], [e for e in hints if trusted_entry(e)],
                ):
                    if not _tap_point(context, f"{tag}RewardDismiss", REWARD_POPUP_DISMISS_POINT):
                        return False
                    dismissed = True
                continue
            # A disappearing button alone is not a receipt. If the overlay
            # was missed, only continue from the same stable, empty pass tab.
            if not dismissed and idx < 6:
                continue
            observed = self._read_tab(context, tag, frame, overlay_checked=True)
            if not observed or observed.name != tab:
                clear_reads = 0
                continue
            current = _ocr_roi(context, frame, f"{tag}Button", PASS_CLAIM_ALL_ROI)
            state = battle_pass_claim_state(current)
            clear_reads = clear_reads + 1 if state and state.point is None else 0
            if clear_reads >= 2:
                return True
        print("[DailyRoutine] 通行证领取后未确认返回原页签，未重复领取。", flush=True)
        return False

    def _claim_current_pass(self, context: Context, prefix: str, pass_label: str) -> bool:
        for tab, suffix, label in (
            ("tasks", "ToTasks", "任务列表"),
            ("daily", "_Daily", "每日任务"),
            ("weekly", "_Weekly", "每周任务"),
            ("rewards", "_Rewards", "等级奖励"),
        ):
            tag = f"{prefix}{suffix}"
            if not self._select_tab(context, tag, tab):
                print(f"[DailyRoutine] 通行证「{pass_label}」未核实「{label}」选中，停止切页。", flush=True)
                return False
            if tab != "tasks" and not self._claim_pass_reward(context, tag, tab):
                print(f"[DailyRoutine] 通行证「{pass_label}」未核实「{label}」奖励状态。", flush=True)
                return False
        print(f"[DailyRoutine] 通行证「{pass_label}」每日/每周任务与等级奖励检查完毕。", flush=True)
        return True

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Pass"
        img: Any = None
        pass_entered = False
        for open_attempt in range(2):
            drawer_prefix = f"{prefix}{open_attempt}" if open_attempt else prefix
            drawer_img, drawer_entries = _open_drawer(context, drawer_prefix)
            if drawer_img is None:
                if _is_stopping(context):
                    return CustomAction.RunResult(success=False)
                print("[DailyRoutine] 未能打开个人抽屉，跳过通行证领取。", flush=True)
                _return_to_lobby(context, f"{prefix}Abort")
                return CustomAction.RunResult(success=False)

            pass_pt = find_drawer_entry_point(drawer_entries, ("环游手册",)) or (155, 545)
            open_tag = f"{prefix}OpenPass{open_attempt}" if open_attempt else f"{prefix}OpenPass"
            if not _tap_point(context, open_tag, pass_pt):
                return CustomAction.RunResult(success=False)

            polled_img, matched, aborted = _poll_screen(
                context,
                lambda frame, idx, _att=open_attempt: self._is_on_pass_screen(
                    context,
                    f"{prefix}Init{_att}_{idx}",
                    frame,
                ),
                initial_delay=1.1,
                interval=0.5,
                max_checks=5,
            )
            if aborted:
                return CustomAction.RunResult(success=False)
            if matched:
                img = polled_img
                pass_entered = True
                break
            if open_attempt == 0:
                print("[DailyRoutine] 环游手册界面尚未就绪，返回大厅重试一次。", flush=True)
                _return_to_lobby(context, f"{prefix}RetryLobby")

        if not pass_entered:
            print("[DailyRoutine] 未识别到环游手册（通行证）界面，跳过。", flush=True)
            _return_to_lobby(context, f"{prefix}NotPass")
            return CustomAction.RunResult(success=False)

        img, title_0 = self._read_pass_title(context, f"{prefix}Title0", img)
        if img is None:
            return CustomAction.RunResult(success=False)
        current_title = title_0
        visited_titles: set[str] = {title_0} if title_0 else set()
        if not self._claim_current_pass(context, f"{prefix}_P0", title_0 or "第1本（名称未确认）"):
            return CustomAction.RunResult(success=False)

        prev_img = safe_screencap(context)
        if prev_img is None:
            return CustomAction.RunResult(success=False)

        init_cards = find_battle_pass_sidebar_cards(_ocr_roi(context, prev_img, f"{prefix}InitSidebar", PASS_SIDEBAR_ROI))
        visited_card_ys = [
            card["card_point"][1]
            for card in init_cards
            if is_battle_pass_title_visited(card["label"], visited_titles)
        ]

        for loop_idx in range(3):
            source = self._read_tab(context, f"{prefix}BeforeSlot{loop_idx}", prev_img)
            if not source or source.name != "rewards":
                return CustomAction.RunResult(success=False)
            if loop_idx == 0:
                sidebar_cards = init_cards
            else:
                sidebar_cards = find_battle_pass_sidebar_cards(
                    _ocr_roi(context, prev_img, f"{prefix}Sidebar{loop_idx}", PASS_SIDEBAR_ROI)
                )

            next_ocr_card = next(
                (
                    card
                    for card in sidebar_cards
                    if not is_battle_pass_title_visited(card["label"], visited_titles)
                    and all(abs(card["card_point"][1] - vy) >= 35 for vy in visited_card_ys)
                ),
                None,
            )

            if next_ocr_card is not None:
                target_label = next_ocr_card["label"]
                point = next_ocr_card["card_point"]
            else:
                slot_skip_ys = visited_card_ys or [PASS_SLOT_POINTS[0][1]]
                point = next(
                    (pt for pt in PASS_SLOT_POINTS if all(abs(pt[1] - vy) >= 35 for vy in slot_skip_ys)),
                    None,
                )
                if point is None:
                    break
                target_label = ""

            def changed(frame, _, idx):
                tag = f"{prefix}Check{loop_idx}_{idx}"
                if not self._read_tab(context, tag, frame):
                    return None
                # The last slot can be empty. OCR occasionally invents a title
                # on an unchanged page, so the title region must change too.
                if not images_differ_in_roi(prev_img, frame, PASS_TITLE_ROI, threshold=8.0):
                    return None
                title = parse_battle_pass_title(_ocr_roi(context, frame, f"{tag}Title", PASS_TITLE_ROI))
                if not title or is_battle_pass_title_visited(title, visited_titles):
                    return None
                if target_label and not is_battle_pass_title_visited(title, {target_label}):
                    return None
                return title

            transition = navigate(
                context, f"{prefix}Slot{loop_idx}", point,
                send=lambda pt, attempt: _tap_point(context, f"{prefix}Slot{loop_idx}_{attempt}", pt),
                detect=changed, initial_delay=.7, interval=.45, max_checks=5,
                screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
            )
            if not transition.confirmed:
                # Only a speculative probe which left the verified page unchanged
                # may finish normally. A visible but unreachable pass is unfinished.
                if not target_label and transition.state == "unverified":
                    last = self._read_tab(context, f"{prefix}LastSlot", transition.frame)
                    if last and last.name == "rewards" and self._same_pass_after_empty_probe(
                        context,
                        f"{prefix}LastSlotTitle",
                        prev_img,
                        transition.frame,
                        current_title,
                    ):
                        break
                print(f"[DailyRoutine] 未确认切换到通行证「{target_label or '下一本'}」，停止领取。", flush=True)
                return CustomAction.RunResult(success=False)

            new_title = transition.value
            current_title = new_title
            visited_titles.add(new_title)
            if target_label:
                visited_titles.add(target_label)
            visited_card_ys.append(point[1])
            if not self._claim_current_pass(context, f"{prefix}_P{loop_idx + 1}", new_title):
                return CustomAction.RunResult(success=False)
            prev_img = safe_screencap(context)
            if prev_img is None:
                return CustomAction.RunResult(success=False)

        returned = _return_to_lobby(context, f"{prefix}Done")
        return CustomAction.RunResult(success=returned and not _is_stopping(context))



@AgentServer.custom_action("daily_routine_friend_support")
class DailyRoutineFriendSupportAction(CustomAction):
    """Collect friend support coins from Business Card screen and return safely to lobby."""

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Friend"
        img, _ = _open_drawer(context, prefix)
        if img is None:
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 未能打开个人抽屉，跳过好友支援奖励。", flush=True)
            _return_to_lobby(context, f"{prefix}Abort")
            return CustomAction.RunResult(success=False)

        card_seen = False

        def inspect_card(frame: Any, attempt: int, idx: int) -> bool:
            nonlocal card_seen
            tag = f"{prefix}Nav{attempt}_{idx}"
            entries = ocr_roi(context, frame, tag, FRIEND_NAV_ROI, include_score=True)
            # A partial or fading menu vetoes a second tap, never authorizes a claim.
            if any(word in "".join(str(e.get("text") or "").split()) for e in entries
                   for word in ("名片", "好友", "邀请玩家")):
                card_seen = True
            if not is_friend_card_screen_entries([e for e in entries if trusted_entry(e, min_score=0.65)]):
                return False
            return not _is_drawer(context, tag, frame)[0] and not has_lobby_overlay(context, tag, frame)

        def retry_friend(frame: Any) -> tuple[int, int] | None:
            tag = f"{prefix}Retry"
            if card_seen or not _is_drawer(context, tag, frame)[0] or has_lobby_overlay(context, tag, frame):
                return None
            return DRAWER_FRIEND_ICON_POINT

        # Cold MuMu cards can take over 8 s while the old drawer remains visible.
        transition = navigate(
            context, prefix, DRAWER_FRIEND_ICON_POINT,
            send=lambda point, attempt: _tap_point(context, f"{prefix}RailFriend{attempt}", point),
            detect=inspect_card, retry_point=retry_friend,
            initial_delay=1.0, interval=0.5, max_checks=24,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        if transition.state == "aborted" or _is_stopping(context):
            return CustomAction.RunResult(success=False)
        if not transition.confirmed:
            print("[DailyRoutine] 未识别到好友/名片界面，跳过支援奖励。", flush=True)
            _return_to_lobby(context, f"{prefix}Back")
            return CustomAction.RunResult(success=False)

        img = transition.frame
        coin_entries = _ocr_roi(context, img, f"{prefix}CoinRoi", FRIEND_SUPPORT_COIN_ROI)
        if has_friend_support_coin_bubble(img, coin_entries):
            tap_pt = find_friend_support_coin_point(coin_entries)
            if not _tap_point(context, f"{prefix}ClaimCoin", tap_pt):
                return CustomAction.RunResult(success=False)
            if not sleep_with_stop(context, 1.05):
                return CustomAction.RunResult(success=False)
            # Dismiss strictly above the bottom-left card strip to avoid opening '修改显示'.
            if not _dismiss_reward_popup_if_present(
                context,
                f"{prefix}AfterClaim",
                dismiss_point=REWARD_POPUP_TOP_SAFE_POINT,
            ):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 好友名片支援金币奖励已收取。", flush=True)
        else:
            print("[DailyRoutine] 好友名片当前无待领取的支援金币。", flush=True)

        returned = _return_to_lobby(context, f"{prefix}Done", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
        return CustomAction.RunResult(success=returned and not _is_stopping(context))


@AgentServer.custom_action("daily_routine_event_checkin")
class DailyRoutineEventCheckinAction(CustomAction):
    """Open Activity Hub -> 限时活动 and claim all available '*签到' event rewards."""

    @staticmethod
    def _verify_claim(
        context: Context, prefix: str, changed: Callable[[Any, str], bool],
    ) -> bool:
        """Only a receipt or a positive change at the selected reward proves a claim."""
        def inspect(frame: Any, index: int) -> str | None:
            tag = f"{prefix}Verify{index}"
            overlay = _reward_overlay(context, frame, tag)
            if overlay:
                return overlay
            return "claimed" if changed(frame, tag) else None

        for attempt in range(2):
            frame, result, aborted = _poll_screen(
                context, inspect, initial_delay=0.65 if not attempt else 0.2, interval=0.35, max_checks=4,
            )
            if aborted or not result:
                return False
            if result == "claimed":
                return True
            if not _close_reward(context, frame, f"{prefix}Close{attempt}", result):
                return False
            if result == "receipt":
                return True
        return False

    def _claim_horizontal_checkin(
        self,
        context: Context,
        prefix: str,
        init_img: Any,
        init_payload: tuple[list[dict[str, Any]], list[dict[str, Any]]],
        *,
        had_red_dot: bool,
    ) -> tuple[bool, int]:
        highlighted = is_event_checkin_first_card_highlighted(init_img)
        if not had_red_dot and not highlighted:
            return True, 0
        day = first_checkin_day(init_payload[1])
        if day is None:
            return False, 0
        label, point = day
        if checkin_claimed_at(init_payload[1], point):
            return True, 0

        def claimed(frame: Any, tag: str) -> bool:
            cards = _ocr_roi(context, frame, f"{tag}Cards", CHECKIN_CARDS_ROI)
            current = first_checkin_day(cards)
            if not current or current[0] != label or abs(current[1][0] - point[0]) > 35:
                return False
            return checkin_claimed_at(cards, point) or (
                highlighted and not is_event_checkin_first_card_highlighted(frame)
                and is_event_checkin_screen_entries(_ocr_roi(context, frame, f"{tag}Hdr", CHECKIN_HEADER_ROI), cards)
            )

        # Each activity is visited once. A persistent highlight is not a second reward.
        if not _tap_point(context, f"{prefix}TapDay0", point):
            return False, 0
        ok = self._verify_claim(context, prefix, claimed)
        return ok, int(ok)

    def _claim_ribbon_checkin(
        self,
        context: Context,
        prefix: str,
        init_img: Any,
        init_payload: tuple[list[dict[str, Any]], list[dict[str, Any]]],
        *,
        had_red_dot: bool,
    ) -> tuple[bool, int]:
        claimed = 0
        scrolled_right = False
        tapped_columns: list[int] = []
        pending_payload: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = init_payload

        for step in range(4):
            if pending_payload is not None:
                day_entries, status_entries = pending_payload
                pending_payload = None
            else:
                img = safe_screencap(context)
                if img is None:
                    return False, claimed
                day_entries = _ocr_roi(context, img, f"{prefix}RibDay{step}", CHECKIN_RIBBON_DAY_ROI)
                status_entries = _ocr_roi(context, img, f"{prefix}RibStat{step}", CHECKIN_RIBBON_STATUS_ROI)
                if not is_ribbon_checkin_screen_entries(day_entries, status_entries):
                    break

            allow_unlabeled = had_red_dot and claimed == 0
            tap_pt = find_ribbon_checkin_claim_point(
                day_entries,
                status_entries,
                allow_unlabeled_fallback=allow_unlabeled,
            )
            if (
                tap_pt is None
                and had_red_dot
                and not scrolled_right
                and should_scroll_ribbon_checkin_right(day_entries, status_entries)
            ):
                sx1, sy1, sx2, sy2 = CHECKIN_RIBBON_SWIPE_LEFT
                if not _swipe_points(context, f"{prefix}RibSwipe", sx1, sy1, sx2, sy2, duration=420):
                    return False, claimed
                if not sleep_with_stop(context, 0.65):
                    return False, claimed
                scrolled_right = True
                continue
            if tap_pt is None:
                break

            if any(abs(x - tap_pt[0]) <= 45 for x in tapped_columns):
                break
            tapped_columns.append(tap_pt[0])
            if not _tap_point(context, f"{prefix}RibTap{step}", tap_pt):
                return False, claimed

            def column_claimed(frame: Any, tag: str) -> bool:
                days = _ocr_roi(context, frame, f"{tag}RibAfterDay", CHECKIN_RIBBON_DAY_ROI)
                badges = _ocr_roi(context, frame, f"{tag}RibAfterStat", CHECKIN_RIBBON_STATUS_ROI)
                return any(abs(col["x"] - tap_pt[0]) <= 55 and col["status"] == "claimed"
                           for col in parse_ribbon_checkin_columns(days, badges))

            if not self._verify_claim(context, f"{prefix}Rib{step}", column_claimed):
                return False, claimed
            claimed += 1

        return True, claimed

    def _claim_generic_checkin(
        self,
        context: Context,
        prefix: str,
        init_img: Any,
        init_entries: list[dict[str, Any]],
    ) -> tuple[bool, int]:
        claimed = 0
        tapped: list[tuple[int, int]] = []
        gen_entries = init_entries
        for step in range(2):
            if step:
                img = safe_screencap(context)
                if img is None:
                    return False, claimed
                gen_entries = _ocr_roi(context, img, f"{prefix}Gen{step}", CHECKIN_GENERIC_BTN_ROI)
            tap_pt = find_generic_checkin_claim_point(gen_entries)
            if tap_pt is None or any(abs(x - tap_pt[0]) <= 50 and abs(y - tap_pt[1]) <= 35 for x, y in tapped):
                break
            tapped.append(tap_pt)
            if not _tap_point(context, f"{prefix}GenTap{step}", tap_pt):
                return False, claimed

            def button_claimed(frame: Any, tag: str) -> bool:
                entries = _ocr_roi(context, frame, f"{tag}GenAfter", CHECKIN_GENERIC_BTN_ROI)
                return checkin_claimed_at(entries, tap_pt)

            if not self._verify_claim(context, f"{prefix}Gen{step}", button_claimed):
                return False, claimed
            claimed += 1
        return True, claimed

    def _claim_current_checkin_page(
        self,
        context: Context,
        prefix: str,
        card_label: str,
        *,
        had_red_dot: bool,
    ) -> tuple[bool, int]:
        def _detect_page(frame: Any, idx: int) -> tuple[str, Any] | None:
            hdr = _ocr_roi(context, frame, f"{prefix}HdrReady{idx}", CHECKIN_HEADER_ROI)
            cards = _ocr_roi(context, frame, f"{prefix}CardsReady{idx}", CHECKIN_CARDS_ROI)
            if first_checkin_day(cards) and any("启程签到" in str(e.get("text") or "") for e in hdr):
                return ("horizontal", (hdr, cards))
            day_e = _ocr_roi(context, frame, f"{prefix}RibDayReady{idx}", CHECKIN_RIBBON_DAY_ROI)
            status_e = _ocr_roi(context, frame, f"{prefix}RibStatReady{idx}", CHECKIN_RIBBON_STATUS_ROI)
            if is_ribbon_checkin_screen_entries(day_e, status_e):
                return ("ribbon", (day_e, status_e))
            if first_checkin_day(cards) and is_event_checkin_screen_entries(hdr, cards):
                return ("horizontal", (hdr, cards))
            gen_e = _ocr_roi(context, frame, f"{prefix}GenReady{idx}", CHECKIN_GENERIC_BTN_ROI)
            if find_generic_checkin_claim_point(gen_e) is not None:
                return ("generic", gen_e)
            if any(str(e.get("text", "")).strip() in ("今日已签到", "今日已签", "今日已领取") for e in gen_e):
                return ("done", None)
            return None

        init_img, matched, aborted = _poll_screen(
            context,
            _detect_page,
            initial_delay=0.0,
            interval=0.45,
            max_checks=3,
        )
        if aborted:
            return False, 0
        if matched is None:
            print(f"[DailyRoutine] 限时签到「{card_label}」未识别到签到面板，状态未核实。", flush=True)
            return False, 0

        kind, payload = matched
        if kind == "done":
            return True, 0
        if kind == "horizontal":
            ok, claimed = self._claim_horizontal_checkin(
                context,
                prefix,
                init_img,
                payload,
                had_red_dot=had_red_dot,
            )
        elif kind == "ribbon":
            ok, claimed = self._claim_ribbon_checkin(
                context,
                prefix,
                init_img,
                payload,
                had_red_dot=had_red_dot,
            )
        else:
            ok, claimed = self._claim_generic_checkin(context, prefix, init_img, payload)

        if not ok:
            print(f"[DailyRoutine] 限时签到「{card_label}」未确认领取结果，不再重复点击。", flush=True)
            return False, claimed
        if claimed > 0:
            print(f"[DailyRoutine] 限时签到「{card_label}」已核实领取 {claimed} 次奖励。", flush=True)
        else:
            print(f"[DailyRoutine] 限时签到「{card_label}」今日已签或暂无可领项。", flush=True)
        return True, claimed

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Checkin"
        if not open_activity_hub(context, prefix):
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[DailyRoutine] 未能进入活动中心，跳过限时签到。", flush=True)
            _return_to_lobby(context, f"{prefix}HubAbort", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
            return CustomAction.RunResult(success=False)

        visited_cards: set[str] = set()
        checked_count = 0
        total_claimed = 0

        for scroll_idx in range(3):
            img = safe_screencap(context)
            if img is None:
                return CustomAction.RunResult(success=False)
            sidebar_entries = _ocr_roi(context, img, f"{prefix}Sidebar{scroll_idx}", ACTIVITY_HUB_SIDEBAR_ROI)
            if not is_activity_hub_entries(sidebar_entries):
                print("[DailyRoutine] 未能确认活动列表，签到检查未完成。", flush=True)
                _return_to_lobby(context, f"{prefix}SidebarAbort", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
                return CustomAction.RunResult(success=False)

            if scroll_idx == 0 and not is_category_expanded(sidebar_entries, "限时活动"):
                cat_pt = find_activity_category_point(sidebar_entries, "限时活动")
                if cat_pt is not None:
                    if not _tap_point(context, f"{prefix}Expand", cat_pt):
                        return CustomAction.RunResult(success=False)
                    if not sleep_with_stop(context, 0.9):
                        return CustomAction.RunResult(success=False)
                    img = safe_screencap(context)
                    if img is None:
                        return CustomAction.RunResult(success=False)
                    sidebar_entries = _ocr_roi(context, img, f"{prefix}SidebarAfterExp", ACTIVITY_HUB_SIDEBAR_ROI)

            checkin_cards = find_activity_cards(sidebar_entries, ("签到",), category="限时活动")
            for card in checkin_cards:
                norm_name = re.sub(r"[\s▼▲►◄▶◀!！·•]+", "", card["text"]).strip()
                if not norm_name or norm_name in visited_cards:
                    continue
                visited_cards.add(norm_name)
                had_red_dot = has_activity_card_red_dot(img, card["label_cy"])
                if not _tap_point(context, f"{prefix}SelectCard{checked_count}", card["tap_point"]):
                    return CustomAction.RunResult(success=False)
                if not sleep_with_stop(context, 1.15):
                    return CustomAction.RunResult(success=False)

                ok, card_claimed = self._claim_current_checkin_page(
                    context,
                    f"{prefix}Card{checked_count}",
                    card["text"],
                    had_red_dot=had_red_dot,
                )
                if not ok:
                    if not _is_stopping(context):
                        _return_to_lobby(context, f"{prefix}ClaimAbort", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
                    return CustomAction.RunResult(success=False)
                checked_count += 1
                total_claimed += card_claimed

                img = safe_screencap(context)
                if img is None:
                    return CustomAction.RunResult(success=False)

            if scroll_idx < 2:
                before_labels = list_category_card_labels(sidebar_entries, "限时活动")
                x1, y1, x2, y2 = ACTIVITY_HUB_SCROLL_SWIPE
                if not _swipe_points(context, f"{prefix}Scroll{scroll_idx}", x1, y1, x2, y2, duration=360):
                    return CustomAction.RunResult(success=False)
                if not sleep_with_stop(context, 0.55):
                    return CustomAction.RunResult(success=False)
                after_img = safe_screencap(context)
                if after_img is None:
                    return CustomAction.RunResult(success=False)
                after_entries = _ocr_roi(
                    context,
                    after_img,
                    f"{prefix}SidebarAfterScroll{scroll_idx}",
                    ACTIVITY_HUB_SIDEBAR_ROI,
                )
                after_labels = list_category_card_labels(after_entries, "限时活动")
                if not after_labels or after_labels == before_labels:
                    break

        if checked_count == 0:
            print("[DailyRoutine] 限时活动中未发现「*签到」卡片，返回大厅。", flush=True)
        elif total_claimed > 0:
            print(f"[DailyRoutine] 限时活动自动签到完成（检查 {checked_count} 项，共领取 {total_claimed} 次）。", flush=True)
        else:
            print(f"[DailyRoutine] 限时活动签到已全部检查（共 {checked_count} 项），今日已签或暂无可领项。", flush=True)

        returned = _return_to_lobby(context, f"{prefix}Done", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
        return CustomAction.RunResult(success=returned and not _is_stopping(context))


@AgentServer.custom_action("daily_routine_eternal_supply")
class DailyRoutineEternalSupplyAction(CustomAction):
    """Open Mall -> 无垠补给 and claim unlocked 7-day supply reward if purchased."""

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}_Supply"
        def finish(ok: bool, reason: str) -> CustomAction.RunResult:
            if _is_stopping(context):
                return CustomAction.RunResult(success=False)
            print(f"[DailyRoutine] 「无垠补给」{reason}", flush=True)
            returned = _return_to_lobby(context, f"{prefix}Done", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
            return CustomAction.RunResult(success=ok and returned and not _is_stopping(context))

        entered, _uid = open_mall_from_lobby(context, prefix)
        if not entered:
            return finish(False, "未能进入商城，检查失败。")

        tab_ok, img, _tab = select_mall_tab(context, prefix, ("无垠补给",), drag_left_if_missing=True)
        if not tab_ok or img is None:
            if img is not None and supply_tab_absent(_ocr_roi(context, img, f"{prefix}CheckTabs", MALL_WIDE_BAR_ROI)):
                check = safe_screencap(context)
                if check is not None and supply_tab_absent(_ocr_roi(context, check, f"{prefix}ConfirmTabs", MALL_WIDE_BAR_ROI)):
                    return finish(True, "已核实商城顶栏没有补给入口，本次未领取，无法判断购买状态。")
            return finish(False, "未能定位或打开商城入口，未确认权益和领取状态。")

        expected_day = None
        claimed: set[int] = set()
        checks = 4

        def on_supply_page(frame: Any, index: int) -> bool:
            name = f"{prefix}{step}_{attempt}_{index}Hdr"
            return is_eternal_supply_page_entries(_ocr_roi(context, frame, name, ETERNAL_SUPPLY_HEADER_ROI))

        def inspect(frame: Any, index: int, *, title_verified: bool = False) -> tuple[str, tuple[int, int] | None] | None:
            nonlocal saw_header, late_grid
            tag = f"{prefix}{step}_{attempt}_{index}"
            if expected_day is not None:
                overlay = _reward_overlay(context, frame, tag)
                if overlay:
                    return overlay, None
            if not title_verified and not on_supply_page(frame, index):
                return None
            grid = _ocr_roi(context, frame, f"{tag}Grid", ETERNAL_SUPPLY_GRID_ROI)
            statuses = supply_statuses(grid)
            if len(statuses) < 7:
                grid = grid + _ocr_roi(context, frame, f"{tag}Status", ETERNAL_SUPPLY_STATUS_ROI)
                statuses = supply_statuses(grid)
            late_grid = expected_day is not None and not saw_header and index == checks - 1 and len(statuses) < 7
            saw_header = True
            # During the page transition even a single orange button can be
            # visible before the remaining day labels or a conflict appear.
            if len(statuses) != 7 or "冲突" in statuses.values():
                return None
            if expected_day is not None and statuses.get(expected_day) != "已领取":
                return None
            if any(statuses.get(day) != "已领取" for day in claimed):
                return None
            if set(statuses.values()) <= {"未解锁", "已领取"}:
                return ("claimed" if "已领取" in statuses.values() else "locked"), None
            point = find_eternal_supply_claim_point(frame, grid)
            return ("claim", point) if point else None

        # Each confirmed day can be clicked once. Read the original cell again
        # after closing a receipt, even if another day is ready in the meantime.
        for step in range(8):
            for attempt in range(3):
                saw_header = late_grid = False
                if step == 0:
                    # MuMu can show the previous page for the first eight
                    # captures. Give the title and grid separate bounded waits.
                    img, title_reads, aborted = _poll_screen(
                        context, lambda frame, i: i + 1 if on_supply_page(frame, i) else None,
                        initial_delay=0, interval=0.45, max_checks=16,
                    )
                    if aborted or _is_stopping(context):
                        return CustomAction.RunResult(success=False)
                    if not title_reads:
                        if attempt == 0:
                            # Re-locate the visible tab once. Never swipe or
                            # repeat a claim while waiting for the destination.
                            retried, _, _ = select_mall_tab(
                                context, f"{prefix}Reopen", ("无垠补给",), drag_left_if_missing=False,
                            )
                            if retried:
                                continue
                        return finish(False, "未确认已打开补给页面。")
                    result = inspect(img, title_reads - 1, title_verified=True)
                    if not result:
                        img, result, aborted = _poll_screen(
                            context, lambda frame, i: inspect(frame, title_reads + i),
                            initial_delay=0.45, interval=0.45, max_checks=checks - 1,
                        )
                else:
                    img, result, aborted = _poll_screen(
                        context, inspect, initial_delay=0.85 if attempt == 0 else 0.0,
                        interval=0.45, max_checks=checks,
                    )
                # MuMu can reveal the title on the final poll before all seven
                # labels settle. Recheck the whole page once, without another tap.
                if not aborted and not result and late_grid:
                    img, result, aborted = _poll_screen(
                        context, lambda frame, _: inspect(frame, checks), initial_delay=0.15, max_checks=1,
                    )
                if aborted or _is_stopping(context):
                    return CustomAction.RunResult(success=False)
                if not result:
                    if expected_day is not None:
                        return finish(False, f"第 {expected_day} 日领取后未能核实结果，未重复点击。")
                    return finish(False, "奖励状态未读清，未执行领取。")
                kind, point = result
                if kind not in ("receipt", "overlay"):
                    break
                if attempt == 2 or not _close_reward(context, img, f"{prefix}Close{step}_{attempt}", kind):
                    return finish(False, "领取后未能关闭奖励遮罩，结果未核实。")
            if expected_day is not None:
                claimed.add(expected_day)
            if kind == "locked":
                return finish(True, "七项均显示未解锁，当前无可领取权益。")
            if kind == "claimed":
                return finish(True, f"已核实本次领取 {len(claimed)} 项。" if claimed else "已解锁的补给均已领取。")
            day = supply_slot(point)
            if day is None or day in claimed or step >= 7:
                return finish(False, "补给状态与已核实记录冲突，未重复点击。")
            if not _tap_point(context, f"{prefix}Claim{day}", point):
                return finish(False, f"第 {day} 日领取点击失败。")
            expected_day = day
        return finish(False, "领取后未能确认最终状态。")
