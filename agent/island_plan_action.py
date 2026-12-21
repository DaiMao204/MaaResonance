"""CustomAction for Island (蜃息岛) read-only scan, stage planning, and safe daily execution."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import traceback
from typing import Any
import webbrowser

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.battle_autoplay_action import BattleAutoplayLoopAction
from agent.planning_lobby import wait_for_planning_lobby
from agent.utils.action_helpers import ocr_roi, parse_action_param, poll_screen, swipe_points, tap_point
from agent.utils.activity_hub_nav import open_activity_hub, select_activity_tab
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import (
    dismiss_reward_popup_if_present, is_stopping, open_drawer, return_to_lobby, unobstructed_lobby,
)
from agent.utils.mall_nav import read_drawer_uid
from maa_resonance.logic.activity_hub import ACTIVITY_HUB_SIDEBAR_ROI, is_activity_hub_entries
from maa_resonance.logic.daily_routine import (
    DRAWER_CLOSE_POINT,
    REWARD_POPUP_HINT_ROI,
    REWARD_POPUP_TITLE_ROI,
    has_reward_popup_entries,
)
from maa_resonance.logic.numeric_ocr import parse_fraction, parse_integer, unique_value
from maa_resonance.logic.planning.ocr_amounts import entry_score
from maa_resonance.logic.planning.island_scanner import (
    ISLAND_TRASH_COLUMNS_ROI, ISLAND_TRASH_FEEDBACK_ROI, _entry_box, _entry_center,
    has_visible_island_zero_revenue, island_footer_zero_candidate,
    island_todo_has_pending, island_todo_resolved_rows,
    is_island_expand_limit, is_island_invest_result_entries, island_invest_confirm_point,
    island_trash_blocked_notice, island_visitor_bonus, reconcile_island_visitors,
)
from maa_resonance.logic.paths import ROOT_PATH
from maa_resonance.logic.planning import (
    FRIEND_ISLAND_BOTTOM_ROI,
    FRIEND_ISLAND_CLEAN_POINT,
    FRIEND_ISLAND_COUNTS_ROI,
    FRIEND_ISLAND_DASHBOARD_ROI,
    FRIEND_ISLAND_INFO_ROI,
    FRIEND_ISLAND_NEXT_POINT,
    FRIEND_ISLAND_RACCOON_POINT,
    ISLAND_BACK_POINT,
    ISLAND_BANNER_ENTRY_POINT,
    ISLAND_BANNER_ENTRY_ROI,
    ISLAND_BOTTOM_DOCK_ROI,
    ISLAND_BROOM_BTN_POINT,
    ISLAND_CARD_PACK_PROMPT_ROI,
    ISLAND_CARD_PACK_SWIPE_END,
    ISLAND_CARD_PACK_SWIPE_START,
    ISLAND_COUNTS_HUD_ROI,
    ISLAND_EXCHANGE_BTN_POINT,
    ISLAND_EXCHANGE_CURRENCIES_ROI,
    ISLAND_EXCHANGE_HEADER_ROI,
    ISLAND_EXCHANGE_LIST_ROI,
    ISLAND_EXPAND_BTN_POINT,
    ISLAND_EXPAND_BUTTONS_ROI,
    ISLAND_EXPAND_MODAL_ROI,
    ISLAND_FORMATION_BTN_ROI,
    ISLAND_FORMATION_COST_ROI,
    ISLAND_FORMATION_START_POINT,
    ISLAND_FRIENDS_BTN_POINT,
    ISLAND_FRIENDS_CLEAN_TAB_POINT,
    ISLAND_FRIENDS_CLOSE_POINT,
    ISLAND_FRIENDS_HEADER_ROI,
    ISLAND_FRIENDS_LIST_ROI,
    ISLAND_FRIENDS_SECURITY_TAB_POINT,
    ISLAND_INVEST_CARDS_ROI,
    ISLAND_INVEST_CONFIRM_MODAL_ROI,
    ISLAND_INVEST_REMAINING_ROI,
    ISLAND_INVEST_SUMMARY_ROI,
    ISLAND_LEFT_HUD_ROI,
    ISLAND_LOOT_LOCKER_BTN_ROI,
    ISLAND_LOOT_LOCKER_TITLE_ROI,
    ISLAND_OPS_COINS_ROI,
    ISLAND_OPS_COLLECT_POINT,
    ISLAND_OPS_FOOTER_ROI,
    ISLAND_OPS_INVEST_TAB_POINT,
    ISLAND_OPS_OVERVIEW_TAB_POINT,
    ISLAND_OPS_METRICS_ROI,
    ISLAND_OPS_STAY_DAYS_ROI,
    ISLAND_OPS_TABS_ROI,
    ISLAND_RACCOON_BTN_POINT,
    ISLAND_REPORT_BASIC_ROI,
    ISLAND_REPORT_BTN_POINT,
    ISLAND_REPORT_CLOSE_POINT,
    ISLAND_REPORT_MODAL_ROI,
    ISLAND_REPORT_LEFT_ROI,
    ISLAND_REPORT_SCORES_ROI,
    ISLAND_REVENUE_BUBBLE_POINT,
    ISLAND_SHELLS_ROI,
    ISLAND_SKY_DISMISS_POINT,
    ISLAND_TICKETS_ROI,
    ISLAND_TODO_BTN_POINT,
    ISLAND_TODO_BUTTONS_ROI,
    ISLAND_TODO_HEADER_ROI,
    ISLAND_TODO_LEVEL_ROI,
    ISLAND_TOP_BAR_ROI,
    ISLAND_TRASH_ACTIONS_ROI,
    ISLAND_TRASH_HEADER_ROI,
    ISLAND_TRASH_MACHINE_ROI,
    ISLAND_TRASH_PENDING_ROI,
    ISLAND_TRASH_STORAGE_ROI,
    IslandActionOutcome,
    IslandDiagnosticRecorder,
    IslandPlanOptions,
    IslandRunReceipt,
    IslandRuntimeConfig,
    choose_best_island_invest_card,
    detect_island_monster_tap_points,
    evaluate_island_expand_safe,
    find_friend_list_visit_points,
    find_island_loot_locker_claim_point,
    find_island_todo_claim_points,
    find_island_trash_collect_point,
    format_island_mxu_summary,
    format_island_plan_markdown,
    format_island_report_html,
    is_free_island_formation_entries,
    is_friend_island_entries,
    is_island_banner_entries,
    is_island_card_pack_entries,
    is_island_exchange_shop_entries,
    is_island_expand_modal_entries,
    is_island_formation_entries,
    is_island_friends_drawer_entries,
    is_island_loot_locker_entries,
    is_island_main_entries,
    is_island_ops_invest_entries,
    is_island_ops_overview_entries,
    is_island_report_entries,
    is_island_todo_entries,
    is_island_trash_screen_entries,
    island_todo_claim_circle_point,
    load_merged_module_snapshot,
    parse_drawer_wallet,
    parse_friend_island_status,
    parse_island_exchange_shop,
    parse_island_expand_modal,
    parse_island_invest_cards,
    parse_island_main_hud,
    parse_island_ops_coins,
    parse_island_ops_invest,
    parse_island_ops_overview,
    parse_island_report_overview,
    parse_island_trash_screen,
    plan_island,
    resolve_island_runtime_config,
    save_account_snapshot_sections,
)

ISLAND_PLAN_ATTACH_NODES: tuple[str, ...] = (
    "IslandPlanOptExecMode",
    "IslandPlanOptAutoScope",
    "IslandPlanOptEnabledModules",
    "IslandPlanOptReserveCoins",
    "IslandPlanOptCustomReserveCoins",
    "IslandPlanOptOwnMonsterCap",
    "IslandPlanOptFriendCleanCap",
    "IslandPlanOptFriendHelpCap",
    "IslandPlanOptAutoOpenReport",
    "IslandPlanOptDebugExport",
)


@dataclass
class _IslandExecState:
    revenue_claimed_coins: int = 0
    trash_blocks_collected: int = 0
    own_monsters_cleared: int = 0
    todo_rewards_claimed: int = 0
    todo_state: str = "unchecked"
    zero_footer_candidate: bool = False
    friend_visits: int = 0
    friend_trash_cleaned: int = 0
    friend_clean_attempts: int = 0
    friend_likes_sent: int = 0
    friend_monsters_helped: int = 0
    invest_executed_count: int = 0
    invest_spent_coins: int = 0
    investment_balance_unread: bool = False
    islands_expanded: int = 0
    expand_spent_coins: int = 0
    expand_spent_tickets: int = 0
    expansion_submitted: bool = False
    expansion_pending: bool = False
    expansion_tickets_after: int | None = None
    battle_rewards: list[dict[str, int]] = field(default_factory=list)
    own_stability_after: int | None = None
    executed: list[IslandActionOutcome] = field(default_factory=list)
    skipped: list[IslandActionOutcome] = field(default_factory=list)
    guard_aborts: list[IslandActionOutcome] = field(default_factory=list)

    def fail(self, stage: str, action_type: str, target: str, detail: str) -> None:
        self.skipped.append(IslandActionOutcome(
            stage=stage, action_type=action_type, target=target, status="failed", detail=detail,
        ))

    def failed(self, stage: str) -> bool:
        return any(item.stage == stage and item.status == "failed" for item in self.skipped)


def _resolve_plan_params(context: Context, argv: Any) -> dict[str, Any]:
    merged = {}
    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for node_name in ISLAND_PLAN_ATTACH_NODES:
            try:
                node_data = get_node_data(node_name)
            except Exception:
                node_data = None
            if isinstance(node_data, dict) and isinstance(node_data.get("attach"), dict):
                merged.update(node_data["attach"])
    merged.update(parse_action_param(getattr(argv, "custom_action_param", None)))
    return merged


def _safe_uid_filename(uid: str) -> str:
    safe_uid = "".join(ch for ch in str(uid or "").strip() if ch.isalnum() or ch in {"_", "-"})
    return safe_uid or "unknown"


def _account_config_path_for_uid(uid: str) -> Path:
    return ROOT_PATH / "config" / "accounts" / f"{_safe_uid_filename(uid)}.json"


def _island_state_path_for_uid(uid: str) -> Path:
    return ROOT_PATH / "config" / "planning" / f"island_state_{_safe_uid_filename(uid)}.json"


def _push_complete_focus(context: Context, message: str) -> None:
    override_fn = getattr(context, "override_pipeline", None)
    if callable(override_fn):
        try:
            override_fn({"IslandPlanComplete": {"focus": {"Node.Action.Succeeded": message}}})
        except Exception:
            pass


def _open_report_in_browser(report_path: Path) -> bool:
    try:
        resolved = report_path.resolve()
        startfile = getattr(os, "startfile", None)
        if callable(startfile):
            startfile(str(resolved))
            return True
        return bool(webbrowser.open(resolved.as_uri()))
    except Exception:
        return False


def _is_on_island_main(context: Context, frame: Any, prefix: str) -> bool:
    top = ocr_roi(context, frame, f"{prefix}Top", ISLAND_TOP_BAR_ROI)
    dock = ocr_roi(context, frame, f"{prefix}Dock", ISLAND_BOTTOM_DOCK_ROI)
    if not is_island_main_entries(top, dock):
        return False
    # 左侧好友抽屉不遮挡顶栏和底栏，右侧可见不代表按钮可操作。
    return not is_island_friends_drawer_entries(ocr_roi(
        context, frame, f"{prefix}Drawer", ISLAND_FRIENDS_HEADER_ROI,
    ))


def _handle_island_card_pack_if_present(
    context: Context,
    prefix: str,
    image: Any = None,
    *,
    diag: IslandDiagnosticRecorder | None = None,
) -> tuple[bool, bool]:
    """若处于「请用手指滑动屏幕」卡包界面则右划拆包并关闭展示与结算弹窗，返回 (handled, ok)。"""
    cur = image if image is not None else safe_screencap(context)
    if cur is None:
        return False, not is_stopping(context)
    prompt_e = ocr_roi(context, cur, f"{prefix}PackPrompt", ISLAND_CARD_PACK_PROMPT_ROI)
    if not is_island_card_pack_entries(prompt_e):
        return False, True

    if not swipe_points(
        context,
        f"{prefix}TearPack",
        ISLAND_CARD_PACK_SWIPE_START,
        ISLAND_CARD_PACK_SWIPE_END,
        duration=450,
        end_hold=80,
    ):
        return True, False
    if not sleep_with_stop(context, 2.2):
        return True, False

    for step in range(10):
        step_img = safe_screencap(context)
        if step_img is None:
            return True, not is_stopping(context)
        if _is_on_island_main(context, step_img, f"{prefix}PackMainChk{step}"):
            break
        todo_btns = ocr_roi(context, step_img, f"{prefix}PackTodoB{step}", ISLAND_TODO_BUTTONS_ROI)
        todo_lvl = ocr_roi(context, step_img, f"{prefix}PackTodoL{step}", ISLAND_TODO_LEVEL_ROI)
        if is_island_todo_entries(todo_btns + todo_lvl):
            break
        reward_t = ocr_roi(context, step_img, f"{prefix}PackRT{step}", REWARD_POPUP_TITLE_ROI)
        reward_h = ocr_roi(context, step_img, f"{prefix}PackRH{step}", REWARD_POPUP_HINT_ROI)
        if has_reward_popup_entries(reward_t, reward_h):
            if not dismiss_reward_popup_if_present(context, f"{prefix}PackDismiss{step}", step_img):
                return True, False
            continue
        if not tap_point(context, f"{prefix}PackNext{step}", (640, 620)):
            return True, False
        if not sleep_with_stop(context, 0.9):
            return True, False

    _record_diag(diag, "card_pack", "opened", "已自动划开海岛卡包奖励并关闭展示与结算弹窗")
    return True, not is_stopping(context)


def _has_island_back_button(context: Context, frame: Any, prefix: str) -> bool:
    """仅在可以靠左上角返回的已知页面使用通用返回键。"""
    def read(key: str, roi: tuple[int, int, int, int]) -> list[dict[str, Any]]:
        return ocr_roi(context, frame, f"{prefix}{key}", roi)

    if is_island_trash_screen_entries(read("Trash", ISLAND_TRASH_HEADER_ROI)):
        return True
    if is_island_todo_entries(read("Todo", ISLAND_TODO_HEADER_ROI) + read("Level", ISLAND_TODO_LEVEL_ROI)):
        return True
    exchange = read("Exchange", ISLAND_EXCHANGE_HEADER_ROI)
    if is_island_exchange_shop_entries(exchange) or (
        exchange and is_island_exchange_shop_entries(exchange, read("ExchangeList", ISLAND_EXCHANGE_LIST_ROI))
    ):
        return True
    tabs = read("Tabs", ISLAND_OPS_TABS_ROI)
    if is_island_ops_overview_entries(tabs, read("Metrics", ISLAND_OPS_METRICS_ROI)):
        return True
    if is_island_ops_invest_entries(tabs, read("Invest", ISLAND_INVEST_SUMMARY_ROI)):
        return True
    if is_island_loot_locker_entries(read("Locker", ISLAND_LOOT_LOCKER_TITLE_ROI)):
        return True
    if is_island_formation_entries(read("Formation", ISLAND_FORMATION_BTN_ROI)):
        return True
    return _is_on_friend_island(context, frame, f"{prefix}Friend")


def _ensure_on_island_main(context: Context, prefix: str, *, max_backs: int = 4) -> bool:
    for step in range(max_backs):
        if is_stopping(context):
            return False
        img = safe_screencap(context)
        if img is None:
            return False
        if _is_on_island_main(context, img, f"{prefix}Chk{step}"):
            return True
        pack_entries = ocr_roi(context, img, f"{prefix}PackPrompt{step}", ISLAND_CARD_PACK_PROMPT_ROI)
        if is_island_card_pack_entries(pack_entries):
            return False
        if not dismiss_reward_popup_if_present(context, f"{prefix}Dismiss{step}", img):
            return False
        img2 = safe_screencap(context)
        if img2 is None:
            return False
        if _is_on_island_main(context, img2, f"{prefix}ChkAfter{step}"):
            return True
        # 检查是否处于经营报表居中弹窗
        rep = ocr_roi(context, img2, f"{prefix}RepChk{step}", ISLAND_REPORT_MODAL_ROI)
        if is_island_report_entries(rep):
            if not tap_point(context, f"{prefix}CloseReport{step}", ISLAND_REPORT_CLOSE_POINT):
                return False
            if not sleep_with_stop(context, 0.8):
                return False
            continue
        # 检查是否打开着好友抽屉
        fhdr = ocr_roi(context, img2, f"{prefix}FHdrChk{step}", ISLAND_FRIENDS_HEADER_ROI)
        if is_island_friends_drawer_entries(fhdr):
            if not tap_point(context, f"{prefix}CloseFriends{step}", ISLAND_FRIENDS_CLOSE_POINT):
                return False
            if not sleep_with_stop(context, 0.8):
                return False
            continue
        if not _has_island_back_button(context, img2, f"{prefix}Subpage{step}"):
            return False
        if not tap_point(context, f"{prefix}Back{step}", ISLAND_BACK_POINT):
            return False
        if not sleep_with_stop(context, 1.4):
            return False
    final_img = safe_screencap(context)
    return bool(final_img is not None and _is_on_island_main(context, final_img, f"{prefix}FinalChk"))


def _record_diag(
    diag: IslandDiagnosticRecorder | None,
    stage: str,
    event: str,
    detail: str = "",
    *,
    data: dict[str, Any] | None = None,
    level: str = "INFO",
) -> None:
    if diag is not None:
        diag.record(stage, event, detail, data=data, level=level)


def _capture_diag(diag: IslandDiagnosticRecorder | None, tag: str, image: Any) -> None:
    if diag is not None and image is not None:
        diag.capture_frame(tag, image)


def _dismiss_tooltip_and_restore(
    context: Context,
    prefix: str,
    *,
    is_friend_island: bool = False,
) -> bool:
    """轻点空白天区关闭误触打开的家具/NPC气泡，并校验仍在预期海岛视图。"""
    tap_point(context, f"{prefix}SkyDismiss", ISLAND_SKY_DISMISS_POINT)
    if not sleep_with_stop(context, 0.3):
        return False
    frame = safe_screencap(context)
    if frame is None:
        return False
    if is_friend_island:
        if _is_on_friend_island(context, frame, f"{prefix}FChk"):
            return True
        tap_point(context, f"{prefix}FBack", ISLAND_BACK_POINT)
        sleep_with_stop(context, 0.8)
        frame2 = safe_screencap(context)
        return bool(frame2 is not None and _is_on_friend_island(context, frame2, f"{prefix}FChk2"))
    if _is_on_island_main(context, frame, f"{prefix}MChk"):
        return True
    return _ensure_on_island_main(context, f"{prefix}MBack")


def _read_live_own_monster_count(context: Context, frame: Any, prefix: str) -> int | None:
    """在当前HUD可清晰读到双计数器时返回最新红怪数，否则返回 None 表示不确定。"""
    cnt_e = ocr_roi(context, frame, f"{prefix}HudCnt", ISLAND_COUNTS_HUD_ROI, include_score=True)
    parsed = parse_island_main_hud((), (), cnt_e)
    return parsed.get("active_monsters") if "visitors_current" in parsed else None


def _island_loading_bar(frame: Any) -> bool:
    """The thin white progress bar is separate from the changing loading caption."""
    if getattr(frame, "shape", ()) != (720, 1280, 3):
        return False
    # The filled line starts at x=40, y=666 on the normalized screen. Require
    # contrast on both sides so a white panel or a flash cannot prolong a wait.
    band = frame[660:676, 48:240].min(axis=2)
    return bool((band[6:9] >= 230).mean() > .94 and (band[:3] >= 230).mean() < .5
                and (band[-3:] >= 230).mean() < .5)


def _can_return_from_island(context: Context, prefix: str, frame: Any) -> bool:
    if _island_loading_bar(frame):
        return False
    if _is_on_island_main(context, frame, f"{prefix}Main"):
        return True
    sidebar = ocr_roi(context, frame, f"{prefix}Activity", ACTIVITY_HUB_SIDEBAR_ROI)
    if is_activity_hub_entries(sidebar):
        return True
    banner = ocr_roi(context, frame, f"{prefix}Banner", ISLAND_BANNER_ENTRY_ROI)
    if is_island_banner_entries(banner):
        return True
    return _has_island_back_button(context, frame, prefix)


def _return_to_lobby_from_island(context: Context, prefix: str) -> bool:
    returned = return_to_lobby(context, prefix, back_from=_can_return_from_island)
    if returned or wait_for_planning_lobby(context, prefix):
        return True
    # MuMu can still be at 89% after the usual five observations. Only an
    # actual loading frame extends the wait. Never navigate a second time.
    deadline = time.monotonic() + 120
    settling = 0
    for attempt in range(81):
        if is_stopping(context) or time.monotonic() > deadline:
            return False
        frame = safe_screencap(context)
        if frame is None or is_stopping(context):
            return False
        if _island_loading_bar(frame):
            settling = 3
        else:
            if unobstructed_lobby(context, f"{prefix}Loaded{attempt}", frame):
                return not is_stopping(context)
            if not settling:
                return False
            settling -= 1
        if attempt == 80 or not sleep_with_stop(context, 1.5):
            return False
    return False


def _navigate_lobby_to_island(context: Context, prefix: str) -> tuple[bool, str, dict[str, int], str]:
    """回到大厅读取 UID/资产后，通过活动中心 -> 经营活动 -> 海岛物语 -> 海岛入口进岛。"""
    if not _return_to_lobby_from_island(context, f"{prefix}ToLobby"):
        return False, "unknown", {}, "stopped" if is_stopping(context) else "not_in_lobby"

    uid = "unknown"
    drawer_wallet: dict[str, int] = {}
    drawer_img, drawer_entries = open_drawer(context, f"{prefix}Drawer", back_from=_can_return_from_island)
    if drawer_img is not None:
        read_uid = read_drawer_uid(context, f"{prefix}Uid", drawer_img)
        if read_uid:
            uid = read_uid
        drawer_wallet = parse_drawer_wallet(drawer_entries)
        tap_point(context, f"{prefix}CloseDrawer", DRAWER_CLOSE_POINT)
        if not sleep_with_stop(context, 0.65):
            return False, uid, drawer_wallet, "stopped"
    if uid == "unknown":
        return False, uid, {}, "drawer_uid_unreadable"

    if not open_activity_hub(context, f"{prefix}ActHub", back_from=_can_return_from_island):
        return False, uid, drawer_wallet, "stopped" if is_stopping(context) else "activity_hub_failed"

    tab_ok, _ = select_activity_tab(context, f"{prefix}SelectTab", "经营活动", ("海岛物语", "海岛"))
    if not tab_ok:
        return False, uid, drawer_wallet, "stopped" if is_stopping(context) else "island_tab_not_found"

    def _check_banner(frame: Any, idx: int) -> tuple[int, int] | None:
        entries = ocr_roi(context, frame, f"{prefix}Banner{idx}", ISLAND_BANNER_ENTRY_ROI)
        if not is_island_banner_entries(entries):
            return None
        for e in entries:
            if isinstance(e, dict) and "海岛入口" in str(e.get("text") or "").replace(" ", ""):
                if "center_x" in e and "center_y" in e:
                    return int(round(float(e["center_x"]))), int(round(float(e["center_y"])))
        return ISLAND_BANNER_ENTRY_POINT

    _, entry_pt, aborted = poll_screen(
        context,
        _check_banner,
        initial_delay=0.6,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, uid, drawer_wallet, "stopped"
    if not isinstance(entry_pt, tuple):
        return False, uid, drawer_wallet, "island_banner_not_found"
    tap_xy = entry_pt
    if not tap_point(context, f"{prefix}TapEntry", tap_xy):
        return False, uid, drawer_wallet, "stopped"

    _, entered, aborted = poll_screen(
        context,
        lambda frame, idx: True if _is_on_island_main(context, frame, f"{prefix}MainPoll{idx}") else None,
        initial_delay=2.4,
        interval=0.7,
        max_checks=7,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, uid, drawer_wallet, "stopped"
    if not entered:
        _return_to_lobby_from_island(context, f"{prefix}EnterFailLobby")
        return False, uid, drawer_wallet, "island_enter_timeout"
    return True, uid, drawer_wallet, "ok_activity_hub"


def _scan_report_modal(
    context: Context, prefix: str, diag: IslandDiagnosticRecorder | None = None,
) -> dict[str, Any]:
    if not tap_point(context, f"{prefix}OpenReport", ISLAND_REPORT_BTN_POINT):
        return {}

    def report_rows(frame: Any, index: int) -> list[dict[str, Any]] | None:
        rows = _spending_ocr(context, frame, f"{prefix}RepChk{index}", ISLAND_REPORT_MODAL_ROI)
        return rows if is_island_report_entries(rows) else None

    img, matched, aborted = poll_screen(
        context,
        report_rows,
        initial_delay=1.0,
        interval=0.45,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not matched or img is None:
        _ensure_on_island_main(context, f"{prefix}RepMissBack")
        return {}
    left_e = ocr_roi(context, img, f"{prefix}RepLeft", ISLAND_REPORT_LEFT_ROI)
    scores_e = _spending_ocr(context, img, f"{prefix}RepScores", ISLAND_REPORT_SCORES_ROI)
    basic_e = _spending_ocr(context, img, f"{prefix}RepBasic", ISLAND_REPORT_BASIC_ROI)
    data = parse_island_report_overview(left_e, scores_e, basic_e)
    if "total_visitors" in data:
        _capture_diag(diag, "report_visitors", img)
    if len(data["scores"]) < 7 and isinstance(matched, list):
        # The narrow score strip sometimes misses a solitary zero. Only use
        # high-confidence numbers at the score positions of this same frame.
        fallback = [
            e for e in matched
            if (pt := _entry_center(e)) and min(abs(pt[0] - x) for x in (696, 818, 938, 1060)) <= 32
            and min(abs(pt[1] - y) for y in (238, 288)) <= 18
            and str(e.get("text", "")).isdigit() and entry_score(e) >= 0.9
        ]
        for key, value in parse_island_report_overview([], fallback, [])["scores"].items():
            data["scores"].setdefault(key, value)
    tap_point(context, f"{prefix}CloseReport", ISLAND_REPORT_CLOSE_POINT)
    sleep_with_stop(context, 0.85)
    _ensure_on_island_main(context, f"{prefix}RepBack")
    return data


def _spending_ocr(
    context: Context, image: Any, name: str, roi: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """保留原始置信度，缺分候选不能按满分参与扣费或回执核验。"""
    entries = ocr_roi(context, image, name, roi, include_score=True)
    for entry in entries:
        entry.setdefault("score", 0.0)
    return entries


def _read_investment(context: Context, image: Any, prefix: str, suffix: str = "") -> dict[str, Any]:
    """首轮读取与每轮扣款后的复核使用同一套置信度检查。"""
    data = parse_island_ops_invest(
        _spending_ocr(context, image, f"{prefix}Rem{suffix}", ISLAND_INVEST_REMAINING_ROI),
        _spending_ocr(context, image, f"{prefix}Sum{suffix}", ISLAND_INVEST_SUMMARY_ROI),
    )
    data["cards"] = parse_island_invest_cards(
        _spending_ocr(context, image, f"{prefix}Cards{suffix}", ISLAND_INVEST_CARDS_ROI)
    )
    data["live_coins"] = parse_island_ops_coins(
        _spending_ocr(context, image, f"{prefix}Coins{suffix}", ISLAND_OPS_COINS_ROI)
    )
    return data


def _maybe_exec_island_invest(
    context: Context,
    prefix: str,
    *,
    ops_data: dict[str, Any],
    invest_data: dict[str, Any],
    reserve_coins: int,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> None:
    """在运营投资页按「分成>票价>减税 + 底线留存 + 零桦石 + 投后核验」安全执行可用投资。"""
    rem = int(invest_data.get("invest_remaining") or 0)
    if rem <= 0:
        known = invest_data.get("invest_remaining") == 0
        detail = "当前剩余投资次数为 0，已跳过。" if known else "未读清剩余投资次数，已跳过本次投资。"
        state.skipped.append(
            IslandActionOutcome(
                stage="auto_invest",
                action_type="auto_invest",
                target="海角城运营投资",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "auto_invest", "skipped_zero_remaining" if known else "remaining_unread", detail)
        return

    cur_coins = int(invest_data.get("live_coins") or 0)
    if cur_coins <= 0:
        guard_msg = "未能读取当前铁盟币余额，已按底线保护硬中止运营投资。"
        state.guard_aborts.append(
            IslandActionOutcome(
                stage="auto_invest",
                action_type="auto_invest",
                target="海角城运营投资",
                status="aborted",
                detail=guard_msg,
            )
        )
        _record_diag(diag, "auto_invest", "guard_unknown_coins", guard_msg, level="WARNING")
        return

    reason_labels = {
        "no_spendable_coins": "可动用铁盟币（超出留存底线部分）为 0，已按底线保护跳过",
        "exceeds_reserve": "候选投资所需铁盟币超出留存底线，已按底线保护跳过",
        "all_capped": "分成/票价/税率均已达目标上限，已跳过",
        "no_eligible_card": "未识别到安全可投的运营立牌（可能含桦石/已满）",
    }

    max_rounds = min(rem, 5)
    for step in range(max_rounds):
        if is_stopping(context):
            break
        cards = list(invest_data.get("cards") or [])
        spendable = max(0, int(cur_coins) - int(reserve_coins))
        chosen, pick_reason = choose_best_island_invest_card(
            cards,
            spendable_coins=spendable,
            share_ratio_pct=float(ops_data.get("share_ratio_pct", 35.0)),
            ticket_price=int(ops_data.get("ticket_price", 2000)),
            tax_rate_pct=float(ops_data.get("tax_rate_pct", 0.0)),
        )
        if chosen is None:
            detail = reason_labels.get(pick_reason, f"未执行投资（{pick_reason}）")
            if state.invest_executed_count == 0:
                state.skipped.append(
                    IslandActionOutcome(
                        stage="auto_invest",
                        action_type="auto_invest",
                        target="海角城运营投资",
                        status="skipped",
                        detail=detail,
                    )
                )
            _record_diag(
                diag,
                "auto_invest",
                f"skipped_{pick_reason}",
                detail,
                data={"cur_coins": cur_coins, "reserve_coins": reserve_coins, "spendable": spendable},
            )
            break

        before_rem = int(invest_data.get("invest_remaining") or 0)
        before_inv = int(invest_data.get("invested_total") or 0)
        tap_xy = chosen.get("tap_point")
        if not tap_xy or not tap_point(context, f"{prefix}ExecInv{step}", tap_xy):
            break
        # Some cards pay directly, while others open a separate confirmation.
        state.investment_balance_unread = True
        invest_data["live_coins"] = None
        if not sleep_with_stop(context, 0.9):
            break

        post_img = safe_screencap(context)
        if post_img is None:
            break
        conf_e = _spending_ocr(context, post_img, f"{prefix}InvConf{step}", ISLAND_INVEST_CONFIRM_MODAL_ROI)
        conf_text = "".join(str(e.get("text") or "") for e in conf_e if isinstance(e, dict))
        if "只有在海角城才能投资" in "".join(conf_text.split()):
            detail = "只有在海角城才能投资。本次已跳过，请在列车抵达海角城后再试。"
            state.skipped.append(IslandActionOutcome(
                stage="auto_invest", action_type="invest_requires_city", target="海角城运营投资",
                status="skipped", detail=detail,
            ))
            _record_diag(diag, "auto_invest", "invest_requires_city", detail)
            # 弹窗为地点提示，不是支付确认。重读当前余额，未读到时不得推定扣款或沿用旧余额。
            balance = parse_island_ops_coins(
                _spending_ocr(context, post_img, f"{prefix}InvRejectedCoins{step}", ISLAND_OPS_COINS_ROI)
            )
            invest_data["live_coins"] = balance
            state.investment_balance_unread = balance is None
            break
        if any(word in conf_text for word in ("确认", "确定", "取消", "桦石")):
            state.investment_balance_unread = False
            invest_data["live_coins"] = cur_coins
            confirm_xy = None if "投资成功" in conf_text else island_invest_confirm_point(conf_e, int(chosen["cost_coins"]))
            if confirm_xy is None:
                detail = "付款弹窗的铁盟币金额、币种或确认按钮未与立牌核对，已停止投资。"
                state.guard_aborts.append(IslandActionOutcome(
                    stage="auto_invest", action_type="auto_invest", target="海角城运营投资",
                    status="aborted", detail=detail,
                ))
                for entry in conf_e:
                    if entry.get("text", "").strip() == "取消" and "center_x" in entry and "center_y" in entry:
                        tap_point(context, f"{prefix}InvCancel{step}", (int(entry["center_x"]), int(entry["center_y"])))
                        break
                _record_diag(diag, "auto_invest", "payment_unverified", detail, level="WARNING")
                break
            if not tap_point(context, f"{prefix}InvConfirm{step}", confirm_xy):
                break
            state.investment_balance_unread = True
            invest_data["live_coins"] = None
            if not sleep_with_stop(context, 0.9):
                break

        # 直扣卡可能立即弹出专属结算层，也可能在付款确认后才出现。
        result_visible = is_island_invest_result_entries(conf_e)
        if not result_visible:
            if not dismiss_reward_popup_if_present(context, f"{prefix}InvReward{step}"):
                break
            after_img = safe_screencap(context)
            if after_img is None:
                break
            result_visible = is_island_invest_result_entries(
                _spending_ocr(context, after_img, f"{prefix}InvResult{step}", ISLAND_INVEST_CONFIRM_MODAL_ROI)
            )
        if result_visible:
            # 实机左下空白区远离所有投资按钮。扣款未核实时只可重读，不再点立牌。
            if not tap_point(context, f"{prefix}InvDismissResult{step}", (173, 550)):
                break
            if not sleep_with_stop(context, 1.5):
                break
            after_img = safe_screencap(context)
            if after_img is None:
                break
        cost = int(chosen["cost_coins"])
        after_parsed = _read_investment(context, after_img, f"{prefix}InvAfter", str(step))
        if result_visible:
            for retry in range(2):
                if after_parsed["live_coins"] == cur_coins - cost and (
                    after_parsed.get("invest_remaining") == before_rem - 1
                    or ("invested_total" in invest_data and after_parsed.get("invested_total") == before_inv + cost)
                ):
                    break
                if not sleep_with_stop(context, 0.75):
                    break
                frame = safe_screencap(context)
                if frame is not None:
                    after_parsed = _read_investment(context, frame, f"{prefix}InvAfter", f"{step}Retry{retry}")
        after_rem = int(after_parsed.get("invest_remaining", before_rem))
        after_inv = int(after_parsed.get("invested_total", before_inv))
        after_coins = after_parsed["live_coins"]
        invest_data["cards"] = after_parsed["cards"]
        invest_data["live_coins"] = after_coins
        state.investment_balance_unread = after_coins is None
        remaining_changed = "invest_remaining" in after_parsed and after_rem == before_rem - 1
        total_changed = "invested_total" in invest_data and after_inv == before_inv + cost
        if after_coins is not None and cur_coins - after_coins == cost and (remaining_changed or total_changed):
            state.invest_executed_count += 1
            state.invest_spent_coins += cost
            invest_data["invest_remaining"] = after_rem
            invest_data.update(after_parsed)
            cur_coins = after_coins
            detail = (
                f"执行运营投资 [{chosen.get('kind')}]（+{chosen.get('benefit_value')}，"
                f"消耗 {cost:,} 币，余次 {before_rem} -> {after_rem}）"
            )
            state.executed.append(
                IslandActionOutcome(
                    stage="auto_invest",
                    action_type="auto_invest",
                    target="海角城运营投资",
                    status="executed",
                    detail=detail,
                )
            )
            _record_diag(
                diag,
                "auto_invest",
                "invested",
                detail,
                data={
                    "kind": chosen.get("kind"),
                    "cost": cost,
                    "before_rem": before_rem,
                    "after_rem": after_rem,
                    "after_invested": after_inv,
                },
            )
            if not remaining_changed or after_rem <= 0:
                break
        else:
            detail = "投资后的余额和剩余次数或累计金额未核对一致，已停止后续投资。"
            if state.invest_executed_count == 0:
                state.skipped.append(
                    IslandActionOutcome(
                        stage="auto_invest",
                        action_type="auto_invest",
                        target="海角城运营投资",
                        status="skipped",
                        detail=detail,
                    )
                )
            _record_diag(diag, "auto_invest", "verify_unchanged", detail, level="WARNING")
            break


def _ops_coin_visible(image: Any, cx: int) -> bool:
    """The coin has a filled, shaded interior. A gold leading digit has thin strokes."""
    import numpy as np

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.dtype != np.uint8:
        return False
    h, w, channels = image.shape
    if h < 720 or w * 9 != h * 16 or channels < 3:
        return False
    ys = np.arange(630, 651) * h // 720
    xs = np.arange(cx - 10, cx + 11) * w // 1280
    b, g, r = image[ys[:, None], xs, :3].astype(np.int16).transpose(2, 0, 1)
    gold = (r > 95) & (r - b > 70) & (g - b > 44)
    return bool(315 <= gold.sum() <= 395 and gold[4:17, 4:17].sum() >= 165
                and gold[7:14].sum(axis=1).min() >= 17
                and r[3:7, 4:-4].mean() - r[-7:-3, 4:-4].mean() >= 35)


def _ops_coin_boundary(image: Any, x: int) -> bool:
    """The OCR boxes may overlap, but the coin and the first digit must be separate."""
    import numpy as np

    if not _ops_coin_visible(image, x - 9):
        return False
    h, w = image.shape[:2]
    ys = np.arange(629, 652) * h // 720
    xs = np.arange(x, x + 22) * w // 1280
    b, g, r = image[ys[:, None], xs, :3].astype(np.int16).transpose(2, 0, 1)
    ink = (r > 95) & (r - b > 70) & (g - b > 44)
    # The right edge of the solid icon ends inside the OCR box. Require
    # empty columns before the next glyph, without trimming the OCR crop.
    columns = ink.sum(axis=0)
    return bool(columns[0] >= 10 and any(
        not columns[i:i+3].any() and columns[i+3:].max() >= 8 for i in range(1, 8)
    ))


def _reread_ops_revenue(
    context: Context, image: Any, prefix: str, footer: list[dict[str, Any]],
) -> int | None:
    """Recheck a right-aligned amount when the adjacent coin looks like a small digit."""
    anchors = {"当前收益": (723, 644), "税后分成": (1033, 660), "收钱": (1169, 646)}
    amounts = []
    for entry in footer:
        text = str(entry.get("text") or "").strip()
        anchor = anchors.pop(text.strip("（）()"), None)
        if "score" not in entry:
            return None
        if anchor:
            center = _entry_center(entry)
            if (not center or entry_score(entry) < .8
                    or abs(center[0] - anchor[0]) > 15 or abs(center[1] - anchor[1]) > 8):
                return None
            continue
        box = _entry_box(entry)
        if not box or not text.isascii() or not (text.isdigit() or text in ("x", "X")):
            return None
        amounts.append((box, text, entry_score(entry)))
    if anchors or len(amounts) not in (2, 3):
        return None
    *fragments, ((x, y, w, h), digits, score) = sorted(amounts)
    if not (digits.isdigit() and score >= .8 and 900 <= x < 1060 and 1066 <= x + w <= 1076
            and 623 <= y <= 631 and 20 <= h <= 30 and y + h <= 655):
        return None
    # One icon can appear as "3" or as two small boxes ("x", "1").
    # Both must fit the icon. Never remove a full-height leading digit.
    for (sx, sy, sw, sh), tiny, weak in fragments:
        if not (0 < weak < .5 and len(tiny) == 1 and 5 <= sw <= 20 and 5 <= sh <= 15
                and abs(sy + sh / 2 - 640) <= 5):
            return None
    value = parse_integer(digits)
    if not value:
        return None
    (sx, _, sw, _), tiny, _ = fragments[0]
    if len(fragments) == 1 and tiny.isdigit() and 0 <= x - (sx + sw) <= 9:
        if not _ops_coin_visible(image, round(sx + sw / 2)):
            return None
    else:
        if not (12 <= x - sx <= 20 and all(box[0] + box[2] <= x + 5 for box, _, _ in fragments)
                and _ops_coin_boundary(image, x)):
            return None
    # Use this very frame. A weak, split, conflicting or clipped reread cannot
    # authorize collection. This recovery is never used as proof of a deposit.
    narrow = _spending_ocr(context, image, f"{prefix}OpsRevenueDigits", (x, 621, 1082 - x, 33))
    if len(narrow) != 1 or entry_score(narrow[0]) < .8:
        return None
    center = _entry_center(narrow[0])
    if not center or abs(center[0] - (x + w / 2)) > 6 or abs(center[1] - 640) > 5:
        return None
    return value if str(narrow[0].get("text") or "").strip() == digits else None


def _scan_and_maybe_claim_ops(
    context: Context,
    prefix: str,
    *,
    claim_revenue: bool,
    report_visitors: int | None = None,
    drawer_coins: int | None = None,
    auto_invest: bool = False,
    reserve_coins: int = 15_000_000,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """点击左下金币气泡进营运概览，读取营业与投资信息；按需收钱与投资。"""
    if not tap_point(context, f"{prefix}OpenOps", ISLAND_REVENUE_BUBBLE_POINT):
        return {}, {}
    img, matched, aborted = poll_screen(
        context,
        lambda frame, idx: True
        if is_island_ops_overview_entries(
            ocr_roi(context, frame, f"{prefix}OpsTab{idx}", ISLAND_OPS_TABS_ROI),
            ocr_roi(context, frame, f"{prefix}OpsBody{idx}", ISLAND_OPS_METRICS_ROI),
        )
        else None,
        initial_delay=1.2,
        interval=0.5,
        max_checks=5,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not matched or img is None:
        _ensure_on_island_main(context, f"{prefix}OpsMissBack")
        return {}, {}

    stay_e = ocr_roi(context, img, f"{prefix}OpsStay", ISLAND_OPS_STAY_DAYS_ROI)
    met_e = _spending_ocr(context, img, f"{prefix}OpsMetrics", ISLAND_OPS_METRICS_ROI)
    foot_e = _spending_ocr(context, img, f"{prefix}OpsFooter", ISLAND_OPS_FOOTER_ROI)
    ops_data = parse_island_ops_overview(stay_e, met_e, foot_e)
    if "pending_revenue_coins" not in ops_data:
        if has_visible_island_zero_revenue(img, foot_e):
            ops_data["pending_revenue_coins"] = 0
        elif (pending_check := _reread_ops_revenue(context, img, prefix, foot_e)) is not None:
            ops_data["pending_revenue_coins"] = pending_check
    state.zero_footer_candidate = ("pending_revenue_coins" not in ops_data
                                   and island_footer_zero_candidate(foot_e))
    visitor_readings = [ops_data["total_visitors"]] if "total_visitors" in ops_data else []

    pending = ops_data.get("pending_revenue_coins")
    after_pending = None
    claim_submitted = False
    if claim_revenue and pending is not None and pending > 0:
        collect_pt = ops_data.get("collect_point") or ISLAND_OPS_COLLECT_POINT
        if tap_point(context, f"{prefix}ClaimRev", collect_pt):
            claim_submitted = True
            sleep_with_stop(context, 1.1)
            cleared = dismiss_reward_popup_if_present(context, f"{prefix}ClaimRevReward")
            after_img = safe_screencap(context) if cleared else None
            if after_img is not None:
                after_foot = _spending_ocr(context, after_img, f"{prefix}OpsAfterFoot", ISLAND_OPS_FOOTER_ROI)
                after_stay = ocr_roi(context, after_img, f"{prefix}OpsAfterStay", ISLAND_OPS_STAY_DAYS_ROI)
                after_met = _spending_ocr(context, after_img, f"{prefix}OpsAfterMet", ISLAND_OPS_METRICS_ROI)
                after_parsed = parse_island_ops_overview(after_stay, after_met, after_foot)
                after_pending = after_parsed.get("pending_revenue_coins")
                if "total_visitors" in after_parsed:
                    visitor_readings.append(after_parsed["total_visitors"])
    elif claim_revenue:
        detail = "当前待领收益为 0，已跳过收钱。" if pending == 0 else "未读清待领收益金额，未点击收钱。"
        state.skipped.append(
            IslandActionOutcome(
                stage="claim_revenue",
                action_type="collect_revenue",
                target="管理中心营运收益",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "claim_revenue", "zero" if pending == 0 else "unread", detail)

    # 领取后已有独立帧可用于核对。仅当存在分歧且未复核时，才额外截图一次。
    confirmed, visitor_note = reconcile_island_visitors(report_visitors, visitor_readings)
    if visitor_note:
        _capture_diag(diag, "ops_visitors", img)
        if confirmed is None and not is_stopping(context):
            frame = safe_screencap(context)
            if frame is not None:
                metrics = _spending_ocr(context, frame, f"{prefix}OpsVisitorsCheck", ISLAND_OPS_METRICS_ROI)
                tabs = ocr_roi(context, frame, f"{prefix}OpsVisitorsTabs", ISLAND_OPS_TABS_ROI)
                if is_island_ops_overview_entries(tabs, metrics):
                    count = parse_island_ops_overview((), metrics, ()).get("total_visitors")
                    if count is not None:
                        visitor_readings.append(count)
                        _capture_diag(diag, "ops_visitors_check", frame)

    # 切到「投资」页签读取剩余次数、已投总额与 3 张立牌，若开启 auto_invest 则按底线执行
    invest_data: dict[str, Any] = {}
    if tap_point(context, f"{prefix}TapInvestTab", ISLAND_OPS_INVEST_TAB_POINT):
        inv_img, inv_ok, inv_aborted = poll_screen(
            context,
            lambda frame, idx: True
            if is_island_ops_invest_entries(
                ocr_roi(context, frame, f"{prefix}InvTab{idx}", ISLAND_OPS_TABS_ROI),
                ocr_roi(context, frame, f"{prefix}InvSumChk{idx}", ISLAND_INVEST_SUMMARY_ROI),
            )
            else None,
            initial_delay=0.9,
            interval=0.45,
            max_checks=4,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if not inv_aborted and inv_ok and inv_img is not None:
            invest_data = _read_investment(context, inv_img, f"{prefix}Inv")
            cards = invest_data["cards"]
            live_coins_top = invest_data["live_coins"]
            _record_diag(
                diag,
                "scan",
                "invest_cards",
                f"解析到 {len(cards)} 张运营投资卡（实时铁盟币={live_coins_top}）",
                data={"live_coins": live_coins_top, "cards": cards},
            )
    # 收钱后「当前收益」常为空。仅在未投资前的实测余额差与待收全额相等时补证。
    if claim_submitted and pending is not None:
        coins = invest_data.get("live_coins")
        if after_pending is None and drawer_coins is not None and coins is not None and coins - drawer_coins == pending:
            after_pending = 0
        claimed = max(0, pending - after_pending) if after_pending is not None else 0
        ops_data["pending_revenue_coins"] = after_pending
        state.revenue_claimed_coins += claimed
        status = "executed" if claimed else "skipped"
        detail = (
            f"收取待领收益 {claimed:,} 铁盟币（收后待领 {after_pending:,}）"
            if claimed else "领取后未核实待领收益减少，尚未计入到账金额。"
        )
        (state.executed if claimed else state.skipped).append(IslandActionOutcome(
            stage="claim_revenue", action_type="collect_revenue", target="管理中心营运收益",
            status=status, detail=detail,
        ))
        _record_diag(diag, "claim_revenue", status, detail)
    if auto_invest and invest_data:
        _maybe_exec_island_invest(
            context, prefix, ops_data=ops_data, invest_data=invest_data,
            reserve_coins=reserve_coins, state=state, diag=diag,
        )
        # 投资页展示额外增益，当前总分成、票价和税率必须回营收概览读取。
        if state.invest_executed_count and not state.investment_balance_unread and not is_stopping(context):
            frame = safe_screencap(context)
            if frame is not None and is_island_ops_invest_entries(
                ocr_roi(context, frame, f"{prefix}RefreshTabs", ISLAND_OPS_TABS_ROI),
                ocr_roi(context, frame, f"{prefix}RefreshSummary", ISLAND_INVEST_SUMMARY_ROI),
            ) and tap_point(context, f"{prefix}RefreshOverview", ISLAND_OPS_OVERVIEW_TAB_POINT):
                for idx in range(3):
                    if not sleep_with_stop(context, 0.7):
                        break
                    frame = safe_screencap(context)
                    if frame is None:
                        continue
                    tabs = ocr_roi(context, frame, f"{prefix}RefreshOpsTabs{idx}", ISLAND_OPS_TABS_ROI)
                    metrics = _spending_ocr(context, frame, f"{prefix}RefreshOpsMetrics{idx}", ISLAND_OPS_METRICS_ROI)
                    if is_island_ops_overview_entries(tabs, metrics):
                        refreshed = parse_island_ops_overview((), metrics, ())
                        if "total_visitors" in refreshed:
                            visitor_readings.append(refreshed["total_visitors"])
                        ops_data.update(refreshed)
                        break

    if visitor_readings:
        ops_data["total_visitors"], visitor_note = reconcile_island_visitors(report_visitors, visitor_readings)
        if visitor_note:
            ops_data["visitor_note"] = visitor_note
            _record_diag(diag, "scan", "visitor_readings", visitor_note, data={
                "report": report_visitors, "ops": visitor_readings, "confirmed": ops_data["total_visitors"],
            })
    _ensure_on_island_main(context, f"{prefix}OpsBack")
    return ops_data, invest_data


def _scan_exchange_shop_readonly(
    context: Context,
    prefix: str,
    *,
    diag: IslandDiagnosticRecorder | None = None,
) -> dict[str, Any]:
    """只读扫描「海岛兑换处」顶栏货币（排球奖币/贝币）与商品价目库存，严禁点击兑换按钮。"""
    if not tap_point(context, f"{prefix}OpenExch", ISLAND_EXCHANGE_BTN_POINT):
        return {}
    img, ok, aborted = poll_screen(
        context,
        lambda frame, idx: True
        if is_island_exchange_shop_entries(
            ocr_roi(context, frame, f"{prefix}ExchHdr{idx}", ISLAND_EXCHANGE_HEADER_ROI),
            ocr_roi(context, frame, f"{prefix}ExchListChk{idx}", ISLAND_EXCHANGE_LIST_ROI),
        )
        else None,
        initial_delay=1.0,
        interval=0.45,
        # The exchange header can first appear on the fifth frame. Observe
        # without tapping the underlying island or any exchange button.
        max_checks=12,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return {}
    if not ok or img is None:
        _record_diag(diag, "scan", "exchange_shop_miss", "未能确认海岛兑换处界面，跳过本次读取。", level="WARNING")
        _ensure_on_island_main(context, f"{prefix}ExchMissBack")
        return {}
    cur_e = ocr_roi(context, img, f"{prefix}ExchCur", ISLAND_EXCHANGE_CURRENCIES_ROI)
    list_e = ocr_roi(context, img, f"{prefix}ExchList", ISLAND_EXCHANGE_LIST_ROI)
    data = parse_island_exchange_shop(cur_e, list_e)
    for attempt in range(3):
        if all(key in data for key in ("volleyball_coins", "shell_coins")) or not sleep_with_stop(context, 0.45):
            break
        frame = safe_screencap(context)
        if frame is None or not is_island_exchange_shop_entries(
            ocr_roi(context, frame, f"{prefix}ExchRetryHdr{attempt}", ISLAND_EXCHANGE_HEADER_ROI),
            ocr_roi(context, frame, f"{prefix}ExchRetryList{attempt}", ISLAND_EXCHANGE_LIST_ROI),
        ):
            continue
        fresh = parse_island_exchange_shop(
            ocr_roi(context, frame, f"{prefix}ExchRetryCur{attempt}", ISLAND_EXCHANGE_CURRENCIES_ROI), (),
        )
        for key in ("volleyball_coins", "shell_coins"):
            if key in fresh:
                data[key] = fresh[key]
    # 兑换页的大额铁盟币可能只读到末六位。钱包以管理中心或大厅的完整读数为准。
    data.pop("coins", None)
    _record_diag(
        diag,
        "scan",
        "exchange_shop",
        f"海岛兑换处只读扫描完成：排球币={data.get('volleyball_coins', '未读')}, 贝币={data.get('shell_coins', '未读')}, 商品={len(data.get('items', []))}项",
        data=data,
    )
    _ensure_on_island_main(context, f"{prefix}ExchBack")
    return data


def _verify_expansion_tickets(
    state: _IslandExecState,
    modal: dict[str, Any],
    tickets_before: int | None,
    tickets_after: int | None,
    diag: IslandDiagnosticRecorder | None,
    *,
    reward_tickets: int = 0,
) -> bool:
    """同一笔已提交的扩建只入账一次。以精确主界面余额核对，不从弹窗缩写倒推。"""
    cost_coins = int(modal.get("cost_coins") or 0)
    cost_tickets = int(modal.get("cost_tickets") or 0)
    if (
        not state.expansion_submitted or not state.expansion_pending or state.islands_expanded
        or tickets_before is None or tickets_after is None
        or cost_coins <= 0 or cost_tickets <= 0
        or tickets_before + reward_tickets - tickets_after != cost_tickets
    ):
        return False
    state.expansion_pending = False
    state.expansion_tickets_after = tickets_after
    state.islands_expanded = 1
    state.expand_spent_coins = cost_coins
    state.expand_spent_tickets = cost_tickets
    detail = f"海岛扩建成功（消耗 {cost_coins:,} 币 + {cost_tickets:,} 资材券，单趟上限 1 次）"
    state.executed.append(IslandActionOutcome(
        stage="auto_expand", action_type="auto_expand", target="海岛扩建",
        status="executed", detail=detail,
    ))
    _record_diag(diag, "auto_expand", "expanded", detail, data={
        "cost_coins": cost_coins, "cost_tickets": cost_tickets,
        "tickets_before": tickets_before, "tickets_after": tickets_after, "reward_tickets": reward_tickets,
    })
    return True


def _expansion_reward_totals(state: _IslandExecState) -> tuple[int, int] | None:
    """仅合并扩建后逐场读到的奖励，不从余额倒推掉落或计算其他未定额的奖励。"""
    if (state.todo_rewards_claimed or state.friend_clean_attempts
            or any(item.action_type == "claim_loot_locker" for item in state.executed)
            or len(state.battle_rewards) != state.own_monsters_cleared + state.friend_monsters_helped):
        return None
    coins = tickets = 0
    for reward in state.battle_rewards:
        if not reward.get("coins") or not reward.get("tickets"):
            return None
        coins += reward["coins"]
        tickets += reward["tickets"]
    return coins, tickets


def _reconcile_before_rewards(
    context: Context, prefix: str, state: _IslandExecState, modal: dict[str, Any],
    tickets_before: int | None, diag: IslandDiagnosticRecorder | None,
) -> None:
    """扩建后金额会延迟刷新，必须在战斗、事项等改变余额之前独立核账。"""
    if not state.expansion_pending or tickets_before is None:
        return
    for idx in range(12):
        if not sleep_with_stop(context, 0.8):
            return
        frame = safe_screencap(context)
        if frame is None or not _is_on_island_main(context, frame, f"{prefix}DebitMain{idx}"):
            continue
        hud = parse_island_main_hud((), (), (), ticket_entries=_spending_ocr(
            context, frame, f"{prefix}DebitTickets{idx}", ISLAND_TICKETS_ROI,
        ))
        if _verify_expansion_tickets(state, modal, tickets_before, hud.get("material_tickets"), diag):
            return


def _read_expansion_lobby_coins(context: Context, prefix: str, expected: int | None) -> int | None:
    """已确认回到大厅后只读左下「资产」，不再进海岛、点头像或打开抽屉。"""
    readings: list[int] = []
    for idx in range(3):
        if is_stopping(context) or (idx and not sleep_with_stop(context, 0.6)):
            break
        frame = safe_screencap(context)
        if frame is None:
            continue
        rows = _spending_ocr(context, frame, f"{prefix}LobbyAssets{idx}", (200, 675, 190, 35))
        if not any(e.get("text") == "资产" and float(e.get("score") or 0) >= 0.8 for e in rows):
            continue
        values = {
            int(text) for e in rows if float(e.get("score") or 0) >= 0.9
            if (text := str(e.get("text", "")).strip()).isascii() and text.isdigit() and len(text) <= 13
        }
        if len(values) != 1:
            continue
        balance = values.pop()
        if balance == expected:
            return balance
        readings.append(balance)
    if len(readings) >= 2 and readings[-1] == readings[-2]:
        return readings[-1]
    return None


def _scan_and_maybe_expand_island(
    context: Context,
    prefix: str,
    *,
    allow_execute: bool,
    current_level: int,
    live_coins: int | None,
    live_tickets: int | None,
    reserve_coins: int,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> dict[str, Any]:
    """点击底栏「扩建」扫描下一岛需求；未开启自动扩建、处于PlanOnly或护栏未通过时一律点「取消」。"""
    if state.expansion_submitted:
        return {}
    if not tap_point(context, f"{prefix}OpenExp", ISLAND_EXPAND_BTN_POINT):
        return {}

    def expansion_result(frame: Any, idx: int) -> str | None:
        entries = _spending_ocr(context, frame, f"{prefix}ExpChk{idx}", ISLAND_EXPAND_MODAL_ROI)
        if is_island_expand_modal_entries(entries):
            return "modal"
        return "limit" if is_island_expand_limit(entries) else None

    img, ok, aborted = poll_screen(
        context,
        expansion_result,
        initial_delay=0.9,
        interval=0.45,
        max_checks=3,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not ok or img is None or ok == "limit":
        at_limit = not aborted and img is not None and ok == "limit"
        detail = "海岛规模已达上限，已解锁全部 6 岛。" if at_limit else "未确认扩建弹窗或规模上限，未执行扩建。"
        _record_diag(diag, "auto_expand", "limit" if at_limit else "no_modal", detail)
        if allow_execute:
            state.skipped.append(
                IslandActionOutcome(
                    stage="auto_expand",
                    action_type="auto_expand",
                    target="海岛扩建",
                    status="skipped",
                    detail=detail,
                )
            )
        _ensure_on_island_main(context, f"{prefix}ExpNoModalBack")
        return {"unlocked_islands": 6} if at_limit else {}

    modal_e = _spending_ocr(context, img, f"{prefix}ExpModal", ISLAND_EXPAND_MODAL_ROI)
    btn_e = _spending_ocr(context, img, f"{prefix}ExpBtns", ISLAND_EXPAND_BUTTONS_ROI)
    modal_data = parse_island_expand_modal(modal_e, btn_e)
    _record_diag(
        diag,
        "scan",
        "expand_modal",
        f"海岛扩建需求：LV{modal_data.get('required_level', 0)} · {modal_data.get('cost_coins', 0):,}币 + {modal_data.get('cost_tickets', 0):,}券",
        data={k: v for k, v in modal_data.items() if k not in ("cancel_point", "confirm_point")}
        | {
            "has_confirm_btn": modal_data.get("confirm_point") is not None,
        },
    )

    if not allow_execute:
        tap_point(context, f"{prefix}ExpReadOnlyCancel", modal_data["cancel_point"])
        sleep_with_stop(context, 0.55)
        _ensure_on_island_main(context, f"{prefix}ExpReadOnlyBack")
        return modal_data

    safe_ok, reason = evaluate_island_expand_safe(
        modal_data,
        current_level=current_level,
        live_coins=live_coins,
        live_tickets=live_tickets,
        reserve_coins=reserve_coins,
    )
    if not safe_ok:
        tap_point(context, f"{prefix}ExpGuardCancel", modal_data["cancel_point"])
        sleep_with_stop(context, 0.55)
        is_guard = any(kw in reason for kw in ("桦石", "未能完整", "未安全识别", "未知"))
        target_list = state.guard_aborts if is_guard else state.skipped
        target_list.append(
            IslandActionOutcome(
                stage="auto_expand",
                action_type="auto_expand",
                target="海岛扩建",
                status="aborted" if is_guard else "skipped",
                detail=reason,
            )
        )
        _record_diag(
            diag,
            "auto_expand",
            "guard_abort" if is_guard else "skipped",
            reason,
            level="WARNING" if is_guard else "INFO",
        )
        _ensure_on_island_main(context, f"{prefix}ExpCancelBack")
        return modal_data

    confirm_pt = modal_data["confirm_point"]
    if tap_point(context, f"{prefix}ExpConfirm", confirm_pt):
        state.expansion_submitted = True
        sleep_with_stop(context, 1.4)
        cleared = dismiss_reward_popup_if_present(context, f"{prefix}ExpReward")
        after_img = safe_screencap(context) if cleared else None
        still_open = bool(
            after_img is not None
            and is_island_expand_modal_entries(
                ocr_roi(context, after_img, f"{prefix}ExpAfterChk", ISLAND_EXPAND_MODAL_ROI)
            )
        )
        after_tickets = None
        if after_img is not None and not still_open and _is_on_island_main(context, after_img, f"{prefix}ExpAfterMain"):
            after_hud = parse_island_main_hud((), (), (), ticket_entries=_spending_ocr(
                context, after_img, f"{prefix}ExpAfterTickets", ISLAND_TICKETS_ROI,
            ))
            after_tickets = after_hud.get("material_tickets")
        state.expansion_tickets_after = after_tickets
        if still_open:
            tap_point(context, f"{prefix}ExpRetryCancel", modal_data["cancel_point"])
            sleep_with_stop(context, 0.55)
            detail = "点击扩建确认后弹窗仍未关闭，已点击取消并中止计入扩建"
            state.skipped.append(
                IslandActionOutcome(
                    stage="auto_expand",
                    action_type="auto_expand",
                    target="海岛扩建",
                    status="skipped",
                    detail=detail,
                )
            )
            _record_diag(diag, "auto_expand", "confirm_still_open", detail, level="WARNING")
        else:
            state.expansion_pending = True
            if not _verify_expansion_tickets(state, modal_data, live_tickets, after_tickets, diag):
                _record_diag(diag, "auto_expand", "pending", "已提交扩建，等待执行后刷新资材券。")
    _ensure_on_island_main(context, f"{prefix}ExpDoneBack")
    return modal_data


def _scan_and_maybe_collect_trash(
    context: Context,
    prefix: str,
    *,
    collect_trash: bool,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> dict[str, Any]:
    """打开海岛垃圾产出总览读取等级与暂存容量；仅在 collect_trash=True 时安全点击右侧「一键收取」。"""
    if not tap_point(context, f"{prefix}TapBroom", ISLAND_BROOM_BTN_POINT):
        if collect_trash:
            detail = "未能点击扫帚打开海岛垃圾产出总览。"
            state.skipped.append(IslandActionOutcome(
                stage="collect_trash", action_type="collect_trash", target="海岛垃圾产出总览",
                status="failed", detail=detail,
            ))
            _record_diag(diag, "collect_trash", "broom_failed", detail, level="WARNING")
        return {}
    img, ok, aborted = poll_screen(
        context,
        lambda frame, idx: True
        if is_island_trash_screen_entries(ocr_roi(context, frame, f"{prefix}TrashChk{idx}", ISLAND_TRASH_HEADER_ROI))
        else None,
        initial_delay=1.1,
        interval=0.5,
        max_checks=5,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not ok or img is None:
        if collect_trash:
            state.skipped.append(
                IslandActionOutcome(
                    stage="collect_trash",
                    action_type="collect_trash",
                    target="海岛垃圾产出总览",
                    status="failed",
                    detail="未能打开海岛垃圾产出总览界面",
                )
            )
            _record_diag(diag, "collect_trash", "open_failed", "未能打开海岛垃圾产出总览界面", level="WARNING")
            _capture_diag(diag, "trash_open_fail", safe_screencap(context))
        _ensure_on_island_main(context, f"{prefix}TrashMissBack")
        return {}

    hdr_e = ocr_roi(context, img, f"{prefix}TrashHdr", ISLAND_TRASH_HEADER_ROI, include_score=True)
    pend_e = ocr_roi(context, img, f"{prefix}TrashPend", ISLAND_TRASH_PENDING_ROI, include_score=True)
    mac_e = ocr_roi(context, img, f"{prefix}TrashMac", ISLAND_TRASH_MACHINE_ROI)
    sto_e = _spending_ocr(context, img, f"{prefix}TrashSto", ISLAND_TRASH_STORAGE_ROI)
    trash_info = parse_island_trash_screen(hdr_e, pend_e, mac_e, sto_e)
    if "producing_islands" not in trash_info and "trash_rate_per_hour" in trash_info:
        # The full header can miss the leftmost rate. Re-read the same frame
        # and require the complete numbered columns to add up to the total.
        columns = _spending_ocr(context, img, f"{prefix}TrashColumns", ISLAND_TRASH_COLUMNS_ROI)
        trash_info = parse_island_trash_screen(hdr_e, pend_e, mac_e, sto_e, column_entries=columns)

    if not collect_trash:
        _ensure_on_island_main(context, f"{prefix}TrashReadOnlyBack")
        return trash_info

    if "trash_blocks_stored" not in trash_info:
        state.skipped.append(IslandActionOutcome(
            stage="collect_trash", action_type="collect_trash", target="海岛垃圾站一键收取",
            status="skipped", detail="未读到当前暂存量，已跳过收取。",
        ))
        _ensure_on_island_main(context, f"{prefix}TrashUnknownBack")
        return trash_info
    stored_before = int(trash_info["trash_blocks_stored"])
    if stored_before <= 0:
        detail = f"暂存区为空（0/{trash_info.get('trash_blocks_cap', 0)}）"
        state.skipped.append(
            IslandActionOutcome(
                stage="collect_trash",
                action_type="collect_trash",
                target="海岛垃圾站一键收取",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "collect_trash", "skipped", detail)
        _ensure_on_island_main(context, f"{prefix}TrashEmptyBack")
        return trash_info

    act_e = ocr_roi(context, img, f"{prefix}TrashBtns", ISLAND_TRASH_ACTIONS_ROI)
    collect_pt = find_island_trash_collect_point(act_e)
    if collect_pt is None:
        guard_msg = "未安全识别到右侧【一键收取】按钮，已触发防误触【一键处理】硬护栏跳过。"
        state.guard_aborts.append(
            IslandActionOutcome(
                stage="collect_trash",
                action_type="collect_trash",
                target="海岛垃圾站一键收取",
                status="aborted",
                detail=guard_msg,
            )
        )
        _record_diag(diag, "collect_trash", "guard_abort", guard_msg, level="WARNING")
        _capture_diag(diag, "trash_guard_abort", img)
        _ensure_on_island_main(context, f"{prefix}TrashGuardBack")
        return trash_info

    if tap_point(context, f"{prefix}TapCollect", collect_pt):
        # A short-lived storage warning can disappear before the reward check.
        # The stationary "停止压缩" label describes the island, not the train.
        notice = ""
        if sleep_with_stop(context, 0.25):
            feedback = safe_screencap(context)
            if feedback is not None:
                messages = ocr_roi(context, feedback, f"{prefix}TrashFeedback", ISLAND_TRASH_FEEDBACK_ROI, include_score=True)
                notice = island_trash_blocked_notice(messages)
                if notice:
                    trash_info["collection_blocked"] = True
        sleep_with_stop(context, 0.85)
        cleared = dismiss_reward_popup_if_present(context, f"{prefix}TrashReward")
        stored_after = stored_before
        confirmed = False
        # 收取会直接把垃圾转移到列车压缩区，不一定有奖励弹窗。只等待回读，不重复点击。
        for attempt in range(3 if cleared else 0):
            if attempt and not sleep_with_stop(context, 0.55):
                break
            after_img = safe_screencap(context)
            if after_img is None:
                continue
            # PC 端首帧有时只读到图标。回读暂存量时也核对同帧容量提示，避免将残缺
            # 的库存读数当成收取成功。暂存量达到上限本身不能证明被拒绝。
            if not notice and stored_before >= int(trash_info.get("trash_blocks_cap") or 0):
                messages = ocr_roi(context, after_img, f"{prefix}TrashFeedbackAfter{attempt}",
                                   ISLAND_TRASH_FEEDBACK_ROI, include_score=True)
                notice = island_trash_blocked_notice(messages)
                if notice:
                    trash_info["collection_blocked"] = True
            after_sto = _spending_ocr(context, after_img, f"{prefix}TrashStoAfter{attempt}", ISLAND_TRASH_STORAGE_ROI)
            after_parsed = parse_island_trash_screen(hdr_e, pend_e, mac_e, after_sto)
            if ("trash_blocks_stored" not in after_parsed or
                    after_parsed.get("trash_blocks_cap") != trash_info.get("trash_blocks_cap")):
                continue
            confirmed = True
            stored_after = int(after_parsed["trash_blocks_stored"])
            trash_info["trash_blocks_stored"] = stored_after
            if stored_after < stored_before:
                break
        delta = 0 if notice else max(0, stored_before - stored_after)
        state.trash_blocks_collected += delta
        if delta:
            detail = f"收取海岛垃圾块 {delta} 块（暂存 {stored_before} -> {stored_after}）"
        else:
            cap = trash_info.get("trash_blocks_cap")
            status = f"暂存 {stored_before} → {stored_after}" if confirmed else "收取后未读到可靠暂存量"
            if cap and stored_after >= cap:
                status += f"，海岛暂存区达到上限（{stored_after}/{cap}）"
            reason = f"界面提示「{notice}」，未能收取" if notice else "未核实收取，列车压缩区余量未知"
            detail = f"{status}。{reason}，未使用付费处理。"
        (state.executed if delta else state.skipped).append(
            IslandActionOutcome(
                stage="collect_trash",
                action_type="collect_trash",
                target="海岛垃圾站一键收取",
                status="executed" if delta else "skipped",
                detail=detail,
            )
        )
        _record_diag(
            diag,
            "collect_trash",
            "blocked" if notice else "collected" if delta else "unconfirmed",
            detail,
            level="INFO" if delta else "WARNING",
            data={"stored_before": stored_before, "stored_after": stored_after if confirmed else None,
                  "collected": delta, "notice": notice},
        )
    else:
        detail = "未能点击海岛垃圾站「一键收取」。"
        state.skipped.append(IslandActionOutcome(
            stage="collect_trash", action_type="collect_trash", target="海岛垃圾站一键收取",
            status="failed", detail=detail,
        ))
        _record_diag(diag, "collect_trash", "tap_failed", detail, level="WARNING")
    _ensure_on_island_main(context, f"{prefix}TrashDoneBack")
    return trash_info


def _exec_claim_todo_rewards(
    context: Context,
    prefix: str,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> int:
    state.todo_state = "unverified"
    if not tap_point(context, f"{prefix}OpenTodo", ISLAND_TODO_BTN_POINT):
        state.skipped.append(IslandActionOutcome(
            stage="claim_todo", action_type="claim_todo", target="事项一览",
            status="failed", detail="未能点击事项一览入口。",
        ))
        return 0
    img, ok, aborted = poll_screen(
        context,
        lambda frame, idx: True
        if is_island_todo_entries(
            ocr_roi(context, frame, f"{prefix}TodoChk{idx}", ISLAND_TODO_BUTTONS_ROI)
            + ocr_roi(context, frame, f"{prefix}TodoLvl{idx}", ISLAND_TODO_LEVEL_ROI)
        )
        else None,
        initial_delay=1.0,
        interval=0.45,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not ok:
        state.skipped.append(
            IslandActionOutcome(
                stage="claim_todo",
                action_type="claim_todo",
                target="事项一览",
                status="failed",
                detail="未能进入事项一览界面",
            )
        )
        _record_diag(diag, "claim_todo", "open_failed", "未能进入事项一览界面", level="WARNING")
        _capture_diag(diag, "todo_open_fail", safe_screencap(context))
        _ensure_on_island_main(context, f"{prefix}TodoMissBack")
        return 0

    def _read_todo_state(frame: Any, tag: str) -> tuple[list[tuple[int, int]], tuple[int, int], list[dict[str, Any]]]:
        btn_entries = ocr_roi(context, frame, f"{prefix}TodoBtns{tag}", ISLAND_TODO_BUTTONS_ROI, include_score=True)
        pts = find_island_todo_claim_points(btn_entries)
        sig = (len(pts), pts[0][1] // 12 if pts else -1)
        return pts, sig, btn_entries

    claimed = 0
    cur = img
    unchanged_sig: tuple[int, int] | None = None
    tried_alt_y = False
    stopped_unchanged = False

    for step in range(12):
        if claimed >= 8 or is_stopping(context):
            break
        if cur is None:
            cur = safe_screencap(context)
        if cur is None:
            break
        claim_pts, before_sig, buttons = _read_todo_state(cur, f"{step}")
        if not claim_pts:
            if island_todo_resolved_rows(buttons) and not island_todo_has_pending(buttons):
                state.todo_state = "clear"
            break

        if before_sig == unchanged_sig:
            if not tried_alt_y:
                tap_xy = claim_pts[0]
                tried_alt_y = True
            else:
                stopped_unchanged = True
                _record_diag(
                    diag,
                    "claim_todo",
                    "unchanged_stop",
                    "点击领取圆钮及文字区后列表无变化，停止重复点击",
                    level="WARNING",
                )
                break
        else:
            tap_xy = island_todo_claim_circle_point(claim_pts[0])
            tried_alt_y = False

        if not tap_point(context, f"{prefix}TodoClaim{step}", tap_xy):
            break
        if not sleep_with_stop(context, 0.95):
            break

        mid_img = safe_screencap(context)
        popup_seen = False
        if mid_img is not None:
            pack_handled, pack_ok = _handle_island_card_pack_if_present(
                context,
                f"{prefix}TodoPack{step}",
                mid_img,
                diag=diag,
            )
            if not pack_ok:
                break
            if pack_handled:
                popup_seen = True
            else:
                reward_t = ocr_roi(context, mid_img, f"{prefix}TodoRTitle{step}", REWARD_POPUP_TITLE_ROI)
                reward_h = ocr_roi(context, mid_img, f"{prefix}TodoRHint{step}", REWARD_POPUP_HINT_ROI)
                popup_seen = has_reward_popup_entries(reward_t, reward_h)
                if not dismiss_reward_popup_if_present(context, f"{prefix}TodoReward{step}", mid_img):
                    break

        after_img = safe_screencap(context)
        if after_img is None:
            break

        after_pts, after_sig, after_btns = _read_todo_state(after_img, f"After{step}")
        after_lvl = ocr_roi(context, after_img, f"{prefix}TodoLvlAfter{step}", ISLAND_TODO_LEVEL_ROI)
        still_on_todo = is_island_todo_entries(after_btns + after_lvl)

        # OCR title jitter alone cannot confirm a reward or reset the tap limit.
        resolved = island_todo_resolved_rows(after_btns)
        if popup_seen or (still_on_todo and len(after_pts) < len(claim_pts)
                          and not island_todo_has_pending(after_btns, claim_pts[0][1])
                          and any(abs(y - claim_pts[0][1]) <= 24 for y in resolved)):
            claimed += 1
            unchanged_sig = None
            tried_alt_y = False
            _record_diag(
                diag,
                "claim_todo",
                f"claimed_{step}",
                f"成功领取第 {claimed} 项任务奖励（tap={tap_xy}, popup={popup_seen}）",
            )
        else:
            unchanged_sig = after_sig if after_pts and abs(after_pts[0][1] - claim_pts[0][1]) <= 16 else before_sig
            _record_diag(
                diag,
                "claim_todo",
                f"no_change_{step}",
                f"点击 {tap_xy} 后任务列表与弹窗均无变化（不计入领取）",
            )

        if not still_on_todo:
            if not popup_seen:
                _record_diag(
                    diag,
                    "claim_todo",
                    "left_todo_screen",
                    "点击领取后界面已离开事项一览，停止继续领取并准备返回",
                    level="WARNING",
                )
            break
        if not after_pts and resolved and not island_todo_has_pending(after_btns):
            state.todo_state = "clear"
            break
        cur = after_img

    state.todo_rewards_claimed += claimed
    if claimed > 0:
        detail = f"自动领取 {claimed} 项已完成任务奖励（严格跳过【追踪】）"
        state.executed.append(
            IslandActionOutcome(
                stage="claim_todo",
                action_type="claim_todo",
                target="事项一览领奖",
                status="executed",
                detail=detail,
            )
        )
        _record_diag(diag, "claim_todo", "claimed", detail, data={"claimed": claimed})
    else:
        detail = (
            "检测到【领取】但点击圆钮与文字区均未触发领奖，已安全停止重复点击"
            if stopped_unchanged
            else "已进入事项一览，本屏未发现可领取按钮。" if state.todo_state == "clear"
            else "已进入事项一览，未核实本屏领奖状态，未计入领取。"
        )
        state.skipped.append(
            IslandActionOutcome(
                stage="claim_todo",
                action_type="claim_todo",
                target="事项一览领奖",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "claim_todo", "skipped", detail, level="WARNING" if stopped_unchanged else "INFO")
    _ensure_on_island_main(context, f"{prefix}TodoDoneBack")
    return claimed


def _read_battle_result(context: Context, frame: Any, prefix: str) -> dict[str, int]:
    """读取无遮挡的胜利结算，三个独立奖励格与稳定指数仅用于回执。"""
    marks = _spending_ocr(context, frame, f"{prefix}Stability", (60, 340, 370, 50))
    if not any("稳定指数" in str(row.get("text")) for row in marks):
        return {}
    result = {}
    values = unique_value(
        parse_fraction(str(row.get("text", "")).replace("：", ":").split(":")[-1])
        for row in marks if float(row.get("score") or 0) >= 0.8
    )
    if values and values[0] <= values[1]:
        result.update(stability_current=values[0], stability_max=values[1])
    for key, x in (("coins", 722), ("shells", 826), ("tickets", 930)):
        entries = _spending_ocr(context, frame, f"{prefix}Reward{key}", (x, 491, 103, 36))
        amount = unique_value(
            parse_integer(str(row.get("text") or ""), max_digits=7)
            for row in entries if float(row.get("score") or 0) >= 0.9
        )
        if amount:
            result[key] = amount
    return result


def _friend_victory_rewards(entries: list[dict[str, Any]]) -> dict[str, int] | None:
    """Friend victories may show no stability label. Read the entire settled reward row."""
    anchors = {"作战胜利": (190, 453), "MVP": (123, 504)}
    slots = (("coins", 722), ("shells", 826), ("tickets", 930))
    result = {}
    for entry in entries:
        text = str(entry.get("text") or "").strip()
        box = _entry_box(entry)
        if not box:
            continue
        x, y, w, h = box
        if text in anchors:
            ax, ay = anchors[text]
            if ("score" not in entry or entry_score(entry) < .9
                    or abs(x + w / 2 - ax) > 20 or abs(y + h / 2 - ay) > 12):
                return None
            del anchors[text]
        if x + w <= 722 or x >= 1033 or y + h <= 491 or y >= 527:
            continue
        # Right-aligned amounts. A split number, low score, extra symbol
        # or text straddling adjacent slots invalidates the whole frame.
        key = next((key for key, left in slots if left <= x and left + 86 <= x + w <= left + 103), None)
        if (not key or key in result or "score" not in entry or entry_score(entry) < .9
                or not 491 <= y <= 506 or not 12 <= h <= 25 or y + h > 527
                or not text.isascii() or not text.isdigit() or text.startswith("0")
                or not 5 * len(text) <= w <= 14 * len(text)):
            return None
        amount = parse_integer(text, max_digits=7)
        if not amount:
            return None
        result[key] = amount
    return result if not anchors and len(result) == len(slots) else None


def _run_zero_cost_monster_battle(
    context: Context,
    prefix: str,
    *,
    state: _IslandExecState | None = None,
    is_friend_island: bool = False,
) -> tuple[bool, str]:
    """在已打开的编队页核验 0 体力 -> 点开始作战 -> 跑快斩自动战斗 -> 结算回到上层海岛。"""
    img, formation_ok, aborted = poll_screen(
        context,
        lambda frame, idx: True
        if is_free_island_formation_entries(
            ocr_roi(context, frame, f"{prefix}FormBtn{idx}", ISLAND_FORMATION_BTN_ROI),
            ocr_roi(context, frame, f"{prefix}FormCost{idx}", ISLAND_FORMATION_COST_ROI, include_score=True),
        )
        else None,
        initial_delay=0.25,
        interval=0.35,
        max_checks=3,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, "stopped"
    if not formation_ok or img is None:
        return False, "not_free_formation"

    if not tap_point(context, f"{prefix}StartBattle", ISLAND_FORMATION_START_POINT):
        return False, "tap_start_failed"

    if not sleep_with_stop(context, 2.2):
        return False, "stopped"

    battle_action = BattleAutoplayLoopAction()
    battle_arg = SimpleNamespace(
        node_name=f"{prefix}Battle",
        custom_action_param=json.dumps(
            {
                "prefer_native_auto": True,
                "play_mode": "fast_rush",
                "max_steps": 600,
                "prefer_leader_skill": True,
                "read_option_nodes": False,
            }
        ),
    )
    if not battle_action.run(context, battle_arg):
        return False, "battle_failed"

    # 战后结算循环：识别胜利/失败/下一步/空白退出，直到回到自家或好友海岛主界面
    victory_seen = getattr(battle_action, "victory_seen", False) is True
    visitor_bonus = None
    next_clicked = False
    reward_waits = 0
    previous_friend_rewards = None
    for settle_step in range(18):
        frame = safe_screencap(context)
        if frame is None:
            return victory_seen, "stopped" if is_stopping(context) else "settlement_unreadable"
        if _is_on_island_main(context, frame, f"{prefix}SettleOwn{settle_step}"):
            return (True, "ok") if victory_seen else (False, "victory_unconfirmed")
        f_dash = ocr_roi(context, frame, f"{prefix}SettleFDash{settle_step}", FRIEND_ISLAND_DASHBOARD_ROI)
        f_bot = ocr_roi(context, frame, f"{prefix}SettleFBot{settle_step}", FRIEND_ISLAND_BOTTOM_ROI)
        if is_friend_island_entries(f_dash, f_bot):
            return (True, "ok") if victory_seen else (False, "victory_unconfirmed")

        center_e = ocr_roi(context, frame, f"{prefix}SettleCenter{settle_step}", (50, 80, 1110, 625), include_score=True)
        center_txt = "".join(str(e.get("text") or "") for e in center_e if isinstance(e, dict)).replace(" ", "")
        center_txt = center_txt.upper()
        if any(kw in center_txt for kw in ("作战失败", "挑战失败", "重新挑战", "DEFEAT", "UNSUCCESSFUL")):
            tap_point(context, f"{prefix}DefeatBack", ISLAND_BACK_POINT)
            sleep_with_stop(context, 1.5)
            return False, "defeated"

        victory_frame = any(kw in center_txt for kw in ("作战胜利", "战斗胜利", "任务完成", "MISSIONCOMPLETED", "SUCCESSFUL", "VICTORY"))
        if victory_frame:
            victory_seen = True

        bonus = island_visitor_bonus(center_e)
        if bonus is not None:
            previous_friend_rewards = None
            if victory_seen and visitor_bonus is None:
                if not tap_point(context, f"{prefix}VisitorDismiss", (640, 550)):
                    return True, "visitor_dismiss_failed"
                visitor_bonus = bonus
            if not sleep_with_stop(context, 0.9):
                return False, "stopped"
            continue

        # Only use two independently complete, identical consecutive reads.
        # Never merge drops across frames or infer the owner's stability.
        friend_rewards = _friend_victory_rewards(center_e) if is_friend_island and victory_frame else None
        confirmed_friend = friend_rewards if friend_rewards == previous_friend_rewards else None
        previous_friend_rewards = friend_rewards
        right_e = ocr_roi(context, frame, f"{prefix}SettleRight{settle_step}", (1020, 500, 260, 220))
        next_pt = None
        for e in right_e:
            if isinstance(e, dict):
                txt = str(e.get("text") or "").replace(" ", "")
                if txt in ("下一步", "继续", "离开") and (point := _entry_center(e)):
                    next_pt = point
                    break
        if next_pt is not None and victory_seen and not next_clicked:
            if state is not None:
                reward = _read_battle_result(context, frame, prefix)
                if not reward and confirmed_friend:
                    reward = confirmed_friend
                # “下一步”可能早于稳定指数和掉落出现。重取整帧并重新定位按钮，
                # 不沿用上一帧坐标，也不合并不同帧的奖励。
                # Friend drops appear after the victory banner and can
                # still be moving on the first full row. Allow two fresh,
                # agreeing reads after several incomplete frames. This
                # never sends another battle or settlement input.
                reward_wait_limit = 5 if is_friend_island else 2
                if not reward and reward_waits < reward_wait_limit and settle_step < 17:
                    reward_waits += 1
                    if not sleep_with_stop(context, 0.45):
                        return True, "stopped"
                    continue
                if visitor_bonus:
                    reward["visitors"] = visitor_bonus
                if reward:
                    state.battle_rewards.append(reward)
                    if not is_friend_island and "stability_current" in reward:
                        state.own_stability_after = reward["stability_current"]
            if not tap_point(context, f"{prefix}SettleNext{settle_step}", next_pt):
                return True, "settlement_tap_failed"
            next_clicked = True
            sleep_with_stop(context, 1.1)
            continue

        if any(
            kw in center_txt
            for kw in ("触碰空白区域退出", "点击空白区域退出", "获得物品", "获得道具")
        ):
            tap_point(context, f"{prefix}SettleTap{settle_step}", (640, 660))
            sleep_with_stop(context, 1.0)
            continue

        sleep_with_stop(context, 0.85)

    return victory_seen, "settlement_timeout"


def _try_enter_and_fight_monster(
    context: Context,
    prefix: str,
    pts: list[tuple[int, int]],
    *,
    is_friend_island: bool,
    max_tries: int,
    diag: IslandDiagnosticRecorder | None = None,
    diag_stage: str = "clear_own_monsters",
    state: _IslandExecState | None = None,
) -> tuple[bool, bool, str]:
    """实时追踪并点击移动中的入侵怪叹号 -> 核验 0 体力编队 -> 未命中时现拍现算补追新坐标 -> 进入战斗。"""
    if not pts or max_tries <= 0:
        return False, False, "not_free_formation"
    entered_battle = False
    current_pt = pts[0]
    for try_i in range(max_tries):
        if not tap_point(context, f"{prefix}TapM{try_i}", current_pt):
            break

        waiting_for_cost = False

        def _check_formation_state(f: Any, chk_i: int) -> str | None:
            nonlocal waiting_for_cost
            btn_e = ocr_roi(context, f, f"{prefix}ChkForm{try_i}_{chk_i}", ISLAND_FORMATION_BTN_ROI)
            cost_e = ocr_roi(context, f, f"{prefix}ChkCost{try_i}_{chk_i}", ISLAND_FORMATION_COST_ROI, include_score=True)
            if is_free_island_formation_entries(btn_e, cost_e):
                return "free"
            if is_island_formation_entries(btn_e):
                # 开始作战按钮可能先于费用出现。只对全空报价补拍一次，不重试可疑或非零读数。
                if not waiting_for_cost and not any(str(e.get("text") or "").strip() for e in cost_e):
                    waiting_for_cost = True
                    return None
                return "paid" if any(
                    float(e.get("score") or 0) >= 0.8 and (parse_integer(str(e.get("text")).lstrip("-−")) or 0) > 0
                    for e in cost_e
                ) else "unverified"
            if waiting_for_cost:
                return "unverified"
            return "miss" if chk_i else None

        _, poll_res, aborted = poll_screen(
            context,
            _check_formation_state,
            initial_delay=0.95,
            interval=0.4,
            max_checks=3,  # 两帧寻找编队，第二帧才出现时仍可补拍一次空白费用。
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted:
            return False, False, "stopped"
        if poll_res == "free" or poll_res is True:
            entered_battle = True
            break
        if poll_res in ("paid", "unverified"):
            _record_diag(
                diag,
                diag_stage,
                "non_zero_cost_formation" if poll_res == "paid" else "free_cost_unverified",
                f"候选坐标 {current_pt} 无法核实为 0 体力编队，直接返回海岛",
                data={"point": [int(current_pt[0]), int(current_pt[1])], "try_i": try_i},
                level="WARNING",
            )
            if not tap_point(context, f"{prefix}PaidBack{try_i}", ISLAND_BACK_POINT):
                return False, False, "restore_failed"
            if not sleep_with_stop(context, 0.85):
                return False, False, "stopped"
            if is_friend_island:
                back_img = safe_screencap(context)
                if back_img is None:
                    return False, False, "stopped" if is_stopping(context) else "restore_failed"
                if not _is_on_friend_island(context, back_img, f"{prefix}PaidFChk{try_i}"):
                    tap_point(context, f"{prefix}PaidFBack2_{try_i}", ISLAND_BACK_POINT)
                    if not sleep_with_stop(context, 0.8):
                        return False, False, "stopped"
                    back_img2 = safe_screencap(context)
                    if back_img2 is None or not _is_on_friend_island(context, back_img2, f"{prefix}PaidFChk2_{try_i}"):
                        return False, False, "restore_failed"
            elif not _ensure_on_island_main(context, f"{prefix}PaidMBack{try_i}"):
                return False, False, "restore_failed"
        else:
            _record_diag(
                diag,
                diag_stage,
                "candidate_miss",
                f"候选坐标 {current_pt} 未进入0体力编队，点击空白天区关闭弹窗",
                data={"point": [int(current_pt[0]), int(current_pt[1])], "try_i": try_i},
            )
            if not _dismiss_tooltip_and_restore(context, f"{prefix}Miss{try_i}", is_friend_island=is_friend_island):
                return False, False, "restore_failed"
        if try_i + 1 >= max_tries or is_stopping(context):
            break
        # 怪会持续走动：禁止复用 2~3 秒前旧帧 pts，必须现拍现算最新位置
        fresh_frame = safe_screencap(context)
        if fresh_frame is None:
            break
        fresh_pts = detect_island_monster_tap_points(fresh_frame)
        if not fresh_pts:
            break
        next_pt = next(
            (pt for pt in fresh_pts if abs(pt[0] - current_pt[0]) > 24 or abs(pt[1] - current_pt[1]) > 24),
            None,
        )
        if next_pt is None:
            tx, ty = fresh_pts[0]
            next_pt = (tx, min(560, ty + 28))
        current_pt = next_pt
        _record_diag(
            diag,
            diag_stage,
            "candidate_redetect",
            f"移动靶重拍重算下一候选 {current_pt}",
            data={"point": [int(current_pt[0]), int(current_pt[1])], "try_i": try_i + 1},
        )
    if not entered_battle:
        return False, False, "not_free_formation"
    won, reason = _run_zero_cost_monster_battle(
        context, f"{prefix}Fight", state=state, is_friend_island=is_friend_island,
    )
    return True, won, reason


def _handle_island_loot_locker_if_present(
    context: Context,
    frame: Any,
    prefix: str,
    *,
    state: _IslandExecState | None = None,
    diag: IslandDiagnosticRecorder | None = None,
) -> tuple[bool, bool]:
    """检测点左下浣熊后是否弹出「战利品寄存柜」，命中则自动点「一键收取」并清理后续奖励弹窗，返回 (handled, aborted)。"""
    if context is None or frame is None:
        return False, False
    title_e = ocr_roi(context, frame, f"{prefix}LockerTitle", ISLAND_LOOT_LOCKER_TITLE_ROI)
    if not is_island_loot_locker_entries(title_e):
        return False, False

    btn_e = ocr_roi(context, frame, f"{prefix}LockerBtns", ISLAND_LOOT_LOCKER_BTN_ROI)
    claim_pt = find_island_loot_locker_claim_point(btn_e)
    _capture_diag(diag, f"loot_locker_{prefix}", frame)
    if not tap_point(context, f"{prefix}Claim", claim_pt):
        return True, True
    if not sleep_with_stop(context, 0.9):
        return True, True
    if not dismiss_reward_popup_if_present(context, f"{prefix}Reward"):
        return True, True
    _, pack_ok = _handle_island_card_pack_if_present(context, f"{prefix}Pack", diag=diag)
    if not pack_ok:
        return True, True
    _ensure_on_island_main(context, f"{prefix}Back")

    detail = f"检测到战利品寄存柜，已点击「一键收取」({claim_pt[0]}, {claim_pt[1]})"
    if state is not None:
        state.executed.append(
            IslandActionOutcome(
                stage="clear_own_monsters",
                action_type="claim_loot_locker",
                target="战利品寄存柜",
                status="executed",
                detail=detail,
            )
        )
    _record_diag(diag, "clear_own_monsters", "loot_locker_claimed", detail, data={"tap_point": list(claim_pt)})
    return True, is_stopping(context)


def _exec_clear_own_monsters(
    context: Context,
    prefix: str,
    *,
    max_fights: int,
    stability_current: int,
    stability_max: int,
    active_monsters: int | None,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> int:
    if active_monsters is None or active_monsters <= 0:
        if active_monsters is None:
            detail = "未读到岛上入侵怪数量，未发起战斗。"
        elif stability_current >= stability_max:
            detail = f"稳定指数已满 {stability_current}/{stability_max} 且岛上无怪，已跳过。"
        else:
            detail = "当前岛上无入侵怪，已跳过。"
        state.skipped.append(
            IslandActionOutcome(
                stage="clear_own_monsters",
                action_type="clear_monsters",
                target="自家入侵野怪",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "clear_own_monsters", "skipped", detail)
        return 0
    if max_fights <= 0:
        return 0

    cleared = 0
    consecutive_misses = 0
    loot_claims = 0
    live_cnt: int | None = int(active_monsters)
    pan_dir_idx = 0
    max_attempts = max(max_fights + 8, max_fights * 2 + 6)
    for idx in range(max_attempts):
        if cleared >= max_fights:
            break
        if is_stopping(context) or not _ensure_on_island_main(context, f"{prefix}Pre{idx}"):
            break
        if idx > 0:
            live_frame = safe_screencap(context)
            polled_cnt = _read_live_own_monster_count(context, live_frame, f"{prefix}LiveHud{idx}") if live_frame is not None else None
            if polled_cnt is not None:
                live_cnt = polled_cnt
            if live_cnt == 0:
                _record_diag(diag, "clear_own_monsters", "hud_zero", "主界面 HUD 怪物数量已归零，停止清怪")
                break
        miss_limit = 5 if (live_cnt is not None and live_cnt > 0) else 3
        # 点左下浣熊图标让镜头自动居中一只怪（若好友助战留有战利品会先弹出「战利品寄存柜」）
        if not tap_point(context, f"{prefix}CenterMonster{idx}", ISLAND_RACCOON_BTN_POINT):
            break
        if not sleep_with_stop(context, 1.25):
            break
        frame = safe_screencap(context)
        if frame is None:
            break
        if loot_claims < 2:
            locker_handled, locker_aborted = _handle_island_loot_locker_if_present(
                context,
                frame,
                f"{prefix}Locker{idx}",
                state=state,
                diag=diag,
            )
            if locker_aborted:
                break
            if locker_handled:
                loot_claims += 1
                continue
        elif context is not None and is_island_loot_locker_entries(
            ocr_roi(context, frame, f"{prefix}LockerLimitChk{idx}", ISLAND_LOOT_LOCKER_TITLE_ROI)
        ):
            _record_diag(
                diag,
                "clear_own_monsters",
                "loot_locker_retry_limit",
                "战利品寄存柜连续收取后仍存在，退出弹窗继续",
                level="WARNING",
            )
            _ensure_on_island_main(context, f"{prefix}LockerLimitBack{idx}")
            consecutive_misses += 1
            if consecutive_misses >= miss_limit:
                break
            continue
        pts = detect_island_monster_tap_points(frame)
        if not pts and not is_stopping(context):
            if sleep_with_stop(context, 0.65):
                frame2 = safe_screencap(context)
                if frame2 is not None:
                    pts2 = detect_island_monster_tap_points(frame2)
                    if pts2:
                        frame = frame2
                        pts = pts2
        _record_diag(
            diag,
            "clear_own_monsters",
            f"scan_{idx}",
            f"第 {idx + 1} 轮检测到 {len(pts)} 个入侵怪叹号候选",
            data={"candidates": [list(p) for p in pts[:6]], "live_cnt": live_cnt},
        )
        if not pts:
            consecutive_misses += 1
            _capture_diag(diag, f"own_mob_empty_{idx}", frame)
            _dismiss_tooltip_and_restore(context, f"{prefix}EmptyRst{idx}", is_friend_island=False)
            if consecutive_misses >= miss_limit:
                break
            if live_cnt is not None and live_cnt > 0 and consecutive_misses in (2, 4):
                swipe_pts = ((920, 380), (360, 380)) if (pan_dir_idx % 2 == 0) else ((360, 380), (920, 380))
                pan_dir_idx += 1
                swipe_points(context, f"{prefix}PanBeach{idx}", swipe_pts[0], swipe_pts[1], duration=450)
                sleep_with_stop(context, 0.6)
            continue

        entered, won, reason = _try_enter_and_fight_monster(
            context,
            f"{prefix}Round{idx}_",
            pts,
            is_friend_island=False,
            max_tries=3,
            diag=diag,
            diag_stage="clear_own_monsters",
            state=state,
        )
        if reason == "stopped":
            break
        if not entered:
            consecutive_misses += 1
            _capture_diag(diag, f"own_mob_miss_{idx}", safe_screencap(context))
            _ensure_on_island_main(context, f"{prefix}MissFormBack{idx}")
            if consecutive_misses >= miss_limit:
                break
            if live_cnt is not None and live_cnt > 0 and consecutive_misses in (2, 4):
                swipe_pts = ((920, 380), (360, 380)) if (pan_dir_idx % 2 == 0) else ((360, 380), (920, 380))
                pan_dir_idx += 1
                swipe_points(context, f"{prefix}PanMiss{idx}", swipe_pts[0], swipe_pts[1], duration=450)
                sleep_with_stop(context, 0.6)
            continue

        if won:
            cleared += 1
            state.own_monsters_cleared += 1
            consecutive_misses = 0
            _record_diag(
                diag,
                "clear_own_monsters",
                f"won_{idx}",
                f"完成自家第 {cleared} 次 0 体力清怪",
                data={"cleared": cleared},
            )
            if reason != "ok":
                state.skipped.append(IslandActionOutcome(
                    stage="clear_own_monsters", action_type="settlement", target="自家清怪结算",
                    status="failed", detail=f"确认胜利，但未能完成结算返回（{reason}）。",
                ))
                break
        else:
            if reason == "defeated":
                detail = "检测到作战失败，已安全中止剩余清怪任务。"
                state.guard_aborts.append(
                    IslandActionOutcome(
                        stage="clear_own_monsters",
                        action_type="clear_monsters",
                        target="自家入侵野怪",
                        status="aborted",
                        detail=detail,
                    )
                )
                _record_diag(diag, "clear_own_monsters", "defeated", detail, level="WARNING")
            else:
                _record_diag(diag, "clear_own_monsters", "battle_abort", f"清怪流程中止：{reason}", level="WARNING")
                state.skipped.append(IslandActionOutcome(
                    stage="clear_own_monsters", action_type="clear_monsters", target="自家入侵野怪",
                    status="failed", detail=f"已进入编队，未能核实清怪结果（{reason}）。",
                ))
            _capture_diag(diag, f"own_mob_fail_{idx}", safe_screencap(context))
            _ensure_on_island_main(context, f"{prefix}FightRecover{idx}")
            break

    if cleared > 0:
        detail = f"共清理 {cleared} 只感叹号入侵野怪"
        state.executed.append(
            IslandActionOutcome(
                stage="clear_own_monsters",
                action_type="clear_monsters",
                target="自家入侵野怪（0体力）",
                status="executed",
                detail=detail,
            )
        )
        _record_diag(diag, "clear_own_monsters", "summary", detail, data={"cleared": cleared})
    elif not any(a.stage == "clear_own_monsters" for a in (*state.guard_aborts, *state.skipped)):
        detail = "未命中有效入侵怪叹号 0 体力编队入口，跳过剩余清怪"
        state.skipped.append(
            IslandActionOutcome(
                stage="clear_own_monsters",
                action_type="clear_monsters",
                target="自家入侵野怪（0体力）",
                status="skipped",
                detail=detail,
            )
        )
        _record_diag(diag, "clear_own_monsters", "skipped", detail, level="WARNING")
    return cleared


def _is_on_friend_island(context: Context, frame: Any, prefix: str) -> bool:
    dash = ocr_roi(context, frame, f"{prefix}FDash", FRIEND_ISLAND_DASHBOARD_ROI)
    bot = ocr_roi(context, frame, f"{prefix}FBot", FRIEND_ISLAND_BOTTOM_ROI)
    return is_friend_island_entries(dash, bot)


def _open_friends_drawer_and_visit_first(
    context: Context,
    prefix: str,
    tab_point: tuple[int, int],
    *,
    diag: IslandDiagnosticRecorder | None = None,
    state: _IslandExecState | None = None,
) -> bool:
    label = "清扫" if tab_point == ISLAND_FRIENDS_CLEAN_TAB_POINT else "治安"

    def failed(detail: str, action_type: str = "friend_list") -> bool:
        if state is not None and not is_stopping(context):
            state.fail("friends_social", action_type, label, detail)
        return False

    def drawer_ready(frame: Any, tag: str) -> bool:
        header = ocr_roi(context, frame, f"{prefix}FHdr{tag}", ISLAND_FRIENDS_HEADER_ROI)
        return is_island_friends_drawer_entries(header) and any(label in str(e.get("text")) for e in header)

    if not _ensure_on_island_main(context, f"{prefix}EnsureMain0"):
        return failed("拜访前未能确认自家海岛主界面。")
    drawer_opened = False
    for attempt in range(2):
        # PC 偶发两次短按都未切页。仅对复核后的那次重试延长按下时间，不增加点击次数。
        if is_stopping(context) or not tap_point(
            context, f"{prefix}OpenDrawer{attempt}", ISLAND_FRIENDS_BTN_POINT,
            **({"duration_ms": 270} if attempt else {}),
        ):
            return failed("未能点击好友列表入口。")
        _, open_ok, aborted = poll_screen(
            context,
            lambda frame, idx: drawer_ready(frame, f"{attempt}_{idx}"),
            initial_delay=0.85,
            interval=0.5,
            max_checks=10,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted:
            return failed("未能确认好友列表已打开。")
        # PC 实测抽屉标题晚约 4 秒出现。不要用返回主页流程复核，它会关闭迟到的抽屉。
        check = None if open_ok else safe_screencap(context)
        if open_ok or (check is not None and drawer_ready(check, f"{attempt}_late")):
            drawer_opened = True
            break
        if attempt == 0:
            if check is None or not _is_on_island_main(context, check, f"{prefix}RetryMain"):
                return failed("未确认好友列表或自家海岛主界面，已停止重试。")
            _capture_diag(diag, "friends_drawer_retry", check)
            _record_diag(
                diag,
                "friends_social",
                "drawer_retry",
                "等待好友列表超时，已确认仍在自家海岛主界面，重试一次",
            )

    if not drawer_opened:
        _record_diag(diag, "friends_social", "drawer_open_failed", "连续 2 次点击好友按钮均未打开抽屉", level="WARNING")
        _capture_diag(diag, "friends_drawer_fail", safe_screencap(context))
        _ensure_on_island_main(context, f"{prefix}DrawerOpenFailBack")
        return failed("未能打开好友列表。")

    if not tap_point(context, f"{prefix}SelectTab", tab_point):
        return failed(f"未能切换到好友{label}列表。")
    list_img, list_ready, aborted = poll_screen(
        context, lambda frame, idx: drawer_ready(frame, f"AfterTab{idx}"),
        initial_delay=0.9, interval=0.4, max_checks=3,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if aborted or not list_ready or list_img is None:
        return failed(f"切换后未能确认好友{label}列表。")
    list_e = ocr_roi(context, list_img, f"{prefix}List", ISLAND_FRIENDS_LIST_ROI)
    visit_pts = find_friend_list_visit_points(list_e)
    if not visit_pts:
        _record_diag(diag, "friends_social", "empty_friend_list", "好友列表当前页签无可访问按钮")
        if not _ensure_on_island_main(context, f"{prefix}NoFriendsBack"):
            return failed(f"未能从好友{label}列表返回海岛主界面。")
        if state is not None:
            state.skipped.append(IslandActionOutcome(
                stage="friends_social", action_type="friend_list", target=label,
                status="skipped", detail=f"好友{label}列表未发现可访问按钮。",
            ))
        return False
    if not tap_point(context, f"{prefix}VisitFirst", visit_pts[0]):
        return failed("未能点击好友海岛访问按钮。", "friend_visit")

    _, visited, aborted = poll_screen(
        context,
        lambda frame, idx: True if _is_on_friend_island(context, frame, f"{prefix}PollF{idx}") else None,
        initial_delay=2.0,
        interval=0.6,
        max_checks=5,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted or not visited:
        if is_stopping(context):
            return False
        _record_diag(diag, "friends_social", "visit_failed", "进入首位好友海岛超时", level="WARNING")
        _capture_diag(diag, "friends_visit_fail", safe_screencap(context))
        _ensure_on_island_main(context, f"{prefix}VisitFailBack")
        return failed("点击访问后未能确认进入好友海岛。", "friend_visit")
    return True


def _visit_friends_pass(
    context: Context,
    prefix: str,
    tab_point: tuple[int, int],
    *,
    visit_budget: int,
    runtime_cfg: IslandRuntimeConfig,
    state: _IslandExecState,
    do_clean: bool,
    do_like: bool,
    do_help: bool,
    visited_names: set[str],
    liked_names: set[str],
    cleaned_names: set[str],
    help_checked_names: set[str],
    diag: IslandDiagnosticRecorder | None = None,
) -> dict[str, Any]:
    """在指定好友列表页签依次访问好友并执行点赞/清扫/0体力治安打怪。"""
    result: dict[str, Any] = {
        "opened": False,
        "saw_wrap": False,
        "defeated": False,
        "last_help_rem": None,
        "last_clean_rem": None,
    }
    if visit_budget <= 0:
        return result
    if not _open_friends_drawer_and_visit_first(context, prefix, tab_point, diag=diag, state=state):
        return result

    def stop_help(detail: str) -> dict[str, Any]:
        if not is_stopping(context):
            state.fail("friends_social", "friend_help_monsters", "好友助战", detail)
        return result

    result["opened"] = True
    seen_in_pass: set[str] = set()
    for v_idx in range(visit_budget):
        if is_stopping(context):
            break
        f_img = safe_screencap(context)
        if f_img is None or not _is_on_friend_island(context, f_img, f"{prefix}Chk{v_idx}"):
            if not is_stopping(context):
                state.fail("friends_social", "friend_visit", "好友海岛", "巡访时未能确认好友海岛页面。")
            break
        dash_e = ocr_roi(context, f_img, f"{prefix}Dash{v_idx}", FRIEND_ISLAND_DASHBOARD_ROI)
        info_e = ocr_roi(context, f_img, f"{prefix}Info{v_idx}", FRIEND_ISLAND_INFO_ROI)
        cnt_e = ocr_roi(context, f_img, f"{prefix}Cnt{v_idx}", FRIEND_ISLAND_COUNTS_ROI)
        bot_e = ocr_roi(context, f_img, f"{prefix}Bot{v_idx}", FRIEND_ISLAND_BOTTOM_ROI)
        f_status = parse_friend_island_status(dash_e, info_e, cnt_e, bot_e)
        fname = str(f_status.get("friend_name") or "").strip()
        if fname and fname in seen_in_pass:
            result["saw_wrap"] = True
            _record_diag(diag, "friends_social", "loop_wrapped", f"好友列表已轮回至 {fname}，结束本轮巡访")
            break
        if fname:
            seen_in_pass.add(fname)
        if not fname or fname not in visited_names:
            state.friend_visits += 1
            if fname:
                visited_names.add(fname)

        help_known = bool(f_status.get("help_remaining_known"))
        clean_known = bool(f_status.get("clean_remaining_known"))
        help_rem = int(f_status.get("help_remaining") or 0)
        clean_rem = int(f_status.get("clean_remaining") or 0)
        f_monsters = int(f_status.get("active_monsters") or 0)
        if help_known:
            result["last_help_rem"] = help_rem
        if clean_known:
            result["last_clean_rem"] = clean_rem

        _record_diag(
            diag,
            "friends_social",
            f"visit_{v_idx}",
            f"访问好友 {fname or '(未识别)'}（怪={f_monsters}, 清扫={clean_rem}, 助战={help_rem}）",
            data={
                "friend_name": fname,
                "active_monsters": f_monsters,
                "clean_remaining": clean_rem,
                "help_remaining": help_rem,
            },
        )

        like_pt = f_status.get("like_point")
        if do_like and like_pt and not f_status["already_liked"] and (not fname or fname not in liked_names):
            if tap_point(context, f"{prefix}Like{v_idx}", like_pt):
                if fname:
                    liked_names.add(fname)
                if not sleep_with_stop(context, 0.55):
                    break
                after_like = safe_screencap(context)
                if after_like is None or not _is_on_friend_island(context, after_like, f"{prefix}AfterLikeChk{v_idx}"):
                    if not is_stopping(context):
                        state.fail("friends_social", "friend_like", "好友点赞", "点赞后未能确认好友海岛页面。")
                    break
                after_buttons = ocr_roi(context, after_like, f"{prefix}AfterLikeBot{v_idx}", FRIEND_ISLAND_BOTTOM_ROI)
                if parse_friend_island_status((), (), (), after_buttons)["already_liked"]:
                    state.friend_likes_sent += 1
            else:
                if not is_stopping(context):
                    state.fail("friends_social", "friend_like", "好友点赞", "未能点击好友点赞。")
                break

        if (
            do_clean
            and state.friend_clean_attempts < runtime_cfg.max_friend_clean_count
            and (not clean_known or clean_rem > 0)
            and (not fname or fname not in cleaned_names)
        ):
            clean_pt = f_status.get("clean_point") or FRIEND_ISLAND_CLEAN_POINT
            if tap_point(context, f"{prefix}Clean{v_idx}", clean_pt):
                state.friend_clean_attempts += 1
                sleep_with_stop(context, 1.0)
                cleared = dismiss_reward_popup_if_present(context, f"{prefix}CleanReward{v_idx}")
                after_img = safe_screencap(context) if cleared else None
                if after_img is None or not _is_on_friend_island(context, after_img, f"{prefix}CleanChk{v_idx}"):
                    if not is_stopping(context):
                        state.fail("friends_social", "friend_clean_trash", "好友清扫", "清扫后未能确认好友海岛页面。")
                    break
                after_dash = ocr_roi(context, after_img, f"{prefix}AfterDash{v_idx}", FRIEND_ISLAND_DASHBOARD_ROI)
                after_parsed = parse_friend_island_status(after_dash, (), (), ())
                after_clean_known = bool(after_parsed.get("clean_remaining_known"))
                after_clean = int(after_parsed.get("clean_remaining") or 0)
                if after_clean_known:
                    result["last_clean_rem"] = after_clean
                    if clean_known and after_clean < clean_rem:
                        state.friend_trash_cleaned += 1
                        _record_diag(
                            diag,
                            "friends_social",
                            "cleaned",
                            f"在 {fname or '好友'} 岛清扫垃圾成功（{clean_rem} -> {after_clean}）",
                        )
                    else:
                        _record_diag(
                            diag,
                            "friends_social",
                            "clean_no_change",
                            f"在 {fname or '好友'} 岛点击清扫后余量未下降（仍为 {after_clean}）",
                        )
                else:
                    _record_diag(
                        diag,
                        "friends_social",
                        "clean_after_unreadable",
                        "清扫后右上角余量未读出，保守不计入清扫成功次数",
                        level="WARNING",
                    )
                if fname:
                    cleaned_names.add(fname)
            else:
                if not is_stopping(context):
                    state.fail("friends_social", "friend_clean_trash", "好友清扫", "未能点击好友清扫。")
                break

        if (
            do_help
            and not result["defeated"]
            and state.friend_monsters_helped < runtime_cfg.max_friend_help_fights
            and (not help_known or help_rem > 0)
            and f_monsters > 0
            and (not fname or fname not in help_checked_names)
        ):
            consecutive_misses = 0
            while (
                not is_stopping(context)
                and state.friend_monsters_helped < runtime_cfg.max_friend_help_fights
                and (not help_known or help_rem > 0)
                and f_monsters > 0
                and consecutive_misses < 3
            ):
                if not tap_point(context, f"{prefix}Raccoon{v_idx}_{state.friend_monsters_helped}", FRIEND_ISLAND_RACCOON_POINT):
                    return stop_help("未能点击好友助战入口。")
                if not sleep_with_stop(context, 1.2):
                    break
                m_img = safe_screencap(context)
                if m_img is None:
                    return stop_help("未能读取好友助战页面。")
                pts = detect_island_monster_tap_points(m_img)
                if not pts and not is_stopping(context):
                    if sleep_with_stop(context, 0.6):
                        m_img2 = safe_screencap(context)
                        if m_img2 is not None:
                            pts2 = detect_island_monster_tap_points(m_img2)
                            if pts2:
                                m_img = m_img2
                                pts = pts2
                _record_diag(
                    diag,
                    "friends_social",
                    f"help_scan_{v_idx}",
                    f"好友 {fname or '(未识别)'} 检测到 {len(pts)} 个入侵怪叹号候选",
                    data={"candidates": [list(p) for p in pts[:6]]},
                )
                if not pts:
                    consecutive_misses += 1
                    _capture_diag(diag, f"friend_mob_empty_{v_idx}", m_img)
                    if not _dismiss_tooltip_and_restore(context, f"{prefix}HelpEmptyRst{v_idx}", is_friend_island=True):
                        return stop_help("查找入侵怪后未能返回好友海岛。")
                    if consecutive_misses == 2 and not is_stopping(context):
                        swipe_points(
                            context,
                            f"{prefix}HelpPan{v_idx}",
                            (920, 380),
                            (360, 380),
                            duration=450,
                        )
                        sleep_with_stop(context, 0.6)
                    continue
                entered, won, reason = _try_enter_and_fight_monster(
                    context,
                    f"{prefix}Help_{v_idx}_{state.friend_monsters_helped}_",
                    pts,
                    is_friend_island=True,
                    max_tries=2,
                    diag=diag,
                    diag_stage="friends_social",
                    state=state,
                )
                if reason == "stopped":
                    _ensure_on_island_main(context, f"{prefix}HelpStopBack")
                    return result
                if reason == "restore_failed":
                    return stop_help("检查助战编队后未能返回好友海岛。")
                if not entered:
                    consecutive_misses += 1
                    _capture_diag(diag, f"friend_mob_miss_{v_idx}", safe_screencap(context))
                    continue
                if not won:
                    if reason == "defeated":
                        result["defeated"] = True
                        state.guard_aborts.append(
                            IslandActionOutcome(
                                stage="friends_social",
                                action_type="friends_social",
                                target="好友海岛治安助战",
                                status="aborted",
                                detail="好友海岛助战失败，已安全中止剩余助战。",
                            )
                        )
                        _record_diag(diag, "friends_social", "help_defeated", "好友助战失败，安全中止", level="WARNING")
                    elif reason == "not_free_formation":
                        # The second cost check can reject a formation the first check allowed.
                        if not _ensure_on_island_main(context, f"{prefix}HelpCostBack"):
                            return stop_help("取消助战编队后未能返回自家海岛。")
                        return result
                    else:
                        _record_diag(diag, "friends_social", "help_abort", f"好友助战中止：{reason}", level="WARNING")
                        return stop_help(f"未能核实好友助战结果（{reason}）。")
                    break

                state.friend_monsters_helped += 1
                if reason != "ok":
                    state.skipped.append(IslandActionOutcome(
                        stage="friends_social", action_type="settlement", target="好友助战结算",
                        status="failed", detail=f"确认助战胜利，但未能完成结算返回（{reason}）。",
                    ))
                    return result
                consecutive_misses = 0
                after_f_img = safe_screencap(context)
                if after_f_img is not None and _is_on_friend_island(context, after_f_img, f"{prefix}HelpAfterChk{v_idx}"):
                    f_status = parse_friend_island_status(
                        ocr_roi(context, after_f_img, f"{prefix}AfterHDash{v_idx}", FRIEND_ISLAND_DASHBOARD_ROI),
                        ocr_roi(context, after_f_img, f"{prefix}AfterHInfo{v_idx}", FRIEND_ISLAND_INFO_ROI),
                        ocr_roi(context, after_f_img, f"{prefix}AfterHCnt{v_idx}", FRIEND_ISLAND_COUNTS_ROI),
                        ocr_roi(context, after_f_img, f"{prefix}AfterHBot{v_idx}", FRIEND_ISLAND_BOTTOM_ROI),
                    )
                    help_known = bool(f_status.get("help_remaining_known"))
                    help_rem = int(f_status.get("help_remaining") or 0)
                    f_monsters = int(f_status.get("active_monsters") or 0)
                    if help_known:
                        result["last_help_rem"] = help_rem
                else:
                    # Settlement may return directly to our own island. Never
                    # repeat the friend controls based on the pre-battle frame.
                    if after_f_img is not None and _is_on_island_main(context, after_f_img, f"{prefix}HelpHome{v_idx}"):
                        return result
                    return stop_help("助战胜利后未能确认海岛页面。")
                _record_diag(
                    diag,
                    "friends_social",
                    "help_won",
                    f"好友 {fname or '(未识别)'} 助战打怪成功（累计={state.friend_monsters_helped}, 余怪={f_monsters}, 余次={help_rem}）",
                )
            if fname:
                help_checked_names.add(fname)
        elif do_help and fname:
            help_checked_names.add(fname)

        if result["defeated"]:
            break
        need_clean = (
            do_clean
            and state.friend_clean_attempts < runtime_cfg.max_friend_clean_count
            and (result["last_clean_rem"] is None or int(result["last_clean_rem"]) > 0)
        )
        need_help = (
            do_help
            and not result["defeated"]
            and state.friend_monsters_helped < runtime_cfg.max_friend_help_fights
            and (result["last_help_rem"] is None or int(result["last_help_rem"]) > 0)
        )
        if not need_clean and not need_help and not do_like:
            break
        if v_idx + 1 >= visit_budget:
            break
        next_pt = f_status.get("next_point") or FRIEND_ISLAND_NEXT_POINT
        if not tap_point(context, f"{prefix}Next{v_idx}", next_pt):
            if not is_stopping(context):
                state.fail("friends_social", "friend_visit", "好友海岛", "未能切换到下一位好友。")
            break
        sleep_with_stop(context, 1.6)

    if not _ensure_on_island_main(context, f"{prefix}ExitBack") and not is_stopping(context):
        state.fail("friends_social", "friend_visit", "好友海岛", "巡访结束后未能返回自家海岛。")
    return result


def _exec_friends_social_routine(
    context: Context,
    prefix: str,
    *,
    runtime_cfg: IslandRuntimeConfig,
    state: _IslandExecState,
    diag: IslandDiagnosticRecorder | None = None,
) -> None:
    do_clean = runtime_cfg.is_enabled("friend_clean_trash") and runtime_cfg.max_friend_clean_count > 0
    do_like = runtime_cfg.is_enabled("friend_like")
    do_help = runtime_cfg.is_enabled("friend_help_monsters") and runtime_cfg.max_friend_help_fights > 0
    if not (do_clean or do_like or do_help):
        return

    visited_names: set[str] = set()
    liked_names: set[str] = set()
    cleaned_names: set[str] = set()
    help_checked_names: set[str] = set()

    first_tab = ISLAND_FRIENDS_CLEAN_TAB_POINT if (do_clean or do_like) else ISLAND_FRIENDS_SECURITY_TAB_POINT
    p1 = _visit_friends_pass(
        context,
        f"{prefix}Pass1",
        first_tab,
        visit_budget=runtime_cfg.max_friend_visits,
        runtime_cfg=runtime_cfg,
        state=state,
        do_clean=do_clean,
        do_like=do_like,
        do_help=do_help,
        visited_names=visited_names,
        liked_names=liked_names,
        cleaned_names=cleaned_names,
        help_checked_names=help_checked_names,
        diag=diag,
    )

    last_help_rem = p1["last_help_rem"]
    still_need_help = (
        do_help
        and not p1["defeated"]
        and not state.failed("friends_social")
        and not is_stopping(context)
        and state.friend_monsters_helped < runtime_cfg.max_friend_help_fights
        and (last_help_rem is None or int(last_help_rem) > 0)
    )
    if (
        still_need_help
        and first_tab == ISLAND_FRIENDS_CLEAN_TAB_POINT
        and (not p1["opened"] or not p1["saw_wrap"])
    ):
        pass2_budget = max(1, runtime_cfg.max_friend_visits)
        _visit_friends_pass(
            context,
            f"{prefix}Pass2Sec",
            ISLAND_FRIENDS_SECURITY_TAB_POINT,
            visit_budget=pass2_budget,
            runtime_cfg=runtime_cfg,
            state=state,
            do_clean=do_clean,
            do_like=do_like,
            do_help=do_help,
            visited_names=visited_names,
            liked_names=liked_names,
            cleaned_names=cleaned_names,
            help_checked_names=help_checked_names,
            diag=diag,
        )

    summary_detail = (
        f"拜访 {state.friend_visits} 位好友：清扫垃圾 {state.friend_trash_cleaned} 次、"
        f"点赞 {state.friend_likes_sent} 次、助战打怪 {state.friend_monsters_helped} 次"
    )
    if state.friend_trash_cleaned > 0 or state.friend_likes_sent > 0 or state.friend_monsters_helped > 0:
        state.executed.append(
            IslandActionOutcome(
                stage="friends_social",
                action_type="friends_social",
                target="好友海岛清扫/点赞/助战",
                status="executed",
                detail=summary_detail,
            )
        )
        _record_diag(diag, "friends_social", "summary", summary_detail)
    elif not any(item.stage == "friends_social" for item in (*state.skipped, *state.guard_aborts)):
        state.skipped.append(
            IslandActionOutcome(
                stage="friends_social",
                action_type="friends_social",
                target="好友海岛清扫/点赞/助战",
                status="skipped",
                detail=summary_detail,
            )
        )
        _record_diag(diag, "friends_social", "skipped", summary_detail)


@AgentServer.custom_action("island_plan_scan_run")
class IslandPlanScanAction(CustomAction):
    """海岛（蜃息岛）只读体检扫描、规划看板与零风险日常闭环自动执行。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        diag_holder: list[IslandDiagnosticRecorder] = []
        try:
            return self._run_scan(context, argv, _diag_holder=diag_holder)
        except Exception as exc:
            tb_text = traceback.format_exc()
            traceback.print_exc()
            bundle_hint = ""
            try:
                err_diag = (
                    diag_holder[0]
                    if diag_holder
                    else IslandDiagnosticRecorder(export_mode="bundle", root_path=ROOT_PATH)
                )
                if err_diag.export_mode == "off":
                    err_diag.export_mode = "log_only"
                err_diag.record_exception("run", exc, tb_text)
                try:
                    err_diag.capture_frame("unhandled_exception", safe_screencap(context))
                except Exception:
                    pass
                exported = err_diag.export(ROOT_PATH / "config" / "planning" / "logs")
                err_artifact = exported.get("bundle_path") or exported.get("log_path")
                if err_artifact is not None:
                    bundle_hint = f"（排错日志已导出：config/planning/logs/{err_artifact.name}）"
            except Exception:
                pass
            err_msg = f"[IslandPlan] 运行过程中发生异常：{type(exc).__name__}: {exc}{bundle_hint}"
            print(err_msg, flush=True)
            _push_complete_focus(context, err_msg)
            return CustomAction.RunResult(success=False)

    def _run_scan(
        self,
        context: Context,
        argv: CustomAction.RunArg,
        *,
        _diag_holder: list[IslandDiagnosticRecorder] | None = None,
    ) -> CustomAction.RunResult:
        prefix = "IslandPlan"
        params = _resolve_plan_params(context, argv)
        runtime_cfg = resolve_island_runtime_config(params)

        diag = IslandDiagnosticRecorder(
            export_mode=runtime_cfg.diag_export_mode,
            root_path=ROOT_PATH,
            options_summary=runtime_cfg.to_summary_dict(),
        )
        if _diag_holder is not None:
            _diag_holder.append(diag)
        diag.record(
            "init",
            "options_resolved",
            f"mode={runtime_cfg.exec_mode}, scope={runtime_cfg.auto_scope}, reserve={runtime_cfg.reserve_coins}",
            data=runtime_cfg.to_summary_dict(),
        )

        first_img = safe_screencap(context)
        if first_img is None:
            diag.record("init", "screencap_failed", "首帧截图失败", level="ERROR")
            return CustomAction.RunResult(success=False)

        if _is_on_island_main(context, first_img, f"{prefix}Init"):
            diag.record("init", "started_on_island", "启动时已在海岛，回厅核对账号后重新进岛")
        in_island, uid, drawer_wallet, reason = _navigate_lobby_to_island(context, prefix)
        if not in_island or not uid or not uid.isascii() or not uid.isdigit() or is_stopping(context):
            message = f"无法核验账号或进入海岛，本次扫描已停止（{reason}）"
            diag.record("entry", "entry_failed", message, level="WARNING")
            print(f"[IslandPlan] {message}", flush=True)
            return CustomAction.RunResult(success=False)
        diag.set_uid(uid)
        diag.record("entry", "entered_verified", "已读取当前账号 UID 并进入海岛", data=drawer_wallet)

        account_path = _account_config_path_for_uid(uid)
        island_state_path = _island_state_path_for_uid(uid)
        previous_snapshot = load_merged_module_snapshot(
            island_state_path,
            trade_account_path=account_path,
            expected_uid=uid,
        )

        main_hud: dict[str, Any] = {}
        report_data: dict[str, Any] = {}
        ops_data: dict[str, Any] = {}
        invest_data: dict[str, Any] = {}
        trash_data: dict[str, Any] = {}
        exchange_data: dict[str, Any] = {}
        expand_data: dict[str, Any] = {}
        post_hud: dict[str, Any] = {}
        exec_state = _IslandExecState()
        drawer_coins = drawer_wallet.get("coins")
        interrupted_reason = ""

        @contextmanager
        def checked_step(stage: str, label: str) -> Iterator[None]:
            # Returning to the island allows independent steps to continue.
            # Keep the failed step in the receipt even with diagnostics disabled.
            try:
                yield
            except Exception as exc:
                diag.record_exception(stage, exc, traceback.format_exc())
                exec_state.fail(stage, "exception", label, f"海岛{label}异常（{type(exc).__name__}）。")

        def ready(stage: str, label: str) -> bool:
            nonlocal interrupted_reason
            if interrupted_reason or is_stopping(context):
                return False
            if _ensure_on_island_main(context, f"{prefix}{stage}"):
                return True
            interrupted_reason = f"海岛{label}未确认返回主界面，已停止后续操作。"
            diag.record("scan", "overview_lost", interrupted_reason, level="ERROR")
            _capture_diag(diag, "overview_lost", safe_screencap(context))
            return False

        if in_island:
            main_img = safe_screencap(context)
            if main_img is None or not _is_on_island_main(context, main_img, f"{prefix}VerifiedMain"):
                return CustomAction.RunResult(success=False)
            main_hud = parse_island_main_hud(
                _spending_ocr(context, main_img, f"{prefix}HudTop", ISLAND_TOP_BAR_ROI),
                _spending_ocr(context, main_img, f"{prefix}HudLeft", ISLAND_LEFT_HUD_ROI),
                ocr_roi(context, main_img, f"{prefix}HudCnt", ISLAND_COUNTS_HUD_ROI, include_score=True),
                ticket_entries=_spending_ocr(context, main_img, f"{prefix}HudTkt", ISLAND_TICKETS_ROI),
                shell_entries=ocr_roi(context, main_img, f"{prefix}HudShl", ISLAND_SHELLS_ROI),
            )
            diag.record("scan", "main_hud", "完成主界面 HUD 扫描", data=main_hud)

            if not is_stopping(context):
                with checked_step("report_modal", "经营报表"):
                    report_data = _scan_report_modal(context, f"{prefix}Scan", diag=diag)
                    diag.record("scan", "report_modal", "完成海岛经营报表总览扫描", data=report_data)

            if ready("BeforeOps", "经营报表后"):
                should_claim_rev = runtime_cfg.exec_mode == "execute_safe_auto" and runtime_cfg.is_enabled("claim_revenue")
                should_auto_invest = runtime_cfg.exec_mode == "execute_safe_auto" and runtime_cfg.is_enabled("auto_invest")
                with checked_step("ops_and_invest", "营运概览与投资"):
                    ops_data, invest_data = _scan_and_maybe_claim_ops(
                        context,
                        f"{prefix}ScanOps",
                        claim_revenue=should_claim_rev,
                        report_visitors=report_data.get("total_visitors"),
                        drawer_coins=drawer_coins,
                        auto_invest=should_auto_invest,
                        reserve_coins=runtime_cfg.reserve_coins,
                        state=exec_state,
                        diag=diag,
                    )
                    invest_summary = {k: v for k, v in invest_data.items() if k != "cards"}
                    diag.record("scan", "ops_and_invest", "完成营运概览与投资扫描", data={**ops_data, **invest_summary})
                if exec_state.failed("ops_and_invest"):
                    exec_state.investment_balance_unread = True

            if ready("BeforeTrash", "管理中心后"):
                should_collect_trash = (
                    runtime_cfg.exec_mode == "execute_safe_auto" and runtime_cfg.is_enabled("collect_trash")
                )
                with checked_step("collect_trash", "垃圾站"):
                    trash_data = _scan_and_maybe_collect_trash(
                        context,
                        f"{prefix}Trash",
                        collect_trash=should_collect_trash,
                        state=exec_state,
                        diag=diag,
                    )
                    diag.record("scan", "trash_station", "完成垃圾站总览扫描", data=trash_data)

            if ready("BeforeExchange", "垃圾站后"):
                with checked_step("exchange_shop", "兑换处"):
                    exchange_data = _scan_exchange_shop_readonly(
                        context,
                        f"{prefix}Exch",
                        diag=diag,
                    )

            should_auto_expand = (
                runtime_cfg.exec_mode == "execute_safe_auto" and runtime_cfg.is_enabled("auto_expand")
                and not exec_state.investment_balance_unread
            )
            if ready("BeforeExpand", "兑换后"):
                cur_level = int(report_data.get("level") or main_hud.get("level") or 0)
                cur_live_coins = invest_data.get("live_coins")
                cur_live_tickets = main_hud.get("material_tickets")
                with checked_step("auto_expand", "扩建"):
                    expand_data = _scan_and_maybe_expand_island(
                        context,
                        f"{prefix}Expand",
                        allow_execute=should_auto_expand,
                        current_level=cur_level,
                        live_coins=cur_live_coins,
                        live_tickets=cur_live_tickets,
                        reserve_coins=runtime_cfg.reserve_coins,
                        state=exec_state,
                        diag=diag,
                    )

            if ready("AfterExpand", "扩建后") and runtime_cfg.exec_mode == "execute_safe_auto":
                if exec_state.expansion_pending and any(runtime_cfg.is_enabled(name) for name in (
                    "clear_own_monsters", "friend_help_monsters", "claim_todo",
                )):
                    with checked_step("expansion_balance", "扩建扣款核对"):
                        _reconcile_before_rewards(
                            context, prefix, exec_state, expand_data, main_hud.get("material_tickets"), diag,
                        )
                if runtime_cfg.is_enabled("clear_own_monsters") and not is_stopping(context):
                    with checked_step("clear_own_monsters", "自家清怪"):
                        _exec_clear_own_monsters(
                            context,
                            f"{prefix}OwnMob",
                            max_fights=runtime_cfg.max_own_monster_fights,
                            stability_current=int(report_data.get("stability_current", 0)),
                            stability_max=int(report_data.get("stability_max") or previous_snapshot.island.stability_max or 200),
                            active_monsters=main_hud.get("active_monsters"),
                            state=exec_state,
                            diag=diag,
                        )

                if ready("BeforeFriend", "清怪后"):
                    with checked_step("friends_social", "好友互动"):
                        _exec_friends_social_routine(
                            context,
                            f"{prefix}Friend",
                            runtime_cfg=runtime_cfg,
                            state=exec_state,
                            diag=diag,
                        )

                if runtime_cfg.is_enabled("claim_todo") and ready("BeforeTodo", "好友互动后"):
                    with checked_step("claim_todo", "事项领取"):
                        _exec_claim_todo_rewards(context, f"{prefix}Todo", exec_state, diag=diag)

                if ready("PostHudBack", "执行后"):
                    post_img = safe_screencap(context)
                    if post_img is not None:
                        post_cnt_e = ocr_roi(context, post_img, f"{prefix}PostHudCnt", ISLAND_COUNTS_HUD_ROI,
                                            include_score=True)
                        post_hud = parse_island_main_hud(
                            _spending_ocr(context, post_img, f"{prefix}PostHudTop", ISLAND_TOP_BAR_ROI),
                            _spending_ocr(context, post_img, f"{prefix}PostHudLeft", ISLAND_LEFT_HUD_ROI),
                            post_cnt_e,
                            ticket_entries=_spending_ocr(context, post_img, f"{prefix}PostHudTkt", ISLAND_TICKETS_ROI),
                            shell_entries=ocr_roi(context, post_img, f"{prefix}PostHudShl", ISLAND_SHELLS_ROI),
                        )
                    # 扩建奖励关闭十余秒后仍可能显示旧余额。离场前只补截图，不再点击。
                    rewards = _expansion_reward_totals(exec_state)
                    if (exec_state.expansion_pending and rewards is not None and cur_live_tickets is not None
                            and expand_data.get("cost_tickets")):
                        expected_tickets = cur_live_tickets - expand_data["cost_tickets"] + rewards[1]
                        for idx in range(4):
                            if post_hud.get("material_tickets") == expected_tickets:
                                break
                            if not sleep_with_stop(context, 0.8):
                                break
                            frame = safe_screencap(context)
                            if frame is None or not _is_on_island_main(context, frame, f"{prefix}RecheckMain{idx}"):
                                continue
                            post_hud.update(parse_island_main_hud((), (), (), ticket_entries=_spending_ocr(
                                context, frame, f"{prefix}RecheckTickets{idx}", ISLAND_TICKETS_ROI,
                            )))
                    diag.record("scan", "post_main_hud", "完成执行后主界面 HUD 刷新", data=post_hud)
            elif (runtime_cfg.exec_mode == "plan_only" and not interrupted_reason and not is_stopping(context)
                  and exec_state.zero_footer_candidate and main_hud.get("hud_pending_zero")):
                frame = safe_screencap(context)
                if frame is not None and _is_on_island_main(context, frame, f"{prefix}PlanPostMain"):
                    post_hud = parse_island_main_hud((), _spending_ocr(
                        context, frame, f"{prefix}PlanPostHudLeft", ISLAND_LEFT_HUD_ROI,
                    ), ())

        if is_stopping(context):
            return CustomAction.RunResult(success=False)
        returned_to_lobby = _return_to_lobby_from_island(context, f"{prefix}FinishLobby")
        if not returned_to_lobby:
            interrupted_reason = interrupted_reason or "海岛结束后未能回到列车大厅。"
            diag.record("finish", "return_failed", interrupted_reason, level="ERROR")
        tickets_before = main_hud.get("material_tickets")
        shells_before = main_hud.get("shell_coins")
        tickets_after = post_hud.get("material_tickets")
        shells_after = post_hud.get("shell_coins")
        if runtime_cfg.exec_mode == "plan_only":
            # 扩建报价中的 255K 是缩写，不能覆盖主界面的精确余额 255542。
            tickets_after = tickets_before
            if tickets_after is None and expand_data.get("cost_tickets"):
                tickets_after = expand_data.get("have_tickets")
            shells_after = exchange_data.get("shell_coins", shells_before)
        coins_after = invest_data.get("live_coins")
        if coins_after is None and drawer_coins is not None and not exec_state.investment_balance_unread:
            coins_after = drawer_coins + exec_state.revenue_claimed_coins - exec_state.invest_spent_coins
        wallet_payload = previous_snapshot.wallet.model_dump(mode="python")
        if exec_state.expansion_submitted:
            # The investment page already reflects collections and investments.
            # A stale island HUD may only refresh after the next battle.
            rewards = _expansion_reward_totals(exec_state)
            expected = None
            if rewards is not None and coins_after is not None and expand_data.get("cost_coins"):
                expected = coins_after - expand_data["cost_coins"] + rewards[0]
            coins_after = None
            if returned_to_lobby:
                with checked_step("expansion_balance", "扩建后余额复核"):
                    coins_after = _read_expansion_lobby_coins(context, prefix, expected)
            if exec_state.islands_expanded and not exec_state.battle_rewards and tickets_after in (None, tickets_before):
                tickets_after = exec_state.expansion_tickets_after
            if exec_state.expansion_pending:
                # When rewards mask the debit, both independent balances must
                # match exactly. Never re-open or confirm a pending purchase.
                if rewards is not None and (
                    (coins_after is not None and coins_after == expected)
                    or (not exec_state.battle_rewards and (coins_after is None or expected is None))
                ):
                    _verify_expansion_tickets(
                        exec_state, expand_data, tickets_before, tickets_after, diag, reward_tickets=rewards[1],
                    )
                if exec_state.expansion_pending:
                    detail = "扩建已提交，但未核实扩建扣款，未计入成功且未重复点击。"
                    exec_state.skipped.append(IslandActionOutcome(
                        stage="auto_expand", action_type="auto_expand", target="海岛扩建",
                        status="skipped", detail=detail,
                    ))
                    _record_diag(diag, "auto_expand", "unconfirmed", detail, level="WARNING")
            diag.record("auto_expand", "balance_readback", "扩建离场余额复核", data={
                "coins_after": coins_after, "tickets_after": tickets_after, "expected_coins": expected,
                "known_battle_rewards": rewards,
            })
        elif exec_state.own_monsters_cleared or exec_state.friend_monsters_helped or exec_state.battle_rewards:
            coins_after = None
            if returned_to_lobby:
                with checked_step("battle_balance", "战后余额复核"):
                    coins_after = _read_expansion_lobby_coins(context, prefix, None)
        if coins_after is not None:
            wallet_payload["coins"] = coins_after
        if "huashi" in drawer_wallet:
            wallet_payload["huashi"] = drawer_wallet["huashi"]

        island_payload = previous_snapshot.island.model_dump(mode="python")
        # A prior balance, or the daily earnings figure, says nothing about the
        # current pending amount when this scan could not read the footer.
        island_payload["pending_revenue_coins"] = None
        island_payload["trash_pending_raw"] = None
        island_payload["active_monsters"] = None
        island_payload["total_visitors"] = None
        for scan in (main_hud, report_data, ops_data, invest_data, trash_data, exchange_data, post_hud):
            for key, value in scan.items():
                if key == "scores":
                    island_payload["scores"] = {**island_payload["scores"], **value}
                elif key in island_payload:
                    island_payload[key] = value
        # Display only. Never use this reconciliation to click or credit a claim.
        if (exec_state.zero_footer_candidate and "pending_revenue_coins" not in ops_data
                and main_hud.get("hud_pending_zero") and post_hud.get("hud_pending_zero")):
            island_payload["pending_revenue_coins"] = 0
            for outcome in exec_state.skipped:
                if outcome.action_type == "collect_revenue":
                    outcome.detail = "主界面前后两次确认待领收益为 0，未点击收钱。"
            diag.record("claim_revenue", "zero_verified", "两次主界面读数均为零，仅更新报告。")
        island_count = post_hud.get("unlocked_islands")
        if island_count is None:
            island_count = expand_data.get("unlocked_islands", report_data.get("unlocked_islands", main_hud.get("unlocked_islands")))
            if island_count is None:
                island_count = trash_data.get("producing_islands")
            if island_count is not None:
                island_count += exec_state.islands_expanded
            if exec_state.expansion_pending:
                # An unconfirmed debit leaves only a pre-expansion observation.
                island_count = None
                island_payload["unlocked_islands_verified"] = False
        if island_count is not None:
            island_payload["unlocked_islands"] = min(6, island_count)
            island_payload["unlocked_islands_verified"] = True
        elif island_payload.get("unlocked_islands_verified") and exec_state.islands_expanded:
            island_payload["unlocked_islands"] = min(6, island_payload["unlocked_islands"] + exec_state.islands_expanded)
        if "active_monsters" not in post_hud and exec_state.own_monsters_cleared and "active_monsters" in main_hud:
            island_payload["active_monsters"] = max(0, main_hud["active_monsters"] - exec_state.own_monsters_cleared)
        if exec_state.own_stability_after is not None:
            island_payload["stability_current"] = exec_state.own_stability_after
        if tickets_after is not None:
            island_payload["material_tickets"] = tickets_after
        elif exec_state.expansion_tickets_after is not None:
            island_payload["material_tickets"] = exec_state.expansion_tickets_after
        island_payload["updated_at"] = None

        save_account_snapshot_sections(
            island_state_path,
            uid=uid,
            wallet=wallet_payload,
            island=island_payload,
        )
        snapshot = load_merged_module_snapshot(
            island_state_path,
            trade_account_path=account_path,
            expected_uid=uid,
        )
        island_report = plan_island(
            snapshot,
            IslandPlanOptions(
                reserve_coins=runtime_cfg.reserve_coins,
                trash_collection_blocked=trash_data.get("collection_blocked", False),
                todo_state=exec_state.todo_state,
            ),
        )
        if coins_after is None:
            island_report.coins_total = None
            island_report.spendable_coins = None
        if "volleyball_coins" not in exchange_data:
            island_report.volleyball_coins = None
        failures = [item.detail for item in exec_state.skipped if item.status == "failed"]
        if failures:
            interrupted_reason = " ".join([*failures, interrupted_reason]).strip()
        if interrupted_reason:
            island_report.warnings.append(interrupted_reason)
        if ops_data.get("visitor_note"):
            island_report.warnings.append(ops_data["visitor_note"])
        if exec_state.own_monsters_cleared and exec_state.own_stability_after is None:
            island_report.warnings.append("清怪后未读到稳定指数，当前记录未核实战后变化。")
        island_report.warnings.extend(
            item.detail for item in exec_state.skipped if item.action_type == "invest_requires_city"
        )
        run_receipt = IslandRunReceipt(
            interrupted_reason=interrupted_reason,
            exec_mode=runtime_cfg.exec_mode,
            auto_scope=runtime_cfg.auto_scope,
            coins_before=drawer_coins,
            coins_after=coins_after,
            tickets_before=tickets_before,
            tickets_after=tickets_after,
            shells_before=shells_before,
            shells_after=shells_after,
            revenue_claimed_coins=exec_state.revenue_claimed_coins,
            trash_blocks_collected=exec_state.trash_blocks_collected,
            own_monsters_cleared=exec_state.own_monsters_cleared,
            todo_rewards_claimed=exec_state.todo_rewards_claimed,
            friend_visits=exec_state.friend_visits,
            friend_trash_cleaned=exec_state.friend_trash_cleaned,
            friend_likes_sent=exec_state.friend_likes_sent,
            friend_monsters_helped=exec_state.friend_monsters_helped,
            invest_executed_count=exec_state.invest_executed_count,
            invest_spent_coins=exec_state.invest_spent_coins,
            islands_expanded=exec_state.islands_expanded,
            expand_spent_coins=exec_state.expand_spent_coins,
            expand_spent_tickets=exec_state.expand_spent_tickets,
            battle_rewards=exec_state.battle_rewards,
            executed=exec_state.executed,
            skipped=exec_state.skipped,
            guard_aborts=exec_state.guard_aborts,
        )

        safe_uid = "".join(ch for ch in str(snapshot.uid or "unknown") if ch.isalnum() or ch in {"_", "-"}) or "unknown"
        report_dir = ROOT_PATH / "config" / "planning"
        report_dir.mkdir(parents=True, exist_ok=True)
        md_path = report_dir / f"latest_island_report_{safe_uid}.md"
        json_path = report_dir / f"latest_island_report_{safe_uid}.json"
        html_path = report_dir / f"latest_island_report_{safe_uid}.html"

        diag.record(
            "summary",
            "receipt",
            (
                f"revenue={exec_state.revenue_claimed_coins}, trash={exec_state.trash_blocks_collected}, "
                f"own_mob={exec_state.own_monsters_cleared}, todo={exec_state.todo_rewards_claimed}, "
                f"visits={exec_state.friend_visits}, clean={exec_state.friend_trash_cleaned}, "
                f"like={exec_state.friend_likes_sent}, help={exec_state.friend_monsters_helped}, "
                f"invest={exec_state.invest_executed_count}, expand={exec_state.islands_expanded}"
            ),
            data=run_receipt.model_dump(mode="json"),
        )

        diag_log_path: Path | None = None
        issue_bundle_path: Path | None = None
        try:
            diag_files = diag.export(
                report_dir / "logs",
                snapshot=snapshot,
                island_report=island_report,
                run_receipt=run_receipt,
            )
            diag_log_path = diag_files.get("log_path")
            issue_bundle_path = diag_files.get("bundle_path")
        except Exception as diag_exc:
            print(f"[IslandPlan] 诊断日志导出失败（不影响主流程）：{diag_exc}", flush=True)

        md_path.write_text(format_island_plan_markdown(island_report, run_receipt), encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "island": island_report.model_dump(mode="json"),
                    "run_receipt": run_receipt.model_dump(mode="json"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        html_path.write_text(
            format_island_report_html(
                island_report,
                run_receipt,
                diag_log_path=diag_log_path,
                issue_bundle_path=issue_bundle_path,
            ),
            encoding="utf-8",
        )

        summary_text = format_island_mxu_summary(
            island_report,
            run_receipt,
            issue_bundle_path=issue_bundle_path or diag_log_path,
        )
        print(summary_text, flush=True)
        _push_complete_focus(context, summary_text)

        if runtime_cfg.auto_open_report and not is_stopping(context):
            _open_report_in_browser(html_path)

        return CustomAction.RunResult(success=not is_stopping(context) and not interrupted_reason)
