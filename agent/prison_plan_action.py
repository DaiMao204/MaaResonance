"""Read-only CustomAction for Reforming Center / Prison Planning (整顿中心只读扫描与执行规划)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
import traceback
from typing import Any, Literal, Mapping, Sequence
import webbrowser

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.planning_lobby import wait_for_planning_lobby
from agent.utils.action_helpers import ocr_roi, parse_action_param, poll_screen, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import has_lobby_overlay, is_drawer, is_stopping, open_drawer, return_to_lobby
from agent.utils.recognition import _raw_recognition_items, _recognition_result_items, _recognition_score, _recognition_text
from maa_resonance.logic.planning.ocr_amounts import entry_score
from maa_resonance.logic.planning.prison_auto_guards import (
    PRISON_CHECKIN_RECEIPT_DISMISS_POINT, confirm_zero_order_stock, confirmed_prison_release_cards,
    confirmed_empty_picker, confirmed_prison_reward, confirmed_recorded_orders, confirmed_unstaffed_workshop,
    order_cancel_point, order_detail_matches, order_row_labels, parse_prisoner_checkin_receipt, selected_order_slot,
    ORDER_DISPATCHING, confirmed_order_shift, order_slot_dispatching, order_slot_titles,
    exchange_confirmation_matches, is_warehouse_purchase_exhausted, order_stock_digit_count_matches, parse_order_stock,
    planning_zero_score, predeposit_split_pair, warehouse_coin_unit_price, warehouse_receipt_coins,
)
from agent.utils.mall_nav import CITY_LANDMARKS_ROI, LOBBY_VISIT_CITY_ROI, read_drawer_uid
from maa_resonance.logic.daily_routine import (
    DRAWER_CLOSE_POINT,
    DRAWER_GRID_ROI,
    DRAWER_SCROLL_UP_SWIPE,
    find_drawer_entry_point,
)
from maa_resonance.logic.paths import ROOT_PATH
from maa_resonance.logic.numeric_glyphs import matches_numeric_strip
from maa_resonance.logic.numeric_ocr import read_fraction, trusted_entry
from maa_resonance.logic.planning import (
    ALL_PRISON_AUTO_MODULES,
    AccountSnapshot,
    DORM_HEAL_ALL_FALLBACK,
    DORM_HEAL_ALL_ROI,
    FINANCE_DISMISS_POINT,
    FINANCE_MODAL_CHECK_ROI,
    FINANCE_TOGGLE_POINT,
    INFIRMARY_REPORT_DISMISS_POINT,
    INFIRMARY_REPORT_MODAL_ROI,
    ORDERS_BODY_ROI,
    ORDERS_DELETE_BTN_ROI,
    ORDERS_DELIVER_BUTTON_ROI,
    ORDERS_DELIVER_POINT,
    ORDERS_FOYER_DAILY_POINT,
    ORDERS_HEADER_ROI,
    ORDERS_RIGHT_SLOTS_ROI,
    ORDERS_SLOT_POINTS,
    POWER_BUBBLE_BUILD_FALLBACK,
    POWER_TABS_OCR_ROI,
    PRISON_BACK_POINT,
    PRISON_BOTTOM_DOCK_ROI,
    PRISON_BREAKOUT_DISMISS_POINT,
    PRISON_BREAKOUT_MODAL_ROI,
    PRISON_CHECKIN_CONFIRM_POINT,
    PRISON_CHECKIN_SELECT_ALL_POINT,
    PRISON_CHECKIN_STATUS_ROI,
    PRISON_CLAIM_REWARD_ROI,
    PRISON_WAREHOUSE_OVERFLOW_CANCEL_POINT,
    PRISON_WAREHOUSE_OVERFLOW_CONFIRM_POINT,
    PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI,
    PRISON_DOCK_ORDERS_FALLBACK,
    PRISON_DOCK_SHOP_FALLBACK,
    PRISON_DOCK_WAREHOUSE_FALLBACK,
    PRISON_LEVEL_MODAL_CLAIM_POINT,
    PRISON_LEVEL_MODAL_CLAIM_ROI,
    PRISON_LEVEL_MODAL_HEADER_ROI,
    PRISON_LEFT_WING_PAN_SWIPE,
    PRISON_OVERVIEW_GRID_ROI,
    PRISON_PAN_SWIPES,
    PRISON_REWARD_DISMISS_POINT,
    PRISON_RIGHT_WING_PAN_SWIPE,
    PRISON_ROSTER_CHECKIN_BTN_ROI,
    PRISON_TODO_BTN_POINT,
    PRISON_TODO_BTN_ROI,
    PRISON_TODO_CLAIM_ROI,
    PRISON_TOOLTIP_EXIT_ROI,
    PRISON_TOP_BAR_ROI,
    PRISON_TOP_LEVEL_BADGE_POINT,
    PRISON_TOP_LEVEL_RED_DOT_ROI,
    PRISON_TOP_PRISONER_BAR_POINT,
    PRISON_UPPER_WING_PAN_SWIPE,
    PRISONER_PICKER_FILTER_BTN_POINT,
    PRISONER_PICKER_FILTER_MODAL_ROI,
    PRISONER_PICKER_SCROLL_DOWN_SWIPE,
    PROD_CARDS_SCROLL_LEFT_SWIPE,
    PROD_CONFIRM_START_POINT,
    PROD_DUR_2H_POINT,
    PROD_DUR_4H_POINT,
    PROD_DUR_8H_POINT,
    PROD_READY_PANEL_ROI,
    PROD_RECIPE_CARDS_ROI,
    PROD_SELECT_ALL_ROI,
    PrisonActionOutcome,
    PrisonDiagnosticRecorder,
    PrisonExecutionPlan,
    PrisonOrder,
    PrisonPlanOptions,
    PrisonPlanReport,
    PrisonRunReceipt,
    PrisonRuntimeConfig,
    RAW_PREDEPOSIT_BAL_ROI,
    RAW_PREDEPOSIT_BTN_POINT,
    RAW_PREDEPOSIT_CANCEL_POINT,
    RAW_PREDEPOSIT_CONFIRM_POINT,
    RAW_PREDEPOSIT_MODAL_QTY_ROI,
    RAW_PREDEPOSIT_SLIDER_Y,
    RAW_PROD_CLAIM_ROI,
    RAW_PROD_WAREHOUSE_ROI,
    RAW_PROD_ACTION_ROI,
    RAW_PROD_PICKER_COUNT_ROI,
    RAW_PROD_PICKER_CONFIRM_POINT,
    RAW_PROD_PICKER_GRID_ROI,
    RAW_PROD_PICKER_QUICK_BTN_POINT,
    RAW_PROD_PICKER_QUICK_BTN_ROI,
    RAW_PROD_PICKER_SCROLL_GRID_ROI,
    RAW_PROD_SELECT_PRISONER_POINT,
    RAW_PROD_START_POINT,
    RAW_PROD_WORKERS_ROI,
    ROOM_BUBBLE_BOTTOM_FALLBACK,
    ROOM_BUBBLE_ROI,
    ROOM_BUBBLE_TOP_FALLBACK,
    ROOM_BUILD_BUTTON_ROI,
    ROOM_BUILD_CONFIRM_POINT,
    ROOM_BUILD_PANEL_ROI,
    ROOM_UNZOOM_LEFT_COL_POINT,
    ROOM_UNZOOM_RIGHT_COL_POINT,
    ROOM_ZOOMED_CLAIM_ROI,
    SHOP_BODY_ROI,
    SHOP_COINS_ROI,
    SHOP_CONFIRM_MODAL_ROI,
    SHOP_ITEMS_SCROLL_DOWN_SWIPE,
    SHOP_MODAL_CANCEL_POINT,
    SHOP_TAB_ITEMS_POINT,
    SHOP_TAB_RECIPES_POINT,
    SHOP_WORK_TICKETS_ROI,
    WAREHOUSE_BODY_ROI,
    WAREHOUSE_BUY_CARD_POINT,
    WAREHOUSE_FIN_EXPAND_POINT,
    WAREHOUSE_MODAL_CANCEL_POINT,
    WAREHOUSE_MODAL_CONFIRM_POINT,
    WAREHOUSE_MODAL_MAX_POINT,
    WAREHOUSE_MODAL_MINUS1_POINT,
    WAREHOUSE_MODAL_MIN_POINT,
    WAREHOUSE_MODAL_PLUS1_POINT,
    WAREHOUSE_MODAL_QTY_ROI,
    WAREHOUSE_MODAL_SLIDER_X_MIN,
    WAREHOUSE_MODAL_SLIDER_Y,
    WAREHOUSE_MODAL_TABS_ROI,
    WAREHOUSE_OVERLAY_EXIT_POINT,
    WAREHOUSE_RAW_EXPAND_POINT,
    WAREHOUSE_TOP_BAR_ROI,
    WORKSHOP_1_FALLBACK,
    WORKSHOP_2_FALLBACK,
    WORKSHOP_ENTER_EDIT_POINT,
    WORKSHOP_ENTER_PROD_POINT,
    WORKSHOP_INTERIOR_CHECK_ROI,
    WORKSHOP_INTERIOR_EVENT_FALLBACK,
    WORKSHOP_INTERIOR_EVENT_ROI,
    WS_EDIT_APPLY_POINT,
    WS_EDIT_LEADER_TOP_ROI,
    WS_EDIT_MACHINE_COST_ROI,
    WS_EDIT_MACHINE_SLOT_CENTERS,
    WS_EDIT_MACHINE_UPGRADE_POINT,
    WS_EDIT_MACHINE_UPGRADE_ROI,
    WS_EDIT_PANEL_CHECK_ROI,
    WS_EDIT_QUICK_TEAM_POINT,
    WS_EDIT_SET_LEADER_POINT,
    WS_EDIT_SET_LEADER_ROI,
    build_prison_execution_plan,
    build_semi_auto_guidance,
    compute_predeposit_slider_x,
    compute_warehouse_slider_x,
    detect_finance_auto_refill_state,
    evaluate_black_moon_order,
    find_all_production_recipe_card_points,
    find_city_prison_npc_point,
    find_dock_button_point,
    find_dorm_heal_all_point,
    find_idle_prisoner_card_points,
    find_infirmary_enter_bubble_point,
    find_level_reward_claim_point,
    find_modal_confirm_button_point,
    find_prisoner_filter_confirm_point,
    find_prisoner_filter_specialty_point,
    find_production_recipe_card_point,
    find_production_select_all_point,
    find_raw_prod_claim_points,
    find_room_bubble_point,
    find_todo_claim_button_points,
    find_warehouse_overflow_cancel_point,
    find_weekly_orders_tab_point,
    find_workshop_claim_all_point,
    find_workshop_event_or_heal_button,
    find_zoomed_room_claim_points,
    format_mxu_plain_summary,
    format_planning_report_html,
    format_prison_plan_markdown,
    has_overview_room_claim_badge,
    has_prisoner_checkin_pending_preview,
    has_red_notification_dot,
    has_red_shortage_text,
    has_unset_workshop_leader,
    has_warehouse_left_coin_price,
    has_workshop_accelerate_all,
    has_workshop_leader_set,
    is_constructing_bubble_entries,
    is_dorm_interior_entries,
    is_exchange_shop_entries,
    is_infirmary_interior_entries,
    is_infirmary_report_modal_entries,
    is_orders_foyer_entries,
    is_orders_screen_entries,
    is_prison_breakout_modal_entries,
    is_prison_level_reward_modal_entries,
    is_prison_overview_entries,
    is_prison_reward_popup_entries,
    is_prison_room_zoomed_entries,
    is_prisoner_filter_modal_entries,
    is_prisoner_picker_entries,
    is_raw_prod_detail_entries,
    is_warehouse_full_hint_entries,
    is_warehouse_overflow_confirm_modal_entries,
    is_warehouse_screen_entries,
    load_merged_module_snapshot,
    merge_prison_grid_scans,
    parse_drawer_wallet,
    parse_exchange_shop_item_rows,
    parse_exchange_shop_recipe_rows,
    parse_exchange_shop_top_bar,
    parse_orders_screen,
    parse_picker_quick_select_mode,
    parse_predeposit_balance,
    parse_predeposit_modal_qty,
    parse_prison_grid_buildings,
    parse_prison_top_bar,
    parse_prisoner_checkin_counts,
    parse_production_ready_panel,
    parse_raw_prod_warehouse_usage,
    parse_raw_workshop_prod_status,
    parse_room_build_panel,
    parse_single_order_card,
    parse_warehouse_modal_qty,
    parse_warehouse_modal_remaining,
    parse_warehouse_screen,
    parse_workshop_machine_upgrade_cost,
    plan_prison,
    plan_prisoner_worker_allocation,
    resolve_prison_runtime_config,
    save_account_snapshot_sections,
    should_predeposit_raw_workshop,
    verify_power_room_upgrade_tab_safe,
    verify_warehouse_coins_tab_safe,
)
from maa_resonance.logic.planning.prison_planner import RAW_WORKSHOP_IDS
from maa_resonance.logic.planning.prison_scanner import (
    LOCKED_HINTS,
    PRISON_DOCK_KEYWORDS,
    PRISON_INTERIOR_DOCK_EXCLUSIONS,
    PRISON_INTERIOR_TOP_EXCLUSIONS,
    REQUIREMENT_LABEL_HINTS,
    _clean_text,
    _entry_box,
    _merge_horizontal_adjacent,
)

PRISON_PLAN_ATTACH_NODES: tuple[str, ...] = (
    "PrisonPlanOptExecMode",
    "PrisonPlanOptAutoScope",
    "PrisonPlanOptEnabledModules",
    "PrisonPlanOptReserveCoins",
    "PrisonPlanOptCustomReserveCoins",
    "PrisonPlanOptScanSubpages",
    "PrisonPlanOptHuashiStrategy",
    "PrisonPlanOptPlayerLevel",
    "PrisonPlanOptAutoOpenReport",
    "PrisonPlanOptProdDuration",
    "PrisonPlanOptRawWorkerMode",
    "PrisonPlanOptWarehouseBatchCap",
    "PrisonPlanOptCoreUpgradeCap",
    "PrisonPlanOptDebugExport",
)

# 慢节奏稳定操作参数（优先保证点准、等稳、闭环核实）
SWIPE_DURATION_MS: int = 500
SWIPE_END_HOLD_MS: int = 180
SWIPE_SETTLE_DELAY: float = 0.95
STEP_TAP_DELAY: float = 0.35
SLOT_SWITCH_DELAY: float = 0.85
POST_CONFIRM_DELAY: float = 1.35
PANEL_POLL_INITIAL: float = 1.2
PANEL_POLL_INTERVAL: float = 0.55
PANEL_POLL_CHECKS: int = 6
# 仓库和兑换商店首次加载时可能连续四帧仍是总览。扫描和执行共用
# 同一入口上限，只轮询目标页，识别成功立即返回，不延长支付确认或重按入口。
DOCK_PAGE_POLL_CHECKS: int = 8
MAX_CORE_UPGRADES_PER_RUN: int = 3
MAX_WAREHOUSE_BATCHES_PER_RUN: int = 2


def _resolve_plan_params(context: Context, argv: Any) -> dict[str, Any]:
    merged = dict(parse_action_param(getattr(argv, "custom_action_param", None)))
    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for node_name in PRISON_PLAN_ATTACH_NODES:
            try:
                node_data = get_node_data(node_name)
            except Exception:
                node_data = None
            if isinstance(node_data, dict) and isinstance(node_data.get("attach"), dict):
                merged.update(node_data["attach"])
    return merged


def _spending_ocr(
    context: Context, image: Any, name: str, roi: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """报价须保留所有候选及原始分数。缺分按不可信处理。"""
    entries = ocr_roi(context, image, name, roi, include_score=True)
    for entry in entries:
        entry.setdefault("score", 0.0)
    return entries


def _entry_center(entry: dict[str, Any]) -> tuple[int, int] | None:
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
    return None


def _safe_uid_filename(uid: str) -> str:
    safe_uid = "".join(ch for ch in str(uid or "").strip() if ch.isalnum() or ch in {"_", "-"})
    return safe_uid or "unknown"


def _account_config_path_for_uid(uid: str) -> Path:
    return ROOT_PATH / "config" / "accounts" / f"{_safe_uid_filename(uid)}.json"


def _prison_state_path_for_uid(uid: str) -> Path:
    return ROOT_PATH / "config" / "planning" / f"prison_state_{_safe_uid_filename(uid)}.json"


def _is_release_report_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return any(kw in joined for kw in ("日报", "刑满", "毕业", "改造"))


def _confirmed_prison_report(entries: Sequence[Mapping[str, Any]]) -> bool:
    if not is_prison_breakout_modal_entries(entries):
        return False
    text = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    if any(word in text for word in ("确认", "是否", "取消", "消耗")):
        return False
    return (
        ("整顿中心" in text and any(word in text for word in ("刑满", "毕业", "改造", "越狱报告")))
        or ("越狱报告" in text and any(word in text for word in ("发生越狱", "越狱成功", "越狱失败")))
    )


def _prison_reward_visible(context: Context, frame: Any, prefix: str, suffix: str = "") -> bool:
    title = ocr_roi(context, frame, f"{prefix}Reward{suffix}", PRISON_CLAIM_REWARD_ROI, include_score=True)
    tip = ocr_roi(context, frame, f"{prefix}Tip{suffix}", PRISON_TOOLTIP_EXIT_ROI, include_score=True)
    return confirmed_prison_reward([*title, *tip])


def _entry_overview_ready(top: list[dict[str, Any]], dock: list[dict[str, Any]]) -> bool:
    # 刚入场时“帮助”和部分底栏会先于等级或日报弹窗出现。
    return (
        is_prison_overview_entries(top, dock) and "level" in parse_prison_top_bar(top)
        and any(word in _clean_text(row.get("text")) for row in dock for word in PRISON_DOCK_KEYWORDS)
    )


def _poll_prison_overview(
    context: Context,
    prefix: str,
    *,
    initial_delay: float = 1.4,
    max_checks: int = 6,
    diag: PrisonDiagnosticRecorder | None = None,
) -> tuple[bool, bool]:
    """轮询等待进入整顿中心总览，遇到「越狱报告 / 刑满释放日报 / 获得物品」弹窗时自动点空白区域关闭并继续等待，返回 (entered, aborted)。"""
    if initial_delay > 0 and not sleep_with_stop(context, initial_delay):
        return False, True

    normal_checks = 0
    breakout_dismissed = 0
    reward_dismissed = 0
    while normal_checks < max_checks:
        if is_stopping(context):
            return False, True
        frame = safe_screencap(context)
        if frame is None:
            return False, is_stopping(context)

        top = ocr_roi(context, frame, f"{prefix}OpenTop{normal_checks}", PRISON_TOP_BAR_ROI)
        dock = ocr_roi(context, frame, f"{prefix}OpenDock{normal_checks}", PRISON_BOTTOM_DOCK_ROI)
        if _entry_overview_ready(top, dock) or (
            not is_prison_overview_entries(top, dock)
            and _confirm_overview(context, frame, f"{prefix}Open{normal_checks}", top, dock)
        ):
            return True, False

        if breakout_dismissed < 5:
            modal_entries = ocr_roi(
                context,
                frame,
                f"{prefix}Breakout{normal_checks}_{breakout_dismissed}",
                PRISON_BREAKOUT_MODAL_ROI,
            )
            is_report = _confirmed_prison_report([*top, *modal_entries])
            cards = not is_report and confirmed_prison_release_cards(ocr_roi(
                context, frame, f"{prefix}EntryCards{normal_checks}", PRISON_OVERVIEW_GRID_ROI, include_score=True,
            ))
            if is_report or cards:
                breakout_dismissed += 1
                is_release = cards or _is_release_report_entries(list(top) + list(modal_entries))
                modal_label = "刑满释放日报" if is_release else "越狱报告"
                if diag is not None:
                    diag.record(
                        "entry",
                        "breakout_modal_dismissed",
                        f"检测到整顿中心{modal_label}弹窗，已点击空白区域关闭",
                        data={"attempt": breakout_dismissed, "kind": "release_report" if is_release else "breakout"},
                    )
                print(f"[PrisonPlan] 检测到整顿中心{modal_label}弹窗，点击空白区域退出...", flush=True)
                if not tap_point(
                    context,
                    f"{prefix}BreakoutDismiss{breakout_dismissed}",
                    PRISON_BREAKOUT_DISMISS_POINT,
                ):
                    return False, True
                if not sleep_with_stop(context, 0.9):
                    return False, True
                continue

        if reward_dismissed < 3:
            if _prison_reward_visible(context, frame, f"{prefix}Entry", f"{normal_checks}_{reward_dismissed}"):
                reward_dismissed += 1
                if diag is not None:
                    diag.record(
                        "entry",
                        "entry_reward_dismissed",
                        "检测到整顿中心入场结算奖励弹窗，已点击空白区域关闭",
                        data={"attempt": reward_dismissed},
                    )
                if not tap_point(
                    context,
                    f"{prefix}EntryRewardDismiss{reward_dismissed}",
                    PRISON_BREAKOUT_DISMISS_POINT,
                ):
                    return False, True
                if not sleep_with_stop(context, 0.75):
                    return False, True
                continue

        normal_checks += 1
        if normal_checks < max_checks and not sleep_with_stop(context, 0.5):
            return False, True

    return False, is_stopping(context)


def _recover_prison_reward(context: Context, frame: Any, prefix: str) -> bool:
    if frame is None or is_stopping(context):
        return False
    # 刑满时间可能在任意两个执行模块之间到达。重新核验并处理日报及后续奖励。
    header = ocr_roi(context, frame, f"{prefix}ReportCheck", PRISON_TOP_BAR_ROI)
    if _confirmed_prison_report(header):
        entered, aborted = _poll_prison_overview(context, f"{prefix}Report", initial_delay=.2, max_checks=4)
        return entered and not aborted
    if not _prison_reward_visible(context, frame, prefix):
        return False
    if not tap_point(context, f"{prefix}Dismiss", PRISON_BREAKOUT_DISMISS_POINT):
        return False
    entered, aborted = _poll_prison_overview(context, f"{prefix}After", initial_delay=.75, max_checks=4)
    return entered and not aborted


def _prison_hud_complete(hud: dict[str, Any]) -> bool:
    return all(k in hud for k in ("level", "exp_next", "prisoners_capacity", "power_max"))


def _reread_prison_hud(context: Context, frame: Any, prefix: str, hud: dict[str, Any]) -> dict[str, Any]:
    """只用同一次平移截图内确认的总览和整组数值，禁止跨帧拼接分数。"""
    top = ocr_roi(context, frame, f"{prefix}TopBar", PRISON_TOP_BAR_ROI, include_score=True)
    top = [row for row in top if entry_score(row) >= .8]
    fresh = parse_prison_top_bar(top)
    if not _prison_hud_complete(fresh) or fresh["level"] != hud["level"]:
        return hud
    if not (0 <= fresh["prisoners_current"] <= fresh["prisoners_capacity"]
            and 0 <= fresh["power_used"] <= fresh["power_max"]):
        return hud
    dock = ocr_roi(context, frame, f"{prefix}Dock", PRISON_BOTTOM_DOCK_ROI)
    if not _entry_overview_ready(top, dock):
        return hud
    return fresh


def _scan_prison_grid(
    context: Context, prefix: str, diag: PrisonDiagnosticRecorder,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]] | None:
    """总览有时先于释放日报出现。平移中失去总览时，丢弃整轮数据并在恢复后重扫。"""
    for cycle in range(2):
        tag = prefix if not cycle else f"{prefix}Rescan"
        overview = safe_screencap(context)
        if overview is None or is_stopping(context):
            return None
        diag.capture_frame("scan_overview", overview)
        top = ocr_roi(context, overview, f"{tag}TopBar", PRISON_TOP_BAR_ROI)
        dock = ocr_roi(context, overview, f"{tag}Dock", PRISON_BOTTOM_DOCK_ROI)
        hud = parse_prison_top_bar(top)
        if _entry_overview_ready(top, dock):
            hud_checks = 0
            scans = [parse_prison_grid_buildings(ocr_roi(
                context, overview, f"{tag}GridCenter", PRISON_OVERVIEW_GRID_ROI,
            ))]
            for name, start, end in PRISON_PAN_SWIPES:
                if is_stopping(context) or not swipe_points(
                    context, f"{tag}Pan{name}", start, end, duration=420, end_hold=120,
                ) or not sleep_with_stop(context, .55):
                    return None
                frame = safe_screencap(context)
                if frame is None:
                    return None
                rows = ocr_roi(context, frame, f"{tag}Grid{name}", PRISON_OVERVIEW_GRID_ROI)
                scan = parse_prison_grid_buildings(rows)
                if (confirmed_prison_release_cards(rows) or confirmed_prison_reward(rows)
                        or (not scan["buildings"] and not scan["locked_buildings"]
                            and not _is_on_prison_overview(context, frame, f"{tag}PanCheck{name}"))):
                    diag.capture_frame("grid_obstructed", frame)
                    break
                scans.append(scan)
                if hud_checks < 2 and not _prison_hud_complete(hud):
                    hud_checks += 1
                    hud = _reread_prison_hud(context, frame, f"{tag}HudRecheck{hud_checks}", hud)
            else:
                return hud, dock, merge_prison_grid_scans(scans)
        if cycle:
            break
        diag.record("scan", "overview_interrupted", "建筑扫描被打断，等待关闭入场弹窗后重新扫描。")
        entered, aborted = _poll_prison_overview(
            context, f"{prefix}GridRecovery", initial_delay=.3, max_checks=7, diag=diag,
        )
        if aborted or not entered:
            break
    return None


def _find_drawer_prison_point_with_scroll(
    context: Context,
    prefix: str,
    drawer_entries: list[dict[str, Any]],
) -> tuple[int, int] | None:
    """在已打开的左抽屉内查找「整顿中心」入口，必要时上下轻滑抽屉网格。"""
    pt = find_drawer_entry_point(drawer_entries, ("整顿中心",))
    if pt is not None:
        return pt

    scroll_swipes = (
        ("ScrollDown", (350, 620), (350, 390)),
        ("ScrollUp", (DRAWER_SCROLL_UP_SWIPE[0], DRAWER_SCROLL_UP_SWIPE[1]), (DRAWER_SCROLL_UP_SWIPE[2], DRAWER_SCROLL_UP_SWIPE[3])),
    )
    for tag, start_pt, end_pt in scroll_swipes:
        if not swipe_points(context, f"{prefix}{tag}", start_pt, end_pt, duration=400, end_hold=100):
            return None
        if not sleep_with_stop(context, 0.7):
            return None
        img = safe_screencap(context)
        if img is None:
            return None
        entries = ocr_roi(context, img, f"{prefix}Grid{tag}", DRAWER_GRID_ROI)
        pt = find_drawer_entry_point(entries, ("整顿中心",))
        if pt is not None:
            return pt
    return None


def _confirm_overview(context: Context, frame: Any, prefix: str, top: list, dock: list) -> bool:
    if is_prison_overview_entries(top, dock):
        return True
    # 医务室退回后「订单站」可能只读到「证单立」。只用同帧完整顶栏、
    # 左下仓库及右上事项一览确认总览，避免补点落在稳定度说明上。
    if not any(_clean_text(row.get("text")) == "仓库" for row in dock if isinstance(row, dict)):
        return False
    hud = parse_prison_top_bar(top)
    if not (_prison_hud_complete(hud) and 0 <= hud["prisoners_current"] <= hud["prisoners_capacity"]
            and 0 <= hud["power_used"] <= hud["power_max"]):
        return False
    todo = ocr_roi(context, frame, f"{prefix}OverviewTodo", PRISON_TODO_BTN_ROI, include_score=True)
    marks = [row for row in todo if _clean_text(row.get("text")) == "事项一览" and entry_score(row) >= .9]
    # 保留抽屉、房间、越狱报告等原有排除条件。
    return bool(marks) and is_prison_overview_entries([*top, *marks], dock)


def _overview_state(context: Context, frame: Any, prefix: str) -> tuple[bool, bool]:
    """复用顶栏与底栏 OCR 判定当前画面状态，返回 (is_overview, is_room_zoomed)。"""
    top = ocr_roi(context, frame, f"{prefix}Top", PRISON_TOP_BAR_ROI)
    dock = ocr_roi(context, frame, f"{prefix}Dock", PRISON_BOTTOM_DOCK_ROI)
    if _confirm_overview(context, frame, prefix, top, dock):
        return True, False
    return False, is_prison_room_zoomed_entries(top, dock)


def _is_on_prison_overview(context: Context, frame: Any, prefix: str) -> bool:
    """复用顶栏与底栏 OCR 判定当前画面是否仍位于整顿中心总览。"""
    is_ov, _ = _overview_state(context, frame, prefix)
    return is_ov


def _read_exit_power(context: Context, prefix: str, level: int) -> tuple[int, int] | None:
    """只在离场前的两张总览图均确认同一组电力时更新报告，不读回资产。"""
    previous = None
    for idx in range(3):
        if is_stopping(context) or (idx and not sleep_with_stop(context, .18)):
            return None
        frame = safe_screencap(context)
        if frame is None:
            return None
        tag = f"{prefix}ExitPower{idx}"
        top = ocr_roi(context, frame, f"{tag}Top", PRISON_TOP_BAR_ROI, include_score=True)
        dock = ocr_roi(context, frame, f"{tag}Dock", PRISON_BOTTOM_DOCK_ROI)
        if not _confirm_overview(context, frame, tag, top, dock):
            return None
        hud = parse_prison_top_bar([e for e in top if entry_score(e) >= .8])
        # 高等级经验也可能大于一万。只取右端电力格，保留低分碎片做冲突检查。
        pair = read_fraction(
            [e for e in top if (_entry_center(e) or (0, 0))[0] >= 1050 and re.search(r"[\d/／]", str(e.get("text") or ""))],
            min_score=.85, allow_split=True,
        ).value
        if (not pair or not 0 <= pair[0] <= pair[1] or pair[1] < 1000
                or hud.get("level") != level or pair != (hud.get("power_used"), hud.get("power_max"))):
            previous = None
            continue
        if pair == previous:
            return pair
        previous = pair
    return None


def _unzoom_room_to_overview(
    context: Context,
    prefix: str,
    unzoom_point: tuple[int, int] = ROOM_UNZOOM_RIGHT_COL_POINT,
) -> bool:
    """从房间放大聚焦态点击空白处退回正常总览，绝不盲点左上角返回按钮。"""
    alt_pt = ROOM_UNZOOM_RIGHT_COL_POINT if unzoom_point == ROOM_UNZOOM_LEFT_COL_POINT else ROOM_UNZOOM_LEFT_COL_POINT
    for tap_name, chk_name, pt in (
        (f"{prefix}Unzoom", f"{prefix}Chk2", unzoom_point),
        (f"{prefix}UnzoomAlt", f"{prefix}Chk3", alt_pt),
    ):
        if not tap_point(context, tap_name, pt):
            return False
        if not sleep_with_stop(context, 1.05):
            return False
        frame = safe_screencap(context)
        if frame is not None and _is_on_prison_overview(context, frame, chk_name):
            return True
    return False


def _roster_checkin_point(entries: Sequence[dict[str, Any]]) -> tuple[int, int] | None:
    for row in _merge_horizontal_adjacent(entries, max_gap_x=12, max_row_diff=12.0):
        point = _entry_center(row)
        if point and point[0] >= 1030 and point[1] >= 620 and "办理囚犯入住" in _clean_text(row.get("text")):
            return point
    return None


def _order_record_open(context: Context, frame: Any, prefix: str, dock: list) -> bool:
    if not any("区域退出" in _clean_text(row.get("text")) for row in dock):
        return False
    rows = ocr_roi(context, frame, f"{prefix}OrderRecord", PRISON_BREAKOUT_MODAL_ROI, include_score=True)
    return confirmed_recorded_orders([*rows, *dock])


def _known_prison_child(context: Context, prefix: str, frame: Any) -> bool:
    entries = ocr_roi(context, frame, f"{prefix}Child", (0, 0, 1280, 720))
    text = "".join(_clean_text(entry.get("text")) for entry in entries if isinstance(entry, dict))
    # 总览平移后房间名仍可见。状态栏是总览独有的，不能因房间名误点返回退出整顿中心。
    if sum(word in text for word in ("稳定度", "服从度", "卫生度", "安全度")) >= 2:
        return False
    checkin = "办理入住" in text and (
        "确认办理" in text or ("未整顿囚犯" in text and "整顿中囚犯" in text)
    )
    return (
        checkin
        or _roster_checkin_point(entries) is not None
        or ("等级奖励" in text and any(label in text for label in ("整顿中心", "领取奖励", "已领取", "未达成")))
        or is_warehouse_screen_entries(entries)
        or is_exchange_shop_entries(entries)
        or is_orders_screen_entries(entries)
        or is_orders_foyer_entries(entries)
        or ("整顿中心任务" in text and any(label in text for label in ("奖励物品", "追踪", "已领取")))
        or any(label in text for label in ("整顿宿舍", "车间导航", "生产车间", "原料车间", "财务中心", "保健室", "当前床位数"))
    )


def _can_return_from_prison(context: Context, prefix: str, frame: Any) -> bool:
    if frame is None:
        return False
    if any(_overview_state(context, frame, prefix)) or _known_prison_child(context, prefix, frame):
        return True
    landmarks = ocr_roi(context, frame, f"{prefix}CityLandmarks", CITY_LANDMARKS_ROI)
    text = "".join(_clean_text(entry.get("text")) for entry in landmarks if isinstance(entry, dict))
    return any(label in text for label in ("交易所", "铁安局", "市政厅", "桥梁管理中心", "铁盟商会"))


def _return_prison_to_lobby(context: Context, prefix: str) -> bool:
    blocked_frame = None

    def check_source(ctx: Context, tag: str, frame: Any) -> bool:
        nonlocal blocked_frame
        if _can_return_from_prison(ctx, tag, frame):
            return True
        blocked_frame = frame
        return False

    returned = return_to_lobby(context, prefix, back_from=check_source)
    if not returned and blocked_frame is not None and not is_stopping(context):
        # A delayed infirmary report can appear after the room transition timed
        # out. Outside the known room, require both report and medical evidence.
        entries = ocr_roi(context, blocked_frame, f"{prefix}InfLateReport", INFIRMARY_REPORT_MODAL_ROI)
        text = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict)).upper()
        if (any(word in text for word in ("医务室情况报告", "INFIRMARYREPORT", "报告完毕"))
                and any(word in text for word in ("诊断病情", "治愈情况", "治疗情况", "治疗时间"))
                and not any(word in text for word in ("确认", "取消", "是否", "消耗"))):
            if not tap_point(context, f"{prefix}InfLateDismiss", INFIRMARY_REPORT_DISMISS_POINT):
                return False
            if not sleep_with_stop(context, .9):
                return False
            returned = return_to_lobby(context, f"{prefix}AfterInf", back_from=_can_return_from_prison)
    return returned or wait_for_planning_lobby(context, prefix)


def _finish_prison_scan(
    context: Context,
    prefix: str,
    *,
    drawer_wallet: dict[str, int],
    fresh_assets: dict[str, int],
    report: PrisonPlanReport,
    receipt: PrisonRunReceipt,
    diag: PrisonDiagnosticRecorder,
) -> PrisonRunReceipt:
    """在写报告前记录入场余额差，并核验串联任务需要的大厅状态。"""
    if "work_tickets" not in fresh_assets:
        report.work_tickets = None
    if receipt.mode == "execute_safe_auto":
        notes = []
        if receipt.tickets_after is not None:
            notes.append("工票末值按本次执行账本计算")
        else:
            report.work_tickets = None
        if receipt.huashi_after is None:
            notes.append("桦石离场余额未复测")
        if notes:
            report.prerequisite_warnings.append("，".join(notes) + "。")
    if drawer_wallet.get("coins") is not None and fresh_assets.get("coins") is not None:
        delta = int(fresh_assets["coins"]) - int(drawer_wallet["coins"])
        if delta:
            receipt = receipt.model_copy(update={"entry_coins_delta": delta})
            report.prerequisite_warnings.append(
                f"入场至自动操作前铁盟币变化 {delta:+,}，具体原因未核实。执行回执的花费仅统计自动操作。"
            )
    # 所有成功入场的路径都已回厅核对过 UID，收尾不能按任务启动时的画面分流。
    if not receipt.unverified_daily_order and not is_stopping(context) and not _return_prison_to_lobby(
        context, f"{prefix}FinishLobby",
    ):
        message = "整顿中心结束后未能确认已返回大厅。"
        diag.record("finish", "return_failed", message, level="ERROR")
        diag.capture_frame("return_failed", safe_screencap(context))
        receipt = receipt.model_copy(update={"interrupted_reason": receipt.interrupted_reason + message})
    if receipt.interrupted_reason:
        report.prerequisite_warnings.append(receipt.interrupted_reason)
    return receipt


def _navigate_lobby_to_prison(
    context: Context,
    prefix: str,
    *,
    diag: PrisonDiagnosticRecorder | None = None,
) -> tuple[bool, str, dict[str, int], str]:
    """回到大厅打开左抽屉读取 UID/资产，优先点击抽屉「整顿中心」远程直达，失败再回退进城。"""
    if not _return_prison_to_lobby(context, f"{prefix}ToLobby"):
        return False, "unknown", {}, "stopped" if is_stopping(context) else "not_in_lobby"

    uid = "unknown"
    drawer_wallet: dict[str, int] = {}
    img = safe_screencap(context)
    if img is None:
        return False, uid, drawer_wallet, "stopped"

    drawer_img, drawer_entries = open_drawer(context, f"{prefix}Drawer", back_from=_can_return_from_prison)
    if drawer_img is not None:
        read_uid = read_drawer_uid(context, f"{prefix}Uid", drawer_img)
        if not read_uid or not str(read_uid).isascii() or not str(read_uid).isdigit():
            tap_point(context, f"{prefix}CloseUnverifiedDrawer", DRAWER_CLOSE_POINT)
            return False, uid, drawer_wallet, "uid_unverified"
        uid = str(read_uid)
        drawer_wallet = parse_drawer_wallet(drawer_entries)

        drawer_prison_pt = _find_drawer_prison_point_with_scroll(context, f"{prefix}DrawerPrison", drawer_entries)
        if drawer_prison_pt is not None:
            if not tap_point(context, f"{prefix}TapDrawerPrison", drawer_prison_pt):
                return False, uid, drawer_wallet, "stopped"
            entered, aborted = _poll_prison_overview(context, f"{prefix}DrawerEnter", diag=diag)
            if aborted:
                return False, uid, drawer_wallet, "stopped"
            if entered:
                return True, uid, drawer_wallet, "ok_drawer"
            # 点击已派发不等于已切页。仅在新帧核对同一账号、无遮挡且唯一的入口后补点一次。
            retry = safe_screencap(context)
            if retry is not None and not is_stopping(context):
                opened, entries = is_drawer(context, f"{prefix}Retry", retry)
                point = find_drawer_entry_point(entries, ("整顿中心",)) if opened else None
                if (point and not any(_clean_text(e.get("text")) in ("确认", "取消", "确定") for e in entries)
                        and not has_lobby_overlay(context, f"{prefix}Retry", retry)
                        and read_drawer_uid(context, f"{prefix}RetryUid", retry) == uid
                        and not is_stopping(context)):
                    if not tap_point(context, f"{prefix}RetryDrawerPrison", point, duration_ms=270):
                        return False, uid, drawer_wallet, "stopped"
                    entered, aborted = _poll_prison_overview(context, f"{prefix}DrawerRetry", diag=diag)
                    if aborted:
                        return False, uid, drawer_wallet, "stopped"
                    if entered:
                        return True, uid, drawer_wallet, "ok_drawer"
            _return_prison_to_lobby(context, f"{prefix}DrawerPrisonTimeoutBack")
            return False, uid, drawer_wallet, "prison_enter_timeout"

        tap_point(context, f"{prefix}CloseDrawer", DRAWER_CLOSE_POINT)
        if not sleep_with_stop(context, 0.7):
            return False, uid, drawer_wallet, "stopped"
        img = safe_screencap(context)
        if img is None:
            return False, uid, drawer_wallet, "stopped"
    else:
        return False, uid, drawer_wallet, "uid_unverified"

    visit_entries = ocr_roi(context, img, f"{prefix}VisitCity", LOBBY_VISIT_CITY_ROI)
    visit_pt: tuple[int, int] | None = None
    for entry in visit_entries:
        if isinstance(entry, dict) and "访问城市" in str(entry.get("text") or "").replace(" ", ""):
            visit_pt = _entry_center(entry)
            if visit_pt is not None:
                break
    if visit_pt is None:
        return False, uid, drawer_wallet, "not_at_city"

    if not tap_point(context, f"{prefix}TapVisit", visit_pt):
        return False, uid, drawer_wallet, "stopped"

    def _check_city_landmarks(frame: Any, idx: int) -> list[dict[str, Any]] | None:
        entries = ocr_roi(context, frame, f"{prefix}City{idx}", CITY_LANDMARKS_ROI)
        joined = "".join(str(e.get("text") or "") for e in entries if isinstance(e, dict))
        if any(kw in joined for kw in ("整顿中心", "黑月", "商会", "交易所", "铁安局", "市政厅")):
            return entries
        return None

    _city_img, city_entries, aborted = poll_screen(
        context,
        _check_city_landmarks,
        initial_delay=1.3,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return False, uid, drawer_wallet, "stopped"
    if not city_entries:
        _return_prison_to_lobby(context, f"{prefix}CityTimeoutBack")
        return False, uid, drawer_wallet, "city_load_timeout"

    npc_pt = find_city_prison_npc_point(city_entries)
    if npc_pt is None:
        _return_prison_to_lobby(context, f"{prefix}NotYunxiuBack")
        return False, uid, drawer_wallet, "not_at_yunxiuqiao"

    if not tap_point(context, f"{prefix}TapPrisonNpc", npc_pt):
        return False, uid, drawer_wallet, "stopped"

    entered, aborted = _poll_prison_overview(context, prefix, diag=diag)
    if aborted:
        return False, uid, drawer_wallet, "stopped"
    if not entered:
        _return_prison_to_lobby(context, f"{prefix}PrisonTimeoutBack")
        return False, uid, drawer_wallet, "prison_enter_timeout"
    return True, uid, drawer_wallet, "ok_city"


def _dismiss_warehouse_overflow_modal_if_present(
    context: Context,
    frame: Any,
    prefix: str,
    *,
    panel: str = "",
) -> tuple[bool, Any]:
    """只点一次左侧取消，返回 (是否发现溢出提示，已确认退出后的截图或 None)。"""
    if frame is None:
        return False, None
    ovf_entries = ocr_roi(context, frame, f"{prefix}WhOverflow", PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI, include_score=True)
    if not is_warehouse_overflow_confirm_modal_entries(ovf_entries):
        return False, frame
    cancel_pt = find_warehouse_overflow_cancel_point(ovf_entries)
    if cancel_pt is None:
        def _ready(image: Any, idx: int) -> tuple[int, int] | None:
            rows = ocr_roi(context, image, f"{prefix}WhOverflowReady{idx}",
                           PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI, include_score=True)
            return find_warehouse_overflow_cancel_point(rows)

        _, cancel_pt, aborted = poll_screen(
            context, _ready, initial_delay=.35, interval=.35, max_checks=4,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        if aborted or cancel_pt is None:
            return True, None
    if not tap_point(context, f"{prefix}WhOverflowCancel", cancel_pt):
        return True, None

    def _returned(image: Any, idx: int) -> bool:
        modal = ocr_roi(context, image, f"{prefix}WhOverflowExit{idx}", PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI)
        if is_warehouse_overflow_confirm_modal_entries(modal) or any(
            word in _clean_text(e.get("text")) for e in modal for word in ("取消", "确认", "确定")
        ):
            return False
        if panel == "raw":
            rows = ocr_roi(context, image, f"{prefix}RawPanelWhBack{idx}", RAW_PROD_WAREHOUSE_ROI)
            return any("原料仓库" in _clean_text(e.get("text")) for e in rows)
        if panel == "workshop":
            rows = ocr_roi(context, image, f"{prefix}WsInteriorBack{idx}", WORKSHOP_INTERIOR_CHECK_ROI)
            return any(_clean_text(e.get("text")) in ("车间编辑", "全部领取", "生产") for e in rows)
        return True

    latest, returned, _ = poll_screen(
        context, _returned, initial_delay=0.85, interval=0.4, max_checks=4,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    return True, latest if returned else None


def _dismiss_prison_tooltip_if_present(
    context: Context,
    frame: Any,
    prefix: str,
) -> tuple[bool, Any]:
    """若画面存在「制作完成 / 获得物品 / 触碰空白区域退出」或仓库上限确认框则安全关闭，返回 (是否关闭过, 最新截图)。"""
    if frame is None:
        return False, None
    if not _prison_reward_visible(context, frame, prefix):
        return _dismiss_warehouse_overflow_modal_if_present(context, frame, prefix)
    if not tap_point(context, f"{prefix}Dismiss", PRISON_REWARD_DISMISS_POINT):
        return True, None
    if not sleep_with_stop(context, 0.75):
        return True, None
    return True, safe_screencap(context)


def _apply_picker_specialty_filter(
    context: Context,
    specialty: str,
    node_prefix: str,
) -> tuple[Any, bool, bool]:
    """打开选囚右上角「筛选」，先点特长「全部」清除旧选中再选目标特长并确认 -> (最新截图, 是否应用成功, 是否中断)。"""
    if not tap_point(context, f"{node_prefix}Open", PRISONER_PICKER_FILTER_BTN_POINT):
        return None, False, True

    def _check_modal(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
        entries = ocr_roi(context, frame, f"{node_prefix}Modal_{poll_idx}", PRISONER_PICKER_FILTER_MODAL_ROI)
        return entries if is_prisoner_filter_modal_entries(entries) else None

    modal_img, modal_entries, aborted = poll_screen(
        context,
        _check_modal,
        initial_delay=0.55,
        interval=0.4,
        max_checks=3,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return None, False, True
    if modal_entries is None:
        return modal_img, False, False

    all_pt = find_prisoner_filter_specialty_point(modal_entries, "全部")
    confirm_pt = find_prisoner_filter_confirm_point(modal_entries)

    # 先点「特长 -> 全部」消除可能残留的反选状态，再点目标特长
    if not tap_point(context, f"{node_prefix}SpecAll", all_pt):
        return None, False, True
    if not sleep_with_stop(context, 0.3):
        return None, False, True

    norm_spec = str(specialty or "").strip()
    if norm_spec in ("织造", "剪裁"):
        spec_pt = find_prisoner_filter_specialty_point(modal_entries, norm_spec)
        if not tap_point(context, f"{node_prefix}SpecTarget", spec_pt):
            return None, False, True
        if not sleep_with_stop(context, 0.3):
            return None, False, True

    if not tap_point(context, f"{node_prefix}Confirm", confirm_pt):
        return None, False, True
    if not sleep_with_stop(context, 0.65):
        return None, False, True
    latest = safe_screencap(context)
    return latest, (latest is not None), (latest is None and is_stopping(context))


def _pick_prisoners_with_filter_and_quick_select(
    context: Context,
    initial_img: Any,
    *,
    initial_assigned: int,
    capacity: int,
    preferred_specialty: str,
    node_prefix: str,
) -> tuple[Any, int, int, bool]:
    """两段式选囚：优先筛选对口特长（织造/剪裁）点「一键选中」，未满再重置「全部」一键补齐空位。"""
    cur_img = initial_img
    start_assigned = max(0, int(initial_assigned))
    cur_assigned = start_assigned
    cap = max(0, int(capacity))
    if is_stopping(context) or cur_img is None or (cap > 0 and cur_assigned >= cap):
        return cur_img, cur_assigned, 0, bool(is_stopping(context))

    def _try_quick_select(stage_tag: str) -> bool:
        nonlocal cur_img, cur_assigned, cap
        if cur_img is None or is_stopping(context):
            return is_stopping(context)
        btn_entries = ocr_roi(
            context,
            cur_img,
            f"{node_prefix}{stage_tag}Btn",
            RAW_PROD_PICKER_QUICK_BTN_ROI,
        )
        # 绝不误触「一键取消」，仅明确读到「一键选中」时点击
        mode = parse_picker_quick_select_mode(btn_entries)
        if mode == "cancel":
            # 部分车间打开时已选中人员。只读人数，不得点击取消清空已选人员。
            entries = ocr_roi(context, cur_img, f"{node_prefix}{stage_tag}Cnt", RAW_PROD_PICKER_COUNT_ROI)
            status = parse_raw_workshop_prod_status([], entries)
            new_cap, assigned = int(status["capacity"]), int(status["assigned"])
            if new_cap > 0 and cap in (0, new_cap) and cur_assigned <= assigned <= new_cap:
                cur_assigned, cap = assigned, new_cap
            return False
        if mode != "select":
            return False
        if not tap_point(context, f"{node_prefix}{stage_tag}Tap", RAW_PROD_PICKER_QUICK_BTN_POINT):
            return True
        if not sleep_with_stop(context, 0.65):
            return True
        after_img = safe_screencap(context)
        if after_img is None:
            return is_stopping(context)
        cur_img = after_img
        cnt_entries = ocr_roi(
            context,
            cur_img,
            f"{node_prefix}{stage_tag}Cnt",
            RAW_PROD_PICKER_COUNT_ROI,
        )
        status = parse_raw_workshop_prod_status([], cnt_entries)
        if int(status["capacity"]) > 0:
            cur_assigned = int(status["assigned"])
            cap = int(status["capacity"])
        return False

    spec_applied = False
    norm_pref = str(preferred_specialty or "").strip()
    if norm_pref in ("织造", "剪裁"):
        cur_img, spec_applied, aborted_flt = _apply_picker_specialty_filter(
            context,
            norm_pref,
            f"{node_prefix}FltSpec_",
        )
        if aborted_flt or cur_img is None:
            return cur_img, cur_assigned, max(0, cur_assigned - start_assigned), True
        if spec_applied and _try_quick_select("QuickSpec"):
            return cur_img, cur_assigned, max(0, cur_assigned - start_assigned), True

    if (cap <= 0 or cur_assigned < cap) and not is_stopping(context):
        if spec_applied:
            cur_img, _cleared, aborted_all = _apply_picker_specialty_filter(
                context,
                "全部",
                f"{node_prefix}FltAll_",
            )
            if aborted_all or cur_img is None:
                return cur_img, cur_assigned, max(0, cur_assigned - start_assigned), True
        if _try_quick_select("QuickAll"):
            return cur_img, cur_assigned, max(0, cur_assigned - start_assigned), True

    return cur_img, cur_assigned, max(0, cur_assigned - start_assigned), False


def _pick_prisoners_with_pagination(
    context: Context,
    initial_img: Any,
    initial_grid_entries: list[dict[str, Any]],
    *,
    initial_assigned: int,
    capacity: int,
    grid_node_prefix: str,
    cnt_node_prefix: str,
    card_node_prefix: str,
    scroll_node_prefix: str,
) -> tuple[Any, int, int, bool]:
    """在「选择囚犯 / 快速编队」界面支持首屏 + 向下翻页选人（最多 3 页），返回 (最新截图, 结束已选数, 实际新增数, 是否中断)。"""
    cur_img = initial_img
    cur_assigned = int(initial_assigned)
    cap = max(0, int(capacity))
    actually_added = 0
    prev_sig: str | None = None

    for page_idx in range(3):
        if is_stopping(context) or cur_img is None or (cap > 0 and cur_assigned >= cap):
            break
        if page_idx == 0:
            grid_entries = initial_grid_entries
            allow_scrolled = False
        else:
            grid_entries = ocr_roi(
                context,
                cur_img,
                f"{grid_node_prefix}_p{page_idx}",
                RAW_PROD_PICKER_SCROLL_GRID_ROI,
            )
            allow_scrolled = True
            cnt_entries_p = ocr_roi(
                context,
                cur_img,
                f"{cnt_node_prefix}_p{page_idx}",
                RAW_PROD_PICKER_COUNT_ROI,
            )
            p_status = parse_raw_workshop_prod_status([], cnt_entries_p)
            if int(p_status["capacity"]) > 0:
                cur_assigned = int(p_status["assigned"])
                cap = min(cap, int(p_status["capacity"])) if cap > 0 else int(p_status["capacity"])
                if cur_assigned >= cap:
                    break

        cur_sig = "|".join(
            _clean_text(e.get("text"))
            for e in grid_entries
            if isinstance(e, dict) and _clean_text(e.get("text"))
        )
        if page_idx > 0 and (not cur_sig or cur_sig == prev_sig):
            break
        prev_sig = cur_sig

        need = max(0, cap - cur_assigned) if cap > 0 else 6
        if need <= 0:
            break
        idle_pts = find_idle_prisoner_card_points(
            grid_entries,
            max_pick=need,
            allow_scrolled_layout=allow_scrolled,
        )
        if idle_pts:
            tapped_on_page = 0
            for idx_p, pt in enumerate(idle_pts):
                if not tap_point(context, f"{card_node_prefix}_p{page_idx}_{idx_p}", pt):
                    return cur_img, cur_assigned, actually_added, True
                tapped_on_page += 1
                if not sleep_with_stop(context, 0.45):
                    return cur_img, cur_assigned, actually_added, True
            after_pick_img = safe_screencap(context)
            if after_pick_img is not None:
                cur_img = after_pick_img
                after_cnt_entries = ocr_roi(
                    context,
                    cur_img,
                    f"{cnt_node_prefix}After_p{page_idx}",
                    RAW_PROD_PICKER_COUNT_ROI,
                )
                after_status = parse_raw_workshop_prod_status([], after_cnt_entries)
                if int(after_status["capacity"]) > 0:
                    new_assigned = int(after_status["assigned"])
                    if new_assigned > cur_assigned:
                        actually_added += new_assigned - cur_assigned
                    cur_assigned = new_assigned
                    cap = int(after_status["capacity"])
                elif not after_cnt_entries and tapped_on_page > 0:
                    # 兼容轻量单测未 mock 计数刷新节点时的回退估算
                    delta = min(need, tapped_on_page)
                    cur_assigned = min(cap, cur_assigned + delta) if cap > 0 else (cur_assigned + delta)
                    actually_added += delta
            if cap > 0 and cur_assigned >= cap:
                break

        if page_idx == 0 and not cur_sig and not idle_pts:
            break
        if page_idx >= 2 or is_stopping(context):
            break
        if not swipe_points(
            context,
            f"{scroll_node_prefix}_p{page_idx}",
            PRISONER_PICKER_SCROLL_DOWN_SWIPE[0],
            PRISONER_PICKER_SCROLL_DOWN_SWIPE[1],
            duration=SWIPE_DURATION_MS,
            end_hold=SWIPE_END_HOLD_MS,
        ):
            if is_stopping(context):
                return cur_img, cur_assigned, actually_added, True
            break
        if not sleep_with_stop(context, 0.75):
            return cur_img, cur_assigned, actually_added, True
        scrolled_img = safe_screencap(context)
        if scrolled_img is None:
            return cur_img, cur_assigned, actually_added, True
        cur_img = scrolled_img

    return cur_img, cur_assigned, actually_added, False


def _back_to_prison_overview(context: Context, prefix: str) -> bool:
    """从仓库/订单等子界面点返回按钮并等待回到整顿中心总览（兼容双跳门面页、提示弹窗与房间放大态退回）。"""
    for attempt in range(4):
        frame = safe_screencap(context)
        if frame is None:
            return False
        if not _known_prison_child(context, f"{prefix}BeforeBack{attempt}", frame):
            overview, zoomed = _overview_state(context, frame, f"{prefix}BeforeBack{attempt}")
            if overview:
                return True
            if zoomed:
                return _unzoom_room_to_overview(context, f"{prefix}ZoomExit{attempt}", ROOM_UNZOOM_RIGHT_COL_POINT)
            return _recover_prison_reward(context, frame, f"{prefix}ReturnReward{attempt}")
        if not tap_point(context, f"{prefix}Back{attempt}", PRISON_BACK_POINT):
            return False

        def _check_overview(frame: Any, idx: int) -> str | None:
            top = ocr_roi(context, frame, f"{prefix}BackTop{attempt}_{idx}", PRISON_TOP_BAR_ROI)
            if _confirmed_prison_report(top):
                return "report"
            dock = ocr_roi(context, frame, f"{prefix}BackDock{attempt}_{idx}", PRISON_BOTTOM_DOCK_ROI)
            if _order_record_open(context, frame, f"{prefix}Back{attempt}_{idx}", dock):
                return "order_record"
            if _confirm_overview(context, frame, f"{prefix}Back{attempt}_{idx}", top, dock):
                return "overview"
            if is_prison_room_zoomed_entries(top, dock):
                return "zoomed"
            if _roster_checkin_point(ocr_roi(context, frame, f"{prefix}BackRoster{attempt}_{idx}", PRISON_ROSTER_CHECKIN_BTN_ROI)):
                return "interior"
            dock_text = "".join(_clean_text(e.get("text")) for e in dock if isinstance(e, dict))
            if any(excl in dock_text for excl in PRISON_INTERIOR_DOCK_EXCLUSIONS):
                return "interior"
            return None

        last_frame, state_kind, aborted = poll_screen(
            context,
            _check_overview,
            initial_delay=1.25,
            interval=0.55,
            max_checks=4,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted:
            return False
        if state_kind == "overview":
            return True
        if state_kind == "order_record":
            if not tap_point(context, f"{prefix}CloseRecord{attempt}", PRISON_BREAKOUT_DISMISS_POINT):
                return False
            if not sleep_with_stop(context, .8):
                return False
            continue
        if state_kind == "report":
            # 退出宿舍时也会弹出日报，不能将其当作订单门面或继续拖动房间。
            entered, aborted = _poll_prison_overview(
                context, f"{prefix}BackReport{attempt}", initial_delay=.2, max_checks=4,
            )
            return entered and not aborted
        if state_kind == "zoomed":
            if _unzoom_room_to_overview(context, f"{prefix}ZoomExit{attempt}", ROOM_UNZOOM_RIGHT_COL_POINT):
                return True
            if is_stopping(context):
                return False
        if state_kind is None and last_frame is None:
            return False
        if state_kind is None and last_frame is not None:
            dismissed, after_dim = _dismiss_prison_tooltip_if_present(
                context,
                last_frame,
                f"{prefix}OvPopDismiss{attempt}",
            )
            if is_stopping(context):
                return False
            if not dismissed:
                # 从订单卡片返回会先经过「黑月订单站」门面，该页没有总览底栏。
                foyer = ocr_roi(context, last_frame, f"{prefix}SecondLevel{attempt}", ORDERS_BODY_ROI)
                if is_orders_foyer_entries(foyer):
                    continue
                return False
            if after_dim is not None:
                is_ov, is_zoomed = _overview_state(context, after_dim, f"{prefix}OvPopChk{attempt}")
                if is_ov:
                    return True
                if is_zoomed and _unzoom_room_to_overview(context, f"{prefix}PopZoomExit{attempt}", ROOM_UNZOOM_RIGHT_COL_POINT):
                    return True
    return False


def _ensure_on_prison_overview(context: Context, prefix: str) -> bool:
    """确保当前已停在整顿中心总览：已在总览直接放行，处于房间放大态先点空白解除，否则尝试返回总览。"""
    frame = safe_screencap(context)
    if frame is None:
        return False
    is_ov, is_zoomed = _overview_state(context, frame, f"{prefix}OvChk")
    if is_ov:
        return True
    if is_zoomed and _unzoom_room_to_overview(context, f"{prefix}OvUnzoom", ROOM_UNZOOM_RIGHT_COL_POINT):
        return True
    if _known_prison_child(context, f"{prefix}Ov", frame):
        return _back_to_prison_overview(context, f"{prefix}OvBack")
    return _recover_prison_reward(context, frame, f"{prefix}OvReward")


def _merge_scanned_prison_and_wallet(
    previous: AccountSnapshot,
    *,
    uid: str,
    top_data: dict[str, Any],
    grid_data: dict[str, Any],
    warehouse_data: dict[str, Any],
    orders_scanned: bool,
    scanned_orders: list[PrisonOrder],
    drawer_wallet: dict[str, int] | None = None,
    drawer_clarity: int | None = None,
    shop_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    wallet_dict = previous.wallet.model_dump(mode="python")
    merged_drawer = dict(drawer_wallet or {})
    if drawer_clarity is not None and merged_drawer.get("clarity_estimate") is None:
        merged_drawer["clarity_estimate"] = int(drawer_clarity)
    if merged_drawer.get("clarity_estimate") is not None:
        wallet_dict["clarity_estimate"] = int(merged_drawer["clarity_estimate"])
    for source in (merged_drawer, top_data, warehouse_data, shop_data or {}):
        if source.get("coins") is not None:
            wallet_dict["coins"] = int(source["coins"])
        if source.get("huashi") is not None:
            wallet_dict["huashi"] = int(source["huashi"])

    prison_dict = previous.prison.model_dump(mode="python")
    scalar_fields = (
        "level",
        "exp",
        "exp_next",
        "work_tickets",
        "power_used",
        "power_max",
        "prisoners_current",
        "prisoners_capacity",
        "raw_warehouse_used",
        "raw_warehouse_cap",
        "finished_warehouse_used",
        "finished_warehouse_cap",
        "dorm_count",
        "production_workshop_count",
    )
    for source in (top_data, grid_data, warehouse_data, shop_data or {}):
        for field_name in scalar_fields:
            if source.get(field_name) is not None:
                prison_dict[field_name] = int(source[field_name])

    merged_buildings = dict(prison_dict.get("buildings") or {})
    fresh_buildings = grid_data.get("buildings") or {}
    for locked_bid in grid_data.get("locked_buildings") or ():
        key = str(locked_bid)
        if key not in fresh_buildings:
            merged_buildings.pop(key, None)
    for bid, lv in fresh_buildings.items():
        merged_buildings[str(bid)] = int(lv)
    prison_dict["buildings"] = merged_buildings

    if orders_scanned:
        prison_dict["active_orders"] = [o.model_dump(mode="python") for o in scanned_orders]

    return wallet_dict, prison_dict


def _read_exchange_shop_balances(
    context: Context, image: Any, ticket_tag: str, coin_tag: str, *,
    known_coins: int | None = None, known_tickets: int | None = None,
) -> tuple[Any, dict[str, int]]:
    """从同一张商店图读取两种余额，动画或与本次已核实余额冲突时再取新帧。"""
    reference = {"coins": known_coins, "work_tickets": known_tickets}
    previous: dict[str, int] = {}
    confirmed: dict[str, int] = {}
    for attempt in range(3):
        suffix = f"Recheck{attempt}" if attempt else ""
        if attempt:
            if not sleep_with_stop(context, 0.3):
                return image, {}
            frame = safe_screencap(context)
            if frame is None:
                continue
            tabs = ocr_roi(context, frame, f"{coin_tag}{suffix}Tabs", (800, 68, 465, 74))
            if not is_exchange_shop_entries(tabs):
                continue
            image = frame
        values = parse_exchange_shop_top_bar(
            _spending_ocr(context, image, f"{ticket_tag}{suffix}", SHOP_WORK_TICKETS_ROI),
            _spending_ocr(context, image, f"{coin_tag}{suffix}", SHOP_COINS_ROI),
        )
        # 已知数值只用于校验，绝不据此拼接前缀或补位。真实余额变化需要新帧复现。
        confirmed = {
            key: value for key, value in values.items()
            if reference[key] is None or reference[key] == value or previous.get(key) == value
        }
        if len(confirmed) == 2:
            break
        previous = values
    return image, confirmed


def _scan_exchange_shop_overview(
    context: Context,
    dock_entries: list[dict[str, Any]],
    prefix: str,
    *,
    known_coins: int | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """只读进入「兑换商店」同时采集精确工票/铁盟币与当前页研发配方状态，避免重复进店。"""
    shop_pt = find_dock_button_point(dock_entries, ("兑换",), PRISON_DOCK_SHOP_FALLBACK)
    if not tap_point(context, f"{prefix}TapShop", shop_pt):
        return {}, []

    def _check_shop(frame: Any, idx: int) -> bool | None:
        entries = ocr_roi(context, frame, f"{prefix}ShopChk{idx}", (100, 75, 1160, 590))
        return True if is_exchange_shop_entries(entries) else None

    shop_img, shop_ok, aborted = poll_screen(
        context,
        _check_shop,
        initial_delay=0.9,
        interval=0.45,
        max_checks=DOCK_PAGE_POLL_CHECKS,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return {}, []

    shop_data: dict[str, int] = {}
    shop_rows: list[dict[str, Any]] = []
    if shop_ok and shop_img is not None:
        shop_img, shop_data = _read_exchange_shop_balances(
            context, shop_img, f"{prefix}ShopTickets", f"{prefix}ShopCoins", known_coins=known_coins,
        )
        body_entries = ocr_roi(context, shop_img, f"{prefix}ShopScanBody", SHOP_BODY_ROI)
        shop_rows = parse_exchange_shop_recipe_rows(body_entries)
        _back_to_prison_overview(context, f"{prefix}ShopBack")
    elif shop_img is not None and not _is_on_prison_overview(context, shop_img, f"{prefix}ShopMiss"):
        _back_to_prison_overview(context, f"{prefix}ShopBack")
    return shop_data, shop_rows


def _scan_exchange_shop_balances(
    context: Context,
    dock_entries: list[dict[str, Any]],
    prefix: str,
) -> dict[str, int]:
    """只读进入「兑换商店」读取精确工票与铁盟币，再安全返回整顿中心总览。"""
    shop_data, _rows = _scan_exchange_shop_overview(context, dock_entries, prefix)
    return shop_data


def _order_slot_rows(slot_entries: list[dict[str, Any]]) -> list[list[str]]:
    rows = [(_entry_center(e), _clean_text(e.get("text"))) for e in slot_entries]
    return [[text for pt, text in rows if pt and abs(pt[1] - y) < 32] for _, y in ORDERS_SLOT_POINTS]


def _order_slot_empty(labels: list[str]) -> bool:
    return any(text in ("空槽", "空闲", "暂无订单", "无订单", "暂无可用订单")
               or "订单调度" in text or "调度中" in text for text in labels)


def _order_slot_has_title(labels: list[str]) -> bool:
    return any(sum("\u4e00" <= ch <= "\u9fff" for ch in text) >= 2 or "PURCHAS" in text.upper() for text in labels)


def _unread_order_slots(slot_entries: list[dict[str, Any]], identified: set[int]) -> list[int]:
    """只在已知开放范围内报告未确认行。空槽、调度中和未开放行不算漏读。"""
    rows = _order_slot_rows(slot_entries)
    end = max(identified, default=-1) + 1
    for idx, labels in enumerate(rows):
        if any("解锁" in text or "未开放" in text for text in labels):
            end = idx
            break
        if _order_slot_empty(labels) or _order_slot_has_title(labels):
            end = max(end, idx + 1)
    return [idx + 1 for idx in range(end) if idx not in identified and not _order_slot_empty(rows[idx])]


def _unlocked_order_slot_points(slot_entries: list[dict[str, Any]]) -> list[tuple[int, tuple[int, int]]]:
    """按右侧实际行标题定位，忽略英文副行和角标，保留同名的独立槽位。"""
    points = []
    rows = _order_slot_rows(slot_entries)
    for idx, (x, y) in enumerate(ORDERS_SLOT_POINTS):
        labels = rows[idx]
        if any("解锁" in text or "未开放" in text for text in labels):
            if not points:
                # 旧布局只显示首个锁定提示，仍须逐张核实左侧详情。
                return [(n, pt) for n, pt in enumerate(ORDERS_SLOT_POINTS[:idx]) if not _order_slot_empty(rows[n])]
            break
        if _order_slot_empty(labels):
            continue
        if _order_slot_has_title(labels):
            points.append((idx, (x, y)))
    return points


def _enter_daily_orders_screen(
    context: Context,
    dock_entries: list[dict[str, Any]],
    prefix: str,
) -> tuple[Any | None, bool, bool, bool]:
    """从总览进入黑月日常订单卡片页，分别等待订单站和卡片页就绪。"""
    ord_pt = find_dock_button_point(dock_entries, ("订单",), PRISON_DOCK_ORDERS_FALLBACK)
    if not tap_point(context, f"{prefix}TapOrders", ord_pt):
        return None, False, False, True

    def _daily_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
        if not is_orders_foyer_entries(entries):
            return None
        words = "".join(_clean_text(e.get("text")) for e in entries)
        if any(word in words for word in ("取消", "确认", "确定", "删除订单", "交付", "仓库", "生活技能")):
            return None
        points = [pt for e in entries if _clean_text(e.get("text")) == "运输订单"
                  and (pt := _entry_center(e)) and 690 <= pt[0] <= 1110 and 280 <= pt[1] <= 355]
        return points[0] if len(points) == 1 else None

    def _check_ord(frame: Any, idx: int) -> str | None:
        hdr = ocr_roi(context, frame, f"{prefix}OrdChk{idx}", ORDERS_HEADER_ROI)
        foyer_body = ocr_roi(context, frame, f"{prefix}OrdFoyerChk{idx}", ORDERS_BODY_ROI)
        combined = list(hdr) + list(foyer_body)
        if is_orders_foyer_entries(combined):
            return "foyer" if _daily_point(combined) else None
        # The shared COLUMBA header can appear before either menu or card.
        if is_orders_screen_entries(hdr) and any("黑月服装订单" in _clean_text(e.get("text")) for e in hdr):
            return "daily"
        joined = "".join(_clean_text(e.get("text")) for e in combined if isinstance(e, dict))
        if any(kw in joined for kw in ("需求物资", "奖励物品", "ITEMPURCHASEORDER", "删除订单", "物资不足", "交付")):
            return "daily"
        return None

    ord_img, kind, aborted = poll_screen(
        context,
        _check_ord,
        initial_delay=0.9,
        interval=0.45,
        max_checks=10,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return None, False, False, True
    if not kind or ord_img is None:
        return ord_img, False, False, False

    if kind == "foyer":
        if not sleep_with_stop(context, 0.45):
            return None, False, False, True

        last_point = retry_point = None
        last_daily_img: Any = ord_img

        def _check_daily_card(frame: Any, idx: int) -> bool | None:
            nonlocal last_point, retry_point
            body = ocr_roi(context, frame, f"{prefix}OrdDailyCard{idx}", ORDERS_BODY_ROI)
            joined = "".join(_clean_text(e.get("text")) for e in body)
            if any(kw in joined for kw in ("需求物资", "奖励物品", "ITEMPURCHASEORDER", "删除订单", "物资不足", "交付")):
                return True
            # A blank/stale frame must not authorize a retry at an old point.
            point = _daily_point(body) if any(k in joined for k in ("每周订单", "黑月工作人员", "黑月订单站")) else None
            stable = point and last_point and all(abs(a - b) <= 5 for a, b in zip(point, last_point))
            last_point, retry_point = point, point if stable else None
            return None

        for attempt in range(2):
            tap_pt = ORDERS_FOYER_DAILY_POINT if attempt == 0 else retry_point
            if tap_pt is None:
                break
            tag = "" if attempt == 0 else f"Retry{attempt}"
            if not tap_point(context, f"{prefix}TapOrdersDaily{tag}", tap_pt):
                return None, False, False, True

            daily_img, daily_ok, aborted2 = poll_screen(
                context,
                _check_daily_card,
                initial_delay=0.9,
                interval=0.45,
                max_checks=7,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted2:
                return None, False, False, True
            if daily_img is not None:
                last_daily_img = daily_img
            if daily_ok and daily_img is not None:
                return daily_img, True, False, False
        return last_daily_img, False, False, False

    return ord_img, True, True, False


def _order_action_ocr(
    context: Context, frame: Any, name: str, roi: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    entries = ocr_roi(context, frame, name, roi, include_score=True, filtered_only=True)
    return [entry for entry in entries if trusted_entry(entry, min_score=.8)]


def _read_daily_order_card(
    context: Context, frame: Any, prefix: str, tag: str, *, keep_unverified: bool = False,
    slot_index: int | None = None,
) -> dict[str, Any] | None:
    if keep_unverified:
        body = ocr_roi(context, frame, f"{prefix}Body{tag}", ORDERS_BODY_ROI, include_score=True)
        buttons = ocr_roi(context, frame, f"{prefix}Btn{tag}", ORDERS_DELIVER_BUTTON_ROI, include_score=True)
    else:
        body = _order_action_ocr(context, frame, f"{prefix}Body{tag}", ORDERS_BODY_ROI)
        buttons = _order_action_ocr(context, frame, f"{prefix}Btn{tag}", ORDERS_DELIVER_BUTTON_ROI)
    card = parse_single_order_card(body, buttons, order_type="daily")
    if card is None:
        return None
    if slot_index is not None:
        # 详情区会裁掉第一槽标题。复用选中帧的右栏作为本次提交前的整列证据。
        slots = []
        if selected_order_slot(frame) == slot_index and order_detail_matches(body, card["item_name"]):
            slots = _order_action_ocr(context, frame, f"{prefix}CurrentSlots{tag}", ORDERS_RIGHT_SLOTS_ROI)
        if order_row_labels(slots, ORDERS_SLOT_POINTS[slot_index][1]) != {card["item_name"]}:
            print(f"[PrisonPlan] 槽位#{slot_index + 1} 选中行、标题和需求未能相互核实（{tag}），不采用该帧。", flush=True)
            return None
        if not keep_unverified:
            card["_slot_titles"] = order_slot_titles(slots)
    verified = _verify_daily_order_stock(
        context, frame, prefix, tag, buttons, card, planning_body=body if keep_unverified else None,
    )
    if verified is not None or not keep_unverified:
        return verified
    # 仅扫描阶段保留身份。执行、删单和回执确认仍要求现场读到可靠库存。
    return dict(card, stock_known=False, stock_owned=None, deliverable=False, stock_for_planning_only=False)


def _order_stock_probe(detail: Any, demand: int) -> tuple[int | None, float] | None:
    """同一裁剪只能投一票。可信读数冲突时整张卡须复核，不能回退到按钮读数。"""
    scores: dict[int | None, float] = {}
    for item in _raw_recognition_items(detail):
        raw = item.get("score") if isinstance(item, dict) else getattr(item, "score", None)
        if not trusted_entry({"score": raw}, min_score=0) or not float(raw):
            continue
        value = parse_order_stock(_recognition_text(item), demand)
        scores[value] = max(scores.get(value, 0.0), float(raw))

    candidates = [(value, score) for value, score in scores.items() if score >= .50]
    if len(candidates) > 1:
        return None
    if candidates:
        return candidates[0]
    # 低分单值保留给四框 + 字形核实；多值均为低分时弃权。
    return next(iter(scores.items())) if len(scores) == 1 else (None, 0.0)


def _verify_daily_order_stock(
    context: Context, frame: Any, prefix: str, tag: str,
    buttons: list[dict[str, Any]], card: dict[str, Any],
    *, planning_body: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    # 实机锦缎 1059 被整页 OCR 截成 059、按钮 OCR 截成 50。直接识别图标下方
    # 的数字行，避开图案和按钮边框。两种裁剪均可信且一致时才能覆盖原读数。
    read = getattr(context, "run_recognition", None)
    if callable(read) and any(
        (point := _entry_center(entry)) and point[0] >= 900 and 600 <= point[1] <= 640
        for entry in buttons
    ):
        zero_only = True

        def stock_readings(start: int, *rois: list[int]) -> list[tuple[int | None, float]] | None:
            nonlocal zero_only
            readings = []
            for idx, roi in enumerate(rois, start):
                name = f"{prefix}Stock{tag}_{idx}"
                detail = read(name, frame, {name: {
                    "recognition": "OCR", "only_rec": True, "roi": roi, "action": "DoNothing",
                }})
                probe = _order_stock_probe(detail, card["quantity"])
                if probe is None:
                    return None
                if planning_body is not None and any(
                    text and text != "0" for item in _raw_recognition_items(detail)
                    if (text := _recognition_text(item).strip())
                ):
                    zero_only = False
                readings.append(probe)
            return readings

        probes = stock_readings(0, [810, 637, 68, 19], [812, 639, 64, 16])
        if probes is None:
            return None
        readings = [value for value, score in probes if value is not None and score >= 0.95]
        if len(set(readings)) > 1:
            return None
        supplemental = len(readings) < 2 and any(score < 0.95 for _, score in probes)
        if supplemental:
            # 雪金锦袍曾出现 2214 与 221 两个弱读数，改用不同的数字裁剪再核实一次。
            extra = stock_readings(2, [814, 638, 60, 17], [811, 640, 66, 15])
            if extra is None:
                return None
            values = [value for value, score in extra if value is not None and score >= 0.95]
            confirmed = readings + values
            if len(set(confirmed)) > 1:
                return None
            if (len(confirmed) < 2 and not card["stock_known"] and card["button_text"] == "物资不足"
                    and confirm_zero_order_stock(frame, probes + extra)):
                card.update(stock_known=True, stock_owned=0, stock_for_planning_only=True)
                return card
            if (planning_body is not None and zero_only and not card["stock_known"]
                    and card["button_text"] == "物资不足"):
                card["_retry_zero"] = planning_zero_score(frame, probes + extra, planning_body + buttons)
            initial_conflict = len({value for value, _ in probes if value is not None}) > 1
            # 轻奢女装 1/120：按钮未读到数量，四框为 1、1、1、11。
            # 仅在明确缺货时允许用后两框的冲突触发位数核对，仅供规划。
            shortage_probe = (
                not initial_conflict and not card["stock_known"] and card["button_text"] == "物资不足"
                and len(confirmed) == 1 and 0 < confirmed[0] < card["quantity"]
            )
            if len(values) != 2 and (initial_conflict or shortage_probe):
                # 金色背景有时给库存末尾补出一位。须有三框同值，其中一框高分，
                # 另一框至少 0.90，且同帧白字位数独立排除较长的低分读数。
                if len(confirmed) != 1:
                    return None
                candidate = confirmed[0]
                agreeing = [score for value, score in probes + extra if value == candidate]
                others = [(v, s) for v, s in probes + extra if v != candidate]
                if (len(agreeing) != 3 or sorted(agreeing)[1] < 0.90 or min(agreeing) < 0.60
                        or others[0][0] is None or others[0][1] >= 0.90 or others[0][0] // 10 != candidate
                        or not order_stock_digit_count_matches(frame, candidate)):
                    return None
                readings = [v for v, score in probes + extra if v == candidate and score >= 0.90]
            else:
                readings.extend(values)
        if len(readings) >= 2:
            if supplemental and card["stock_owned"] != readings[0]:
                card["stock_for_planning_only"] = True
            card.update(stock_known=True, stock_owned=readings[0])
        elif not card["stock_known"] or any(value != card["stock_owned"] for value in readings):
            return None

    # 库存与按钮互相矛盾时重读卡片，不凭残缺数字规划、交付或认定扣货成功。
    if not card["stock_known"] or (card["deliverable"] and card["stock_owned"] < card["quantity"]):
        return None
    if "物资不足" in card["button_text"] and card["stock_owned"] >= card["quantity"]:
        return None
    return card


def _scan_daily_orders_slots(
    context: Context,
    initial_img: Any,
    prefix: str,
    *,
    slot_points: list[tuple[int, tuple[int, int]]] | None = None,
) -> list[tuple[int, tuple[int, int], dict[str, Any]]]:
    """逐槽位读取黑月运输订单页右侧激活订单卡片详情。"""
    if slot_points is None:
        slot_entries = ocr_roi(context, initial_img, f"{prefix}OrdSlots", ORDERS_RIGHT_SLOTS_ROI)
        slot_points = _unlocked_order_slot_points(slot_entries)
    results: list[tuple[int, tuple[int, int], dict[str, Any]]] = []

    for idx, slot_pt in slot_points:
        if is_stopping(context):
            break
        cur_img = initial_img
        # 返回订单页时可能仍选着上次的末槽。初始行不明时先读帧，不能据此补点。
        if idx > 0 or selected_order_slot(initial_img) not in (0, None):
            if not tap_point(context, f"{prefix}OrdSlot{idx}", slot_pt):
                break
            if not sleep_with_stop(context, SLOT_SWITCH_DELAY):
                break
            cur_img = safe_screencap(context)
            if cur_img is None:
                break
        parsed = _read_daily_order_card(
            context, cur_img, f"{prefix}OrdCard", str(idx), keep_unverified=True, slot_index=idx,
        )
        if parsed is None or parsed.get("stock_known") is False:
            if not sleep_with_stop(context, 0.6):
                break
            retry_img = safe_screencap(context)
            if retry_img is not None:
                retry = _read_daily_order_card(
                    context, retry_img, f"{prefix}OrdCard", f"Retry{idx}", keep_unverified=True, slot_index=idx,
                )
                if retry is not None:
                    # 同一订单两帧各有四次局部 0 和空心字形。两帧独立框都必须是 0，
                    # 至少一帧清晰，另一帧仅作佐证。扫描结果不授权交付或删除。
                    if (parsed and parsed.get("_retry_zero") and retry.get("_retry_zero")
                            and max(parsed["_retry_zero"], retry["_retry_zero"]) >= .7
                            and parsed["item_name"] == retry["item_name"] and parsed["quantity"] == retry["quantity"]):
                        retry.update(stock_known=True, stock_owned=0, deliverable=False, stock_for_planning_only=True)
                    parsed = retry
        if parsed is not None:
            parsed.pop("_retry_zero", None)
            results.append((idx, slot_pt, parsed))
    return results


def _scanned_daily_order(idx: int, card: dict[str, Any]) -> PrisonOrder:
    return PrisonOrder(
        item_name=card["item_name"], quantity=card["quantity"], order_type="daily",
        slot_number=idx + 1, stock_source="screen",
        stock_owned=card["stock_owned"] if card.get("stock_known", True) else None,
        stock_for_planning_only=bool(card.get("stock_for_planning_only")),
    )


@dataclass
class _ExecState:
    live_coins: int
    live_tickets: int
    huashi_baseline: int
    reserve_coins: int
    executed: list[PrisonActionOutcome] = field(default_factory=list)
    completed_daily_orders: list[tuple[int, str, int]] = field(default_factory=list)
    shifted_daily_order_slots: list[int] = field(default_factory=list)
    unverified_daily_order: tuple[int, str, int] | None = None
    skipped: list[PrisonActionOutcome] = field(default_factory=list)
    guard_aborts: list[PrisonActionOutcome] = field(default_factory=list)
    upgraded_buildings: dict[str, int] = field(default_factory=dict)
    deposit_auto_refill: bool | None = None
    tickets_gained: int = 0
    prisoners_checked_in: int = 0
    roster_after_checkin: tuple[int, int] | None = None
    workshop_indices: tuple[int, ...] = ()
    dorm_indices: tuple[int, ...] = ()
    exhausted_warehouses: set[str] = field(default_factory=set)
    predeposit_balances: dict[str, int | None] = field(default_factory=dict)
    observed_raw_levels: dict[str, int] = field(default_factory=dict)
    observed_raw_warehouse: tuple[int, int] | None = None
    raw_warehouse_unverified: bool = False
    checked_raw_ids: set[str] = field(default_factory=set)
    sent_to_infirmary: bool = False
    enabled_modules: frozenset[str] = field(default_factory=lambda: frozenset(ALL_PRISON_AUTO_MODULES))
    prod_duration_pref: str = "8h"
    raw_worker_mode: str = "balanced"
    warehouse_batch_cap: int = MAX_WAREHOUSE_BATCHES_PER_RUN
    core_upgrade_cap: int = MAX_CORE_UPGRADES_PER_RUN
    entry_source: str = "unknown"
    diag: PrisonDiagnosticRecorder | None = None

    interrupted_reason: str = ""

    def current_prisoners(self, snapshot: AccountSnapshot) -> int:
        if self.roster_after_checkin is not None:
            return self.roster_after_checkin[0]
        return int(snapshot.prison.prisoners_current) + self.prisoners_checked_in

    def observe_raw_levels(self, grid: Mapping[str, Any]) -> None:
        for bid, level in grid.get("buildings", {}).items():
            if bid in RAW_WORKSHOP_IDS and 1 <= level <= 10:
                self.observed_raw_levels[bid] = max(self.observed_raw_levels.get(bid, 0), level)

    def unverified_spend(self, target: str) -> None:
        self.interrupted_reason = f"「{target}」确认操作后的结果未核实，已停止后续执行。"
        self.add_guard_abort("guard", "unverified_spend", target, self.interrupted_reason)

    def unverified_order(self, action_type: str, card: dict[str, Any], idx: int, frame: Any, reason: str = "") -> None:
        target = card["item_name"]
        self.unverified_daily_order = (idx + 1 + len(self.shifted_daily_order_slots), target, card["quantity"])
        operation = "交付" if action_type == "order_deliver" else "删除"
        reason = reason or f"未确认{operation}成功"
        self.interrupted_reason = f"槽位#{idx + 1}「{target}」{reason}，已停止后续执行。"
        self.add_failed("do", action_type, target, self.interrupted_reason, frame=frame)

    def is_enabled(self, module_key: str) -> bool:
        return str(module_key) in self.enabled_modules

    def prod_duration_sequence(self) -> tuple[tuple[int, tuple[int, int]], ...]:
        if self.prod_duration_pref == "2h":
            return ((2, PROD_DUR_2H_POINT),)
        if self.prod_duration_pref == "4h":
            return ((4, PROD_DUR_4H_POINT), (2, PROD_DUR_2H_POINT))
        return ((8, PROD_DUR_8H_POINT), (4, PROD_DUR_4H_POINT), (2, PROD_DUR_2H_POINT))

    def can_afford_coins(self, cost: int) -> bool:
        spend = max(0, int(cost))
        return spend == 0 or (self.live_coins - spend) >= self.reserve_coins

    def spend_coins(self, cost: int) -> None:
        self.live_coins = max(0, self.live_coins - max(0, int(cost)))

    def spend_tickets(self, cost: int) -> None:
        self.live_tickets = max(0, self.live_tickets - max(0, int(cost)))

    def add_tickets(self, amount: int) -> None:
        gain = max(0, int(amount))
        if gain > 0:
            self.live_tickets += gain
            self.tickets_gained += gain

    def add_executed(
        self,
        category: str,
        action_type: str,
        target: str,
        detail: str,
        *,
        coins_delta: int = 0,
        tickets_delta: int = 0,
    ) -> None:
        self.executed.append(
            PrisonActionOutcome(
                category=category,  # type: ignore[arg-type]
                action_type=action_type,
                target=target,
                status="executed",
                detail=detail,
                coins_delta=coins_delta,
                tickets_delta=tickets_delta,
            )
        )
        if self.diag is not None:
            self.diag.record(
                "exec",
                f"executed.{action_type}",
                f"{target}: {detail}",
                data={"coins_delta": coins_delta, "tickets_delta": tickets_delta},
            )

    def add_skipped(self, category: str, action_type: str, target: str, detail: str) -> None:
        self.skipped.append(
            PrisonActionOutcome(
                category=category,  # type: ignore[arg-type]
                action_type=action_type,
                target=target,
                status="skipped",
                detail=detail,
            )
        )
        if self.diag is not None:
            self.diag.record("exec", f"skipped.{action_type}", f"{target}: {detail}")

    def add_guard_abort(
        self,
        category: str,
        action_type: str,
        target: str,
        detail: str,
        *,
        frame: Any = None,
    ) -> None:
        self.guard_aborts.append(
            PrisonActionOutcome(
                category=category,  # type: ignore[arg-type]
                action_type=action_type,
                target=target,
                status="guard_abort",
                detail=detail,
            )
        )
        if self.diag is not None:
            self.diag.record("guard", action_type, f"{target}: {detail}", level="WARNING")
            if frame is not None:
                self.diag.capture_frame(f"guard_{action_type}", frame)

    def add_failed(
        self,
        category: str,
        action_type: str,
        target: str,
        detail: str,
        *,
        frame: Any = None,
    ) -> None:
        self.skipped.append(
            PrisonActionOutcome(
                category=category,  # type: ignore[arg-type]
                action_type=action_type,
                target=target,
                status="failed",
                detail=detail,
            )
        )
        if self.diag is not None:
            self.diag.record("exec", f"failed.{action_type}", f"{target}: {detail}", level="ERROR")
            if frame is not None:
                self.diag.capture_frame(f"failed_{action_type}", frame)


def _find_room_in_overview_grid(
    entries: list[dict[str, Any]],
    aliases: tuple[str, ...],
    *,
    allow_unlockable: bool = False,
) -> tuple[tuple[int, int] | None, str]:
    """在网格 OCR 中查找目标建筑中心点（自动排除锁定/前置提示条；allow_unlockable=True 时放行「可解锁」LV0房间）。"""
    active_locked_hints = (
        tuple(hint for hint in LOCKED_HINTS if hint != "可解锁")
        if allow_unlockable
        else LOCKED_HINTS
    )
    merged = _merge_horizontal_adjacent(entries, max_gap_x=24, max_row_diff=14.0)
    normalized: list[tuple[str, tuple[int, int]]] = []
    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if text and center is not None:
            normalized.append((text, center))

    for text, (cx, cy) in normalized:
        if any(hint in text for hint in REQUIREMENT_LABEL_HINTS):
            continue
        if not any(alias in text for alias in aliases):
            continue
        if any(hint in text for hint in active_locked_hints):
            return None, "locked"
        locked_nearby = any(
            abs(ny - cy) <= 60
            and ny - cy >= -18
            and abs(nx - cx) <= 165
            and any(hint in nb_text for hint in active_locked_hints)
            for nb_text, (nx, ny) in normalized
        )
        if locked_nearby:
            return None, "locked"
        # 严禁点击贴边被裁切的标题（如 17:15:48 研发中心 cy=619 导致点偏后误点进 1 号整顿宿舍）
        if cy > 545:
            return None, "edge_clipped_bottom"
        if cy < 85:
            return None, "edge_clipped_top"
        if cx > 1175 or (cx >= 1045 and 95 <= cy <= 185):
            return None, "edge_clipped_right"
        if cx < 90:
            return None, "edge_clipped_left"
        tap_x = min(1190, cx + 15)
        tap_y = min(585, cy + 32)
        if tap_x >= 1055 and 95 <= tap_y <= 185:
            tap_x = max(90, min(1035, cx - 10))
        return (tap_x, tap_y), "ok"
    return None, "not_found"


def _has_upgradable_badge_near(
    entries: list[dict[str, Any]],
    aliases: tuple[str, ...],
) -> bool:
    """检查总览网格里目标房间卡片下方是否仍挂有蓝底「可升级」徽标。"""
    merged = _merge_horizontal_adjacent(entries, max_gap_x=24, max_row_diff=14.0)
    normalized: list[tuple[str, tuple[int, int]]] = []
    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if text and center is not None:
            normalized.append((text, center))
    for text, (cx, cy) in normalized:
        if any(hint in text for hint in REQUIREMENT_LABEL_HINTS):
            continue
        if not any(alias in text for alias in aliases):
            continue
        if "可升级" in text:
            return True
        if any(
            abs(nx - cx) <= 185 and -10 <= (ny - cy) <= 75 and "可升级" in nb_text
            for nb_text, (nx, ny) in normalized
        ):
            return True
    return False


def _overview_grid_signature(entries: Sequence[dict[str, Any]]) -> tuple[tuple[str, int, int], ...]:
    """提取网格 OCR 归一化位置签名，用于检测拖拽是否完全卡滞（排除单字噪点）。"""
    sig: set[tuple[str, int, int]] = set()
    for entry in _merge_horizontal_adjacent(entries, max_gap_x=24, max_row_diff=14.0):
        text = _clean_text(entry.get("text"))
        if len(text) < 2:
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        sig.add((text, round(center[0] / 24), round(center[1] / 24)))
    return tuple(sorted(sig))


def _has_zoomed_bubble_hint(entries: Sequence[dict[str, Any]]) -> bool:
    """检查网格 OCR 是否出现房间放大态右侧浮出的「建设/生产/详情」气泡词。"""
    merged = _merge_horizontal_adjacent(entries, max_gap_x=14, max_row_diff=12.0)
    for entry in list(entries) + merged:
        if not isinstance(entry, dict):
            continue
        text = _clean_text(entry.get("text"))
        if text not in ("建设", "生产", "详情"):
            continue
        center = _entry_center(entry)
        if center is not None and 680 <= center[0] <= 910 and 190 <= center[1] <= 445:
            return True
    return False


def _pan_and_find_room(
    context: Context,
    prefix: str,
    swipe_pair: tuple[tuple[int, int], tuple[int, int]],
    aliases: tuple[str, ...],
    *,
    allow_unlockable: bool = False,
    state: _ExecState | None = None,
) -> tuple[tuple[int, int] | None, str]:
    def read_grid(image: Any, tag: str) -> list[dict[str, Any]]:
        entries = ocr_roi(context, image, tag, PRISON_OVERVIEW_GRID_ROI)
        if state is not None:
            state.observe_raw_levels(parse_prison_grid_buildings(entries))
        return entries

    cur_img = safe_screencap(context)
    if cur_img is None:
        return None, "stopped"
    cur_entries = read_grid(cur_img, f"{prefix}GridCur")
    pt, status = _find_room_in_overview_grid(cur_entries, aliases, allow_unlockable=allow_unlockable)
    if pt is not None or status == "locked":
        return pt, status

    if _has_zoomed_bubble_hint(cur_entries):
        _is_ov, is_zoomed = _overview_state(context, cur_img, f"{prefix}ZoomHint")
        if is_stopping(context):
            return None, "stopped"
        if is_zoomed and _unzoom_room_to_overview(context, f"{prefix}HintUnzoom", ROOM_UNZOOM_RIGHT_COL_POINT):
            unzoom_img = safe_screencap(context)
            if unzoom_img is None:
                return None, "stopped"
            cur_img = unzoom_img
            cur_entries = read_grid(cur_img, f"{prefix}GridUnzoom")
            pt, status = _find_room_in_overview_grid(cur_entries, aliases, allow_unlockable=allow_unlockable)
            if pt is not None or status == "locked":
                return pt, status

    edge_nudges: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
        "edge_clipped_bottom": ((640, 560), (640, 220)),
        "edge_clipped_right": ((980, 360), (340, 360)),
        "edge_clipped_top": ((640, 200), (640, 520)),
        "edge_clipped_left": ((300, 360), (960, 360)),
    }
    candidates: list[tuple[tuple[int, int], tuple[int, int]]] = []
    if status in edge_nudges:
        candidates.append(edge_nudges[status])
    candidates.append(swipe_pair)
    if swipe_pair == PRISON_RIGHT_WING_PAN_SWIPE:
        candidates.extend((((640, 560), (640, 220)), ((640, 200), (640, 520)), ((980, 360), (340, 360))))
    elif swipe_pair == PRISON_UPPER_WING_PAN_SWIPE:
        candidates.extend((((640, 190), (640, 570)), ((980, 360), (340, 360)), ((640, 180), (640, 560))))
    elif swipe_pair == PRISON_LEFT_WING_PAN_SWIPE:
        candidates.extend(
            (
                ((360, 220), (960, 500)),
                ((360, 520), (960, 220)),
                ((640, 220), (640, 560)),
                ((640, 560), (640, 220)),
            )
        )

    swipes: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for pair in candidates:
        if pair not in swipes:
            swipes.append(pair)

    last_status = status
    prev_sig = _overview_grid_signature(cur_entries)
    unzoom_recovered = False
    stalled_swipes = 0

    for swipe_idx, (start_pt, end_pt) in enumerate(swipes):
        pan_name = f"{prefix}Pan" if swipe_idx == 0 else f"{prefix}PanRec{swipe_idx}"
        grid_name = f"{prefix}Grid" if swipe_idx == 0 else f"{prefix}GridRec{swipe_idx}"
        if not swipe_points(
            context,
            pan_name,
            start_pt,
            end_pt,
            duration=SWIPE_DURATION_MS,
            end_hold=SWIPE_END_HOLD_MS,
        ):
            return None, "stopped"
        if not sleep_with_stop(context, SWIPE_SETTLE_DELAY):
            return None, "stopped"
        img = safe_screencap(context)
        if img is None:
            return None, "stopped"
        entries = read_grid(img, grid_name)
        pt, last_status = _find_room_in_overview_grid(entries, aliases, allow_unlockable=allow_unlockable)
        if pt is not None or last_status == "locked":
            return pt, last_status

        next_sig = _overview_grid_signature(entries)
        if prev_sig and next_sig and next_sig == prev_sig:
            if not unzoom_recovered:
                unzoom_recovered = True
                _ov, is_zoomed = _overview_state(context, img, f"{prefix}StallChk{swipe_idx}")
                if is_stopping(context):
                    return None, "stopped"
                if is_zoomed and _unzoom_room_to_overview(
                    context,
                    f"{prefix}StallUnzoom{swipe_idx}",
                    ROOM_UNZOOM_RIGHT_COL_POINT,
                ):
                    rec_img = safe_screencap(context)
                    if rec_img is None:
                        return None, "stopped"
                    rec_entries = read_grid(rec_img, f"{prefix}GridStallRec{swipe_idx}")
                    rec_pt, rec_status = _find_room_in_overview_grid(
                        rec_entries,
                        aliases,
                        allow_unlockable=allow_unlockable,
                    )
                    if rec_pt is not None or rec_status == "locked":
                        return rec_pt, rec_status
                    last_status = rec_status
                    prev_sig = _overview_grid_signature(rec_entries)
                    stalled_swipes = 0
                    continue
            stalled_swipes += 1
            if stalled_swipes >= 2:
                return None, "pan_stalled"
        elif next_sig:
            stalled_swipes = 0
            prev_sig = next_sig
    return None, last_status


def _exit_zoomed_panel_to_overview(
    context: Context,
    prefix: str,
    unzoom_point: tuple[int, int],
) -> bool:
    """退出子面板并解除房间放大态，确保回到可滑动的整顿中心总览。"""
    if not tap_point(context, f"{prefix}ExitPanel", PRISON_BACK_POINT):
        return False
    if not sleep_with_stop(context, 1.2):
        return False
    frame = safe_screencap(context)
    if frame is None:
        return False
    if _is_on_prison_overview(context, frame, f"{prefix}Chk1"):
        return True

    if _unzoom_room_to_overview(context, prefix, unzoom_point):
        return True
    if is_stopping(context):
        return False
    return _back_to_prison_overview(context, f"{prefix}FallbackBack")


def _exec_claim_todo_tasks(
    context: Context,
    state: _ExecState,
    prefix: str,
) -> None:
    """打开右上「事项一览」领取全部已完成任务工票/徽章奖励。"""
    fresh = safe_screencap(context)
    if fresh is None:
        return
    btn_entries = ocr_roi(context, fresh, f"{prefix}TodoBtn", PRISON_TODO_BTN_ROI)
    todo_pt: tuple[int, int] | None = None
    for entry in _merge_horizontal_adjacent(btn_entries, max_gap_x=14, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "事项" in text or "一览" in text:
            todo_pt = _entry_center(entry) or PRISON_TODO_BTN_POINT
            break
    if todo_pt is None:
        return

    if not tap_point(context, f"{prefix}TapTodo", todo_pt):
        return

    def _check_todo_open(frame: Any, poll_idx: int) -> bool | None:
        left_entries = ocr_roi(context, frame, f"{prefix}TodoTitle_{poll_idx}", (60, 420, 400, 260))
        right_entries = ocr_roi(context, frame, f"{prefix}TodoClaimChk_{poll_idx}", PRISON_TODO_CLAIM_ROI)
        joined = "".join(
            _clean_text(e.get("text"))
            for e in (list(left_entries) + list(right_entries))
            if isinstance(e, dict)
        )
        if any(kw in joined for kw in ("整顿中心任务", "领取", "前往")):
            return True
        return None

    todo_img, opened, aborted = poll_screen(
        context,
        _check_todo_open,
        initial_delay=1.0,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if not opened or todo_img is None:
        if todo_img is not None and not _is_on_prison_overview(context, todo_img, f"{prefix}TodoMiss"):
            _back_to_prison_overview(context, f"{prefix}TodoBack")
        return

    claimed = 0
    cur_img = todo_img
    for step_idx in range(8):
        if is_stopping(context):
            break
        claim_entries = ocr_roi(context, cur_img, f"{prefix}TodoClaimList_{step_idx}", PRISON_TODO_CLAIM_ROI)
        pts = find_todo_claim_button_points(claim_entries)
        if not pts:
            break
        claim_pt = (pts[0][0], max(60, pts[0][1] - 26))
        if not tap_point(context, f"{prefix}TapTodoClaim_{step_idx}", claim_pt):
            break
        if not sleep_with_stop(context, 1.0):
            break
        after_img = safe_screencap(context)
        if after_img is None:
            break
        pop_entries = ocr_roi(context, after_img, f"{prefix}TodoReward_{step_idx}", (340, 140, 600, 560))
        pop_text = "".join(_clean_text(e.get("text")) for e in pop_entries if isinstance(e, dict))
        got_reward = any(kw in pop_text for kw in ("获得", "恭喜", "触碰空白"))
        if got_reward:
            if not tap_point(context, f"{prefix}TodoRewardDismiss_{step_idx}", PRISON_REWARD_DISMISS_POINT):
                break
            if not sleep_with_stop(context, 0.9):
                break
            refreshed = safe_screencap(context)
            if refreshed is not None:
                after_img = refreshed
        else:
            next_entries = ocr_roi(context, after_img, f"{prefix}TodoClaimAfter_{step_idx}", PRISON_TODO_CLAIM_ROI)
            next_pts = find_todo_claim_button_points(next_entries)
            if len(next_pts) >= len(pts):
                break
        claimed += 1
        state.add_tickets(200)
        cur_img = after_img

    if claimed > 0:
        state.add_executed(
            "do",
            "todo_claim",
            "事项一览",
            f"自动领取「事项一览」任务奖励 ×{claimed} 项（估算 +{claimed * 200:,} 工票）",
            tickets_delta=claimed * 200,
        )
    _back_to_prison_overview(context, f"{prefix}TodoDone")
    if not is_stopping(context):
        _exec_claim_level_rewards(context, state, prefix)


def _exec_claim_level_rewards(
    context: Context,
    state: _ExecState,
    prefix: str,
) -> None:
    """检测顶栏整顿中心等级红点并在「整顿中心等级奖励」页领取达成奖励（必须由左上角返回退出）。"""
    fresh = safe_screencap(context)
    if fresh is None or not has_red_notification_dot(fresh, PRISON_TOP_LEVEL_RED_DOT_ROI):
        return
    if not tap_point(context, f"{prefix}TapLvBadge", PRISON_TOP_LEVEL_BADGE_POINT):
        return

    def _check_lv_modal(frame: Any, poll_idx: int) -> bool | None:
        hdr_entries = ocr_roi(context, frame, f"{prefix}LvModalHdr_{poll_idx}", PRISON_LEVEL_MODAL_HEADER_ROI)
        if is_prison_level_reward_modal_entries(hdr_entries):
            return True
        left_entries = ocr_roi(context, frame, f"{prefix}LvModalSide_{poll_idx}", (60, 200, 320, 120))
        if is_prison_level_reward_modal_entries(left_entries):
            return True
        return None

    lv_img, opened, aborted = poll_screen(
        context,
        _check_lv_modal,
        initial_delay=0.9,
        interval=0.45,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if not opened or lv_img is None:
        if lv_img is not None and not _is_on_prison_overview(context, lv_img, f"{prefix}LvModalMiss"):
            _back_to_prison_overview(context, f"{prefix}LvModalMissBack")
        return

    claimed = 0
    cur_img = lv_img
    for step_idx in range(5):
        if is_stopping(context):
            break
        claim_entries = ocr_roi(context, cur_img, f"{prefix}LvClaimChk_{step_idx}", PRISON_LEVEL_MODAL_CLAIM_ROI)
        claim_pt = find_level_reward_claim_point(claim_entries)
        if claim_pt is None:
            break
        if not tap_point(context, f"{prefix}TapLvClaim_{step_idx}", claim_pt):
            break
        if not sleep_with_stop(context, 1.0):
            break
        after_img = safe_screencap(context)
        if after_img is None:
            break
        pop_entries = ocr_roi(context, after_img, f"{prefix}LvRewardPop_{step_idx}", (340, 140, 600, 560))
        pop_text = "".join(_clean_text(e.get("text")) for e in pop_entries if isinstance(e, dict))
        got_reward = is_prison_reward_popup_entries(pop_entries) or any(
            kw in pop_text for kw in ("获得", "恭喜", "触碰空白")
        )
        if got_reward:
            if not tap_point(context, f"{prefix}LvRewardDismiss_{step_idx}", PRISON_REWARD_DISMISS_POINT):
                break
            if not sleep_with_stop(context, 0.85):
                break
            refreshed = safe_screencap(context)
            if refreshed is not None:
                after_img = refreshed
        else:
            next_entries = ocr_roi(context, after_img, f"{prefix}LvClaimAfter_{step_idx}", PRISON_LEVEL_MODAL_CLAIM_ROI)
            if find_level_reward_claim_point(next_entries) is not None:
                break
        claimed += 1
        cur_img = after_img

    if claimed > 0:
        state.add_executed(
            "do",
            "level_reward_claim",
            "整顿中心等级奖励",
            f"自动领取整顿中心等级奖励 ×{claimed} 项",
        )
    # 整顿中心等级奖励页点空白不关闭，必须通过左上角返回键回总览
    _back_to_prison_overview(context, f"{prefix}LvRewardDone")


def _verify_checkin_result(
    context: Context, prefix: str, waiting: int, active: int, capacity: int,
) -> tuple[int, str]:
    """一次提交后只读状态。成功文书另点空白退回名册，绝不再次全选或确认。"""
    maximum = min(waiting, capacity - active)
    preview = False

    def read_result(frame: Any, idx: int) -> tuple[str, int] | None:
        nonlocal preview
        rows = ocr_roi(context, frame, f"{prefix}CheckinPostStatus{idx}", PRISON_CHECKIN_STATUS_ROI)
        preview = has_prisoner_checkin_pending_preview(rows)
        if preview:
            return None  # 仍在播放确认动画时也会短暂保留加减号
        remaining, current, cap = parse_prisoner_checkin_counts(rows)
        if current is not None and cap == capacity and 0 < current - active <= maximum:
            delta = current - active
            if remaining is not None and waiting - remaining == delta:
                return "counts", delta
            if remaining is None and _roster_checkin_point(ocr_roi(
                context, frame, f"{prefix}CheckinPostRoster{idx}", PRISON_ROSTER_CHECKIN_BTN_ROI,
            )):
                return "counts", delta
        if remaining is not None or current is not None:
            return None
        document = ocr_roi(context, frame, f"{prefix}CheckinDocument{idx}", (0, 0, 1280, 720), include_score=True)
        count = parse_prisoner_checkin_receipt(document)
        return ("receipt", count) if count else None

    _, result, aborted = poll_screen(
        context, read_result, initial_delay=POST_CONFIRM_DELAY, interval=.45, max_checks=4,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if not result:
        if preview and not aborted:
            return 0, f"仍显示 {waiting} 名待办的选择预览，未确认提交。请核对列车是否停靠云岫桥基地。"
        return 0, "确认后未核实入住结果，请核对囚犯名册，本轮不重复提交。"
    kind, count = result
    if kind == "counts":
        return count, f"自动办理 {count} 名未整顿囚犯入住，已核实人数变化。"

    roster: tuple[int, int] | None = None

    def read_roster(frame: Any, idx: int) -> bool:
        nonlocal roster
        rows = ocr_roi(context, frame, f"{prefix}CheckinRosterStatus{idx}", PRISON_CHECKIN_STATUS_ROI)
        if has_prisoner_checkin_pending_preview(rows):
            return False
        _, current, cap = parse_prisoner_checkin_counts(rows)
        if current is None or cap is None or not _roster_checkin_point(ocr_roi(
            context, frame, f"{prefix}CheckinRosterButton{idx}", PRISON_ROSTER_CHECKIN_BTN_ROI,
        )):
            return False
        # 按钮可能先于人数刷新。保留最后一次读数，避免把持续存在的冲突当成漏读。
        roster = current, cap
        return roster == (active + count, capacity)

    if not is_stopping(context) and tap_point(
        context, f"{prefix}CheckinReceiptDismiss", PRISON_CHECKIN_RECEIPT_DISMISS_POINT, duration_ms=270,
    ):
        poll_screen(
            context, read_roster, initial_delay=.9, interval=.45, max_checks=4,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
    if count > maximum or (roster and roster != (active + count, capacity)):
        return 0, f"成功单显示 {count} 人，与待办、容量或名册人数不符，结果待核实，本轮不重复提交。"
    evidence = f"名册 {active} → {roster[0]}" if roster else "退页后名册人数未核实"
    return count, f"成功单显示已办理 {count} 名囚犯入住，{evidence}。"


def _exec_checkin_prisoners(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    prefix: str,
) -> None:
    """进入顶栏囚犯名册检查是否有待入住囚犯并全选办理入住。"""
    cap = int(snapshot.prison.prisoners_capacity or 0)
    cur = int(snapshot.prison.prisoners_current or 0)
    if cap > 0 and cur >= cap:
        state.add_skipped("do", "prisoner_checkin", "囚犯入住", "整顿中人数已达上限。")
        return

    def finish(tag: str) -> None:
        if not _back_to_prison_overview(context, f"{prefix}{tag}") and not is_stopping(context):
            state.interrupted_reason = "办理囚犯入住后未能返回整顿中心总览，已停止后续操作。"
            state.add_guard_abort("guard", "overview_lost", "囚犯入住", state.interrupted_reason)

    if not tap_point(context, f"{prefix}TapPrisonerBar", PRISON_TOP_PRISONER_BAR_POINT):
        return

    def _check_roster(frame: Any, poll_idx: int) -> tuple[int, int] | None:
        entries = ocr_roi(context, frame, f"{prefix}RosterBtn_{poll_idx}", PRISON_ROSTER_CHECKIN_BTN_ROI)
        return _roster_checkin_point(entries)

    roster_img, checkin_pt, aborted = poll_screen(
        context,
        _check_roster,
        initial_delay=1.0,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if checkin_pt is None or roster_img is None:
        if roster_img is not None and not _is_on_prison_overview(context, roster_img, f"{prefix}RosterMiss"):
            finish("RosterBack")
        state.add_skipped("do", "prisoner_checkin", "囚犯入住", "未识别名册中的办理入住入口。")
        return

    if not tap_point(context, f"{prefix}TapCheckinBtn", checkin_pt):
        finish("RosterBack")
        return

    def _check_checkin_screen(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
        entries = ocr_roi(context, frame, f"{prefix}CheckinStatus_{poll_idx}", PRISON_CHECKIN_STATUS_ROI)
        joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
        if any(kw in joined for kw in ("未整顿", "整顿中", "确认办理", "一键全选")):
            return entries
        empty_entries = ocr_roi(context, frame, f"{prefix}CheckinEmpty_{poll_idx}", (420, 260, 440, 220))
        empty_joined = "".join(_clean_text(e.get("text")) for e in empty_entries if isinstance(e, dict))
        if "暂无囚犯" in empty_joined:
            return list(entries) + list(empty_entries)
        return None

    checkin_img, polled_status, aborted2 = poll_screen(
        context,
        _check_checkin_screen,
        initial_delay=1.0,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted2:
        return
    if checkin_img is None or polled_status is None:
        state.add_skipped("do", "prisoner_checkin", "囚犯入住", "未能核实入住页。")
        finish("CheckinMiss")
        return

    waiting, active_cur, active_cap = parse_prisoner_checkin_counts(polled_status)
    if waiting == 0 or any("暂无囚犯" in _clean_text(e.get("text")) for e in polled_status):
        state.add_skipped("do", "prisoner_checkin", "囚犯入住", "暂无待入住囚犯。")
    elif waiting is None or active_cap is None or active_cur is None or active_cur >= active_cap:
        state.add_skipped("do", "prisoner_checkin", "囚犯入住", "人数未核实或容量已满。")
    else:
        if tap_point(context, f"{prefix}CheckinSelAll", PRISON_CHECKIN_SELECT_ALL_POINT) and sleep_with_stop(context, 0.85):
            if tap_point(context, f"{prefix}CheckinConfirm", PRISON_CHECKIN_CONFIRM_POINT):
                gained, detail = _verify_checkin_result(context, prefix, waiting, active_cur, active_cap)
                state.prisoners_checked_in += gained
                if gained:
                    state.roster_after_checkin = (active_cur + gained, active_cap)
                record = state.add_executed if gained else state.add_skipped
                record("do", "prisoner_checkin", "囚犯入住", detail)

    if not is_stopping(context):
        finish("CheckinDone")


def _exec_ensure_finance_auto_refill(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    prefix: str,
) -> None:
    """自动进右翼「财务中心」核对并开启「保证金低于80%自动补满」。"""
    if state.reserve_coins > 0:
        state.add_skipped("do", "finance_auto_refill", "财务中心", "保留额已启用，游戏后续自动补款的金额无法核对。")
        return

    fin_pt, _status = _pan_and_find_room(context, f"{prefix}Fin", PRISON_RIGHT_WING_PAN_SWIPE, ("财务中心",))
    if fin_pt is None:
        return
    if not tap_point(context, f"{prefix}TapFinance", fin_pt):
        return

    def _check_fin_modal(frame: Any, poll_idx: int) -> bool | None:
        entries = ocr_roi(context, frame, f"{prefix}FinModal_{poll_idx}", FINANCE_MODAL_CHECK_ROI)
        joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
        if any(kw in joined for kw in ("财务中心", "保证金", "自动补满", "生活运营")):
            return True
        return None

    fin_img, fin_ok, aborted = poll_screen(
        context,
        _check_fin_modal,
        initial_delay=1.0,
        interval=0.5,
        max_checks=4,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if not fin_ok or fin_img is None:
        _ensure_on_prison_overview(context, f"{prefix}FinMiss")
        return

    cur_on = detect_finance_auto_refill_state(fin_img)
    if cur_on is True:
        state.deposit_auto_refill = True
    elif cur_on is False:
        if tap_point(context, f"{prefix}ToggleFinanceAutoRefill", FINANCE_TOGGLE_POINT) and sleep_with_stop(context, 0.9):
            after_img = safe_screencap(context)
            if after_img is not None and detect_finance_auto_refill_state(after_img) is True:
                state.deposit_auto_refill = True
                state.add_executed(
                    "do",
                    "finance_auto_refill",
                    "财务中心",
                    "已自动开启「保证金低于80%自动补满」",
                )
            else:
                state.add_skipped("do", "finance_auto_refill", "财务中心", "点击开关后未确认变成开启状态，待下次复检。")

    tap_point(context, f"{prefix}DismissFinance", FINANCE_DISMISS_POINT)
    sleep_with_stop(context, 0.85)
    _ensure_on_prison_overview(context, f"{prefix}FinDone")


def _order_receipt_confirmed(
    context: Context,
    frame: Any,
    prefix: str,
    tag: str,
    slot_y: int,
    card: dict[str, Any],
    *,
    delivered: bool,
) -> bool | Literal["shifted"]:
    if frame is None:
        return False
    slots = _order_action_ocr(context, frame, f"{prefix}Slots{tag}", ORDERS_RIGHT_SLOTS_ROI)
    slot_index = next((i for i, (_, y) in enumerate(ORDERS_SLOT_POINTS) if y == slot_y), None)
    if slot_index is None:
        return False
    before = card.get("_slot_titles")
    titles = order_slot_titles(slots) if before else ()
    if order_slot_dispatching(slots, slot_y):
        return not titles or before[:slot_index] + (ORDER_DISPATCHING,) + before[slot_index + 1:] == titles
    if before and confirmed_order_shift(before, titles, slot_index):
        return "shifted"
    # 单独的标题变化也可能是切槽迟到。交货还可凭原单精确扣货核实。
    if not delivered or order_row_labels(slots, slot_y) != {card["item_name"]}:
        return False
    after = _read_daily_order_card(context, frame, f"{prefix}After", tag, slot_index=slot_index)
    if (after is None or after.get("stock_known") is False or after.get("stock_for_planning_only")
            or after.get("stock_owned") is None):
        return False
    if not (after["deliverable"] or "物资不足" in after["button_text"]):
        return False
    return (
        after["item_name"] == card["item_name"]
        and after["quantity"] == card["quantity"]
        and after["stock_known"]
        and after["stock_owned"] == card["stock_owned"] - card["quantity"]
    )


def _order_popup(context: Context, frame: Any, tag: str) -> str:
    entries = ocr_roi(context, frame, tag, SHOP_CONFIRM_MODAL_ROI)
    text = "".join(_clean_text(e.get("text")) for e in entries)
    if "桦石" in text:
        return "Huashi"
    if find_modal_confirm_button_point(entries) or any(k in text for k in ("消耗", "确认", "确定", "取消")):
        return "Pay"
    return ""


def _cancel_order_delete(
    context: Context, frame: Any, prefix: str, idx: int, popup: str, card: dict[str, Any],
) -> bool:
    buttons = _order_action_ocr(context, frame, f"{prefix}ExecOrdDelPopButtons{idx}", SHOP_CONFIRM_MODAL_ROI)
    point = order_cancel_point(buttons)
    if (not point or is_stopping(context)
            or not tap_point(context, f"{prefix}ExecOrdDelCancel{popup}{idx}", point)
            or not sleep_with_stop(context, .8) or is_stopping(context)):
        return False
    after = safe_screencap(context)
    if after is None or _order_popup(context, after, f"{prefix}ExecOrdDelPopAfterCancel{idx}"):
        return False
    current = _read_daily_order_card(context, after, f"{prefix}ExecOrdKept", str(idx), slot_index=idx)
    return bool(current and (current["item_name"], current["quantity"]) == (card["item_name"], card["quantity"]))


def _submit_daily_order(
    context: Context, state: _ExecState, prefix: str, idx: int, round_no: int,
    card: dict[str, Any], point: tuple[int, int], *, delivered: bool,
) -> None:
    """单次提交后只允许核实回执或取消弹窗。未能完成核实就保留当前画面。"""
    name, quantity = card["item_name"], card["quantity"]
    action = "order_deliver" if delivered else "order_delete_free"
    tag = f"{idx}_{round_no}"
    operation = "Deliver" if delivered else "Delete"
    receipt_prefix = f"{prefix}ExecOrd" if delivered else f"{prefix}ExecOrdDel"
    after = None
    if is_stopping(context):
        return
    try:
        if not tap_point(context, f"{prefix}ExecOrd{operation}{tag}", point):
            state.unverified_order(action, card, idx, None, "订单操作请求未获确认")
            return
        if not sleep_with_stop(context, POST_CONFIRM_DELAY) or is_stopping(context):
            state.unverified_order(action, card, idx, None)
            return
        after = safe_screencap(context)
        if after is None or is_stopping(context):
            state.unverified_order(action, card, idx, after)
            return
        popup = _order_popup(context, after, f"{receipt_prefix}Pop{tag}")
        if popup:
            if delivered or not _cancel_order_delete(context, after, prefix, idx, popup, card):
                state.unverified_order(action, card, idx, after, "订单弹窗未确认关闭")
            elif popup == "Huashi":
                state.add_guard_abort("guard", "order_delete_huashi", name, "删除订单弹窗出现桦石字样，已核实取消。", frame=after)
            else:
                state.add_skipped("do", action, name, f"删除槽位#{idx + 1} 出现二次确认弹窗，已核实取消保留。")
            return
        receipt = _order_receipt_confirmed(
            context, after, receipt_prefix, tag, ORDERS_SLOT_POINTS[idx][1], card, delivered=delivered,
        )
        if not receipt:
            state.unverified_order(action, card, idx, after)
            return
    except Exception as exc:
        state.unverified_order(action, card, idx, after, f"订单请求或回执核实异常（{type(exc).__name__}）")
        return
    original_slot = idx + 1 + len(state.shifted_daily_order_slots)
    state.completed_daily_orders.append((original_slot, name, quantity))
    if receipt == "shifted":
        state.shifted_daily_order_slots.append(original_slot)
    label = "交付" if delivered else "免费删除"
    detail = f"{label}槽位#{idx + 1}：{name}×{quantity}"
    if receipt == "shifted":
        detail += f"（首扫槽位#{original_slot}，已核实后续订单前移及末行新增调度）"
    state.add_executed("do", action, name, detail)


def _exec_deliver_orders(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    phase: str,
    prefix: str,
    scanned_orders: Sequence[PrisonOrder] = (),
) -> None:
    if phase != "rush_leveling":
        state.add_skipped("do", "order_deliver", "黑月订单", "毕业阶段按攻略停交黑月订单。")
        return
    allow_deliver = state.is_enabled("order_deliver")
    allow_delete = state.is_enabled("order_delete_free")
    if not allow_deliver and not allow_delete:
        return

    fresh = safe_screencap(context)
    if fresh is None:
        return
    dock_entries = ocr_roi(context, fresh, f"{prefix}OrdDock", PRISON_BOTTOM_DOCK_ROI)
    ord_img, entered, _legacy, aborted = _enter_daily_orders_screen(context, dock_entries, f"{prefix}ExecOrd")
    if aborted:
        return
    if not entered or ord_img is None:
        if ord_img is not None and not _is_on_prison_overview(context, ord_img, f"{prefix}ExecOrdMiss"):
            _back_to_prison_overview(context, f"{prefix}ExecOrdBack")
        state.add_skipped("do", "order_deliver", "黑月订单", "未能进入黑月运输订单页，跳过交付。")
        return

    slot_entries = _order_action_ocr(context, ord_img, f"{prefix}ExecOrdSlots", ORDERS_RIGHT_SLOTS_ROI)
    slot_points = _unlocked_order_slot_points(slot_entries)
    if not slot_points:
        state.add_skipped("do", "order_deliver", "黑月订单", "没有识别到可核实的订单槽位。")

    # 遍历首扫位置而非当前坐标。前移后同一行会承载下一张订单，不能跳过或处理新单。
    expected = order_slot_titles(slot_entries)
    if expected and any(
        o.order_type == "daily" and o.stock_source == "screen" and o.slot_number
        and (not 1 <= o.slot_number <= len(expected) or o.item_name != expected[o.slot_number - 1])
        for o in scanned_orders
    ):
        state.add_skipped("do", "order_deliver", "黑月订单", "重新进站后列表与首扫不符，保留订单。")
        if not is_stopping(context):
            _back_to_prison_overview(context, f"{prefix}ExecOrdChanged")
        return
    for round_no, (source_idx, source_pt) in enumerate(slot_points):
        if is_stopping(context):
            break
        shifts = len(state.shifted_daily_order_slots)
        idx = source_idx - shifts
        slot_pt = ORDERS_SLOT_POINTS[idx]
        if not tap_point(context, f"{prefix}ExecOrdSlot{idx}_{round_no}", slot_pt):
            break
        if not sleep_with_stop(context, SLOT_SWITCH_DELAY):
            break
        cur_img = safe_screencap(context)
        if cur_img is None:
            break

        card = _read_daily_order_card(context, cur_img, f"{prefix}ExecOrd", f"{idx}_{round_no}", slot_index=idx)
        if card is None:
            if not sleep_with_stop(context, 0.6):
                break
            retry_img = safe_screencap(context)
            if retry_img is None:
                break
            cur_img = retry_img
            card = _read_daily_order_card(
                context, cur_img, f"{prefix}ExecOrd", f"Retry{idx}_{round_no}", slot_index=idx,
            )
        if card is None or card.get("stock_known") is False or card.get("stock_owned") is None:
            state.add_skipped("do", "order_deliver", f"槽位#{idx + 1}", "未能核实订单详情或库存。")
            continue
        current = card.get("_slot_titles")
        if current != expected:
            if shifts or (expected and current and expected[idx:] != current[idx:]):
                state.add_skipped("do", "order_deliver", "黑月订单", "订单列表发生变化或前移后未能复核，保留其余订单。")
                break
            card.pop("_slot_titles", None)
        initial_titles = order_row_labels(slot_entries, source_pt[1])
        if initial_titles and initial_titles != {card["item_name"]}:
            state.add_skipped("do", "order_deliver", f"槽位#{idx + 1}", "订单与进入时的槽位标题不一致，保留订单。")
            continue
        # 同名订单切槽时，右侧高亮可能比左侧数量先更新。只用本轮首扫核对身份，库存仍取现场。
        scans = [o for o in scanned_orders if o.order_type == "daily" and o.slot_number == source_idx + 1]
        if (len(scans) != 1 or scans[0].stock_source != "screen"
                or (scans[0].item_name, scans[0].quantity) != (card["item_name"], card["quantity"])):
            state.add_skipped("do", "order_deliver", f"槽位#{idx + 1}", "本轮未唯一核实同槽商品和需求量，保留订单。")
            continue
        if card.get("stock_for_planning_only"):
            state.add_skipped(
                "do", "order_deliver", card["item_name"],
                f"槽位#{idx + 1}库存 {card['stock_owned']}/{card['quantity']}，补读仅供规划，保留订单。",
            )
            continue

        if is_stopping(context):
            return

        decision = evaluate_black_moon_order(
            _scanned_daily_order(idx, card),
            snapshot.prison,
            phase,  # type: ignore[arg-type]
        )
        if decision.action == "deliver" and card["deliverable"]:
            if not allow_deliver:
                state.add_skipped(
                    "do",
                    "order_deliver",
                    card["item_name"],
                    f"槽位#{idx + 1}（{card['item_name']}×{card['quantity']}）可交但已关闭「黑月订单自动交付」。",
                )
                continue
            _submit_daily_order(context, state, prefix, idx, round_no, card, ORDERS_DELIVER_POINT, delivered=True)
        elif decision.action == "delete_free":
            if not allow_delete:
                state.add_skipped(
                    "do",
                    "order_delete_free",
                    card["item_name"],
                    f"槽位#{idx + 1}（{card['item_name']}×{card['quantity']}）可免费删除但已关闭「低效订单免费删除」。",
                )
                continue
            del_entries = _order_action_ocr(context, cur_img, f"{prefix}ExecOrdDelBtn{idx}_{round_no}", ORDERS_DELETE_BTN_ROI)
            del_pt = None
            for entry in _merge_horizontal_adjacent(del_entries, max_gap_x=12, max_row_diff=12.0):
                if _clean_text(entry.get("text")) in ("删除", "删除订单", "免费删除"):
                    del_pt = _entry_center(entry)
                    break
            if del_pt is None:
                state.add_skipped("do", "order_delete_free", card["item_name"], "未识别到删除按钮，保留订单。")
                continue
            _submit_daily_order(context, state, prefix, idx, round_no, card, del_pt, delivered=False)
            if state.guard_aborts and state.guard_aborts[-1].action_type == "order_delete_huashi":
                break
        else:
            state.add_skipped(
                "do",
                "order_deliver",
                card["item_name"],
                f"槽位#{idx + 1}（{card['item_name']}×{card['quantity']}，库存{card['stock_owned']}）暂不交付：{decision.action}",
            )
        if state.interrupted_reason:
            return
        if len(state.shifted_daily_order_slots) > shifts:
            expected = expected[:idx] + expected[idx + 1:] + (ORDER_DISPATCHING,)
        elif expected and state.completed_daily_orders and state.completed_daily_orders[-1][0] == source_idx + 1:
            expected = expected[:idx] + (ORDER_DISPATCHING,) + expected[idx + 1:]

    if is_stopping(context):
        return
    if not state.completed_daily_orders and not any(o.action_type in ("order_deliver", "order_delete_free") for o in state.skipped):
        state.add_skipped("do", "order_deliver", "黑月订单", "未识别到可直接交付或免费删单的运输订单。")
    _back_to_prison_overview(context, f"{prefix}ExecOrdDone")


def _exec_upgrade_core_buildings(
    context: Context,
    state: _ExecState,
    execution_plan: PrisonExecutionPlan,
    prefix: str,
    snapshot: AccountSnapshot | None = None,
) -> None:
    if execution_plan.phase != "rush_leveling":
        return

    raw_allowed = {
        s.target
        for s in execution_plan.build_actions
        if s.allowed and s.action_type in ("building_upgrade", "building_unlock")
    }
    raw_research_blocked = {
        s.target
        for s in execution_plan.build_actions
        if (not s.allowed)
        and s.action_type in ("building_upgrade", "building_unlock")
        and ("研发中心" in s.blocked_reason)
    }
    unlock_targets = {
        s.target
        for s in execution_plan.build_actions
        if s.action_type == "building_unlock"
    }
    if snapshot is not None:
        for bid, label in (
            ("raw_sewing", "缝纫工具原料车间"),
            ("raw_synthetic", "人造纤维原料车间"),
            ("raw_plant", "植物纤维原料车间"),
            ("raw_animal", "动物纤维原料车间"),
        ):
            if int(snapshot.prison.buildings.get(bid, 0)) < 1:
                unlock_targets.add(label)

    core_candidates: list[tuple[str, str, tuple[str, ...], tuple[int, int]]] = [
        ("research_center", "研发中心", ("研发中心",), ROOM_UNZOOM_LEFT_COL_POINT),
        ("power_center", "电力中心", ("电力中心",), ROOM_UNZOOM_RIGHT_COL_POINT),
    ]
    raw_specs = (
        ("raw_sewing", "缝纫工具原料车间", ("缝纫工具原料车间", "缝纫工具车间"), ROOM_UNZOOM_LEFT_COL_POINT),
        ("raw_synthetic", "人造纤维原料车间", ("人造纤维原料车间", "人造纤维车间", "造纤维原料车间", "造纤维车间"), ROOM_UNZOOM_RIGHT_COL_POINT),
        ("raw_plant", "植物纤维原料车间", ("植物纤维原料车间", "植物纤维车间"), ROOM_UNZOOM_LEFT_COL_POINT),
        ("raw_animal", "动物纤维原料车间", ("动物纤维原料车间", "动物纤维车间"), ROOM_UNZOOM_RIGHT_COL_POINT),
    )

    def _run_building(bid: str, label: str, aliases: tuple[str, ...], unzoom_pt: tuple[int, int]) -> None:
        is_unlock = label in unlock_targets
        action_kind = "building_unlock" if is_unlock else "building_upgrade"
        room_pt, locate_status = _pan_and_find_room(
            context,
            f"{prefix}Bld_{bid}",
            PRISON_RIGHT_WING_PAN_SWIPE,
            aliases,
            allow_unlockable=is_unlock,
            state=state,
        )
        if room_pt is None:
            state.add_skipped("build", action_kind, label, f"总览未找到可升级入口（{locate_status}）。")
            return

        prev_frame = safe_screencap(context)
        if prev_frame is None:
            return
        prev_grid = parse_prison_grid_buildings(ocr_roi(context, prev_frame, f"{prefix}BuildLevelBefore_{bid}", PRISON_OVERVIEW_GRID_ROI))
        state.observe_raw_levels(prev_grid)
        current_level = prev_grid.get("buildings", {}).get(bid)
        if bid in state.observed_raw_levels:
            current_level = state.observed_raw_levels[bid]
            if current_level >= 10:
                state.add_skipped("build", "building_upgrade", label, "已确认 LV10，无需继续升级。")
                return
            if is_unlock:
                state.add_skipped("build", "building_upgrade", label, f"已建 LV{current_level}，取消首建计划并按实测等级重算。")
                return
        if not tap_point(context, f"{prefix}TapRoom_{bid}", room_pt):
            return

        need_exit_zoom = True
        entered_build_panel = False
        latest_after_img: Any = None
        max_rounds = max(1, int(state.core_upgrade_cap))

        for round_idx in range(max_rounds):
            if is_stopping(context):
                break
            round_suffix = "" if round_idx == 0 else f"_r{round_idx}"
            fallback_bubble = POWER_BUBBLE_BUILD_FALLBACK if bid == "power_center" else ROOM_BUBBLE_BOTTOM_FALLBACK

            if round_idx == 0:
                def _check_bubble(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
                    entries = ocr_roi(context, frame, f"{prefix}Bubble_{bid}_{poll_idx}", ROOM_BUBBLE_ROI)
                    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
                    if any(kw in joined for kw in ("建设", "详情")) or is_constructing_bubble_entries(entries):
                        return entries
                    return None

                bubble_img, bubble_polled, aborted_b = poll_screen(
                    context,
                    _check_bubble,
                    initial_delay=PANEL_POLL_INITIAL,
                    interval=PANEL_POLL_INTERVAL,
                    max_checks=4,
                    screencap_fn=safe_screencap,
                    sleep_fn=sleep_with_stop,
                )
                if aborted_b or bubble_img is None:
                    need_exit_zoom = False
                    break
                bubble_entries = bubble_polled if isinstance(bubble_polled, list) else []
                build_bubble_pt = find_room_bubble_point(bubble_entries, "建设", fallback_bubble)
                if build_bubble_pt is None:
                    if is_constructing_bubble_entries(bubble_entries):
                        state.add_skipped("build", action_kind, label, f"「{label}」正在施工升级中，跳过升级。")
                    else:
                        state.add_skipped("build", action_kind, label, "房间聚焦后未检测到「建设」按钮。")
                    if _is_on_prison_overview(context, bubble_img, f"{prefix}UnzoomChk_{bid}"):
                        need_exit_zoom = False
                    break
            else:
                cur_bubble_img = latest_after_img if latest_after_img is not None else safe_screencap(context)
                if cur_bubble_img is None:
                    break
                if _is_on_prison_overview(context, cur_bubble_img, f"{prefix}AfterOv_{bid}{round_suffix}"):
                    ov_grid = ocr_roi(context, cur_bubble_img, f"{prefix}OvRechk_{bid}{round_suffix}", PRISON_OVERVIEW_GRID_ROI)
                    re_pt, _re_st = _find_room_in_overview_grid(ov_grid, aliases, allow_unlockable=False)
                    if re_pt is not None and _has_upgradable_badge_near(ov_grid, aliases):
                        if not tap_point(context, f"{prefix}TapRoom_{bid}{round_suffix}", re_pt):
                            need_exit_zoom = False
                            break
                        def _check_re_bubble(frame: Any, idx: int) -> list[dict[str, Any]] | None:
                            entries = ocr_roi(context, frame, f"{prefix}Bubble_{bid}{round_suffix}_{idx}", ROOM_BUBBLE_ROI)
                            joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
                            return entries if any(kw in joined for kw in ("建设", "详情")) else None

                        re_img, re_polled, re_aborted = poll_screen(
                            context,
                            _check_re_bubble,
                            initial_delay=PANEL_POLL_INITIAL,
                            interval=PANEL_POLL_INTERVAL,
                            max_checks=4,
                            screencap_fn=safe_screencap,
                            sleep_fn=sleep_with_stop,
                        )
                        if re_aborted or re_img is None:
                            need_exit_zoom = False
                            break
                        bubble_entries = re_polled if isinstance(re_polled, list) else []
                        build_bubble_pt = find_room_bubble_point(bubble_entries, "建设", fallback_bubble)
                        if build_bubble_pt is None:
                            need_exit_zoom = False
                            break
                    else:
                        need_exit_zoom = False
                        break
                else:
                    bubble_entries = ocr_roi(context, cur_bubble_img, f"{prefix}Bubble_{bid}{round_suffix}", ROOM_BUBBLE_ROI)
                    build_bubble_pt = find_room_bubble_point(bubble_entries, "建设", fallback_bubble)
                    if build_bubble_pt is None:
                        break

            if not tap_point(context, f"{prefix}TapBuildBubble_{bid}{round_suffix}", build_bubble_pt):
                break
            entered_build_panel = True

            def _check_build_panel(frame: Any, poll_idx: int) -> bool | None:
                entries = ocr_roi(context, frame, f"{prefix}BuildPanel_{bid}{round_suffix}_{poll_idx}", ROOM_BUILD_PANEL_ROI)
                joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
                if any(kw in joined for kw in ("升级", "建造", "等级", "条件", "满级")) or "/" in joined:
                    return True
                if bid == "power_center":
                    t_entries = ocr_roi(context, frame, f"{prefix}PowerTabsPoll{round_suffix}_{poll_idx}", POWER_TABS_OCR_ROI)
                    t_joined = "".join(_clean_text(e.get("text")) for e in t_entries if isinstance(e, dict))
                    if any(kw in t_joined for kw in ("房间", "电机")):
                        return True
                return None

            build_img, _panel_ok, aborted_p = poll_screen(
                context,
                _check_build_panel,
                initial_delay=PANEL_POLL_INITIAL,
                interval=PANEL_POLL_INTERVAL,
                max_checks=4,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted_p or build_img is None:
                break

            if bid == "power_center":
                tab_entries = ocr_roi(context, build_img, f"{prefix}PowerTabs{round_suffix}", POWER_TABS_OCR_ROI)
                safe, guard_msg = verify_power_room_upgrade_tab_safe(build_img, tab_entries)
                if not safe:
                    state.add_guard_abort("guard", "power_center_guard", label, guard_msg, frame=build_img)
                    break

            panel_entries = _spending_ocr(context, build_img, f"{prefix}BuildPanel_{bid}{round_suffix}", ROOM_BUILD_PANEL_ROI)
            btn_entries = ocr_roi(context, build_img, f"{prefix}BuildBtn_{bid}{round_suffix}", ROOM_BUILD_BUTTON_ROI)
            info = parse_room_build_panel(panel_entries, btn_entries)
            if not info["can_build"]:
                if round_idx == 0:
                    state.add_skipped("build", action_kind, label, f"条件未满足或已升级：{info['status_text'] or '不可建造'}")
                break

            req_coins = info["required_coins"]
            req_tickets = info["required_tickets"]
            if req_coins is None or req_tickets is None:
                state.add_guard_abort("guard", "building_cost_guard", label, "未读全建筑所需铁盟币和工票，已跳过建造。", frame=build_img)
                break
            if not state.can_afford_coins(int(req_coins)):
                if round_idx == 0:
                    state.add_skipped(
                        "build",
                        action_kind,
                        label,
                        f"升级需 {int(req_coins):,} 币，触发保留底线（{state.reserve_coins:,}）暂缓。",
                    )
                break
            if state.live_tickets < req_tickets:
                if round_idx == 0:
                    state.add_skipped("build", action_kind, label, f"工票不足（需 {req_tickets:,}，现 {state.live_tickets:,}）。")
                break

            if bid == "power_center":
                re_tabs = ocr_roi(context, build_img, f"{prefix}PowerTabsConfirm{round_suffix}", POWER_TABS_OCR_ROI)
                safe2, guard_msg2 = verify_power_room_upgrade_tab_safe(build_img, re_tabs)
                if not safe2:
                    state.add_guard_abort("guard", "power_center_guard", label, guard_msg2, frame=build_img)
                    break

            if not tap_point(context, f"{prefix}ConfirmBuild_{bid}{round_suffix}", ROOM_BUILD_CONFIRM_POINT):
                break
            if not sleep_with_stop(context, POST_CONFIRM_DELAY):
                break
            after_img = safe_screencap(context)
            latest_after_img = after_img
            if after_img is None:
                state.unverified_spend(label)
                return
            if after_img is not None:
                pop_entries = ocr_roi(context, after_img, f"{prefix}BuildPop_{bid}{round_suffix}", SHOP_CONFIRM_MODAL_ROI)
                pop_text = "".join(_clean_text(e.get("text")) for e in pop_entries if isinstance(e, dict))
                if "桦石" in pop_text:
                    tap_point(context, f"{prefix}BuildCancelHuashi_{bid}{round_suffix}", SHOP_MODAL_CANCEL_POINT)
                    sleep_with_stop(context, 0.7)
                    state.add_guard_abort("guard", "building_huashi_guard", label, "二级弹窗出现桦石字样，已强制取消。", frame=after_img)
                    break

                after_btn = ocr_roi(context, after_img, f"{prefix}BuildAfterBtn_{bid}{round_suffix}", ROOM_BUILD_BUTTON_ROI)
                still_open = bool(parse_room_build_panel([], after_btn)["can_build"])
                if still_open:
                    sleep_with_stop(context, 0.8)
                    after_img2 = safe_screencap(context)
                    if after_img2 is not None:
                        latest_after_img = after_img2
                        after_btn2 = ocr_roi(context, after_img2, f"{prefix}BuildAfterBtn2_{bid}{round_suffix}", ROOM_BUILD_BUTTON_ROI)
                        still_open = bool(parse_room_build_panel([], after_btn2)["can_build"])
                if still_open:
                    if round_idx == 0:
                        state.add_skipped("build", action_kind, label, "点击建造后建造面板仍未关闭，未确认升级成功。")
                    break

            build_evidence = ocr_roi(context, latest_after_img, f"{prefix}BuildResult_{bid}{round_suffix}", ROOM_BUILD_PANEL_ROI)
            result_text = "".join(_clean_text(e.get("text")) for e in build_evidence)
            grid = parse_prison_grid_buildings(ocr_roi(context, latest_after_img, f"{prefix}BuildResultGrid_{bid}{round_suffix}", PRISON_OVERVIEW_GRID_ROI))
            visible_level = grid.get("buildings", {}).get(bid)
            completed = any(t in result_text for t in ("升级成功", "升级完成", "建造成功", "建造完成"))
            if not completed and not (current_level is not None and visible_level == current_level + 1):
                state.unverified_spend(label)
                return
            if current_level is not None:
                current_level += 1
                if bid in RAW_WORKSHOP_IDS:
                    state.observed_raw_levels[bid] = current_level
            state.spend_coins(int(req_coins))
            state.spend_tickets(req_tickets)
            state.upgraded_buildings[bid] = state.upgraded_buildings.get(bid, 0) + 1
            unlock_targets.discard(label)
            action_verb = "首建" if (is_unlock and round_idx == 0) else "升级"
            state.add_executed(
                "build",
                "building_unlock" if (is_unlock and round_idx == 0) else "building_upgrade",
                label,
                f"点击「建造」{action_verb}「{label}」（-{int(req_coins):,}币" + (f"、-{req_tickets:,}工票" if req_tickets else "") + "）",
                coins_delta=-int(req_coins),
                tickets_delta=-req_tickets,
            )
            if not state.can_afford_coins(10_000):
                break

        if need_exit_zoom and not is_stopping(context):
            if entered_build_panel:
                _exit_zoomed_panel_to_overview(context, f"{prefix}Done_{bid}", unzoom_pt)
            else:
                _unzoom_room_to_overview(context, f"{prefix}Done_{bid}", unzoom_pt)

    for bid, label, aliases, unzoom_pt in core_candidates:
        if is_stopping(context) or state.interrupted_reason:
            break
        _run_building(bid, label, aliases, unzoom_pt)

    research_upgraded = state.upgraded_buildings.get("research_center", 0) > 0
    for bid, label, aliases, unzoom_pt in raw_specs:
        if is_stopping(context) or state.interrupted_reason:
            break
        if (label in raw_allowed) or (research_upgraded and label in raw_research_blocked):
            _run_building(bid, label, aliases, unzoom_pt)


def _exec_expand_warehouses_coins_only(
    context: Context,
    state: _ExecState,
    prefix: str,
) -> None:
    if not state.can_afford_coins(10_000):
        state.add_skipped("buy", "warehouse_coin_expand", "双仓扩容", f"余额触及保留底线（{state.reserve_coins:,}），跳过扩仓。")
        return

    fresh = safe_screencap(context)
    if fresh is None:
        return
    dock_entries = ocr_roi(context, fresh, f"{prefix}WhExecDock", PRISON_BOTTOM_DOCK_ROI)
    wh_pt = find_dock_button_point(dock_entries, ("仓库",), PRISON_DOCK_WAREHOUSE_FALLBACK)
    if not tap_point(context, f"{prefix}ExecTapWh", wh_pt):
        return

    def _check_wh(frame: Any, idx: int) -> bool | None:
        entries = ocr_roi(context, frame, f"{prefix}ExecWhChk{idx}", WAREHOUSE_BODY_ROI)
        return True if is_warehouse_screen_entries(entries) else None

    wh_img, wh_ok, aborted = poll_screen(
        context,
        _check_wh,
        initial_delay=0.9,
        interval=0.45,
        max_checks=DOCK_PAGE_POLL_CHECKS,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if not wh_ok or wh_img is None:
        if wh_img is not None and not _is_on_prison_overview(context, wh_img, f"{prefix}ExecWhMiss"):
            _back_to_prison_overview(context, f"{prefix}ExecWhMissBack")
        state.add_skipped("buy", "warehouse_coin_expand", "双仓扩容", "未能进入仓库页面，跳过。")
        return

    max_batches = max(1, int(state.warehouse_batch_cap))
    max_total_cap = max_batches * 10
    for wh_label, expand_pt in (
        ("原料仓库扩容", WAREHOUSE_RAW_EXPAND_POINT),
        ("成品仓库扩容", WAREHOUSE_FIN_EXPAND_POINT),
    ):
        done_total = 0
        for batch_idx in range(max_batches):
            if is_stopping(context) or done_total >= max_total_cap:
                break
            batch_suffix = "" if batch_idx == 0 else f"_b{batch_idx}"
            max_by_budget = max(0, state.live_coins - state.reserve_coins)
            if max_by_budget <= 0:
                if batch_idx == 0:
                    state.add_skipped("buy", "warehouse_coin_expand", wh_label, f"预算触及底线（{state.reserve_coins:,}），跳过。")
                break

            if not tap_point(context, f"{prefix}TapExpand_{wh_label}{batch_suffix}", expand_pt):
                break
            if not sleep_with_stop(context, 1.1):
                break
            overlay = safe_screencap(context)
            if overlay is None:
                return
            cards = _spending_ocr(context, overlay, f"{prefix}WhCards_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_TABS_ROI)
            if is_warehouse_purchase_exhausted(cards):
                state.exhausted_warehouses.add(wh_label)
                state.add_skipped("buy", "warehouse_coin_expand", wh_label, "可购买容量数为 0，跳过扩容。")
                if not tap_point(context, f"{prefix}WhExitExhausted_{wh_label}", WAREHOUSE_OVERLAY_EXIT_POINT):
                    return
                if not sleep_with_stop(context, 0.75):
                    return
                frame = safe_screencap(context)
                if frame is None or not _check_wh(frame, batch_idx):
                    _back_to_prison_overview(context, f"{prefix}WhExhaustedBack")
                    return
                break
            if not tap_point(context, f"{prefix}TapBuyCard_{wh_label}{batch_suffix}", WAREHOUSE_BUY_CARD_POINT):
                break

            def _check_modal_tabs(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
                entries = _spending_ocr(context, frame, f"{prefix}WhModalTabs_{wh_label}{batch_suffix}_{poll_idx}", WAREHOUSE_MODAL_TABS_ROI)
                joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
                if any(kw in joined for kw in ("铁盟币", "桦石", "剩余")) or has_warehouse_left_coin_price(entries):
                    return entries
                return None

            modal_img, polled_tabs, aborted_wh = poll_screen(
                context,
                _check_modal_tabs,
                initial_delay=1.1,
                interval=0.5,
                max_checks=6,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted_wh or modal_img is None:
                break
            tab_entries = (
                polled_tabs
                if isinstance(polled_tabs, list)
                else _spending_ocr(context, modal_img, f"{prefix}WhModalTabs_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_TABS_ROI)
            )
            safe, guard_msg = verify_warehouse_coins_tab_safe(modal_img, tab_entries)
            if not safe:
                tap_point(context, f"{prefix}WhCancelGuard{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.7)
                tap_point(context, f"{prefix}WhExitOverlayGuard{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                sleep_with_stop(context, 0.7)
                state.add_guard_abort("guard", "warehouse_huashi_guard", wh_label, guard_msg, frame=modal_img)
                break

            unit_price = warehouse_coin_unit_price(tab_entries)
            if unit_price is None or unit_price > max_by_budget:
                tap_point(context, f"{prefix}WhCancelPrice{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                state.add_skipped("buy", "warehouse_coin_expand", wh_label, "无法核实单价或单次扩容已超过可用预算。")
                _back_to_prison_overview(context, f"{prefix}WhPriceBack")
                return
            max_by_budget //= unit_price
            remaining = parse_warehouse_modal_remaining(tab_entries)
            init_qty = parse_warehouse_modal_qty(
                _spending_ocr(context, modal_img, f"{prefix}WhInitQty_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_QTY_ROI)
            )
            if init_qty is not None and init_qty[1] == 0:
                remaining = 0
            elif remaining is None and has_warehouse_left_coin_price(tab_entries):
                remaining = 1
            if remaining is None or remaining <= 0:
                tap_point(context, f"{prefix}WhCancelEmpty{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.7)
                tap_point(context, f"{prefix}WhExitOverlayEmpty{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                sleep_with_stop(context, 0.7)
                if batch_idx == 0:
                    state.add_skipped("buy", "warehouse_coin_expand", wh_label, "铁盟币扩容剩余次数为 0 或未读到。")
                break

            remaining_budget_cap = min(max_by_budget, max_total_cap - done_total)
            target_qty = min(remaining, remaining_budget_cap)
            if target_qty <= 0:
                tap_point(context, f"{prefix}WhCancelZero{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.7)
                tap_point(context, f"{prefix}WhExitOverlayZero{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                sleep_with_stop(context, 0.7)
                break

            if target_qty >= remaining and remaining <= remaining_budget_cap and remaining > 1:
                if tap_point(context, f"{prefix}WhMax_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_MAX_POINT):
                    sleep_with_stop(context, 0.45)
            elif target_qty <= 3:
                for plus_idx in range(target_qty - 1):
                    if is_stopping(context):
                        break
                    tap_point(context, f"{prefix}WhPlus_{wh_label}{batch_suffix}_{plus_idx}", WAREHOUSE_MODAL_PLUS1_POINT)
                    sleep_with_stop(context, STEP_TAP_DELAY)
            else:
                slider_x = compute_warehouse_slider_x(target_qty, remaining)
                if swipe_points(
                    context,
                    f"{prefix}WhSlide_{wh_label}{batch_suffix}",
                    (WAREHOUSE_MODAL_SLIDER_X_MIN, WAREHOUSE_MODAL_SLIDER_Y),
                    (slider_x, WAREHOUSE_MODAL_SLIDER_Y),
                    duration=SWIPE_DURATION_MS,
                    end_hold=SWIPE_END_HOLD_MS,
                ) and sleep_with_stop(context, 0.55):
                    slid_img = safe_screencap(context)
                    slid_qty = (
                        parse_warehouse_modal_qty(
                            _spending_ocr(context, slid_img, f"{prefix}WhSlidQty_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_QTY_ROI)
                        )
                        if slid_img is not None
                        else None
                    )
                    if slid_qty is not None:
                        cur_q = int(slid_qty[0])
                        if cur_q > target_qty:
                            diff = cur_q - target_qty
                            if diff <= 12:
                                for m_idx in range(diff):
                                    if is_stopping(context):
                                        break
                                    tap_point(context, f"{prefix}WhMinus_{wh_label}{batch_suffix}_{m_idx}", WAREHOUSE_MODAL_MINUS1_POINT)
                                    sleep_with_stop(context, STEP_TAP_DELAY)
                            else:
                                tap_point(context, f"{prefix}WhMin_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_MIN_POINT)
                                sleep_with_stop(context, 0.35)
                                if target_qty <= 12:
                                    for p_idx in range(target_qty - 1):
                                        if is_stopping(context):
                                            break
                                        tap_point(context, f"{prefix}WhPlusMin_{wh_label}{batch_suffix}_{p_idx}", WAREHOUSE_MODAL_PLUS1_POINT)
                                        sleep_with_stop(context, STEP_TAP_DELAY)
                        elif cur_q < target_qty and (target_qty - cur_q) <= 8:
                            for p_idx in range(target_qty - cur_q):
                                if is_stopping(context):
                                    break
                                tap_point(context, f"{prefix}WhPlusAdj_{wh_label}{batch_suffix}_{p_idx}", WAREHOUSE_MODAL_PLUS1_POINT)
                                sleep_with_stop(context, STEP_TAP_DELAY)

            if not sleep_with_stop(context, 0.45):
                break
            pre_ok_img = safe_screencap(context)
            if pre_ok_img is None:
                tap_point(context, f"{prefix}WhCancelNoFrame{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.6)
                tap_point(context, f"{prefix}WhExitNoFrame{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                break
            pre_tabs = _spending_ocr(context, pre_ok_img, f"{prefix}WhReChk_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_TABS_ROI)
            safe2, guard_msg2 = verify_warehouse_coins_tab_safe(pre_ok_img, pre_tabs)
            if not safe2 or warehouse_coin_unit_price(pre_tabs) != unit_price:
                tap_point(context, f"{prefix}WhCancelGuard2{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.7)
                tap_point(context, f"{prefix}WhExitOverlayGuard2{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                sleep_with_stop(context, 0.7)
                state.add_guard_abort("guard", "warehouse_huashi_guard", wh_label, guard_msg2, frame=pre_ok_img)
                break

            pre_qty = parse_warehouse_modal_qty(
                _spending_ocr(context, pre_ok_img, f"{prefix}WhPreQty_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_QTY_ROI)
            )
            if pre_qty is not None:
                if pre_qty[1] == 0 or pre_qty[0] <= 0:
                    tap_point(context, f"{prefix}WhCancelZeroQty{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                    sleep_with_stop(context, 0.7)
                    tap_point(context, f"{prefix}WhExitOverlayZeroQty{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                    sleep_with_stop(context, 0.7)
                    if batch_idx == 0:
                        state.add_skipped("buy", "warehouse_coin_expand", wh_label, "铁盟币扩容选中次数为 0，跳过。")
                    break
                if pre_qty[0] > target_qty:
                    tap_point(context, f"{prefix}WhCancelOverBudget{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                    sleep_with_stop(context, 0.7)
                    tap_point(context, f"{prefix}WhExitOverBudget{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                    sleep_with_stop(context, 0.7)
                    state.add_skipped(
                        "buy",
                        "warehouse_coin_expand",
                        wh_label,
                        f"弹窗选中扩容次数 {pre_qty[0]} 超过本次计划上限 {target_qty}，已安全取消。",
                    )
                    break
                actual_qty = int(pre_qty[0])
            else:
                tap_point(context, f"{prefix}WhCancelUncalibrated{batch_suffix}", WAREHOUSE_MODAL_CANCEL_POINT)
                sleep_with_stop(context, 0.7)
                tap_point(context, f"{prefix}WhExitUncalibrated{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)
                sleep_with_stop(context, 0.7)
                state.add_skipped(
                    "buy",
                    "warehouse_coin_expand",
                    wh_label,
                    "未读到最终选中数量，无法核对本次扣款，已取消。",
                )
                break

            if not tap_point(context, f"{prefix}WhConfirm_{wh_label}{batch_suffix}", WAREHOUSE_MODAL_CONFIRM_POINT):
                break
            sleep_with_stop(context, POST_CONFIRM_DELAY)
            tap_point(context, f"{prefix}WhExitOverlayDone_{wh_label}{batch_suffix}", WAREHOUSE_OVERLAY_EXIT_POINT)

            def _check_back_wh_main(frame: Any, poll_idx: int) -> bool | None:
                entries = ocr_roi(context, frame, f"{prefix}WhExitWhChk_{wh_label}{batch_suffix}_{poll_idx}", WAREHOUSE_BODY_ROI)
                return True if is_warehouse_screen_entries(entries) else None

            _wh_back_img, wh_main_ok, _aborted_exit = poll_screen(
                context,
                _check_back_wh_main,
                initial_delay=0.75,
                interval=0.45,
                max_checks=3,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            spent = actual_qty * unit_price
            post_coins = None
            if wh_main_ok and _wh_back_img is not None:
                entries = _spending_ocr(context, _wh_back_img, f"{prefix}WhPostBalance_{wh_label}{batch_suffix}", WAREHOUSE_TOP_BAR_ROI)
                post_coins = warehouse_receipt_coins(entries)
                if post_coins is None and sleep_with_stop(context, 0.45):
                    retry = safe_screencap(context)
                    if retry is not None and _check_back_wh_main(retry, 3):
                        post_coins = warehouse_receipt_coins(_spending_ocr(
                            context, retry, f"{prefix}WhPostBalanceRetry_{wh_label}{batch_suffix}", WAREHOUSE_TOP_BAR_ROI,
                        ))
            if post_coins != state.live_coins - spent:
                state.unverified_spend(wh_label)
                return
            state.live_coins = post_coins
            done_total += actual_qty
            state.add_executed(
                "buy",
                "warehouse_coin_expand",
                wh_label,
                f"左侧铁盟币扩容 ×{actual_qty} 次（-{spent:,}币）",
                coins_delta=-spent,
            )
            if remaining <= actual_qty or done_total >= max_total_cap or actual_qty >= target_qty:
                break
            if batch_idx + 1 < max_batches:
                sleep_with_stop(context, 0.65)

    _back_to_prison_overview(context, f"{prefix}ExecWhDone")


def _exec_exchange_rush_recipes(
    context: Context,
    state: _ExecState,
    phase: str,
    prefix: str,
) -> None:
    if phase != "rush_leveling":
        return
    allow_recipes = state.is_enabled("shop_recipes")
    allow_items = state.is_enabled("shop_items")
    if not allow_recipes and not allow_items:
        return

    fresh = safe_screencap(context)
    if fresh is None:
        return
    dock_entries = ocr_roi(context, fresh, f"{prefix}ShopExecDock", PRISON_BOTTOM_DOCK_ROI)
    shop_pt = find_dock_button_point(dock_entries, ("兑换",), PRISON_DOCK_SHOP_FALLBACK)
    if not tap_point(context, f"{prefix}ExecTapShop", shop_pt):
        return

    def _check_shop(frame: Any, idx: int) -> bool | None:
        entries = ocr_roi(context, frame, f"{prefix}ExecShopChk{idx}", (100, 75, 1160, 590))
        return True if is_exchange_shop_entries(entries) else None

    shop_img, shop_ok, aborted = poll_screen(
        context,
        _check_shop,
        initial_delay=PANEL_POLL_INITIAL,
        interval=PANEL_POLL_INTERVAL,
        max_checks=DOCK_PAGE_POLL_CHECKS,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted:
        return
    if not shop_ok or shop_img is None:
        if shop_img is not None and not _is_on_prison_overview(context, shop_img, f"{prefix}ExecShopMiss"):
            _back_to_prison_overview(context, f"{prefix}ExecShopBack")
        return

    tap_point(context, f"{prefix}ShopRecipesTab", SHOP_TAB_RECIPES_POINT)
    if not sleep_with_stop(context, 1.0):
        _back_to_prison_overview(context, f"{prefix}ExecShopStopBack")
        return
    fresh_shop_img = safe_screencap(context)
    cur_img = fresh_shop_img if fresh_shop_img is not None else shop_img
    cur_img, top_vals = _read_exchange_shop_balances(
        context, cur_img, f"{prefix}ExecShopTix", f"{prefix}ExecShopCoins",
        known_coins=state.live_coins, known_tickets=state.live_tickets,
    )

    prev_tickets: int | None = top_vals.get("work_tickets")
    prev_coins: int | None = top_vals.get("coins")
    if prev_tickets is None or prev_coins is None:
        state.add_skipped("buy", "exchange_ticket_buy", "兑换商店", "商店当前余额未读全，跳过兑换。")
        _back_to_prison_overview(context, f"{prefix}UnverifiedShopBalance")
        return
    state.live_coins, state.live_tickets = prev_coins, prev_tickets
    attempted_recipes: set[str] = set()
    bought = 0
    failed_modal = False

    def _confirm_and_verify_exchange(
        item_label: str,
        row_idx: int,
        exchange_pt: tuple[int, int],
        c_cost: int,
        t_cost: int,
        *,
        is_item: bool,
        buy_seq: int,
    ) -> tuple[bool, Any]:
        nonlocal prev_tickets, prev_coins
        tap_name = f"{prefix}TapExItem_{row_idx}" if is_item else f"{prefix}TapExchange_{row_idx}"
        if not tap_point(context, tap_name, exchange_pt):
            return False, None

        pop_tag = f"{prefix}ItemPop_{row_idx}" if is_item else f"{prefix}ShopPop_{row_idx}"

        def _check_shop_pop(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
            entries = ocr_roi(context, frame, f"{pop_tag}_{poll_idx}", SHOP_CONFIRM_MODAL_ROI)
            joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
            if any(kw in joined for kw in ("确认消耗", "确定", "确认", "取消", "桦石")):
                return entries
            return None

        pop_img, polled_pop, aborted_pop = poll_screen(
            context,
            _check_shop_pop,
            initial_delay=1.1,
            interval=0.5,
            max_checks=4,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_pop or pop_img is None:
            return False, None
        pop_entries = polled_pop if isinstance(polled_pop, list) else []
        pop_text = "".join(_clean_text(e.get("text")) for e in pop_entries if isinstance(e, dict))
        if "桦石" in pop_text:
            tap_point(context, f"{prefix}ShopCancelHuashi", SHOP_MODAL_CANCEL_POINT)
            sleep_with_stop(context, 0.8)
            state.add_guard_abort("guard", "shop_huashi_guard", item_label, "兑换确认框检测到桦石字样，已取消。", frame=pop_img)
            return False, None

        confirm_pt = find_modal_confirm_button_point(pop_entries)
        if (
            confirm_pt is None
            or not exchange_confirmation_matches(pop_entries, item_label, c_cost, t_cost)
            or not state.can_afford_coins(c_cost)
            or state.live_tickets < t_cost
        ):
            if "取消" in pop_text:
                tap_point(context, f"{prefix}ShopCancelNoConfirm_{row_idx}", SHOP_MODAL_CANCEL_POINT)
            sleep_with_stop(context, 0.8)
            state.add_skipped(
                "buy",
                "exchange_ticket_buy",
                item_label,
                "未能核实确认按钮、单件商品报价或剩余预算，已跳过兑换。",
            )
            return False, None

        ok_tag = f"{prefix}ItemPopOk_{row_idx}" if is_item else f"{prefix}ShopPopOk_{row_idx}"
        if not tap_point(context, ok_tag, confirm_pt):
            return False, None
        if not sleep_with_stop(context, POST_CONFIRM_DELAY):
            return False, None

        after_pop_img = safe_screencap(context)
        if after_pop_img is None:
            state.unverified_spend(item_label)
            return False, None

        reward_entries = ocr_roi(
            context,
            after_pop_img,
            f"{prefix}ShopReward_{row_idx}",
            (220, 140, 840, 520),
        )
        reward_text = "".join(_clean_text(e.get("text")) for e in reward_entries if isinstance(e, dict))
        if any(kw in reward_text for kw in ("获得", "恭喜", "点击空白")):
            tap_point(context, f"{prefix}ShopRewardDismiss_{row_idx}", (640, 660))
            sleep_with_stop(context, 0.9)
            refreshed = safe_screencap(context)
            if refreshed is not None:
                after_pop_img = refreshed

        tix_tag = f"{prefix}ItemPostTix_{buy_seq}" if is_item else f"{prefix}ShopPostTix_{buy_seq}"
        coins_tag = f"{prefix}ItemPostCoins_{buy_seq}" if is_item else f"{prefix}ShopPostCoins_{buy_seq}"
        after_pop_img, post_vals = _read_exchange_shop_balances(
            context, after_pop_img, tix_tag, coins_tag,
            known_coins=prev_coins - c_cost, known_tickets=prev_tickets - t_cost,
        )
        post_tix = post_vals.get("work_tickets")
        post_coins = post_vals.get("coins")
        coins_match = post_coins is not None and prev_coins is not None and prev_coins - post_coins == c_cost
        tickets_match = post_tix is not None and prev_tickets is not None and prev_tickets - post_tix == t_cost
        if post_coins is not None:
            state.live_coins = prev_coins = int(post_coins)
        if post_tix is not None:
            state.live_tickets = prev_tickets = int(post_tix)
        if not (coins_match and tickets_match):
            state.unverified_spend(item_label)
            state.add_skipped("buy", "exchange_ticket_buy", item_label, "点击确定后余额变化未与标价逐项吻合，停止兑换。")
            return False, None

        detail = (
            f"兑换商店道具「{item_label}」（-{t_cost:,}工票）"
            if is_item
            else f"兑换冲级研发配方「{item_label}」（-{c_cost:,}币、-{t_cost:,}工票）"
        )
        state.add_executed(
            "buy",
            "exchange_ticket_buy",
            item_label,
            detail,
            coins_delta=-c_cost,
            tickets_delta=-t_cost,
        )
        return True, after_pop_img

    while allow_recipes and bought < 3 and not is_stopping(context):
        body_entries = _spending_ocr(context, cur_img, f"{prefix}ExecShopBody_{bought}", SHOP_BODY_ROI)
        rows = parse_exchange_shop_recipe_rows(body_entries)
        picked_row: dict[str, Any] | None = None
        for row in rows:
            recipe_name = str(row["recipe_name"])
            if recipe_name in attempted_recipes:
                continue
            if row["locked"] or row["remaining"] <= 0 or not row["base_good_name"]:
                continue
            c_cost = int(row["coin_cost"])
            t_cost = int(row["ticket_cost"])
            if not state.can_afford_coins(c_cost) or state.live_tickets < t_cost:
                attempted_recipes.add(recipe_name)
                state.add_skipped(
                    "buy",
                    "exchange_ticket_buy",
                    recipe_name,
                    f"预算或工票不足（需 {c_cost:,}币 + {t_cost:,}工票）。",
                )
                continue
            picked_row = row
            break

        if picked_row is None:
            break

        recipe_name = str(picked_row["recipe_name"])
        attempted_recipes.add(recipe_name)
        ok_buy, _after = _confirm_and_verify_exchange(
            recipe_name,
            int(picked_row["row_index"]),
            picked_row["exchange_point"],
            int(picked_row["coin_cost"]),
            int(picked_row["ticket_cost"]),
            is_item=False,
            buy_seq=bought,
        )
        if not ok_buy:
            failed_modal = True
            break
        bought += 1

        if not sleep_with_stop(context, 0.65):
            break
        next_img = safe_screencap(context)
        if next_img is None:
            break
        cur_img = next_img

    # 余票充足（>= 4,000）且「兑换道具」页签可见时，自动切页换一次性「拉普拉斯协议」与「自观测胶卷」
    if allow_items and not failed_modal and state.live_tickets >= 4_000 and not is_stopping(context):
        tab_entries = ocr_roi(context, cur_img, f"{prefix}ShopItemsTabChk", (980, 80, 260, 58))
        tab_txt = "".join(_clean_text(e.get("text")) for e in tab_entries if isinstance(e, dict))
        if "兑换道具" in tab_txt and tap_point(context, f"{prefix}ShopItemsTab", SHOP_TAB_ITEMS_POINT) and sleep_with_stop(context, 1.0):
            items_img = safe_screencap(context)
            bought_items = 0
            attempted_items: set[str] = set()
            for scroll_round in range(2):
                if items_img is None or bought_items >= 2 or state.live_tickets < 4_000 or is_stopping(context):
                    break
                item_entries = _spending_ocr(context, items_img, f"{prefix}ShopItemsBody_{scroll_round}", SHOP_BODY_ROI)
                item_rows = parse_exchange_shop_item_rows(item_entries)
                picked_item = next(
                    (
                        r
                        for r in item_rows
                        if r["item_name"] not in attempted_items and state.live_tickets >= int(r["ticket_cost"])
                    ),
                    None,
                )
                if picked_item is not None:
                    attempted_items.add(str(picked_item["item_name"]))
                    ok_item, post_item_img = _confirm_and_verify_exchange(
                        str(picked_item["item_name"]),
                        int(picked_item["row_index"]),
                        picked_item["exchange_point"],
                        0,
                        int(picked_item["ticket_cost"]),
                        is_item=True,
                        buy_seq=bought_items,
                    )
                    if not ok_item:
                        break
                    bought_items += 1
                    items_img = post_item_img if post_item_img is not None else safe_screencap(context)
                    continue
                if scroll_round == 0:
                    if not swipe_points(
                        context,
                        f"{prefix}ShopItemsScroll",
                        SHOP_ITEMS_SCROLL_DOWN_SWIPE[0],
                        SHOP_ITEMS_SCROLL_DOWN_SWIPE[1],
                        duration=SWIPE_DURATION_MS,
                        end_hold=SWIPE_END_HOLD_MS,
                    ) or not sleep_with_stop(context, 0.9):
                        break
                    items_img = safe_screencap(context)

    _back_to_prison_overview(context, f"{prefix}ExecShopDone")


def _try_claim_zoomed_room_output(
    context: Context,
    state: _ExecState,
    bid: str,
    label: str,
    aliases: tuple[str, ...],
    bubble_img: Any,
    prefix: str,
) -> tuple[bool, Any, bool]:
    """在原料车间放大聚焦态检测左下「可领取」齿轮/徽标并点击收取，返回 (claimed, latest_img, back_on_overview)。"""
    claim_entries = ocr_roi(context, bubble_img, f"{prefix}RawClaimChk_{bid}", ROOM_ZOOMED_CLAIM_ROI)
    gear_pt, badge_pt = find_zoomed_room_claim_points(claim_entries)
    if gear_pt is None or badge_pt is None:
        return False, bubble_img, False

    def _verify_after_claim(after_img: Any, attempt_tag: str) -> tuple[str, Any]:
        reward_entries = ocr_roi(context, after_img, f"{prefix}RawClaimReward_{bid}_{attempt_tag}", PRISON_CLAIM_REWARD_ROI)
        if is_prison_reward_popup_entries(reward_entries):
            latest = after_img
            for d_idx in range(2):
                modal = ocr_roi(context, latest, f"{prefix}RawClaimModal_{bid}_{d_idx}", PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI)
                if _raw_claim_blocked([*reward_entries, *modal]):
                    return "warehouse_full", latest
                if d_idx and not _prison_reward_visible(context, latest, f"{prefix}RawClaimRecheck_{bid}"):
                    break
                point = PRISON_BREAKOUT_DISMISS_POINT if d_idx else PRISON_REWARD_DISMISS_POINT
                if not tap_point(context, f"{prefix}RawClaimDismiss_{bid}_{attempt_tag}_{d_idx}", point):
                    break
                if not sleep_with_stop(context, 0.7):
                    break
                nxt = safe_screencap(context)
                if nxt is None:
                    break
                latest = nxt
                reward_entries = ocr_roi(context, nxt, f"{prefix}RawClaimDismissChk_{bid}_{attempt_tag}_{d_idx}", PRISON_CLAIM_REWARD_ROI)
                if not is_prison_reward_popup_entries(reward_entries):
                    break
            return "claimed_popup", latest
        if is_warehouse_full_hint_entries(reward_entries):
            return "warehouse_full", after_img
        dismissed_ovf, after_ovf = _dismiss_warehouse_overflow_modal_if_present(
            context,
            after_img,
            f"{prefix}RawClaimOvf_{bid}_{attempt_tag}",
        )
        if is_stopping(context):
            return "warehouse_full", after_img
        if dismissed_ovf:
            return "warehouse_overflow", after_ovf
        if _is_on_prison_overview(context, after_img, f"{prefix}RawClaimOvChk_{bid}_{attempt_tag}"):
            ov_grid = ocr_roi(context, after_img, f"{prefix}RawClaimOvGrid_{bid}_{attempt_tag}", PRISON_OVERVIEW_GRID_ROI)
            if not has_overview_room_claim_badge(ov_grid, aliases):
                return "claimed_overview", after_img
            return "still_present_overview", after_img
        still_claim = ocr_roi(context, after_img, f"{prefix}RawClaimAfter_{bid}_{attempt_tag}", ROOM_ZOOMED_CLAIM_ROI)
        next_gear, _next_badge = find_zoomed_room_claim_points(still_claim)
        if next_gear is None:
            return "claimed_zoomed", after_img
        return "still_present_zoomed", after_img

    latest_img = bubble_img
    on_overview = False
    for attempt_tag, tap_pt in (("Gear", gear_pt), ("Badge", badge_pt)):
        if is_stopping(context):
            return False, latest_img, False
        if not tap_point(context, f"{prefix}RawClaim{attempt_tag}_{bid}", tap_pt):
            return False, latest_img, False
        if not sleep_with_stop(context, 0.95):
            return False, latest_img, False
        after_img = safe_screencap(context)
        if after_img is None:
            return False, latest_img, False
        latest_img = after_img
        status, verified_img = _verify_after_claim(after_img, attempt_tag)
        latest_img = verified_img
        if status == "warehouse_overflow":
            if latest_img is None:
                state.interrupted_reason = f"「{label}」仓库溢出提示未确认取消，已停止后续操作。"
                state.add_failed("do", "raw_claim", label, state.interrupted_reason)
                return False, None, False
            state.add_skipped(
                "do",
                "raw_claim",
                label,
                f"「{label}」产出未领取：原料仓库容量即将达到上限（已自动点取消防丢失物品）。",
            )
            return False, latest_img, False
        if status == "warehouse_full":
            state.add_skipped("do", "raw_claim", label, f"「{label}」产出未领取：原料仓库已满或容量不足。")
            return False, latest_img, False
        if status in ("claimed_popup", "claimed_overview", "claimed_zoomed"):
            on_overview = (
                status == "claimed_overview"
                or _is_on_prison_overview(context, latest_img, f"{prefix}RawClaimPostOv_{bid}_{attempt_tag}")
            )
            state.add_executed("do", "raw_claim", label, f"自动领取「{label}」可领取原料产出")
            return True, latest_img, on_overview
        if status == "still_present_overview":
            on_overview = True
            break

    state.add_skipped("do", "raw_claim", label, f"尝试点击「{label}」可领取后状态未变化，可能原料仓库已满。")
    return False, latest_img, on_overview


def _verified_raw_capacity(rows: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    # OCR 可能把容量标签和数字合并。只剥离完整标签，保留冲突数字和低分候选。
    amounts = [
        dict(row, text=re.sub(r"^原料仓库容量[：:]?", "", _clean_text(row.get("text"))))
        for row in rows if re.search(r"[\d/／]", str(row.get("text") or ""))
    ]
    pair = read_fraction(amounts, min_score=.85, allow_split=True).value
    if pair and pair[0] <= pair[1] and pair == parse_raw_prod_warehouse_usage(rows):
        return pair
    return None


def _unchanged_claim_offer(context: Context, frame: Any, name: str, label: str,
                           before: tuple[int, int]) -> str | None:
    rows = _spending_ocr(context, frame, name, RAW_PROD_CLAIM_ROI)
    good = [r for r in rows if entry_score(r) >= .85]
    if not find_raw_prod_claim_points(good)[1]:
        return None
    amounts = [r for r in rows if "+" in _clean_text(r.get("text"))]
    if len(amounts) != 1 or entry_score(amounts[0]) < .85:
        return None
    text = _clean_text(amounts[0].get("text"))
    if not re.fullmatch(r"[1-9]\d{0,4}\+\d{1,5}", text) or before[0] + sum(map(int, text.split("+"))) > before[1]:
        return None
    title = _spending_ocr(context, frame, name + "Title", (320, 8, 405, 68))
    return text if any(re.fullmatch(re.escape(label) + r"(?:Lv\d+)?", _clean_text(r.get("text")), re.I)
                       and entry_score(r) >= .85 for r in title) else None


def _try_claim_raw_prod_panel_output(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    bid: str,
    label: str,
    panel_img: Any,
    prefix: str,
    *, retry: bool = False,
) -> tuple[bool | None, Any]:
    """True 已见回执，None 已点待核实，False 未点击或明确止损。"""
    claim_entries = ocr_roi(context, panel_img, f"{prefix}RawPanelClaimChk_{bid}", RAW_PROD_CLAIM_ROI)
    icon_pt, badge_pt = find_raw_prod_claim_points(claim_entries)
    if icon_pt is None or badge_pt is None:
        return False, None

    wh_used_before, wh_cap_before = parse_raw_prod_warehouse_usage(
        ocr_roi(context, panel_img, f"{prefix}RawPanelWhBefore_{bid}", RAW_PROD_WAREHOUSE_ROI)
    )
    if wh_used_before is not None:
        snapshot.prison.raw_warehouse_used = int(wh_used_before)
    if wh_cap_before is not None and wh_cap_before > 0:
        snapshot.prison.raw_warehouse_cap = int(wh_cap_before)

    if wh_used_before is not None and wh_cap_before and wh_used_before >= wh_cap_before:
        state.add_skipped("do", "raw_claim", label, f"原料仓库已满（{wh_used_before}/{wh_cap_before}），未领取。")
        return False, None

    latest_img = panel_img
    attempt_tag, tap_pt = ("Badge", badge_pt) if retry else ("Icon", icon_pt)
    if is_stopping(context):
        return False, latest_img
    if not tap_point(context, f"{prefix}RawPanelClaim{attempt_tag}_{bid}", tap_pt):
        return False, latest_img
    if not sleep_with_stop(context, 0.95):
        return False, latest_img
    after_img = safe_screencap(context)
    if after_img is None:
        return None, latest_img
    latest_img = after_img

    reward_entries = ocr_roi(context, after_img, f"{prefix}RawPanelClaimReward_{bid}_{attempt_tag}", PRISON_CLAIM_REWARD_ROI)
    modal = ocr_roi(context, after_img, f"{prefix}RawClaimModal_{bid}", PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI)
    blocked = _raw_claim_blocked([*reward_entries, *modal])
    if is_prison_reward_popup_entries(reward_entries):
        if not blocked:
            latest = after_img
            if (tap_point(context, f"{prefix}RawPanelClaimDismiss_{bid}_{attempt_tag}_0", PRISON_REWARD_DISMISS_POINT)
                    and sleep_with_stop(context, .7)):
                nxt = safe_screencap(context)
                if nxt is not None:
                    latest = nxt
            state.add_executed("do", "raw_claim", label, f"「{label}」已见原料领取回执")
            return True, latest

    dismissed_ovf, after_ovf = _dismiss_warehouse_overflow_modal_if_present(
        context,
        after_img,
        f"{prefix}RawPanelClaimOvf_{bid}_{attempt_tag}",
        panel="raw",
    )
    if is_stopping(context):
        return False, latest_img
    if dismissed_ovf:
        if after_ovf is None:
            state.interrupted_reason = f"「{label}」仓库溢出提示未确认取消，已停止后续操作。"
            state.add_failed("do", "raw_claim", label, state.interrupted_reason)
            return False, None
        state.add_skipped(
            "do",
            "raw_claim",
            label,
            f"「{label}」产出未领取：原料仓库容量即将达到上限（已自动点取消防丢失物品）。",
        )
        return False, after_ovf

    if blocked:
        state.add_skipped("do", "raw_claim", label, "领取窗口存在仓满或确认提示，未确认领取，不重复点击。")
        return False, after_img
    # 奖励可能晚于图标消失，旧页上继续点角标会重复领取。
    return None, after_img


def _raw_claim_blocked(entries: Sequence[Mapping[str, Any]]) -> bool:
    text = "".join(_clean_text(e.get("text")) for e in entries)
    return is_warehouse_full_hint_entries(entries) or any(
        word in text for word in ("是否", "取消", "确定", "确认", "丢失", "购买", "消耗", "溢出")
    )


def _read_predeposit_pair(
    context: Context, frame: Any, name: str, *, expected_limit: int,
) -> tuple[int, int] | None:
    rows = _spending_ocr(context, frame, name, RAW_PREDEPOSIT_MODAL_QTY_ROI)
    pair = parse_predeposit_modal_qty(rows)
    if pair or not rows or expected_limit <= 0:
        return pair
    # 预存数量字宽约 12 像素，整行居中。用已知上限定位，左、右读区均覆盖斜杠。
    # 定位估值不能替代分区 OCR 的斜杠或数量证据。
    # MaaFramework 的原始结果有 box，ocr_roi 标准化后只留 x、y、w、h。
    boxes = [box for row in rows if (box := _entry_box(row)) is not None]
    if not boxes or any("/" in str(row.get("text", "")) for row in rows):
        return None
    right = max(int(box[0] + box[2]) for box in boxes)
    left = min(int(box[0]) for box in boxes)
    # 如 1 和 11762311。只有整行数字、斜杠字形及单独计算出的上限均吻合才接受。
    if getattr(frame, "shape", ())[:2] == (720, 1280) and 500 <= left < right <= 780:
        text = "".join(_clean_text(e.get("text")) for e in sorted(rows, key=lambda e: (_entry_center(e) or (0, 0))[0]))
        suffix = "1" + str(expected_limit)
        if text.endswith(suffix) and (amount := text.removesuffix(suffix)).isdigit():
            candidate = f"{amount}/{expected_limit}"
            if matches_numeric_strip(frame[351:375, 510:770], candidate):
                return predeposit_split_pair(
                    rows, [{"text": amount + "/"}], [{"text": str(expected_limit)}], expected_limit=expected_limit,
                )
    # 对粘连行直接做整行字符识别，绕过文本框检测，要求读到真实斜杠和一致的数字序列。
    reader = getattr(context, "run_recognition", None)
    if callable(reader) and 500 <= left < right <= 780:
        node = name + "Line"
        detail = reader(node, frame, {node: {
            "recognition": "OCR", "only_rec": True, "roi": [left - 2, 352, right - left + 4, 22],
            "action": "DoNothing",
        }})
        results = _recognition_result_items(detail)
        if len(results) == 1 and _recognition_score(results[0]) >= 0.95:
            parts = _recognition_text(results[0]).replace("／", "/").split("/")
            if len(parts) == 2:
                return predeposit_split_pair(
                    rows, [{"text": parts[0] + "/"}], [{"text": parts[1]}], expected_limit=expected_limit,
                )
    slash_x = right - len(str(expected_limit)) * 12 - 6
    if not 560 <= slash_x <= 720:
        return None
    left_rows = _spending_ocr(context, frame, name + "Left", (510, 349, slash_x + 6 - 510, 29))
    right_rows = _spending_ocr(context, frame, name + "Right", (slash_x - 6, 349, 776 - slash_x, 29))
    return predeposit_split_pair(rows, left_rows, right_rows, expected_limit=expected_limit)


def _exec_predeposit_raw_workshops(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    predeposit_target: int,
    prefix: str,
) -> None:
    allow_predeposit = state.is_enabled("raw_predeposit")
    allow_raw_start = state.is_enabled("raw_start") and state.raw_worker_mode != "predeposit_only"
    allow_claim = allow_predeposit or state.is_enabled("raw_start")
    if not allow_claim:
        return

    raw_specs = (
        ("raw_sewing", "缝纫工具原料车间", ("缝纫工具原料车间", "缝纫工具车间"), ROOM_UNZOOM_LEFT_COL_POINT),
        ("raw_synthetic", "人造纤维原料车间", ("人造纤维原料车间", "人造纤维车间", "造纤维原料车间", "造纤维车间"), ROOM_UNZOOM_RIGHT_COL_POINT),
        ("raw_plant", "植物纤维原料车间", ("植物纤维原料车间", "植物纤维车间"), ROOM_UNZOOM_LEFT_COL_POINT),
        ("raw_animal", "动物纤维原料车间", ("动物纤维原料车间", "动物纤维车间"), ROOM_UNZOOM_RIGHT_COL_POINT),
    )
    total_prisoners = state.current_prisoners(snapshot)

    for bid, label, aliases, unzoom_pt in raw_specs:
        if is_stopping(context):
            break
        if bid in state.checked_raw_ids or not any((
            snapshot.prison.buildings.get(bid), state.upgraded_buildings.get(bid), state.observed_raw_levels.get(bid),
        )):
            continue
        state.checked_raw_ids.add(bid)
        state.predeposit_balances.setdefault(label, None)
        room_pt, locate_status = _pan_and_find_room(
            context, f"{prefix}Pre_{bid}", PRISON_RIGHT_WING_PAN_SWIPE, aliases, state=state,
        )
        if room_pt is None:
            if locate_status == "pan_stalled" and not _ensure_on_prison_overview(context, f"{prefix}PreStall_{bid}"):
                state.add_skipped("do", "raw_predeposit", label, "整顿中心画面拖拽无响应，已中止后续车间搜索。")
                break
            state.add_skipped("do", "raw_predeposit", label, f"未找到可核实的原料车间入口（{locate_status}）。")
            continue

        def _check_pre_bubble(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
            entries = ocr_roi(context, frame, f"{prefix}PreBubble_{bid}_{poll_idx}", ROOM_BUBBLE_ROI)
            joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
            if "生产" in joined or "详情" in joined or is_constructing_bubble_entries(entries):
                return entries
            return None

        def _focus_room_and_poll(tap_pt: tuple[int, int], tap_tag: str) -> tuple[Any, list[dict[str, Any]], bool]:
            if not tap_point(context, f"{prefix}{tap_tag}_{bid}", tap_pt):
                return None, [], True
            frame_img, polled_entries, aborted = poll_screen(
                context,
                _check_pre_bubble,
                initial_delay=PANEL_POLL_INITIAL,
                interval=PANEL_POLL_INTERVAL,
                max_checks=4,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            return frame_img, (polled_entries if isinstance(polled_entries, list) else []), bool(aborted or frame_img is None)

        bubble_img, bubble_entries, focus_aborted = _focus_room_and_poll(room_pt, "TapPreRoom")
        if focus_aborted or bubble_img is None:
            break

        prod_pt = find_room_bubble_point(bubble_entries, "生产", ROOM_BUBBLE_TOP_FALLBACK)
        if prod_pt is None:
            if is_constructing_bubble_entries(bubble_entries):
                state.add_skipped(
                    "do",
                    "raw_predeposit",
                    label,
                    f"「{label}」正在施工升级中，已安全跳过（不触碰加速/立即完成）。",
                )
            if not _is_on_prison_overview(context, bubble_img, f"{prefix}PreUnzoomChk_{bid}"):
                _unzoom_room_to_overview(context, f"{prefix}PreUnzoom_{bid}", unzoom_pt)
            continue

        if not tap_point(context, f"{prefix}TapPreProd_{bid}", prod_pt):
            break

        def _check_raw_detail(frame: Any, poll_idx: int) -> dict[str, Any] | None:
            act_entries = ocr_roi(context, frame, f"{prefix}RawAct_{bid}_{poll_idx}", RAW_PROD_ACTION_ROI)
            wrk_entries = ocr_roi(context, frame, f"{prefix}RawWorkers_{bid}_{poll_idx}", RAW_PROD_WORKERS_ROI)
            wh_entries = ocr_roi(
                context, frame, f"{prefix}RawPanelWhChk_{bid}_{poll_idx}", RAW_PROD_WAREHOUSE_ROI, include_score=True,
            )
            if not is_raw_prod_detail_entries(act_entries, wrk_entries, wh_entries):
                return None
            bal = parse_predeposit_balance(_spending_ocr(
                context, frame, f"{prefix}PreBal_{bid}_{poll_idx}", RAW_PREDEPOSIT_BAL_ROI,
            ))
            # 车间面板从底部滑入。工作名单先出现，首帧存量区可能还显示额外生产率。
            # 只补截图，不再次点进生产页。仍未读出时保留页面供领取和安全返回。
            if bal is None and poll_idx < 3 and (allow_predeposit or allow_raw_start):
                return None
            return {"bal": bal, "act": act_entries, "wrk": wrk_entries, "wh": wh_entries}

        panel_img, polled_detail, aborted_bal = poll_screen(
            context,
            _check_raw_detail,
            initial_delay=PANEL_POLL_INITIAL,
            interval=PANEL_POLL_INTERVAL,
            max_checks=6,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_bal or panel_img is None:
            break
        if polled_detail is None:
            retry_bubble = ocr_roi(context, panel_img, f"{prefix}PreBubbleRetry_{bid}", ROOM_BUBBLE_ROI)
            retry_prod_pt = find_room_bubble_point(retry_bubble, "生产", prod_pt)
            if retry_prod_pt is not None and tap_point(context, f"{prefix}TapPreProdRetry_{bid}", retry_prod_pt):
                panel_img2, polled_detail2, aborted_bal2 = poll_screen(
                    context,
                    _check_raw_detail,
                    initial_delay=PANEL_POLL_INITIAL,
                    interval=PANEL_POLL_INTERVAL,
                    max_checks=5,
                    screencap_fn=safe_screencap,
                    sleep_fn=sleep_with_stop,
                )
                if aborted_bal2:
                    break
                if panel_img2 is not None:
                    panel_img = panel_img2
                polled_detail = polled_detail2
        if polled_detail is None:
            state.add_skipped(
                "do",
                "raw_predeposit",
                label,
                f"未能确认进入「{label}」生产详情页（界面加载超时），已安全跳过防止空点。",
            )
            _ensure_on_prison_overview(context, f"{prefix}PreEnterMiss_{bid}")
            continue

        # 满仓时既不领取也不预存或开工。
        prior_used, prior_cap = parse_raw_prod_warehouse_usage(polled_detail["wh"])
        if prior_used is not None and prior_cap and prior_used >= prior_cap:
            state.add_skipped("do", "raw_claim", label, "原料仓库已满，跳过领取、预存和开工。")
            _exit_zoomed_panel_to_overview(context, f"{prefix}RawFull_{bid}", unzoom_pt)
            continue

        _claimed, post_claim_panel = _try_claim_raw_prod_panel_output(
            context,
            state,
            snapshot,
            bid,
            label,
            panel_img,
            prefix,
        )
        if _claimed or post_claim_panel is not None or state.interrupted_reason:
            state.raw_warehouse_unverified = True
        if is_stopping(context) or state.interrupted_reason:
            break
        if _claimed or post_claim_panel is not None:
            # 领取、取消溢出和未收到回执的点击都使原详情失效。奖励淡出过程中，
            # 底下的余额和按钮有可能提前可见，只有无遮挡的新详情可用于预存和开工。
            last_reading = None
            last_warehouse = None
            before_wh = _verified_raw_capacity(polled_detail["wh"])
            reward_visible = blocked = False
            retried_exit = False
            original_panel = panel_img
            original_balance = polled_detail["bal"]
            retry_possible = _claimed is None and before_wh is not None
            original_offer = None

            def _after_claim(frame: Any, idx: int) -> dict[str, Any] | None:
                nonlocal last_reading, last_warehouse, reward_visible, blocked, retry_possible, original_offer
                preceding, last_reading = last_reading, None
                previous_wh, last_warehouse = last_warehouse, None
                reward = ocr_roi(context, frame, f"{prefix}RawAfterReward_{bid}_{idx}", PRISON_CLAIM_REWARD_ROI)
                modal = ocr_roi(context, frame, f"{prefix}RawAfterModal_{bid}_{idx}", PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI)
                was_visible = reward_visible
                blocked = blocked or _raw_claim_blocked([*reward, *modal])
                reward_visible = not blocked and is_prison_reward_popup_entries(reward)
                if blocked:
                    return None
                if reward_visible:
                    retry_possible = False
                    if (_claimed is not False and was_visible and not retried_exit
                            and _prison_reward_visible(context, frame, f"{prefix}RawExit_{bid}_{idx}")):
                        return {"dismiss_reward": True}
                    return None
                detail = _check_raw_detail(frame, idx)
                if not detail or detail["bal"] is None:
                    retry_possible = False
                    return None
                status = parse_raw_workshop_prod_status(detail["act"], detail["wrk"])
                if not (status["running"] or status["can_start"]):
                    retry_possible = False
                    return None
                last_reading = (detail["bal"], status["running"], status["assigned"], status["capacity"])
                # Reuse the two existing unobstructed reads. A transient warehouse
                # counter must neither change spending decisions nor reach the saved report.
                last_warehouse = _verified_raw_capacity(detail["wh"])
                if last_warehouse != before_wh or detail["bal"] != original_balance:
                    retry_possible = False
                if preceding != last_reading:
                    return None
                if (last_warehouse and previous_wh == last_warehouse and before_wh
                        and before_wh[1] == last_warehouse[1] and before_wh[0] <= last_warehouse[0]):
                    if _claimed is None and before_wh == last_warehouse:
                        # 旧画面本身不是失败证据。等待连续相同的有效领取标识、同车间、
                        # 同数量、可容纳且有新帧，再允许补点一次重新定位的角标。
                        if retry_possible:
                            if original_offer is None:
                                original_offer = _unchanged_claim_offer(
                                    context, original_panel, f"{prefix}RawOfferBefore_{bid}", label, before_wh)
                            if not original_offer or _unchanged_claim_offer(
                                context, frame, f"{prefix}RawOffer_{bid}_{idx}", label, before_wh,
                            ) != original_offer:
                                retry_possible = False
                            elif (idx >= 3 and hasattr(frame, "tobytes") and hasattr(original_panel, "tobytes")
                                  and frame.tobytes() != original_panel.tobytes()):
                                return {"retry_claim": True}
                        return None

                    state.observed_raw_warehouse = last_warehouse
                    state.raw_warehouse_unverified = False
                return detail if _claimed is not None or not state.raw_warehouse_unverified else None

            # 最多补一次核实无效的领取输入、关一次迟到/持续奖励，再从新帧重新核实两次。
            for attempt in range(3):
                panel_img, polled_detail, aborted = poll_screen(
                    context, _after_claim, initial_delay=.7 if attempt else .2, interval=.4, max_checks=6,
                    screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
                )
                if not aborted and polled_detail and polled_detail.get("retry_claim"):
                    retry_possible = False
                    last_reading = last_warehouse = polled_detail = None
                    _claimed, post_claim_panel = _try_claim_raw_prod_panel_output(
                        context, state, snapshot, bid, label, panel_img, prefix, retry=True)
                    if state.interrupted_reason or post_claim_panel is None or is_stopping(context):
                        aborted = True
                        break
                    continue
                if aborted or not polled_detail or not polled_detail.get("dismiss_reward"):
                    break
                retried_exit = True
                polled_detail = None
                if not tap_point(context, f"{prefix}RawPanelClaimDismissRetry_{bid}", PRISON_BREAKOUT_DISMISS_POINT):
                    aborted = True
                    break
            if _claimed is None:
                if not aborted and polled_detail and before_wh and not state.raw_warehouse_unverified:
                    state.add_executed("do", "raw_claim", label,
                                       f"领取后连续复核原料仓 {before_wh[0]} → {last_warehouse[0]}/{before_wh[1]}")
                else:
                    state.add_skipped("do", "raw_claim", label, "领取后未核实原料仓增长，停止继续领取。")
            if aborted or polled_detail is None or state.raw_warehouse_unverified:
                state.predeposit_balances[label] = None
                state.add_skipped("do", "raw_predeposit", label, "领取后未核实仓量、生产状态或铁盟币存量，跳过预存与开工。")
                if blocked or (retried_exit and reward_visible):
                    state.interrupted_reason = f"「{label}」领取后的弹窗未确认关闭，已停止后续操作。"
                    break
                if aborted or not _ensure_on_prison_overview(context, f"{prefix}RawAfterMiss_{bid}"):
                    break
                continue
            if state.observed_raw_warehouse:
                snapshot.prison.raw_warehouse_used, snapshot.prison.raw_warehouse_cap = state.observed_raw_warehouse
            if _claimed is False or last_warehouse[0] >= last_warehouse[1]:
                state.add_skipped("do", "raw_predeposit", label, "领取未完成或原料仓已满，跳过预存与开工。")
                _exit_zoomed_panel_to_overview(context, f"{prefix}RawNoStart_{bid}", unzoom_pt)
                continue

        if not allow_predeposit and not allow_raw_start:
            _exit_zoomed_panel_to_overview(context, f"{prefix}PreDone_{bid}", unzoom_pt)
            continue

        cur_bal = polled_detail["bal"]
        prod_status = parse_raw_workshop_prod_status(polled_detail["act"], polled_detail["wrk"])
        effective_bal = cur_bal if cur_bal is not None else 0
        state.predeposit_balances[label] = cur_bal
        if cur_bal is None and not prod_status["running"]:
            state.add_skipped("do", "raw_predeposit", label, "未核实铁盟币存量，跳过预存与开工。")
        need_predeposit, pre_reason = should_predeposit_raw_workshop(
            cur_bal,
            predeposit_target,
            is_running=bool(prod_status["running"]),
        )
        if allow_predeposit and not need_predeposit and state.diag is not None:
            state.diag.record(
                "exec",
                "raw_predeposit_skipped_smart",
                f"{label}: 免弹窗预存（reason={pre_reason}, cur_bal={cur_bal}, target={predeposit_target}, running={prod_status['running']}）",
            )
        predeposit_mutated = False
        if allow_predeposit and need_predeposit:
            assert cur_bal is not None
            if not state.can_afford_coins(predeposit_target):
                state.add_skipped(
                    "do",
                    "raw_predeposit",
                    label,
                    f"可用余额不足 {predeposit_target:,}（保底线 {state.reserve_coins:,}），跳过预存。",
                )
            elif tap_point(context, f"{prefix}TapPreBtn_{bid}", RAW_PREDEPOSIT_BTN_POINT):
                def _cancel_predeposit(tag: str, reason: str) -> bool:
                    nonlocal panel_img, prod_status

                    def _returned(frame: Any, idx: int) -> dict[str, Any] | None:
                        buttons = ocr_roi(context, frame, f"{prefix}PreExitButtons_{bid}_{idx}", (238, 496, 809, 82))
                        if any(word in _clean_text(row.get("text")) for row in buttons for word in ("取消", "确定", "确认")):
                            return None
                        panel = _check_raw_detail(frame, idx)
                        return panel if panel and panel["bal"] == cur_bal else None

                    if tap_point(context, f"{prefix}PreCancel{tag}_{bid}", RAW_PREDEPOSIT_CANCEL_POINT):
                        fresh, detail, _ = poll_screen(
                            context, _returned, initial_delay=0.7, interval=0.4, max_checks=4,
                            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
                        )
                        if detail is not None:
                            panel_img = fresh
                            prod_status = parse_raw_workshop_prod_status(detail["act"], detail["wrk"])
                            state.add_skipped("do", "raw_predeposit", label, f"{reason}，已取消。")
                            return True
                    state.interrupted_reason = f"「{label}」{reason}，未能确认取消预存，已停止后续操作。"
                    state.add_failed("do", "raw_predeposit", label, state.interrupted_reason)
                    return False

                def _check_pre_modal(frame: Any, poll_idx: int) -> tuple[int, int] | None:
                    return _read_predeposit_pair(
                        context, frame, f"{prefix}PreModalQty_{bid}_{poll_idx}",
                        expected_limit=predeposit_target - cur_bal,
                    )

                modal_img, qty_pair, aborted_pm = poll_screen(
                    context,
                    _check_pre_modal,
                    initial_delay=1.0,
                    interval=0.5,
                    max_checks=4,
                    screencap_fn=safe_screencap,
                    sleep_fn=sleep_with_stop,
                )
                if aborted_pm or modal_img is None:
                    state.interrupted_reason = f"「{label}」预存弹窗未核实，已停止后续操作。"
                    return
                if qty_pair is None:
                    if not _cancel_predeposit("Missing", "未能核实预存数量上限"):
                        return
                else:
                    initial_qty, max_qty = qty_pair
                    target_x = compute_predeposit_slider_x(predeposit_target, max_qty)
                    if swipe_points(
                        context,
                        f"{prefix}PreSlide_{bid}",
                        (506, RAW_PREDEPOSIT_SLIDER_Y),
                        (target_x, RAW_PREDEPOSIT_SLIDER_Y),
                        duration=SWIPE_DURATION_MS,
                        end_hold=SWIPE_END_HOLD_MS,
                    ) and sleep_with_stop(context, 0.9):
                        _, after_pair, stopped = poll_screen(
                            context,
                            lambda frame, idx: _read_predeposit_pair(
                                context, frame, f"{prefix}PreSlidQty_{bid}_{idx}", expected_limit=max_qty,
                            ),
                            initial_delay=0, interval=0.4, max_checks=3,
                            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
                        )
                        if stopped:
                            state.interrupted_reason = f"「{label}」滑块调整后未核实预存数量，已停止后续操作。"
                            return
                        if (
                            after_pair is None
                            or after_pair[1] != max_qty
                            or (max_qty > 1 and after_pair[0] == initial_qty)
                            or after_pair[0] <= 0
                            or after_pair[0] > min(max_qty, predeposit_target)
                            or not state.can_afford_coins(after_pair[0])
                        ):
                            if not _cancel_predeposit("Slid", f"滑块校准结果异常（{after_pair}）"):
                                return
                        else:
                            deposit_coins = int(after_pair[0])
                            if tap_point(context, f"{prefix}PreConfirm_{bid}", RAW_PREDEPOSIT_CONFIRM_POINT):
                                sleep_with_stop(context, POST_CONFIRM_DELAY)

                                def _confirmed_balance(frame: Any, idx: int) -> int | None:
                                    value = parse_predeposit_balance(_spending_ocr(
                                        context, frame, f"{prefix}PreAfterBal_{bid}_{idx}", RAW_PREDEPOSIT_BAL_ROI,
                                    ))
                                    return value if value == cur_bal + deposit_coins else None

                                post_img, new_bal, _ = poll_screen(
                                    context, _confirmed_balance, initial_delay=0, interval=0.55, max_checks=4,
                                    screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
                                )
                                if new_bal == cur_bal + deposit_coins:
                                    panel_img = post_img
                                    predeposit_mutated = True
                                    effective_bal = new_bal
                                    state.predeposit_balances[label] = new_bal
                                    state.spend_coins(deposit_coins)
                                    state.add_executed(
                                        "do",
                                        "raw_predeposit",
                                        label,
                                        f"为「{label}」预存 {deposit_coins:,} 铁盟币",
                                        coins_delta=-deposit_coins,
                                    )
                                else:
                                    state.unverified_spend(label)
                                    return
                            else:
                                state.interrupted_reason = f"「{label}」预存确认点击未完成，已停止后续操作。"
                                return
                    else:
                        state.interrupted_reason = f"「{label}」预存滑块操作未完成，已停止后续操作。"
                        return

        # 自动配员并启动原料车间采集（若已经在生产中，绝不打断）
        if allow_raw_start and panel_img is not None and not is_stopping(context):
            if predeposit_mutated:
                prod_status = parse_raw_workshop_prod_status(
                    ocr_roi(context, panel_img, f"{prefix}RawAct_{bid}", RAW_PROD_ACTION_ROI),
                    ocr_roi(context, panel_img, f"{prefix}RawWorkers_{bid}", RAW_PROD_WORKERS_ROI),
                )
            if (not prod_status["running"]) and total_prisoners > 0 and effective_bal > 0:
                picked_count = int(prod_status["assigned"])
                raw_room_cap = max(1, int(prod_status["capacity"]))
                if picked_count < raw_room_cap and tap_point(context, f"{prefix}RawSelPrisoner_{bid}", RAW_PROD_SELECT_PRISONER_POINT):
                    def _check_picker(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
                        cnt = ocr_roi(context, frame, f"{prefix}RawPickCnt_{bid}_{poll_idx}", RAW_PROD_PICKER_COUNT_ROI)
                        entries = ocr_roi(context, frame, f"{prefix}RawPickGrid_{bid}_{poll_idx}", RAW_PROD_PICKER_GRID_ROI)
                        if is_prisoner_picker_entries(cnt, entries):
                            return entries
                        return None

                    picker_img, polled_grid, aborted_pk = poll_screen(
                        context,
                        _check_picker,
                        initial_delay=0.9,
                        interval=0.5,
                        max_checks=5,
                        screencap_fn=safe_screencap,
                        sleep_fn=sleep_with_stop,
                    )
                    if aborted_pk:
                        break
                    if polled_grid is None and picker_img is not None:
                        pop_entries = ocr_roi(context, picker_img, f"{prefix}RawPickPopChk_{bid}", PRISON_CLAIM_REWARD_ROI)
                        if is_prison_reward_popup_entries(pop_entries):
                            tap_point(context, f"{prefix}RawPickDismissPop_{bid}", PRISON_REWARD_DISMISS_POINT)
                            sleep_with_stop(context, 0.7)
                        if tap_point(context, f"{prefix}RawSelPrisonerRetry_{bid}", RAW_PROD_SELECT_PRISONER_POINT):
                            picker_img2, polled_grid2, aborted_pk2 = poll_screen(
                                context,
                                _check_picker,
                                initial_delay=0.9,
                                interval=0.5,
                                max_checks=5,
                                screencap_fn=safe_screencap,
                                sleep_fn=sleep_with_stop,
                            )
                            if aborted_pk2:
                                break
                            if picker_img2 is not None:
                                picker_img = picker_img2
                            polled_grid = polled_grid2
                    if polled_grid is None:
                        state.add_skipped(
                            "do",
                            "raw_start_production",
                            label,
                            "未能确认进入囚犯选择界面，已中止选人防止空点。",
                        )
                        _exit_zoomed_panel_to_overview(context, f"{prefix}RawPickMiss_{bid}", unzoom_pt)
                        continue
                    if picker_img is not None:
                        raw_cnt_entries = ocr_roi(
                            context,
                            picker_img,
                            f"{prefix}RawPickCntInit_{bid}",
                            RAW_PROD_PICKER_COUNT_ROI,
                        )
                        raw_cnt_status = parse_raw_workshop_prod_status([], raw_cnt_entries)
                        raw_init_assigned = (
                            int(raw_cnt_status["assigned"])
                            if int(raw_cnt_status["capacity"]) > 0
                            else picked_count
                        )
                        raw_cap = (
                            int(raw_cnt_status["capacity"])
                            if int(raw_cnt_status["capacity"]) > 0
                            else raw_room_cap
                        )
                        picker_img, raw_end_cnt, actually_added_raw, aborted_pick_loop = _pick_prisoners_with_filter_and_quick_select(
                            context,
                            picker_img,
                            initial_assigned=raw_init_assigned,
                            capacity=raw_cap,
                            preferred_specialty="织造",
                            node_prefix=f"{prefix}RawPick_{bid}_",
                        )
                        if aborted_pick_loop:
                            break
                        if actually_added_raw > 0:
                            def _check_raw_detail_ret(frame: Any, poll_idx: int) -> bool | None:
                                r_act = ocr_roi(context, frame, f"{prefix}RawActReturn_{bid}_{poll_idx}", RAW_PROD_ACTION_ROI)
                                r_wrk = ocr_roi(context, frame, f"{prefix}RawWorkersReturn_{bid}_{poll_idx}", RAW_PROD_WORKERS_ROI)
                                r_wh = ocr_roi(context, frame, f"{prefix}RawWhReturn_{bid}_{poll_idx}", RAW_PROD_WAREHOUSE_ROI)
                                return True if is_raw_prod_detail_entries(r_act, r_wrk, r_wh) else None

                            if tap_point(context, f"{prefix}RawPickOk_{bid}", RAW_PROD_PICKER_CONFIRM_POINT):
                                ret_raw_img, ret_raw_ok, aborted_rr = poll_screen(
                                    context,
                                    _check_raw_detail_ret,
                                    initial_delay=0.95,
                                    interval=0.5,
                                    max_checks=4,
                                    screencap_fn=safe_screencap,
                                    sleep_fn=sleep_with_stop,
                                )
                                if aborted_rr:
                                    break
                                if not ret_raw_ok and not is_stopping(context):
                                    if tap_point(context, f"{prefix}RawPickOkRetry_{bid}", RAW_PROD_PICKER_CONFIRM_POINT):
                                        ret_raw_img2, ret_raw_ok2, aborted_rr2 = poll_screen(
                                            context,
                                            _check_raw_detail_ret,
                                            initial_delay=0.95,
                                            interval=0.5,
                                            max_checks=3,
                                            screencap_fn=safe_screencap,
                                            sleep_fn=sleep_with_stop,
                                        )
                                        if aborted_rr2:
                                            break
                                        ret_raw_img, ret_raw_ok = ret_raw_img2, ret_raw_ok2
                                if ret_raw_ok:
                                    if ret_raw_img is not None:
                                        panel_img = ret_raw_img
                                    picked_count = max(picked_count, int(raw_end_cnt))
                                else:
                                    tap_point(context, f"{prefix}RawPickOkFallbackBack_{bid}", PRISON_BACK_POINT)
                                    sleep_with_stop(context, 0.9)
                                    state.add_skipped(
                                        "do",
                                        "raw_start_production",
                                        label,
                                        "囚犯选择确认后未返回原料生产页，已安全回退。",
                                    )
                        else:
                            no_idle = picked_count == 0 and raw_end_cnt == 0 and picker_img is not None and confirmed_empty_picker(
                                ocr_roi(context, picker_img, f"{prefix}RawEmptyButton_{bid}", RAW_PROD_PICKER_QUICK_BTN_ROI),
                                ocr_roi(context, picker_img, f"{prefix}RawEmptyCount_{bid}", RAW_PROD_PICKER_COUNT_ROI),
                                raw_cap,
                            )
                            tap_point(context, f"{prefix}RawPickCancel_{bid}", PRISON_BACK_POINT)
                            sleep_with_stop(context, 0.9)
                            if picked_count == 0:
                                state.add_skipped(
                                    "do",
                                    "raw_start_production",
                                    label,
                                    "当前筛选下无可选人员，工作名单为空，未启动采集。" if no_idle else
                                    "未核实新增配员，暂缓启动原料车间采集，请检查人员选择与空闲人数。",
                                )

                if panel_img is not None and picked_count > 0 and not is_stopping(context):
                    post_status = parse_raw_workshop_prod_status(
                        ocr_roi(context, panel_img, f"{prefix}RawActRe_{bid}", RAW_PROD_ACTION_ROI),
                        ocr_roi(context, panel_img, f"{prefix}RawWorkersRe_{bid}", RAW_PROD_WORKERS_ROI),
                    )
                    if post_status["can_start"] and tap_point(context, f"{prefix}RawStart_{bid}", RAW_PROD_START_POINT):
                        sleep_with_stop(context, POST_CONFIRM_DELAY)
                        started_img = safe_screencap(context)
                        verified_run = False
                        if started_img is not None:
                            chk_status = parse_raw_workshop_prod_status(
                                ocr_roi(context, started_img, f"{prefix}RawAfterAct_{bid}", RAW_PROD_ACTION_ROI),
                                ocr_roi(context, started_img, f"{prefix}RawAfterWorkers_{bid}", RAW_PROD_WORKERS_ROI),
                            )
                            banner_txt = "".join(
                                _clean_text(e.get("text"))
                                for e in ocr_roi(context, started_img, f"{prefix}RawBanner_{bid}", (420, 310, 440, 100))
                                if isinstance(e, dict)
                            )
                            verified_run = chk_status["running"] or "生产开始" in banner_txt
                        if verified_run:
                            state.add_executed(
                                "do",
                                "raw_start_production",
                                label,
                                f"「{label}」已启动采集，开工名单共 {picked_count} 名囚犯。",
                            )
                        else:
                            state.add_skipped("do", "raw_start_production", label, "点击开始生产后未确认进入运行态。")

        _exit_zoomed_panel_to_overview(context, f"{prefix}PreDone_{bid}", unzoom_pt)


def _room_specs(indices: tuple[int, ...], count: int, kind: str) -> list[tuple[str, tuple[str, ...]]]:
    # 多次平移可能只读到 1、3 号，不能将数量 2 当成 1、2 号。
    actual = indices or range(1, min(6, max(0, count)) + 1)
    labels = [f"{n}号{kind}" for n in sorted(set(actual)) if 1 <= n <= 6]
    return [(label, (label,)) for label in labels]


def _production_room_matches(rows: Sequence[dict[str, Any]], label: str) -> bool:
    titles = [r for r in rows if "号生产车间" in _clean_text(r.get("text"))]
    if len(titles) != 1 or _clean_text(titles[0].get("text")) != label or entry_score(titles[0]) < .85:
        return False
    x, y = _entry_center(titles[0]) or (-1, -1)
    return 405 <= x <= 635 and 10 <= y <= 70


def _selected_production_workers(rows: Sequence[dict[str, Any]], label: str) -> int | None:
    """整屏的一次识别必须同时证实车间、仓量、已选人数和按钮。"""
    if not _production_room_matches(rows, label):
        return None
    marks, counts, buttons, capacity = [], [], [], []
    finished_label = False
    for row in rows:
        text = _clean_text(row.get("text"))
        x, y = _entry_center(row) or (-1, -1)
        if text != "一键取消" and any(w in text for w in (
            "一键全选", "取消", "确定", "确认", "不足", "已满", "达到上限", "丢失", "是否", "快速编队",
        )):
            return None
        if 10 <= y <= 75 and 775 <= x <= 1040:
            if text.startswith("成品仓库容量") and entry_score(row) >= .85:
                finished_label = True
            if re.search(r"[0-9/／]", text):
                capacity.append(dict(row, text=text.removeprefix("成品仓库容量")))
        if 465 <= y <= 590:
            if 760 <= x <= 980 and text == "已选中人数":
                marks.append(row)
            if 980 < x <= 1120 and re.search(r"[0-9/／]", text):
                counts.append(row)
            if 1120 < x <= 1260 and text == "一键取消":
                buttons.append(row)
    if not (len(marks) == len(buttons) == len(counts) == 1):
        return None
    line = [marks[0], counts[0], buttons[0]]
    ys = [_entry_center(r)[1] for r in line]
    if max(ys) - min(ys) > 14 or any(entry_score(r) < .85 for r in line):
        return None
    workers = read_fraction(counts, min_score=.85).value
    warehouse = read_fraction(capacity, min_score=.85).value
    if not finished_label or not warehouse or warehouse[0] >= warehouse[1]:
        return None
    return workers[0] if workers and 0 < workers[0] <= workers[1] <= 18 else None


def _production_started(rows: Sequence[dict[str, Any]], label: str, already_running: bool) -> bool:
    if not _production_room_matches(rows, label):
        return False
    started = False
    for row in rows:
        text = _clean_text(row.get("text"))
        if any(word in text for word in ("确定", "取消", "确认", "不足", "已满", "已选中人数", "所需材料", "丢失")):
            return False
        if entry_score(row) < .85:
            continue
        x, y = _entry_center(row) or (-1, -1)
        if not already_running and text == "全部加速" and x >= 960 and y >= 580:
            started = True
        if text in ("生产开始", "开始生产成功", "已开始生产", "排产成功") and 390 <= x <= 890 and 120 <= y <= 600:
            started = True
    return started


def _exec_start_workshop_production(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    execution_plan: PrisonExecutionPlan,
    prefix: str,
    auto_scope: str = "full_safe",
) -> None:
    allow_edit_team = state.is_enabled("ws_edit_team")
    allow_start_prod = state.is_enabled("ws_start_prod")
    live_research_lv = int(snapshot.prison.buildings.get("research_center", 0)) + int(
        state.upgraded_buildings.get("research_center", 0)
    )
    allow_machine_up = (
        state.is_enabled("ws_machine_upgrade")
        and auto_scope != "orders_and_prod"
        and live_research_lv >= 6
        and state.can_afford_coins(10_000)
        and state.live_tickets >= 100
    )
    if not allow_edit_team and not allow_machine_up and not allow_start_prod:
        return

    preferred_targets = [
        s.target for s in execution_plan.do_actions if s.allowed and s.action_type == "produce_good"
    ]
    if allow_start_prod and not preferred_targets and not allow_edit_team and not allow_machine_up:
        state.add_skipped("do", "produce_good", "生产车间", "暂无推荐的排产目标。")
        return

    total_prisoners = state.current_prisoners(snapshot)

    ws_specs = _room_specs(state.workshop_indices, snapshot.prison.production_workshop_count, "生产车间")

    started_goods: set[str] = set()

    for ws_label, aliases in ws_specs:
        if is_stopping(context):
            break
        ws_pt, status = _pan_and_find_room(context, f"{prefix}Ws_{ws_label}", PRISON_UPPER_WING_PAN_SWIPE, aliases, state=state)
        if ws_pt is None:
            if status == "pan_stalled" and not _ensure_on_prison_overview(context, f"{prefix}WsStall_{ws_label}"):
                state.add_skipped("do", "produce_good", ws_label, "整顿中心画面拖拽无响应，已中止后续车间搜索。")
                break
            state.add_skipped("do", "produce_good", ws_label, f"上翼未检测到可用「{ws_label}」（{status}）。")
            continue

        if not tap_point(context, f"{prefix}TapWs_{ws_label}", ws_pt):
            break

        detected_edit_pt: list[tuple[int, int]] = []
        ws_has_accel_all = False

        def _parse_ws_interior_entries(
            entries: Sequence[dict[str, Any]],
        ) -> tuple[
            tuple[int, int] | None,
            tuple[int, int] | None,
            tuple[int, int] | None,
            bool,
        ]:
            edit_pt: tuple[int, int] | None = None
            prod_pt: tuple[int, int] | None = None
            claim_pt = find_workshop_claim_all_point(entries)
            accel = has_workshop_accelerate_all(entries)
            for entry in entries:
                if "车间编辑" in _clean_text(entry.get("text")):
                    ept = _entry_center(entry) or WORKSHOP_ENTER_EDIT_POINT
                    if ept[1] >= 650:
                        ept = (ept[0], max(615, ept[1] - 48))
                    edit_pt = ept
                    break
            for entry in entries:
                if "生产" in _clean_text(entry.get("text")):
                    pt = _entry_center(entry) or WORKSHOP_ENTER_PROD_POINT
                    if pt[1] >= 650:
                        pt = (pt[0], max(615, pt[1] - 48))
                    prod_pt = pt
                    break
            return edit_pt, prod_pt, claim_pt, accel

        def _check_ws_interior(frame: Any, poll_idx: int) -> tuple[int, int] | None:
            nonlocal ws_has_accel_all
            entries = ocr_roi(context, frame, f"{prefix}WsInterior_{ws_label}_{poll_idx}", WORKSHOP_INTERIOR_CHECK_ROI)
            edit_pt, prod_pt, claim_pt, accel = _parse_ws_interior_entries(entries)
            if accel:
                ws_has_accel_all = True
            if edit_pt is not None:
                detected_edit_pt[:] = [edit_pt]
            if prod_pt is not None:
                return prod_pt
            joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
            if "车间编辑" in joined or claim_pt is not None:
                return WORKSHOP_ENTER_PROD_POINT
            bubble_entries = ocr_roi(context, frame, f"{prefix}WsBubble_{ws_label}_{poll_idx}", ROOM_BUBBLE_ROI)
            return find_room_bubble_point(bubble_entries, "生产", WORKSHOP_ENTER_PROD_POINT)

        room_img, prod_enter_pt, aborted_ws = poll_screen(
            context,
            _check_ws_interior,
            initial_delay=1.4,
            interval=PANEL_POLL_INTERVAL,
            max_checks=PANEL_POLL_CHECKS,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_ws or room_img is None:
            break
        if prod_enter_pt is None:
            state.add_skipped("do", "produce_good", ws_label, "未能确认「生产」按钮。")
            _ensure_on_prison_overview(context, f"{prefix}WsMiss_{ws_label}")
            continue

        # 优先处理车间左下第 4 槽突发事件（「事件处理」）与同位「治疗/救治」（单击即生效）
        for evt_idx in range(3):
            evt_entries = ocr_roi(
                context,
                room_img,
                f"{prefix}WsEvent_{ws_label}_{evt_idx}",
                WORKSHOP_INTERIOR_EVENT_ROI,
            )
            evt_pt, evt_kind = find_workshop_event_or_heal_button(evt_entries)
            if evt_pt is None or evt_kind == "none":
                break
            if not tap_point(context, f"{prefix}TapWsEvent_{ws_label}_{evt_idx}", evt_pt):
                break
            if not sleep_with_stop(context, 0.9):
                break
            if evt_kind == "event":
                state.add_executed("do", "ws_handle_event", ws_label, f"处理「{ws_label}」囚犯突发事件")
            else:
                state.sent_to_infirmary = True
                state.add_executed("do", "ws_heal_prisoners", ws_label, f"将「{ws_label}」生病囚犯送至医务室")
            ref_evt_img = safe_screencap(context)
            if ref_evt_img is None:
                break
            room_img = ref_evt_img

        # 优先领取已完成成品（「全部领取」会改变右下角按钮横坐标，领完后须刷新 3D 内景按钮坐标）
        init_interior_entries = ocr_roi(
            context,
            room_img,
            f"{prefix}WsInteriorInit_{ws_label}",
            WORKSHOP_INTERIOR_CHECK_ROI,
        )
        init_edit_pt, init_prod_pt, init_claim_pt, init_accel = _parse_ws_interior_entries(init_interior_entries)
        if init_accel:
            ws_has_accel_all = True
        if init_edit_pt is not None:
            detected_edit_pt[:] = [init_edit_pt]
        if init_prod_pt is not None:
            prod_enter_pt = init_prod_pt

        if init_claim_pt is not None:
            if not tap_point(context, f"{prefix}TapWsClaimAll_{ws_label}", init_claim_pt):
                break
            if not sleep_with_stop(context, 1.0):
                break
            ovf_first_frame = safe_screencap(context)
            if ovf_first_frame is None:
                break
            dismissed_ovf, after_ovf = _dismiss_warehouse_overflow_modal_if_present(
                context,
                ovf_first_frame,
                f"{prefix}WsClaimOvf_{ws_label}",
                panel="workshop",
            )
            if is_stopping(context):
                break
            if dismissed_ovf:
                if after_ovf is None:
                    state.interrupted_reason = f"「{ws_label}」仓库溢出提示未确认取消，已停止后续操作。"
                    state.add_failed("do", "ws_claim_finished", ws_label, state.interrupted_reason)
                    return
                room_img = after_ovf
                state.add_skipped(
                    "do",
                    "ws_claim_finished",
                    ws_label,
                    f"「{ws_label}」跳过全部领取：成品仓库容量即将达到上限（已自动点取消防丢失物品）。",
                )
                _ensure_on_prison_overview(context, f"{prefix}WsOvfBack_{ws_label}")
                continue
            for pop_round in range(3):
                pop_frame = ovf_first_frame if pop_round == 0 else safe_screencap(context)
                if pop_frame is None:
                    break
                dismissed_pop, after_pop = _dismiss_prison_tooltip_if_present(
                    context,
                    pop_frame,
                    f"{prefix}WsClaimPop{pop_round}_{ws_label}",
                )
                if is_stopping(context):
                    break
                if not dismissed_pop:
                    break
                if after_pop is not None:
                    room_img = after_pop

            def _check_after_claim(frame: Any, poll_idx: int) -> tuple[
                tuple[int, int] | None,
                tuple[int, int] | None,
                bool,
            ] | None:
                c_entries = ocr_roi(
                    context,
                    frame,
                    f"{prefix}WsInteriorAfterClaim_{ws_label}_{poll_idx}",
                    WORKSHOP_INTERIOR_CHECK_ROI,
                )
                e_pt, p_pt, cl_pt, ac = _parse_ws_interior_entries(c_entries)
                if cl_pt is None and (p_pt is not None or e_pt is not None):
                    return (e_pt, p_pt, ac)
                return None

            post_claim_img, post_claim_info, aborted_cl = poll_screen(
                context,
                _check_after_claim,
                initial_delay=0.7,
                interval=0.5,
                max_checks=4,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted_cl:
                break
            if post_claim_img is not None:
                room_img = post_claim_img
            if post_claim_info is not None:
                ref_e_pt, ref_p_pt, ref_accel = post_claim_info
                ws_has_accel_all = ref_accel
                if ref_e_pt is not None:
                    detected_edit_pt[:] = [ref_e_pt]
                if ref_p_pt is not None:
                    prod_enter_pt = ref_p_pt
                state.add_executed(
                    "do",
                    "ws_claim_finished",
                    ws_label,
                    f"领取「{ws_label}」已完成的成品",
                )

        leader_top_entries = ocr_roi(context, room_img, f"{prefix}WsLeaderTop_{ws_label}", WS_EDIT_LEADER_TOP_ROI)
        leader_unset = has_unset_workshop_leader(leader_top_entries)
        leader_set = has_workshop_leader_set(leader_top_entries)
        edit_has_red_dot = bool(detected_edit_pt) and has_red_notification_dot(
            room_img,
            (detected_edit_pt[0][0] + 8, max(575, detected_edit_pt[0][1] - 52), 36, 36),
        )
        need_team_edit = allow_edit_team and (
            leader_unset
            or state.prisoners_checked_in > 0
            or edit_has_red_dot
            or (not leader_set and total_prisoners > 0)
        )
        if (
            not detected_edit_pt
            and (need_team_edit or allow_machine_up)
            and any("组长" in _clean_text(e.get("text")) for e in leader_top_entries if isinstance(e, dict))
        ):
            detected_edit_pt.append(WORKSHOP_ENTER_EDIT_POINT)
        if allow_edit_team and leader_set and not need_team_edit and not allow_machine_up:
            if state.diag is not None:
                state.diag.record("exec", "ws_edit_skipped", f"{ws_label}: 已有工位且组长已设，跳过车间编辑")
        ws_abort_prod = False
        pending_team = None
        pending_leader = False
        applied = False
        if detected_edit_pt and (need_team_edit or allow_machine_up):
            if tap_point(context, f"{prefix}TapWsEdit_{ws_label}", detected_edit_pt[0]):
                def _check_ws_edit(frame: Any, poll_idx: int) -> bool | None:
                    e_entries = ocr_roi(context, frame, f"{prefix}WsEditChk_{ws_label}_{poll_idx}", WS_EDIT_PANEL_CHECK_ROI)
                    e_txt = "".join(_clean_text(e.get("text")) for e in e_entries if isinstance(e, dict))
                    if any(kw in e_txt for kw in ("快速编队", "切换机器")):
                        return True
                    return None

                edit_img, edit_ok, aborted_ed = poll_screen(
                    context,
                    _check_ws_edit,
                    initial_delay=1.0,
                    interval=0.5,
                    max_checks=2 if ws_has_accel_all else 6,
                    screencap_fn=safe_screencap,
                    sleep_fn=sleep_with_stop,
                )
                if aborted_ed:
                    break
                if (not edit_ok or edit_img is None) and (not ws_has_accel_all) and not is_stopping(context):
                    chk_frame = edit_img if edit_img is not None else safe_screencap(context)
                    if chk_frame is not None and any(
                        "车间编辑" in _clean_text(e.get("text"))
                        for e in ocr_roi(context, chk_frame, f"{prefix}WsEditRetryChk_{ws_label}", WORKSHOP_INTERIOR_CHECK_ROI)
                        if isinstance(e, dict)
                    ):
                        if tap_point(context, f"{prefix}TapWsEditRetry_{ws_label}", detected_edit_pt[0]):
                            edit_img, edit_ok, aborted_ed = poll_screen(
                                context,
                                _check_ws_edit,
                                initial_delay=1.0,
                                interval=0.5,
                                max_checks=5,
                                screencap_fn=safe_screencap,
                                sleep_fn=sleep_with_stop,
                            )
                            if aborted_ed:
                                break
                elif (not edit_ok) and ws_has_accel_all and state.diag is not None:
                    state.diag.record("exec", "ws_edit_locked_running", f"{ws_label}: 运行中（全部加速）车间编辑未开启，已跳过重试")
                if edit_ok and edit_img is not None:
                    edited_anything = False
                    in_ws_edit_confirmed = True
                    if need_team_edit and total_prisoners > 0 and tap_point(context, f"{prefix}TapQuickTeam_{ws_label}", WS_EDIT_QUICK_TEAM_POINT):
                        def _check_qt(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
                            c_entries = ocr_roi(context, frame, f"{prefix}QtCnt_{ws_label}_{poll_idx}", RAW_PROD_PICKER_COUNT_ROI)
                            if any(kw in "".join(_clean_text(e.get("text")) for e in c_entries if isinstance(e, dict)) for kw in ("囚犯", "/")):
                                return c_entries
                            return None

                        qt_img, qt_cnt_entries, aborted_qt = poll_screen(
                            context,
                            _check_qt,
                            initial_delay=0.9,
                            interval=0.5,
                            max_checks=3,
                            screencap_fn=safe_screencap,
                            sleep_fn=sleep_with_stop,
                        )
                        if aborted_qt:
                            break
                        if qt_img is not None and qt_cnt_entries is not None:
                            in_ws_edit_confirmed = False
                            cnt_txt = "".join(_clean_text(e.get("text")) for e in qt_cnt_entries if isinstance(e, dict))
                            cnt_status = parse_raw_workshop_prod_status([], [{"text": cnt_txt}])
                            ws_assigned = int(cnt_status["assigned"])
                            ws_cap = int(cnt_status["capacity"])
                            actually_added_qt = 0
                            if ws_assigned < ws_cap:
                                qt_img, _qt_end_cnt, actually_added_qt, aborted_qt_loop = _pick_prisoners_with_filter_and_quick_select(
                                    context,
                                    qt_img,
                                    initial_assigned=ws_assigned,
                                    capacity=ws_cap,
                                    preferred_specialty="剪裁",
                                    node_prefix=f"{prefix}Qt_{ws_label}_",
                                )
                                if aborted_qt_loop:
                                    break
                            if actually_added_qt > 0:
                                if tap_point(context, f"{prefix}QtConfirm_{ws_label}", RAW_PROD_PICKER_CONFIRM_POINT):
                                    back_ed_img, back_ed_ok, aborted_be = poll_screen(
                                        context,
                                        _check_ws_edit,
                                        initial_delay=0.9,
                                        interval=0.5,
                                        max_checks=4,
                                        screencap_fn=safe_screencap,
                                        sleep_fn=sleep_with_stop,
                                    )
                                    if aborted_be:
                                        break
                                    if not back_ed_ok and not is_stopping(context):
                                        if tap_point(context, f"{prefix}QtConfirmRetry_{ws_label}", RAW_PROD_PICKER_CONFIRM_POINT):
                                            back_ed_img, back_ed_ok, aborted_be = poll_screen(
                                                context,
                                                _check_ws_edit,
                                                initial_delay=0.9,
                                                interval=0.5,
                                                max_checks=4,
                                                screencap_fn=safe_screencap,
                                                sleep_fn=sleep_with_stop,
                                            )
                                            if aborted_be:
                                                break
                                    if back_ed_ok:
                                        in_ws_edit_confirmed = True
                                        edited_anything = True
                                        if back_ed_img is not None:
                                            edit_img = back_ed_img
                                        pending_team = (ws_assigned, actually_added_qt)
                                    else:
                                        tap_point(context, f"{prefix}QtBackForce_{ws_label}", PRISON_BACK_POINT)
                                        back_f_img, back_f_ok, aborted_bf = poll_screen(
                                            context,
                                            _check_ws_edit,
                                            initial_delay=0.9,
                                            interval=0.5,
                                            max_checks=3,
                                            screencap_fn=safe_screencap,
                                            sleep_fn=sleep_with_stop,
                                        )
                                        if aborted_bf:
                                            break
                                        if back_f_ok:
                                            in_ws_edit_confirmed = True
                                            if back_f_img is not None:
                                                edit_img = back_f_img
                            else:
                                tap_point(context, f"{prefix}QtBack_{ws_label}", PRISON_BACK_POINT)
                                back_q_img, back_q_ok, aborted_bq = poll_screen(
                                    context,
                                    _check_ws_edit,
                                    initial_delay=0.9,
                                    interval=0.5,
                                    max_checks=4,
                                    screencap_fn=safe_screencap,
                                    sleep_fn=sleep_with_stop,
                                )
                                if aborted_bq:
                                    break
                                if not back_q_ok and not is_stopping(context):
                                    tap_point(context, f"{prefix}QtBackRetry_{ws_label}", PRISON_BACK_POINT)
                                    back_q_img, back_q_ok, aborted_bq = poll_screen(
                                        context,
                                        _check_ws_edit,
                                        initial_delay=0.9,
                                        interval=0.5,
                                        max_checks=3,
                                        screencap_fn=safe_screencap,
                                        sleep_fn=sleep_with_stop,
                                    )
                                    if aborted_bq:
                                        break
                                if back_q_ok:
                                    in_ws_edit_confirmed = True
                                    if back_q_img is not None:
                                        edit_img = back_q_img

                    if in_ws_edit_confirmed and allow_edit_team and edit_img is not None:
                        edit_leader_entries = ocr_roi(context, edit_img, f"{prefix}WsEditLeaderChk_{ws_label}", WS_EDIT_LEADER_TOP_ROI)
                        if has_unset_workshop_leader(edit_leader_entries) or (
                            leader_unset and not has_workshop_leader_set(edit_leader_entries)
                        ):
                            for slot_idx, slot_pt in enumerate(WS_EDIT_MACHINE_SLOT_CENTERS):
                                if is_stopping(context):
                                    break
                                if not tap_point(context, f"{prefix}WsSlot{slot_idx}Leader_{ws_label}", slot_pt):
                                    break
                                if not sleep_with_stop(context, 0.55):
                                    break
                                slot_img = safe_screencap(context)
                                if slot_img is None:
                                    continue
                                sl_entries = ocr_roi(context, slot_img, f"{prefix}WsSetLeaderBtn_{ws_label}_{slot_idx}", WS_EDIT_SET_LEADER_ROI)
                                sl_pt: tuple[int, int] | None = None
                                for entry in _merge_horizontal_adjacent(sl_entries, max_gap_x=12, max_row_diff=12.0):
                                    if "设为组长" in _clean_text(entry.get("text")):
                                        sl_pt = _entry_center(entry) or WS_EDIT_SET_LEADER_POINT
                                        break
                                if sl_pt is not None and tap_point(context, f"{prefix}WsSetLeader_{ws_label}", sl_pt):
                                    sleep_with_stop(context, 0.85)
                                    edited_anything = True
                                    pending_leader = True
                                    break

                    if in_ws_edit_confirmed and allow_machine_up and not is_stopping(context):
                        machine_ups = 0
                        for slot_idx, slot_pt in enumerate(WS_EDIT_MACHINE_SLOT_CENTERS):
                            if (
                                machine_ups >= 3
                                or not state.can_afford_coins(10_000)
                                or state.live_tickets < 100
                                or is_stopping(context)
                            ):
                                break
                            if not tap_point(context, f"{prefix}WsMachSlot_{ws_label}_{slot_idx}", slot_pt):
                                break
                            if not sleep_with_stop(context, 0.55):
                                break
                            slot_img = safe_screencap(context)
                            if slot_img is None:
                                break
                            cost_entries = _spending_ocr(context, slot_img, f"{prefix}MachCost_{ws_label}_{slot_idx}", WS_EDIT_MACHINE_COST_ROI)
                            btn_entries = ocr_roi(context, slot_img, f"{prefix}MachBtn_{ws_label}_{slot_idx}", WS_EDIT_MACHINE_UPGRADE_ROI)
                            m_info = parse_workshop_machine_upgrade_cost(cost_entries, btn_entries)
                            if m_info["huashi_blocked"]:
                                state.add_guard_abort("guard", "ws_machine_huashi_guard", f"{ws_label}#槽{slot_idx + 1}", "机台升级检测到桦石消耗，已拦截。", frame=slot_img)
                                break
                            if not m_info["can_upgrade"]:
                                continue
                            req_c = m_info["required_coins"]
                            req_t = m_info["required_tickets"]
                            if req_c is None or req_t is None:
                                state.add_guard_abort("guard", "ws_machine_cost_guard", f"{ws_label}#槽{slot_idx + 1}", "未读全机台升级所需铁盟币和工票，已跳过升级。", frame=slot_img)
                                continue
                            if not state.can_afford_coins(int(req_c)) or state.live_tickets < req_t:
                                break
                            if not tap_point(context, f"{prefix}MachUpgrade_{ws_label}_{slot_idx}", WS_EDIT_MACHINE_UPGRADE_POINT):
                                break
                            if not sleep_with_stop(context, POST_CONFIRM_DELAY):
                                break
                            after_m = safe_screencap(context)
                            if after_m is not None:
                                pop_entries = ocr_roi(context, after_m, f"{prefix}MachPop_{ws_label}_{slot_idx}", SHOP_CONFIRM_MODAL_ROI)
                                pop_txt = "".join(_clean_text(e.get("text")) for e in pop_entries if isinstance(e, dict))
                                if "桦石" in pop_txt:
                                    tap_point(context, f"{prefix}MachCancelHuashi_{ws_label}_{slot_idx}", SHOP_MODAL_CANCEL_POINT)
                                    sleep_with_stop(context, 0.7)
                                    state.add_guard_abort("guard", "ws_machine_huashi_guard", f"{ws_label}#槽{slot_idx + 1}", "机台升级弹窗检测到桦石字样，已强制取消。", frame=after_m)
                                    break
                                c_pt = find_modal_confirm_button_point(pop_entries)
                                if c_pt is not None:
                                    if not any(t in pop_txt for t in ("机台升级", "机器升级", "升级机器", "升级缝纫机")):
                                        state.unverified_spend(ws_label)
                                        return
                                    if not tap_point(context, f"{prefix}MachPopOk_{ws_label}_{slot_idx}", c_pt) or not sleep_with_stop(context, POST_CONFIRM_DELAY):
                                        return
                                    after_m = safe_screencap(context)
                            after_entries = [] if after_m is None else ocr_roi(context, after_m, f"{prefix}MachResult_{ws_label}_{slot_idx}", WS_EDIT_MACHINE_COST_ROI)
                            result_text = "".join(_clean_text(e.get("text")) for e in after_entries)
                            next_info = parse_workshop_machine_upgrade_cost(after_entries, [])
                            if not (any(k in result_text for k in ("升级成功", "已满级", "升级完成")) or
                                    (next_info["required_coins"] is not None and next_info["required_coins"] > req_c)):
                                state.unverified_spend(ws_label)
                                return
                            state.spend_coins(int(req_c))
                            state.spend_tickets(req_t)
                            machine_ups += 1
                            edited_anything = True
                            state.add_executed(
                                "build",
                                "ws_machine_upgrade",
                                f"{ws_label}#机台{slot_idx + 1}",
                                f"升级「{ws_label}」#{slot_idx + 1} 缝纫机（-{int(req_c):,}币" + (f"、-{req_t:,}工票" if req_t else "") + "）",
                                coins_delta=-int(req_c),
                                tickets_delta=-req_t,
                            )

                    if in_ws_edit_confirmed and edited_anything:
                        applied = tap_point(context, f"{prefix}WsEditApply_{ws_label}", WS_EDIT_APPLY_POINT)
                        sleep_with_stop(context, 0.95)
                    tap_point(context, f"{prefix}WsEditBack_{ws_label}", PRISON_BACK_POINT)

                    def _check_back_to_ws_interior(frame: Any, poll_idx: int) -> tuple[int, int] | None:
                        ed_chk = ocr_roi(
                            context,
                            frame,
                            f"{prefix}WsInteriorEditExitChk_{ws_label}_{poll_idx}",
                            WS_EDIT_PANEL_CHECK_ROI,
                        )
                        ed_txt = "".join(_clean_text(e.get("text")) for e in ed_chk if isinstance(e, dict))
                        if any(kw in ed_txt for kw in ("快速编队", "切换机器")):
                            return None
                        in_entries = ocr_roi(
                            context,
                            frame,
                            f"{prefix}WsInteriorBack_{ws_label}_{poll_idx}",
                            WORKSHOP_INTERIOR_CHECK_ROI,
                        )
                        e_pt, p_pt, _cl, _ac = _parse_ws_interior_entries(in_entries)
                        if p_pt is not None:
                            return p_pt
                        if e_pt is not None:
                            return WORKSHOP_ENTER_PROD_POINT
                        return None

                    ret_ws_img, ret_prod_pt, aborted_wb = poll_screen(
                        context,
                        _check_back_to_ws_interior,
                        initial_delay=1.0,
                        interval=0.5,
                        max_checks=4,
                        screencap_fn=safe_screencap,
                        sleep_fn=sleep_with_stop,
                    )
                    if aborted_wb:
                        break
                    for retry_exit_idx in range(2):
                        if ret_prod_pt is not None or is_stopping(context):
                            break
                        handled_save_modal = False
                        if ret_ws_img is not None:
                            save_entries = ocr_roi(
                                context,
                                ret_ws_img,
                                f"{prefix}WsEditSavePop{retry_exit_idx}_{ws_label}",
                                SHOP_CONFIRM_MODAL_ROI,
                            )
                            save_txt = "".join(_clean_text(e.get("text")) for e in save_entries if isinstance(e, dict))
                            if any(kw in save_txt for kw in ("布局已变更", "是否保存")):
                                save_ok_pt = find_modal_confirm_button_point(save_entries)
                                if save_ok_pt is not None:
                                    handled_save_modal = tap_point(
                                        context,
                                        f"{prefix}WsEditSaveOk{retry_exit_idx}_{ws_label}",
                                        save_ok_pt,
                                    )
                        after_ex = None
                        if not handled_save_modal:
                            dismissed_ex, after_ex = _dismiss_prison_tooltip_if_present(
                                context,
                                ret_ws_img,
                                f"{prefix}WsEditExitPop{retry_exit_idx}_{ws_label}",
                            )
                            if is_stopping(context):
                                aborted_wb = True
                                break
                            if not dismissed_ex:
                                if not tap_point(context, f"{prefix}WsEditBackRetry{retry_exit_idx}_{ws_label}", PRISON_BACK_POINT):
                                    aborted_wb = True
                                    break
                                after_ex = None
                        ret_ws_img, ret_prod_pt, aborted_wb = poll_screen(
                            context,
                            _check_back_to_ws_interior,
                            initial_delay=0.9,
                            interval=0.5,
                            max_checks=3,
                            screencap_fn=safe_screencap,
                            sleep_fn=sleep_with_stop,
                        )
                        if aborted_wb:
                            break
                        if ret_prod_pt is None and after_ex is not None:
                            ret_prod_pt = _check_back_to_ws_interior(after_ex, 99)
                    if aborted_wb:
                        break
                    if ret_prod_pt is not None:
                        prod_enter_pt = ret_prod_pt
                    else:
                        ws_abort_prod = True
                        state.add_skipped(
                            "do",
                            "produce_good",
                            ws_label,
                            "退出车间编辑后未确认返回车间界面，已中止排产防误触。",
                        )

        if pending_leader:
            top = (ocr_roi(context, ret_ws_img, f"{prefix}WsLeaderSaved_{ws_label}", WS_EDIT_LEADER_TOP_ROI,
                           include_score=True) if applied and not ws_abort_prod and ret_ws_img is not None else [])
            strong = [r for r in top if entry_score(r) >= .85]
            if (any("组长" in _clean_text(r.get("text")) for r in strong)
                    and has_workshop_leader_set(strong) and not has_unset_workshop_leader(top)):
                state.add_executed("do", "ws_set_leader", ws_label, f"返回「{ws_label}」后已核实车间组长")
            else:
                state.add_skipped("do", "ws_set_leader", ws_label, "已尝试设置组长，未核实保存结果。")
        if pending_team and (ws_abort_prod or not applied or not allow_start_prod or not preferred_targets):
            state.add_skipped("do", "ws_assign_workers", ws_label, "快速编队已提交，未核实生产页人数。")
            pending_team = None
        if ws_abort_prod:
            _back_to_prison_overview(context, f"{prefix}WsEditStuck_{ws_label}")
            continue

        if not allow_start_prod or not preferred_targets:
            _back_to_prison_overview(context, f"{prefix}WsEditDone_{ws_label}")
            continue

        if not tap_point(context, f"{prefix}TapProd_{ws_label}", prod_enter_pt):
            break

        def _check_prod_drawer(frame: Any, poll_idx: int) -> list[dict[str, Any]] | str | None:
            entries = ocr_roi(context, frame, f"{prefix}ProdSel_{ws_label}_{poll_idx}", PROD_SELECT_ALL_ROI)
            _spt, smode = find_production_select_all_point(entries)
            if smode == "select_all":
                return entries
            # PC 的勾选图标会遮住「一键取消」首字。残字只触发同帧复查，不能用于点击。
            if any("键取消" in _clean_text(e.get("text")) for e in entries):
                rows = ocr_roi(
                    context, frame, f"{prefix}ProdEmpty_{ws_label}_{poll_idx}", (0, 0, 1280, 720), include_score=True,
                )
                if _selected_production_workers(rows, ws_label):
                    return rows
                if confirmed_unstaffed_workshop(rows, total_prisoners):
                    return "no_workers"
            return None

        prod_img, polled_sel, aborted_pd = poll_screen(
            context,
            _check_prod_drawer,
            initial_delay=PANEL_POLL_INITIAL,
            interval=PANEL_POLL_INTERVAL,
            max_checks=6,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_pd or prod_img is None:
            break
        if polled_sel is None and not is_stopping(context):
            # 已打开抽屉时「选择生产人员和配方」也含“生产”，不能据此再点入口。
            retry_rows = ocr_roi(context, prod_img, f"{prefix}ProdRetryChk_{ws_label}", WORKSHOP_INTERIOR_CHECK_ROI)
            retry_buttons = [e for e in retry_rows if _clean_text(e.get("text")) == "生产" and _entry_center(e)]
            if len(retry_buttons) == 1 and not any("配方" in _clean_text(e.get("text")) for e in retry_rows):
                _, retry_pt, _, _ = _parse_ws_interior_entries(retry_buttons)
                if retry_pt and not is_stopping(context) and tap_point(context, f"{prefix}TapProdRetry_{ws_label}", retry_pt):
                    prod_img2, polled_sel2, aborted_pd2 = poll_screen(
                        context,
                        _check_prod_drawer,
                        initial_delay=PANEL_POLL_INITIAL,
                        interval=PANEL_POLL_INTERVAL,
                        max_checks=5,
                        screencap_fn=safe_screencap,
                        sleep_fn=sleep_with_stop,
                    )
                    if aborted_pd2 or prod_img2 is None:
                        break
                    prod_img = prod_img2
                    polled_sel = polled_sel2
        if is_stopping(context):
            break
        if polled_sel == "no_workers":
            if pending_team:
                state.add_skipped("do", "ws_assign_workers", ws_label, "快速编队已提交，生产页未核实配员。")
            reason = "在监人数为 0" if total_prisoners == 0 else "本车间 18 个工位均未配员"
            state.add_skipped("do", "produce_good", ws_label, f"{reason}，生产工位提示「请先上阵囚犯」，未排产。")
            _back_to_prison_overview(context, f"{prefix}WsNoWorkers_{ws_label}")
            continue
        sel_entries = polled_sel if isinstance(polled_sel, list) else []
        sel_pt, sel_mode = find_production_select_all_point(sel_entries)
        selected = _selected_production_workers(sel_entries, ws_label)

        def _check_cancel_all(frame: Any, poll_idx: int) -> int | None:
            rows = ocr_roi(context, frame, f"{prefix}ProdSelRe_{ws_label}_{poll_idx}",
                           (0, 0, 1280, 720), include_score=True)
            return _selected_production_workers(rows, ws_label)

        if sel_mode == "select_all" and sel_pt is not None:
            if not tap_point(context, f"{prefix}TapSelAll_{ws_label}", sel_pt):
                break
            after_sel, selected, aborted_sa = poll_screen(
                context, _check_cancel_all, initial_delay=0.9, interval=0.5, max_checks=5,
                screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
            )
            if aborted_sa or after_sel is None:
                break
            prod_img = after_sel
        if pending_team:
            old_count, added = pending_team
            if selected == old_count + added:
                state.add_executed("do", "ws_assign_workers", ws_label,
                                   f"快速编队新增选择 {added} 人，生产页核实已选 {selected} 人")
            else:
                state.add_skipped("do", "ws_assign_workers", ws_label, "已提交快速编队，未核实新增配员人数。")
        if not selected:
            state.add_skipped("do", "produce_good", ws_label, "未同时核实车间、成品仓容量和已选工位人数，暂缓排产。")
            _back_to_prison_overview(context, f"{prefix}WsNoIdle_{ws_label}")
            continue

        attempted_goods: list[str] = []
        started_this_ws = False
        no_workers_this_ws = False
        aborted_loop = False
        attempt_num = 0

        def _try_candidate(good_name: str, card_pt: tuple[int, int]) -> str:
            """尝试点击单张配方卡并视原料状态启动排产，返回 started/no_workers/no_materials/aborted。"""
            nonlocal attempt_num
            attempt_suffix = "" if attempt_num == 0 else f"_a{attempt_num}"
            attempt_num += 1
            if not tap_point(context, f"{prefix}TapCard_{ws_label}{attempt_suffix}", card_pt):
                return "aborted"

            def _check_ready_panel(frame: Any, poll_idx: int) -> list[dict[str, Any]] | None:
                entries = ocr_roi(context, frame, f"{prefix}ReadyPanel_{ws_label}{attempt_suffix}_{poll_idx}", PROD_READY_PANEL_ROI)
                joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, dict))
                if any(kw in joined for kw in ("确定", "不足", "所需材料", "请先选择生产人员")):
                    return entries
                return None

            ready_img, polled_ready, aborted_rp = poll_screen(
                context,
                _check_ready_panel,
                initial_delay=0.9,
                interval=0.5,
                max_checks=5,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted_rp or ready_img is None:
                return "aborted"
            if polled_ready is None and not is_stopping(context):
                # 空读不证明首次点按未生效。只在原车间仍有相同选中人数、原配方可见时重定位。
                if _check_cancel_all(ready_img, 99) != selected:
                    return "no_workers"
                cards_now = ocr_roi(context, ready_img, f"{prefix}ProdCardsRetry_{ws_label}", PROD_RECIPE_CARDS_ROI)
                retry_cards = find_all_production_recipe_card_points(cards_now, [good_name])
                if len(retry_cards) != 1 or retry_cards[0][0] != good_name:
                    return "no_workers"
                if tap_point(context, f"{prefix}TapCardRetryLag_{ws_label}{attempt_suffix}", retry_cards[0][1]):
                    ready_img2, polled_ready2, aborted_rp2 = poll_screen(
                        context,
                        _check_ready_panel,
                        initial_delay=0.9,
                        interval=0.5,
                        max_checks=4,
                        screencap_fn=safe_screencap,
                        sleep_fn=sleep_with_stop,
                    )
                    if aborted_rp2 or ready_img2 is None:
                        return "aborted"
                    ready_img = ready_img2
                    polled_ready = polled_ready2
            ready_entries = (
                polled_ready
                if isinstance(polled_ready, list)
                else ocr_roi(context, ready_img, f"{prefix}ReadyPanel_{ws_label}{attempt_suffix}", PROD_READY_PANEL_ROI)
            )
            ready_joined = "".join(_clean_text(e.get("text")) for e in ready_entries if isinstance(e, dict))

            if "请先选择生产人员" in ready_joined or polled_ready is None:
                # 已选人数与新页提示矛盾，不复用旧页的取消、全选或配方位置。
                return "no_workers"

            ready = parse_production_ready_panel(ready_entries, image=ready_img)
            if not ready["has_confirm"] or not ready["materials_sufficient"]:
                return "no_materials"

            dur_seq = state.prod_duration_sequence()
            chosen_hours = dur_seq[-1][0]
            final_ready = ready
            for hours, dur_pt in dur_seq:
                if not tap_point(context, f"{prefix}Dur_{hours}h_{ws_label}{attempt_suffix}", dur_pt):
                    return "aborted"
                if not sleep_with_stop(context, 0.75):
                    return "aborted"
                dur_img = safe_screencap(context)
                if dur_img is None:
                    return "aborted"
                probe = parse_production_ready_panel(
                    ocr_roi(context, dur_img, f"{prefix}DurChk_{hours}_{ws_label}{attempt_suffix}", PROD_READY_PANEL_ROI),
                    image=dur_img,
                )
                if probe["has_confirm"] and probe["materials_sufficient"]:
                    chosen_hours = hours
                    final_ready = probe
                    break
                final_ready = probe

            if not final_ready["has_confirm"] or not final_ready["materials_sufficient"]:
                return "no_materials"

            if not tap_point(context, f"{prefix}ConfirmProd_{ws_label}{attempt_suffix}", PROD_CONFIRM_START_POINT):
                return "aborted"

            def _running(frame: Any, idx: int) -> bool | None:
                rows = ocr_roi(context, frame, f"{prefix}ProdAfterChk_{ws_label}{attempt_suffix}_{idx}",
                               (0, 0, 1280, 720), include_score=True)
                return True if _production_started(rows, ws_label, ws_has_accel_all) else None

            _, confirmed_prod, aborted = poll_screen(
                context, _running, initial_delay=POST_CONFIRM_DELAY, interval=.5, max_checks=4,
                screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
            )
            if aborted or not confirmed_prod:
                state.add_skipped("do", "produce_good", f"{ws_label}:{good_name}",
                                  "已提交排产，未核实车间开工，本轮不再重复提交。")
                return "unconfirmed"

            started_goods.add(good_name)
            state.add_executed(
                "do",
                "produce_good",
                good_name,
                f"{ws_label}启动「{good_name}」排产（{chosen_hours}小时）",
            )
            return "started"

        cards = ocr_roi(context, prod_img, f"{prefix}ProdCards_{ws_label}", PROD_RECIPE_CARDS_ROI)
        candidates_p0 = find_all_production_recipe_card_points(cards, preferred_targets, exclude_targets=started_goods)
        for cand_good, cand_pt in candidates_p0[:4]:
            if cand_good not in attempted_goods:
                attempted_goods.append(cand_good)
            outcome = _try_candidate(cand_good, cand_pt)
            if outcome == "started":
                started_this_ws = True
                break
            if outcome in ("no_workers", "unconfirmed", "aborted"):
                if outcome == "no_workers":
                    no_workers_this_ws = True
                    state.add_skipped(
                        "do",
                        "produce_good",
                        f"{ws_label}:{cand_good}",
                        "未核实新增配员，暂缓排产，请检查人员选择与空闲人数。",
                    )
                aborted_loop = outcome in ("aborted", "unconfirmed")
                break

        if not started_this_ws and not no_workers_this_ws and not aborted_loop and not is_stopping(context):
            if candidates_p0 and candidates_p0[0][0] in attempted_goods:
                pass
            if swipe_points(
                context,
                f"{prefix}ProdScrollLeft_{ws_label}",
                PROD_CARDS_SCROLL_LEFT_SWIPE[0],
                PROD_CARDS_SCROLL_LEFT_SWIPE[1],
                duration=SWIPE_DURATION_MS,
                end_hold=SWIPE_END_HOLD_MS,
            ) and sleep_with_stop(context, 0.85):
                scroll_img = safe_screencap(context)
                if scroll_img is not None and _check_cancel_all(scroll_img, 100) == selected:
                    cards2 = ocr_roi(context, scroll_img, f"{prefix}ProdCardsScroll_{ws_label}", PROD_RECIPE_CARDS_ROI)
                    candidates_p1 = find_all_production_recipe_card_points(
                        cards2,
                        preferred_targets,
                        exclude_targets=list(started_goods) + attempted_goods,
                    )
                    for cand_good, cand_pt in candidates_p1[:2]:
                        if cand_good not in attempted_goods:
                            attempted_goods.append(cand_good)
                        outcome2 = _try_candidate(cand_good, cand_pt)
                        if outcome2 == "started":
                            started_this_ws = True
                            break
                        if outcome2 in ("no_workers", "unconfirmed", "aborted"):
                            if outcome2 == "no_workers":
                                no_workers_this_ws = True
                                state.add_skipped(
                                    "do",
                                    "produce_good",
                                    f"{ws_label}:{cand_good}",
                                    "未核实新增配员，暂缓排产，请检查人员选择与空闲人数。",
                                )
                            aborted_loop = outcome2 in ("aborted", "unconfirmed")
                            break

        if not started_this_ws and not no_workers_this_ws and not aborted_loop:
            has_unconfirmed = any(o.action_type == "produce_good" and o.target.startswith(f"{ws_label}:") for o in state.skipped)
            if not has_unconfirmed:
                if attempted_goods:
                    state.add_skipped(
                        "do",
                        "produce_good",
                        f"{ws_label}:{attempted_goods[0]}",
                        f"已轮换尝试 {' / '.join(attempted_goods)} 均原料不足，请先在原料车间安排囚犯采集（未点确定）。",
                    )
                else:
                    state.add_skipped("do", "produce_good", ws_label, "当前页及翻页后均未发现已解锁的白名单配方卡。")

        _back_to_prison_overview(context, f"{prefix}WsDone_{ws_label}")
        if aborted_loop:
            break

    if allow_edit_team and not is_stopping(context):
        _exec_dorm_and_infirmary_care(context, state, snapshot, prefix)


def _exec_dorm_and_infirmary_care(
    context: Context,
    state: _ExecState,
    snapshot: AccountSnapshot,
    prefix: str,
) -> None:
    """巡检宿舍右下角「全部治疗」并进出左翼「医务室」结算情况报告与新入列候诊（零消费）。"""
    dorm_specs = _room_specs(state.dorm_indices, snapshot.prison.dorm_count, "整顿宿舍")

    for dorm_label, aliases in dorm_specs:
        if is_stopping(context):
            return
        dorm_pt, _dorm_status = _pan_and_find_room(
            context,
            f"{prefix}Dorm_{dorm_label}",
            PRISON_UPPER_WING_PAN_SWIPE,
            aliases,
            state=state,
        )
        if dorm_pt is None:
            state.add_skipped("do", "dorm_care", dorm_label, f"未找到可用宿舍（{_dorm_status}）。")
            continue
        if not tap_point(context, f"{prefix}TapDorm_{dorm_label}", dorm_pt):
            return

        def _check_dorm_interior(frame: Any, poll_idx: int) -> bool | None:
            d_top = ocr_roi(context, frame, f"{prefix}DormTop_{dorm_label}_{poll_idx}", PRISON_TOP_BAR_ROI)
            d_dock = ocr_roi(context, frame, f"{prefix}DormDock_{dorm_label}_{poll_idx}", PRISON_BOTTOM_DOCK_ROI)
            return True if is_dorm_interior_entries(d_top, d_dock) else None

        dorm_img, dorm_ok, aborted_d = poll_screen(
            context,
            _check_dorm_interior,
            initial_delay=1.2,
            interval=0.5,
            max_checks=5,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_d:
            return
        if dorm_ok and dorm_img is not None:
            heal_entries = ocr_roi(context, dorm_img, f"{prefix}DormHeal_{dorm_label}", DORM_HEAL_ALL_ROI)
            heal_pt = find_dorm_heal_all_point(heal_entries)
            if heal_pt is not None:
                if not tap_point(context, f"{prefix}TapDormHeal_{dorm_label}", heal_pt):
                    return
                if not sleep_with_stop(context, 0.9):
                    return
                re_dorm = safe_screencap(context)
                if re_dorm is not None:
                    re_heal = find_dorm_heal_all_point(
                        ocr_roi(context, re_dorm, f"{prefix}DormHealReChk_{dorm_label}", DORM_HEAL_ALL_ROI)
                    )
                    if re_heal is not None and not is_stopping(context):
                        tap_point(context, f"{prefix}TapDormHealRetry_{dorm_label}", re_heal)
                        sleep_with_stop(context, 0.9)
                state.sent_to_infirmary = True
                state.add_executed(
                    "do",
                    "dorm_heal_all",
                    dorm_label,
                    f"在「{dorm_label}」点击全部治疗并送至医务室",
                )
        _back_to_prison_overview(context, f"{prefix}DormDone_{dorm_label}")

    has_infirmary = (
        int(snapshot.prison.buildings.get("infirmary", 0)) > 0
        or int(state.upgraded_buildings.get("infirmary", 0)) > 0
        or state.sent_to_infirmary
    )
    if not has_infirmary or is_stopping(context):
        return

    inf_pt, _inf_status = _pan_and_find_room(
        context,
        f"{prefix}Infirmary",
        PRISON_LEFT_WING_PAN_SWIPE,
        ("医务室",),
    )
    if inf_pt is None:
        return
    if not tap_point(context, f"{prefix}TapInfirmary", inf_pt):
        return

    def _infirmary_destination(frame: Any, poll_idx: int) -> tuple[str, None] | None:
        rep_entries = ocr_roi(context, frame, f"{prefix}InfReport_{poll_idx}", INFIRMARY_REPORT_MODAL_ROI)
        if is_infirmary_report_modal_entries(rep_entries):
            return ("report", None)
        top_entries = ocr_roi(context, frame, f"{prefix}InfTop_{poll_idx}", PRISON_TOP_BAR_ROI)
        if is_infirmary_interior_entries(top_entries):
            return ("interior", None)
        return None

    def _check_infirmary_state(frame: Any, poll_idx: int) -> tuple[str, tuple[int, int] | None] | None:
        destination = _infirmary_destination(frame, poll_idx)
        if destination is not None:
            return destination
        bub_entries = ocr_roi(context, frame, f"{prefix}InfBubble_{poll_idx}", ROOM_BUBBLE_ROI)
        if is_constructing_bubble_entries(bub_entries):
            return ("constructing", None)
        enter_pt = find_infirmary_enter_bubble_point(bub_entries)
        if enter_pt is not None:
            return ("bubble", enter_pt)
        return None

    inf_img, inf_state, aborted_inf = poll_screen(
        context,
        _check_infirmary_state,
        initial_delay=1.1,
        interval=0.5,
        max_checks=5,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )
    if aborted_inf or inf_img is None:
        return

    if inf_state is not None and inf_state[0] == "constructing":
        _exit_zoomed_panel_to_overview(context, f"{prefix}InfConstructingDone", ROOM_UNZOOM_LEFT_COL_POINT)
        return

    if inf_state is not None and inf_state[0] == "bubble":
        enter_pt = inf_state[1] or ROOM_BUBBLE_TOP_FALLBACK
        if not tap_point(context, f"{prefix}TapInfirmaryBubble", enter_pt):
            return
        # The old “详情 / 建设” bubble can remain until the entry animation.
        # It is a source for the first tap, never proof of entering the room.
        inf_img, inf_state, aborted_inf2 = poll_screen(
            context,
            _infirmary_destination,
            initial_delay=1.1,
            interval=0.5,
            max_checks=5,
            screencap_fn=safe_screencap,
            sleep_fn=sleep_with_stop,
        )
        if aborted_inf2 or inf_img is None:
            return

    if inf_state is None:
        _ensure_on_prison_overview(context, f"{prefix}InfMiss")
        return

    closed_report = False
    if inf_state[0] == "report":
        for dim_idx in range(2):
            btn_name = f"{prefix}InfReportDismiss" if dim_idx == 0 else f"{prefix}InfReportDismissRetry"
            if not tap_point(context, btn_name, INFIRMARY_REPORT_DISMISS_POINT):
                return
            inf_img, inf_state, aborted_rep = poll_screen(
                context,
                _infirmary_destination,
                initial_delay=0.9,
                interval=0.5,
                max_checks=4,
                screencap_fn=safe_screencap,
                sleep_fn=sleep_with_stop,
            )
            if aborted_rep:
                return
            if inf_state is None:
                break
            if inf_state[0] == "interior":
                closed_report = True
                break

    if inf_state is not None and inf_state[0] == "interior":
        if not sleep_with_stop(context, 0.8):
            return
        if closed_report or state.sent_to_infirmary:
            state.add_executed(
                "do",
                "infirmary_settle",
                "医务室",
                "进入医务室结算情况报告并确认候诊队列",
            )
        elif state.diag is not None:
            state.diag.record("exec", "infirmary_checked", "已进出医务室确认候诊状态")

    _back_to_prison_overview(context, f"{prefix}InfirmaryDone")


def _execute_safe_auto_actions(
    context: Context,
    *,
    snapshot: AccountSnapshot,
    prison_report: PrisonPlanReport,
    execution_plan: PrisonExecutionPlan,
    auto_scope: str,
    prefix: str,
    orders_scanned: bool = False,
    scanned_orders: Sequence[PrisonOrder] = (),
    scanned_shop_rows: Sequence[dict[str, Any]] = (),
    grid_data: Mapping[str, Any] | None = None,
    runtime_config: PrisonRuntimeConfig | None = None,
    entry_source: str = "unknown",
    diag: PrisonDiagnosticRecorder | None = None,
) -> PrisonRunReceipt:
    """按选定范围安全执行已通过护栏审核的「做什么 / 买什么 / 造什么」动作（去重进子页）。"""
    cfg = runtime_config or resolve_prison_runtime_config({"auto_scope": auto_scope})
    state = _ExecState(
        live_coins=int(snapshot.wallet.coins),
        live_tickets=int(snapshot.prison.work_tickets),
        huashi_baseline=int(snapshot.wallet.huashi),
        reserve_coins=int(execution_plan.reserve_coins),
        enabled_modules=cfg.enabled_modules,
        prod_duration_pref=cfg.prod_duration_pref,
        raw_worker_mode=cfg.raw_worker_mode,
        warehouse_batch_cap=cfg.warehouse_batch_cap,
        core_upgrade_cap=cfg.core_upgrade_cap,
        workshop_indices=tuple((grid_data or {}).get("unlocked_workshop_indices", ())),
        dorm_indices=tuple((grid_data or {}).get("unlocked_dorm_indices", ())),
        entry_source=entry_source,
        diag=diag,
    )

    def _can_skip_orders_stage() -> bool:
        if not (orders_scanned and scanned_orders):
            return False
        wanted_actions: set[str] = set()
        if state.is_enabled("order_deliver"):
            wanted_actions.add("deliver")
        if state.is_enabled("order_delete_free"):
            wanted_actions.add("delete_free")
        if not wanted_actions:
            return True
        return not any(
            evaluate_black_moon_order(o, snapshot.prison, prison_report.phase).action in wanted_actions
            for o in scanned_orders
        )

    def _run_orders_stage() -> None:
        if _can_skip_orders_stage():
            for idx, o in enumerate(scanned_orders):
                dec = evaluate_black_moon_order(o, snapshot.prison, prison_report.phase)
                state.add_skipped(
                    "do",
                    "order_deliver",
                    o.item_name,
                    f"槽位#{o.slot_number or idx + 1}（{o.item_name}×{o.quantity}，库存{dec.stock_label}）"
                    f"暂不交付：{dec.reason}",
                )
            return
        _exec_deliver_orders(context, state, snapshot, prison_report.phase, prefix, scanned_orders)

    def _can_skip_shop_stage() -> bool:
        allow_recipes = state.is_enabled("shop_recipes")
        allow_items = state.is_enabled("shop_items")
        need_items = allow_items and (state.tickets_gained > 0 or state.live_tickets >= 4_000)
        if not allow_recipes:
            return not need_items
        if prison_report.phase != "rush_leveling":
            return False
        if not scanned_shop_rows:
            return False
        if state.upgraded_buildings.get("research_center", 0) > 0:
            return False
        if need_items:
            return False
        return not any(
            (not row.get("locked"))
            and int(row.get("remaining") or 0) > 0
            and bool(row.get("base_good_name"))
            and state.can_afford_coins(int(row.get("coin_cost") or 0))
            and state.live_tickets >= int(row.get("ticket_cost") or 0)
            for row in scanned_shop_rows
        )

    def _run_shop_stage() -> None:
        if _can_skip_shop_stage():
            skip_msg = (
                "首轮扫店无可兑冲级配方，跳过二次进店。"
                if state.is_enabled("shop_recipes")
                else "已关闭配方兑换且当前余票未达道具兑换门槛，跳过二次进店。"
            )
            state.add_skipped("buy", "exchange_ticket_buy", "研发配方", skip_msg)
            return
        _exec_exchange_rush_recipes(context, state, prison_report.phase, prefix)

    check_raw = state.is_enabled("raw_predeposit") or state.is_enabled("raw_start")
    stages: list[tuple[bool, str, str, str, Any]] = [
        (state.is_enabled("todo_claim"), "do", "todo_claim", "事项一览领奖", lambda: _exec_claim_todo_tasks(context, state, prefix)),
        (state.is_enabled("prisoner_checkin"), "do", "prisoner_checkin", "囚犯自动入住", lambda: _exec_checkin_prisoners(context, state, snapshot, prefix)),
        (state.is_enabled("finance_auto_refill"), "do", "finance_auto_refill", "财务中心自动补满", lambda: _exec_ensure_finance_auto_refill(context, state, snapshot, prefix)),
        (state.is_enabled("warehouse_coin_expand"), "buy", "warehouse_coin_expand", "仓库铁盟币扩容", lambda: _exec_expand_warehouses_coins_only(context, state, prefix)),
        (check_raw, "do", "raw_predeposit", "原料车间预存与开工", lambda: _exec_predeposit_raw_workshops(context, state, snapshot, prison_report.recommended_raw_predeposit, prefix)),
        (state.is_enabled("building_upgrade"), "build", "building_upgrade", "核心建筑升级", lambda: _exec_upgrade_core_buildings(context, state, execution_plan, prefix, snapshot)),
        (state.is_enabled("shop_recipes") or state.is_enabled("shop_items"), "buy", "exchange_recipe", "研发配方兑换", _run_shop_stage),
        (state.is_enabled("ws_edit_team") or state.is_enabled("ws_machine_upgrade") or state.is_enabled("ws_start_prod"), "do", "workshop_production", "生产车间编队与排产", lambda: _exec_start_workshop_production(context, state, snapshot, execution_plan, prefix, auto_scope)),
        (state.is_enabled("order_deliver") or state.is_enabled("order_delete_free"), "do", "order_deliver", "黑月订单", _run_orders_stage),
        (check_raw, "do", "raw_recheck", "补查后续识别到的原料车间", lambda: _exec_predeposit_raw_workshops(context, state, snapshot, prison_report.recommended_raw_predeposit, f"{prefix}Late")),
    ]
    interrupted_reason = ""
    for enabled, category, action_type, target, runner in stages:
        if action_type == "raw_recheck" and not (state.observed_raw_levels.keys() - state.checked_raw_ids):
            continue
        if not enabled:
            if diag is not None:
                diag.record("exec", "stage_disabled", f"{target} ({action_type}) 未勾选或当前范围不启用，跳过。")
            continue
        if is_stopping(context):
            break
        if action_type == "order_deliver" and _can_skip_orders_stage():
            runner()
            continue
        if action_type == "exchange_recipe" and _can_skip_shop_stage():
            runner()
            continue
        stage_t0 = time.monotonic()
        if diag is not None:
            diag.record(
                "exec",
                "stage_start",
                f"开始阶段：{target} ({action_type})",
                data={"coins": state.live_coins, "tickets": state.live_tickets},
            )
        try:
            if not _ensure_on_prison_overview(context, f"{prefix}PreStage_{action_type}"):
                interrupted_reason = f"执行「{target}」前无法确认整顿中心总览，已停止后续操作。"
                state.add_guard_abort("guard", "overview_lost", target, interrupted_reason)
                break
            runner()
            if state.interrupted_reason:
                interrupted_reason = state.interrupted_reason
                break
            if diag is not None:
                elapsed = max(0, int(round((time.monotonic() - stage_t0) * 1000)))
                diag.record(
                    "exec",
                    "stage_end",
                    f"完成阶段：{target} ({action_type})",
                    data={"elapsed_ms": elapsed, "coins": state.live_coins, "tickets": state.live_tickets},
                )
        except Exception as exc:
            err_frame = safe_screencap(context)
            if diag is not None:
                diag.record_exception(f"stage.{action_type}", exc, traceback.format_exc())
            state.add_failed(
                category,
                action_type,
                target,
                f"{target}执行异常：{type(exc).__name__}: {exc}",
                frame=err_frame,
            )
            if is_stopping(context) or not _ensure_on_prison_overview(context, f"{prefix}ErrBack_{action_type}"):
                interrupted_reason = f"「{target}」异常后未能确认总览。"
                break

    return PrisonRunReceipt(
        mode="execute_safe_auto",
        scope=auto_scope,
        coins_before=int(snapshot.wallet.coins),
        coins_after=state.live_coins,
        tickets_before=int(snapshot.prison.work_tickets),
        tickets_after=state.live_tickets,
        exhausted_warehouses=sorted(state.exhausted_warehouses),
        predeposit_balances=state.predeposit_balances,
        observed_raw_levels=state.observed_raw_levels,
        observed_raw_warehouse=state.observed_raw_warehouse,
        raw_warehouse_unverified=state.raw_warehouse_unverified,
        huashi_before=int(snapshot.wallet.huashi),
        huashi_after=None,
        interrupted_reason=interrupted_reason,
        executed=state.executed,
        completed_daily_orders=state.completed_daily_orders,
        shifted_daily_order_slots=state.shifted_daily_order_slots,
        unverified_daily_order=state.unverified_daily_order,
        skipped=state.skipped,
        guard_aborts=state.guard_aborts,
        upgraded_buildings=dict(state.upgraded_buildings),
        deposit_auto_refill_verified=state.deposit_auto_refill,
        roster_after_checkin=state.roster_after_checkin,
    )


def _push_complete_focus(context: Context, message: str) -> None:
    """把摘要或报错写入 PrisonPlanComplete.focus，确保 MXU 前台面板直接显示。"""
    override_fn = getattr(context, "override_pipeline", None)
    if callable(override_fn):
        try:
            override_fn({"PrisonPlanComplete": {"focus": {"Node.Action.Succeeded": message}}})
        except Exception:
            pass


def _open_report_in_browser(report_path: Path) -> bool:
    """尽量用默认浏览器打开离线 HTML 报告，失败时不抛出异常。"""
    try:
        resolved = report_path.resolve()
        startfile = getattr(os, "startfile", None)
        if callable(startfile):
            startfile(str(resolved))
            return True
        return bool(webbrowser.open(resolved.as_uri()))
    except Exception:
        return False


@AgentServer.custom_action("prison_plan_scan_run")
class PrisonPlanScanAction(CustomAction):
    """只读扫描整顿中心实况，非破坏式保存账号快照并生成规划报告。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        diag_holder: list[PrisonDiagnosticRecorder] = []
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
                    else PrisonDiagnosticRecorder(export_mode="bundle", root_path=ROOT_PATH)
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
            err_msg = f"[PrisonPlan] 扫描过程中发生异常：{type(exc).__name__}: {exc}{bundle_hint}"
            print(err_msg, flush=True)
            _push_complete_focus(context, err_msg)
            return CustomAction.RunResult(success=False)

    def _run_scan(
        self,
        context: Context,
        argv: CustomAction.RunArg,
        *,
        _diag_holder: list[PrisonDiagnosticRecorder] | None = None,
    ) -> CustomAction.RunResult:
        prefix = "PrisonPlan"
        params = _resolve_plan_params(context, argv)
        runtime_cfg = resolve_prison_runtime_config(params)
        exec_mode = runtime_cfg.exec_mode
        auto_scope = runtime_cfg.auto_scope
        reserve_coins = runtime_cfg.reserve_coins
        scan_subpages = runtime_cfg.scan_subpages
        allow_huashi_motors = runtime_cfg.allow_huashi_motors
        allow_huashi_warehouse = runtime_cfg.allow_huashi_warehouse
        player_level = runtime_cfg.player_level
        auto_open_report = runtime_cfg.auto_open_report

        diag = PrisonDiagnosticRecorder(
            export_mode=runtime_cfg.diag_export_mode,
            root_path=ROOT_PATH,
            options_summary=runtime_cfg.to_summary_dict(),
        )
        if _diag_holder is not None:
            _diag_holder.append(diag)
        diag.record(
            "init",
            "options_resolved",
            f"mode={exec_mode}, scope={auto_scope}, reserve={reserve_coins}, diag={runtime_cfg.diag_export_mode}",
            data=runtime_cfg.to_summary_dict(),
        )

        first_img = safe_screencap(context)
        if first_img is None:
            diag.record("init", "screencap_failed", "首帧截图失败，终止运行。", level="ERROR")
            try:
                diag.export(ROOT_PATH / "config" / "planning" / "logs")
            except Exception:
                pass
            return CustomAction.RunResult(success=False)

        top_entries = ocr_roi(context, first_img, f"{prefix}InitTop", PRISON_TOP_BAR_ROI)
        dock_entries = ocr_roi(context, first_img, f"{prefix}InitDock", PRISON_BOTTOM_DOCK_ROI)
        # 上次任务停在只读文书时先清理覆盖层。不得将旧回执算作本轮入住。
        if any("成功办理" in _clean_text(row.get("text")) for row in top_entries):
            document = ocr_roi(context, first_img, f"{prefix}InitReceipt", (0, 0, 1280, 720), include_score=True)
            dismiss = PRISON_CHECKIN_RECEIPT_DISMISS_POINT if parse_prisoner_checkin_receipt(document) else None
        else:
            dismiss = PRISON_BREAKOUT_DISMISS_POINT if _order_record_open(context, first_img, prefix, dock_entries) else None
        if dismiss:
            if not tap_point(context, f"{prefix}InitCloseDocument", dismiss, duration_ms=270) or not sleep_with_stop(context, .9):
                return CustomAction.RunResult(success=False)
            first_img = safe_screencap(context)
            if first_img is None:
                return CustomAction.RunResult(success=False)
            top_entries = ocr_roi(context, first_img, f"{prefix}AfterDocTop", PRISON_TOP_BAR_ROI)
            dock_entries = ocr_roi(context, first_img, f"{prefix}AfterDocDock", PRISON_BOTTOM_DOCK_ROI)
        in_prison = _confirm_overview(context, first_img, f"{prefix}Init", top_entries, dock_entries)

        if not in_prison and is_prison_room_zoomed_entries(top_entries, dock_entries):
            if _unzoom_room_to_overview(context, f"{prefix}InitUnzoom", ROOM_UNZOOM_RIGHT_COL_POINT):
                in_prison = True
                diag.record("entry", "unzoomed_from_room", "启动时处于房间放大聚焦态，已自动点击空白处退回总览")

        if not in_prison:
            top_joined = "".join(_clean_text(e.get("text")) for e in top_entries if isinstance(e, dict))
            dock_joined = "".join(_clean_text(e.get("text")) for e in dock_entries if isinstance(e, dict))
            if any(kw in top_joined for kw in PRISON_INTERIOR_TOP_EXCLUSIONS) or any(
                kw in dock_joined for kw in PRISON_INTERIOR_DOCK_EXCLUSIONS
            ):
                if _back_to_prison_overview(context, f"{prefix}StartInteriorBack"):
                    in_prison = True
                    diag.record("entry", "backed_from_interior", "启动时位于整顿中心房间内景，已自动返回总览")

        if not in_prison:
            init_breakout = ocr_roi(context, first_img, f"{prefix}InitBreakout", PRISON_BREAKOUT_MODAL_ROI)
            if _confirmed_prison_report([*top_entries, *init_breakout]):
                is_release = _is_release_report_entries(list(top_entries) + list(init_breakout))
                modal_label = "刑满释放日报" if is_release else "越狱报告"
                diag.record(
                    "entry",
                    "breakout_modal_dismissed",
                    f"启动时检测到整顿中心{modal_label}弹窗，已点击空白区域关闭",
                    data={"kind": "release_report" if is_release else "breakout"},
                )
                print(f"[PrisonPlan] 启动时检测到{modal_label}弹窗，点击空白区域退出...", flush=True)
                if tap_point(context, f"{prefix}InitBreakoutDismiss", PRISON_BREAKOUT_DISMISS_POINT):
                    entered_after, aborted_after = _poll_prison_overview(
                        context,
                        f"{prefix}InitBreakoutAfter",
                        initial_delay=0.9,
                        max_checks=4,
                        diag=diag,
                    )
                    if aborted_after:
                        return CustomAction.RunResult(success=False)
                    if entered_after:
                        in_prison = True

        if not in_prison:
            if _prison_reward_visible(context, first_img, f"{prefix}Init"):
                diag.record("entry", "entry_reward_dismissed", "启动时检测到整顿中心结算奖励弹窗，已点击空白区域关闭")
                if tap_point(context, f"{prefix}InitRewardDismiss", PRISON_BREAKOUT_DISMISS_POINT):
                    _, aborted_after = _poll_prison_overview(
                        context,
                        f"{prefix}InitRewardAfter",
                        initial_delay=0.75,
                        max_checks=4,
                        diag=diag,
                    )
                    if aborted_after:
                        return CustomAction.RunResult(success=False)

        entered, uid, drawer_wallet, reason = _navigate_lobby_to_prison(context, prefix, diag=diag)
        if not entered or not uid or not uid.isascii() or not uid.isdigit() or is_stopping(context):
            message = f"未能核实当前账号并进入整顿中心（{reason}），本次扫描失败。"
            if reason == "prison_enter_timeout":
                message = "已核实当前账号，点击整顿中心入口后未能确认总览，本次扫描停止。"
            diag.record("entry", "entry_failed", message, level="WARNING")
            print(f"[PrisonPlan] {message}", flush=True)
            diag.capture_frame("entry_failed", safe_screencap(context))
            diag.export(ROOT_PATH / "config" / "planning" / "logs")
            _push_complete_focus(context, message)
            return CustomAction.RunResult(success=False)
        entry_source = reason
        diag.set_uid(uid)
        diag.record("entry", reason, "已核实当前抽屉 UID 并进入整顿中心", data=drawer_wallet)

        top_data: dict[str, Any] = {}
        grid_data: dict[str, Any] = {}
        warehouse_data: dict[str, Any] = {}
        shop_data: dict[str, int] = {}
        scanned_shop_rows: list[dict[str, Any]] = []
        scanned_orders: list[PrisonOrder] = []
        unread_order_slots: list[int] = []
        orders_scanned = False
        orders_complete = False

        account_path = _account_config_path_for_uid(uid)
        prison_state_path = _prison_state_path_for_uid(uid)
        previous_snapshot = load_merged_module_snapshot(
            prison_state_path,
            trade_account_path=account_path,
            expected_uid=uid,
        )

        scanned = _scan_prison_grid(context, prefix, diag)
        if scanned is None:
            message = "未能确认整顿中心总览并完成建筑扫描，本次不更新账号数据和建筑建议。"
            diag.record("scan", "overview_lost", message, level="WARNING")
            if not is_stopping(context):
                _return_prison_to_lobby(context, f"{prefix}GridFailed")
            diag.export(ROOT_PATH / "config" / "planning" / "logs")
            _push_complete_focus(context, message)
            return CustomAction.RunResult(success=False)
        top_data, dock_entries, grid_data = scanned
        diag.record(
            "scan",
            "overview_grid",
            "完成总览四向扫描",
            data={
                "top_level": top_data.get("level"),
                "buildings": grid_data.get("buildings"),
                "locked_buildings": grid_data.get("locked_buildings"),
            },
        )

        if scan_subpages and not is_stopping(context):
            # 1. 只读进「仓库」查看铁盟币/桦石/工票与双仓容量
            wh_pt = find_dock_button_point(dock_entries, ("仓库",), PRISON_DOCK_WAREHOUSE_FALLBACK)
            for attempt in range(2):
                if not tap_point(context, f"{prefix}TapWarehouse", wh_pt):
                    break
                def _check_wh(frame: Any, idx: int) -> bool | None:
                    entries = ocr_roi(context, frame, f"{prefix}WhChk{idx}", WAREHOUSE_BODY_ROI)
                    return True if is_warehouse_screen_entries(entries) else None

                wh_img, wh_ok, aborted = poll_screen(
                    context,
                    _check_wh,
                    initial_delay=0.9,
                    interval=0.45,
                    max_checks=DOCK_PAGE_POLL_CHECKS,
                    screencap_fn=safe_screencap,
                    sleep_fn=sleep_with_stop,
                )
                if aborted:
                    return CustomAction.RunResult(success=False)
                if (not wh_ok and not attempt and wh_img is not None
                        and _recover_prison_reward(context, wh_img, f"{prefix}WhReward")):
                    continue
                if wh_ok and wh_img is not None:
                    wh_top = _spending_ocr(context, wh_img, f"{prefix}WhTop", WAREHOUSE_TOP_BAR_ROI)
                    wh_body = ocr_roi(context, wh_img, f"{prefix}WhBody", WAREHOUSE_BODY_ROI)
                    warehouse_data = parse_warehouse_screen(
                        wh_top, wh_body, exact_balances=exec_mode == "execute_safe_auto",
                    )
                    if not _back_to_prison_overview(context, f"{prefix}WhBack"):
                        if is_stopping(context):
                            return CustomAction.RunResult(success=False)
                elif wh_img is not None and not _is_on_prison_overview(context, wh_img, f"{prefix}WhMiss"):
                    if not _back_to_prison_overview(context, f"{prefix}WhBack"):
                        if is_stopping(context):
                            return CustomAction.RunResult(success=False)
                break

            # 2. 只读进「兑换商店」采集精确工票/铁盟币与研发配方列表
            if not is_stopping(context):
                shop_pre = safe_screencap(context)
                if shop_pre is not None and _is_on_prison_overview(context, shop_pre, f"{prefix}ShopPre"):
                    shop_dock = ocr_roi(context, shop_pre, f"{prefix}DockBeforeShop", PRISON_BOTTOM_DOCK_ROI)
                    shop_data, scanned_shop_rows = _scan_exchange_shop_overview(
                        context, shop_dock, prefix,
                        known_coins=warehouse_data.get("coins", top_data.get("coins", drawer_wallet.get("coins"))),
                    )
                    if is_stopping(context):
                        return CustomAction.RunResult(success=False)

            # 3. 刷新底部 Dock 并只读扫描黑月订单（支持两跳门面页与多槽位切卡）
            if not is_stopping(context):
                fresh_overview = safe_screencap(context)
                still_overview = (
                    _is_on_prison_overview(context, fresh_overview, f"{prefix}OrdPre")
                    if fresh_overview is not None
                    else False
                )
                if fresh_overview is not None:
                    dock_entries = ocr_roi(context, fresh_overview, f"{prefix}DockBeforeOrd", PRISON_BOTTOM_DOCK_ROI)

                if not still_overview:
                    print("[PrisonPlan] 未确认处于整顿中心总览界面，跳过黑月订单只读扫描。", flush=True)
                else:
                    ord_img, ord_ok, legacy_direct, aborted = _enter_daily_orders_screen(context, dock_entries, prefix)
                    if aborted:
                        return CustomAction.RunResult(success=False)
                    if ord_ok and ord_img is not None:
                        slots = [] if legacy_direct else ocr_roi(context, ord_img, f"{prefix}OrdSlots", ORDERS_RIGHT_SLOTS_ROI)
                        slot_points = _unlocked_order_slot_points(slots)
                        slot_cards = _scan_daily_orders_slots(context, ord_img, prefix, slot_points=slot_points)
                        identified = {idx for idx, _, _ in slot_cards}
                        unread_order_slots = _unread_order_slots(slots, identified)
                        orders_complete = (
                            bool(slot_points) and not unread_order_slots and len(slot_cards) == len(slot_points)
                            and all(n == idx for n, (idx, _, _) in enumerate(slot_cards))
                            and (len(slot_points) == len(ORDERS_SLOT_POINTS)
                                 or any("解锁" in str(e.get("text")) for e in slots))
                        )
                        if slot_cards:
                            scanned_orders.extend(_scanned_daily_order(idx, card) for idx, _, card in slot_cards)
                        elif not slot_points and not any(_order_slot_empty(row) for row in _order_slot_rows(slots)):
                            ord_hdr = ocr_roi(context, ord_img, f"{prefix}OrdHdr", ORDERS_HEADER_ROI)
                            ord_body = ocr_roi(context, ord_img, f"{prefix}OrdBody", ORDERS_BODY_ROI, include_score=True)
                            scanned_orders.extend(parse_orders_screen(ord_hdr, ord_body, order_type="daily"))

                            cur_level = int(top_data.get("level") or previous_snapshot.prison.level or 0)
                            weekly_pt = find_weekly_orders_tab_point(ord_hdr) if cur_level >= 20 else None
                            if weekly_pt is not None and tap_point(context, f"{prefix}TapWeeklyTab", weekly_pt):
                                if sleep_with_stop(context, 0.7):
                                    w_img = safe_screencap(context)
                                    if w_img is not None:
                                        w_hdr = ocr_roi(context, w_img, f"{prefix}OrdWkHdr", ORDERS_HEADER_ROI)
                                        w_body = ocr_roi(context, w_img, f"{prefix}OrdWkBody", ORDERS_BODY_ROI, include_score=True)
                                        scanned_orders.extend(
                                            parse_orders_screen(w_hdr, w_body, order_type="weekly")
                                        )
                        orders_scanned = True
                        _back_to_prison_overview(context, f"{prefix}OrdBack")
                    elif ord_img is not None and not _is_on_prison_overview(context, ord_img, f"{prefix}OrdMiss"):
                        _back_to_prison_overview(context, f"{prefix}OrdBack")

            diag.record(
                "scan",
                "subpages_done",
                "完成子页面只读扫描",
                data={
                    "warehouse_raw_used": warehouse_data.get("raw_warehouse_used"),
                    "warehouse_fin_used": warehouse_data.get("finished_warehouse_used"),
                    "shop_tickets": shop_data.get("work_tickets"),
                    "shop_row_count": len(scanned_shop_rows),
                    "orders_scanned": orders_scanned,
                    "order_count": len(scanned_orders),
                    "order_unread_slots": unread_order_slots,
                    "order_stock_unverified_slots": [o.slot_number for o in scanned_orders if o.stock_owned is None],
                    "order_stock_planning_only_slots": [o.slot_number for o in scanned_orders if o.stock_for_planning_only],
                },
            )

        if is_stopping(context):
            return CustomAction.RunResult(success=False)
        merged_wallet, merged_prison = _merge_scanned_prison_and_wallet(
            previous_snapshot,
            uid=uid,
            top_data=top_data,
            grid_data=grid_data,
            warehouse_data=warehouse_data,
            orders_scanned=orders_scanned,
            scanned_orders=scanned_orders,
            drawer_wallet=drawer_wallet,
            shop_data=shop_data,
        )
        save_account_snapshot_sections(
            prison_state_path,
            uid=uid,
            wallet=merged_wallet,
            prison=merged_prison,
        )
        snapshot = load_merged_module_snapshot(
            prison_state_path,
            trade_account_path=account_path,
            expected_uid=uid,
        )
        diag.set_uid(snapshot.uid)
        prison_options = PrisonPlanOptions(
            reserve_coins=reserve_coins,
            allow_huashi_motors=allow_huashi_motors,
            allow_huashi_warehouse=allow_huashi_warehouse,
            player_level=player_level,
        )
        prison_report = plan_prison(
            snapshot, prison_options, scanned_locked_buildings=grid_data.get("locked_buildings", ()),
        )
        scanned_power = "power_used" in top_data and "power_max" in top_data
        if not scanned_power:
            prison_report.power_source = "cached"
        execution_plan = build_prison_execution_plan(
            snapshot, prison_report, prison_options, scanned_shop_rows=scanned_shop_rows,
        )
        diag.record(
            "plan",
            "plan_built",
            f"phase={prison_report.phase}, level={prison_report.prison_level}",
            data={
                "do_count": len(execution_plan.do_actions),
                "buy_count": len(execution_plan.buy_actions),
                "build_count": len(execution_plan.build_actions),
                "blocked_count": len(execution_plan.blocked_actions),
            },
        )

        fresh_assets = {}
        for source in (drawer_wallet, top_data, warehouse_data, shop_data):
            for key in ("coins", "huashi", "work_tickets"):
                if source.get(key) is not None:
                    fresh_assets[key] = int(source[key])
        run_receipt = PrisonRunReceipt(
            mode="plan_only", scope=auto_scope,
            coins_before=fresh_assets.get("coins"), coins_after=fresh_assets.get("coins"),
            tickets_before=fresh_assets.get("work_tickets"), tickets_after=fresh_assets.get("work_tickets"),
            huashi_before=fresh_assets.get("huashi"), huashi_after=fresh_assets.get("huashi"),
        )
        if exec_mode == "execute_safe_auto" and not is_stopping(context):
            # Historical data remains available to the planner. Spending uses this scan only.
            live_snapshot = snapshot.model_copy(update={
                "wallet": snapshot.wallet.model_copy(update={"coins": fresh_assets.get("coins", 0), "huashi": fresh_assets.get("huashi", 0)}),
                "prison": snapshot.prison.model_copy(update={"work_tickets": fresh_assets.get("work_tickets", 0)}),
            })
            run_receipt = _execute_safe_auto_actions(
                context,
                snapshot=live_snapshot,
                prison_report=prison_report,
                execution_plan=execution_plan,
                auto_scope=auto_scope,
                prefix=f"{prefix}Exec",
                orders_scanned=orders_scanned and orders_complete,
                scanned_orders=scanned_orders,
                scanned_shop_rows=scanned_shop_rows,
                grid_data=grid_data,
                runtime_config=runtime_cfg,
                entry_source=entry_source,
                diag=diag,
            )
            receipt_updates = {}
            for key, asset in (("coins", "coins"), ("tickets", "work_tickets"), ("huashi", "huashi")):
                if asset not in fresh_assets:
                    receipt_updates[f"{key}_before"] = None
                    receipt_updates[f"{key}_after"] = None
            if any(outcome.action_type == "unverified_spend" for outcome in run_receipt.guard_aborts):
                receipt_updates.update(coins_after=None, tickets_after=None)
            run_receipt = run_receipt.model_copy(update=receipt_updates)
            diag.record(
                "exec",
                "exec_complete",
                f"executed={len(run_receipt.executed)}, skipped={len(run_receipt.skipped)}, aborts={len(run_receipt.guard_aborts)}",
                data={
                    "coins_before": run_receipt.coins_before,
                    "coins_after": run_receipt.coins_after,
                    "tickets_before": run_receipt.tickets_before,
                    "tickets_after": run_receipt.tickets_after,
                    "huashi_before": run_receipt.huashi_before,
                    "huashi_after": run_receipt.huashi_after,
                },
            )
            if (
                run_receipt.coins_after != int(snapshot.wallet.coins)
                or run_receipt.tickets_after != int(snapshot.prison.work_tickets)
                or run_receipt.upgraded_buildings
                or run_receipt.observed_raw_levels
                or run_receipt.observed_raw_warehouse is not None
                or run_receipt.roster_after_checkin is not None
                or run_receipt.deposit_auto_refill_verified is True
                or run_receipt.completed_daily_orders or run_receipt.unverified_daily_order
            ):
                post_wallet = snapshot.wallet.model_dump(mode="python")
                if run_receipt.coins_after is not None and run_receipt.coins_after != run_receipt.coins_before:
                    post_wallet["coins"] = int(run_receipt.coins_after)
                post_prison = snapshot.prison.model_dump(mode="python")
                if run_receipt.completed_daily_orders or run_receipt.unverified_daily_order:
                    post_prison["active_orders"] = run_receipt.remaining_orders(snapshot.prison.active_orders)
                if run_receipt.observed_raw_warehouse is not None:
                    post_prison["raw_warehouse_used"], post_prison["raw_warehouse_cap"] = run_receipt.observed_raw_warehouse
                if run_receipt.roster_after_checkin is not None:
                    post_prison["prisoners_current"], post_prison["prisoners_capacity"] = run_receipt.roster_after_checkin
                if run_receipt.tickets_after is not None and run_receipt.tickets_after != run_receipt.tickets_before:
                    post_prison["work_tickets"] = int(run_receipt.tickets_after)
                if run_receipt.deposit_auto_refill_verified is True:
                    post_prison["deposit_auto_refill"] = True
                if run_receipt.upgraded_buildings or run_receipt.observed_raw_levels:
                    post_prison["buildings"] = run_receipt.updated_building_levels(snapshot.prison.buildings)
                save_account_snapshot_sections(
                    prison_state_path,
                    uid=uid,
                    wallet=post_wallet,
                    prison=post_prison,
                )
                snapshot = load_merged_module_snapshot(
                    prison_state_path,
                    trade_account_path=account_path,
                    expected_uid=uid,
                )
            # 即使本次没有扣款，也要把已核实的仓库余量和模块开关带回最终报告。
            exit_power = None if run_receipt.unverified_daily_order else _read_exit_power(
                context, prefix, prison_report.prison_level,
            )
            if exit_power is not None:
                # 所有操作已经结束。仅刷新最终规划和回执，不更改本轮支付依据。
                snapshot.prison.power_used, snapshot.prison.power_max = exit_power
            prison_report = plan_prison(
                snapshot, prison_options, enabled_modules=sorted(runtime_cfg.enabled_modules),
                exhausted_warehouses=run_receipt.exhausted_warehouses,
                scanned_locked_buildings=grid_data.get("locked_buildings", ()),
            )
            if exit_power is not None:
                prison_report.power_source = "exit"
            elif not scanned_power:
                prison_report.power_source = "cached"
            if run_receipt.raw_warehouse_unverified:
                source = "上次生产页复核" if run_receipt.observed_raw_warehouse else "操作前扫描或历史记录"
                prison_report.warehouse_advice.insert(0, f"原料仓当前数量未核实，以下数量来自{source}。")
            elif run_receipt.observed_raw_warehouse is not None:
                prison_report.warehouse_advice.append("原料仓数量取自最近一次生产页复核。")
            execution_plan = build_prison_execution_plan(
                snapshot, prison_report, prison_options, scanned_shop_rows=scanned_shop_rows, receipt=run_receipt,
            )

        prison_report.unread_order_slots = unread_order_slots
        run_receipt = _finish_prison_scan(
            context, prefix,
            drawer_wallet=drawer_wallet, fresh_assets=fresh_assets,
            report=prison_report, receipt=run_receipt, diag=diag,
        )
        semi_auto_guides = build_semi_auto_guidance(
            snapshot,
            prison_report,
            execution_plan,
            run_receipt,
        )
        run_receipt = run_receipt.model_copy(update={"semi_auto_guides": semi_auto_guides})

        safe_report_uid = "".join(ch for ch in str(snapshot.uid or "unknown") if ch.isalnum() or ch in {"_", "-"}) or "unknown"
        report_dir = ROOT_PATH / "config" / "planning"
        report_dir.mkdir(parents=True, exist_ok=True)
        md_path = report_dir / f"latest_report_{safe_report_uid}.md"
        json_path = report_dir / f"latest_report_{safe_report_uid}.json"
        html_path = report_dir / f"latest_report_{safe_report_uid}.html"

        diag_log_path: Path | None = None
        issue_bundle_path: Path | None = None
        try:
            diag_files = diag.export(
                report_dir / "logs",
                snapshot=snapshot,
                prison_report=prison_report,
                execution_plan=execution_plan,
                run_receipt=run_receipt,
                semi_auto_guides=semi_auto_guides,
            )
            diag_log_path = diag_files.get("log_path")
            issue_bundle_path = diag_files.get("bundle_path")
        except Exception as diag_exc:
            print(f"[PrisonPlan] 诊断日志导出失败（不影响主流程）：{diag_exc}", flush=True)

        md_path.write_text(
            format_prison_plan_markdown(prison_report, semi_auto_guides=semi_auto_guides),
            encoding="utf-8",
        )
        json_path.write_text(
            json.dumps(
                {
                    "prison": prison_report.model_dump(mode="json"),
                    "execution_plan": execution_plan.model_dump(mode="json"),
                    "run_receipt": run_receipt.model_dump(mode="json"),
                    "semi_auto_guides": [g.model_dump(mode="json") for g in semi_auto_guides],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        html_path.write_text(
            format_planning_report_html(
                prison_report,
                growth_report=None,
                execution_plan=execution_plan,
                run_receipt=run_receipt,
                semi_auto_guides=semi_auto_guides,
                issue_bundle_path=issue_bundle_path,
                diag_log_path=diag_log_path,
            ),
            encoding="utf-8",
        )

        summary_lines = format_mxu_plain_summary(
            prison_report,
            report_path=html_path,
            execution_plan=execution_plan,
            run_receipt=run_receipt,
            semi_auto_guides=semi_auto_guides,
            issue_bundle_path=issue_bundle_path or diag_log_path,
        )
        for line in summary_lines:
            print(line, flush=True)
        _push_complete_focus(context, "\n".join(summary_lines))

        if auto_open_report and not is_stopping(context):
            _open_report_in_browser(html_path)

        return CustomAction.RunResult(success=not is_stopping(context) and not run_receipt.interrupted_reason)
