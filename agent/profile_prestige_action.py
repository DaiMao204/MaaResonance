from __future__ import annotations

import copy
import calendar
import hashlib
import json
import math
import os
import tempfile
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.context import Context


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.utils.action_helpers import ocr_roi
from agent.utils.input_guard import (
    _is_stopping, _raw_screencap, check_pc_game_frame, get_effective_controller_info, is_win32_bg_controller_info,
    run_guarded_click, run_guarded_swipe, sleep_with_stop, wait_mouse_button_released,
)
from maa_resonance.logic.profile_parser import classify_city_unlock_probe
from maa_resonance.logic.profile_parser import clean_text
from maa_resonance.logic.numeric_glyphs import matches_numeric_strip, verify_drink_counter
from maa_resonance.logic.shelf_lot import (
    ShelfLot, StockLine, has_stock_digits, shelf_lot, unresolved_stock_conflicts, verified_stock_line,
)
from maa_resonance.logic.numeric_ocr import (
    entry_score, normalize_number, normalize_ratio, parse_amount, parse_cart, parse_fraction, parse_integer,
    read_fraction, selection_count, tax_rate_units, trusted_entry, unique_value,
)
from maa_resonance.logic.profile_parser import crew_page_signature
from maa_resonance.logic.profile_parser import crew_sort_arrow_down
from maa_resonance.logic.profile_parser import crew_sort_entry
from maa_resonance.logic.profile_parser import crew_sort_tap_point
from maa_resonance.logic.profile_parser import crew_warehouse_readiness
from maa_resonance.logic.profile_parser import drawer_matches_uid_hint
from maa_resonance.logic.profile_parser import load_city_names
from maa_resonance.logic.profile_parser import load_role_names
from maa_resonance.logic.profile_parser import parse_account_uid
from maa_resonance.logic.profile_parser import should_confirm_uid_via_drawer
from maa_resonance.logic.profile_parser import parse_cargo_capacity
from maa_resonance.logic.profile_parser import parse_city_prestige_values
from maa_resonance.logic.profile_parser import parse_city_prestige_values_from_entries
from maa_resonance.logic.profile_parser import parse_role_badges_from_image
from maa_resonance.logic.profile_parser import parse_role_resonance_from_entries
from maa_resonance.logic.profile_parser import parse_role_resonance_texts
from maa_resonance.logic.profile_parser import planner_role_resonance_level
from maa_resonance.logic.profile_parser import normalize_role_resonance_level
from maa_resonance.logic.profile_parser import prestige_values_to_levels
from maa_resonance.logic.profile_parser import resolve_resonance_votes
from maa_resonance.logic.profile_parser import role_resonance_max
from maa_resonance.logic.profile_parser import save_role_badge_debug_crops
from maa_resonance.logic.profile_parser import visible_role_names_from_entries
from maa_resonance.logic.fatigue import huashi_daily_evidence
from maa_resonance.logic.fatigue import huashi_exhausted_seen
from maa_resonance.logic.fatigue import huashi_notice_from_texts
from maa_resonance.logic.fatigue import medicine_inventory_count
from maa_resonance.logic.fatigue import medicine_no_inventory_seen
from maa_resonance.logic.fatigue import strength_status_from_texts
from maa_resonance.logic.manual_trade import calculate_auto_two_city_trade
from maa_resonance.logic.manual_trade import calculate_manual_two_city_trade
from maa_resonance.logic.manual_trade import _complete_product_buy_lot_by_city
from maa_resonance.logic.manual_trade import quote_trade_cart
from maa_resonance.logic.manual_trade import build_default_account_config
from maa_resonance.logic.manual_trade import save_manual_two_city_result
from maa_resonance.logic.navigation_runtime import run_navigation_transition
from maa_resonance.logic.strength_entry import EntryFrame, classify_entry, picker_ready
from maa_resonance.logic.planner import COLUMBA_LOCAL_MARKET_DATA_PATH
from maa_resonance.logic.planner import COLUMBA_TRADE_DATA_PATH
from maa_resonance.logic.planner import PRODUCT_SCAN_BUY_LOT_MIN_TRUST_RATIO
from maa_resonance.logic.planner import RoutePlanOptions
from maa_resonance.logic.planner import TradeMarketUnavailable
from maa_resonance.logic.planner import WULINYUAN_CITY_NAME
from maa_resonance.logic.planner import WULINYUAN_TRADE_ENABLED
from maa_resonance.logic.planner import calculate_product_buy_lot
from maa_resonance.logic.planner import effective_product_buy_lot
from maa_resonance.logic.planner import get_observed_product_buy_lot
from maa_resonance.logic.planner import js_round
from maa_resonance.logic.planner import load_columba_trade_data
from maa_resonance.logic.planner import load_default_tired_data
from maa_resonance.logic.planner import load_station_world_coords
from maa_resonance.logic.planner import normalize_city_name
from maa_resonance.logic.planner import product_buy_lot_trusted
from maa_resonance.logic.task_log import redact_task_record, rotate_task_logs
from maa_resonance.logic.trade_cart import (
    cart_parts, cart_row_conflict, confirm_cart_probe, explicit_cart, has_split_suffix, overlapping_cart,
    repeated_digit_cart,
)
from maa_resonance.logic.trade_parser import checkout_amount, checkout_overlay, checkout_total_is_suffix
from maa_resonance.logic.trade_parser import exchange_tax_rate, trade_amount
from maa_resonance.logic.trade_restock import RestockError, RestockJournal
from maa_resonance.logic.trade_parser import in_exchange_cargo_row, verified_exchange_entries
from maa_resonance.logic.trade_parser import initial_stock_depleted, match_trade_good, stock_overlays, trade_good_labels
from maa_resonance.logic.trade_parser import haggle_percent, labelled_haggle_percent
from maa_resonance.logic.trade_parser import trade_good_clipped_below, trade_good_position_stable, trade_good_row_locked
from maa_resonance.logic.trade_parser import trade_good_row_texts, trade_shelf_top_title
from maa_resonance.logic.trade_parser import trade_list_page_signature
from maa_resonance.logic.trade_parser import trade_list_text_signature
from maa_resonance.logic.trade_parser import visible_product_unlock_status
from maa_resonance.logic.trade_parser import visible_product_unlock_status_from_texts
from maa_resonance.logic.network_guard import is_network_poor_popup_pixels
from maa_resonance.logic.travel_parser import travel_status_from_texts
from maa_resonance.logic.travel_pickup import cruise_hud_state, is_travel_hud
from maa_resonance.logic.travel_pickup_runtime import run_pickup_window
from maa_resonance.logic.pc_launch_recovery import classify_launch_screen
from maa_resonance.logic.route_map import daily_checkin_ocr
from utils.map_probe import destination_map_coordinate_probe
from utils.map_probe import (
    DESTINATION_TITLE_ALIASES, destination_map_vicinity_probe, ensure_city_unlock_map_ready,
    select_city_map_label,
)


TASK_ENTRY = "ReadAccountPrestige"
CITY_UNLOCK_TASK_ENTRY = "ReadAccountCityUnlock"
ROLE_RESONANCE_TASK_ENTRY = "ReadAccountRoleResonance"
CARGO_TASK_ENTRY = "ReadAccountCargoCapacity"
ACCOUNT_PROFILE_TASK_ENTRY = "ReadAccountProfile"
LAUNCH_GAME_TASK_ENTRY = "LaunchGame"
MANUAL_TWO_CITY_TASK_ENTRY = "ManualTwoCityBusiness"
IMPACT_DRILL_BUTTON_LABELS = ["撞击脱离", "撞击脫离", "撞击脱離", "撞击脫離", "撞击准备"]
AUTO_TWO_CITY_TASK_ENTRY = "AutoTwoCityBusiness"
AUTO_TWO_CITY_EXCLUDE_OPTION = "AutoTwoCityExcludeCities"
TRADE_WULINYUAN_DEFAULT_ENABLED = WULINYUAN_TRADE_ENABLED
TRADE_WULINYUAN_DISABLED_REASON = "跑商任务配置已关闭武林源"
TRADE_WULINYUAN_LEGACY_DISABLED_REASONS = {"武林源当前临时关闭"}
MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND = "one_round"
MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED = "until_fatigue_exhausted"
MANUAL_TWO_CITY_ACCOUNT_READ_SMART = "smart"
MANUAL_TWO_CITY_ACCOUNT_READ_FULL = "full"
MANUAL_TWO_CITY_ACCOUNT_READ_NONE = "none"
MANUAL_TWO_CITY_SMART_SCAN_DAILY = "daily"
MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS = "every_3_days"
MANUAL_TWO_CITY_SMART_SCAN_WEEKLY = "weekly"
MANUAL_TWO_CITY_SMART_SCAN_MONTHLY = "monthly"
MANUAL_TWO_CITY_SMART_SCAN_INTERVAL_DAYS = {
    MANUAL_TWO_CITY_SMART_SCAN_DAILY: 1,
    MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS: 3,
    MANUAL_TWO_CITY_SMART_SCAN_WEEKLY: 7,
    MANUAL_TWO_CITY_SMART_SCAN_MONTHLY: 30,
}
MANUAL_TWO_CITY_SMART_SCAN_INTERVAL_LABELS = {
    MANUAL_TWO_CITY_SMART_SCAN_DAILY: "每天",
    MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS: "每 3 天",
    MANUAL_TWO_CITY_SMART_SCAN_WEEKLY: "每周",
    MANUAL_TWO_CITY_SMART_SCAN_MONTHLY: "每月",
}
MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE = "one_round_complete"
MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED = "fatigue_exhausted"
MANUAL_TWO_CITY_TERMINAL_FAILED = "failed"
MANUAL_TWO_CITY_RECOVERY_DEFAULT_MAX_ATTEMPTS = 2
MANUAL_TWO_CITY_RECOVERY_TARGET_LABELS = {
    "current_city": "当前城市",
    "trade_page": "交易所",
    "buy_page": "买入页",
    "sell_page": "卖出页",
    "depart": "买入后出发流程",
    "travel_monitor": "行车监听",
}
MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER = 50
BUY_BOOK_MAX_PER_BATCH = 10
BUY_BOOK_TOOL_TARGET = (1082, 104)
BUY_BOOK_MENU_TARGET = (1082, 162)
BUY_BOOK_INCREMENT_TARGET = (827, 387)
BUY_BOOK_MENU_USE_BUTTON_X = 922
BUY_BOOK_MENU_FALLBACK_TARGETS = ((1082, 162), (1082, 206), (1050, 162))
BUY_BOOK_MENU_CLOSE_TARGETS = ((1082, 104), (450, 100))
BUY_BOOK_TOOL_ROI = [980, 70, 180, 65]
BUY_BOOK_MENU_ROI = [880, 90, 330, 270]
BUY_BOOK_MENU_PANEL_ROI = [560, 60, 480, 660]
BUY_BOOK_POPUP_ROI = [300, 150, 720, 440]
BUY_BOOK_CONFIRM_ROI = [880, 500, 200, 90]
BUY_HAGGLE_BUTTON_ROI = [1080, 405, 190, 120]
BUY_HAGGLE_PERCENT_ROI = [988, 446, 68, 33]
BUY_CART_SELECTED_ROI = [860, 80, 400, 90]
BUY_GOODS_LIST_ROI = [500, 105, 430, 585]
# Both pages have 全部取消 once anything is selected. It is a cart control,
# never evidence for the direction of a trade.
BUY_PAGE_READY_TEXTS = ["预计买入", "全部买入", "买入总价", "砍价幅度"]
BUY_PAGE_CARGO_LOAD_ROI = [880, 360, 390, 72]
BUY_PAGE_CARGO_LOAD_PROBE_ROI = [1070, 360, 210, 72]
BUY_PAGE_TAX_RATE_ROI = [880, 480, 390, 75]
BUY_PAGE_ICON_LOT_ROI = [520, 130, 120, 570]
BUY_PAGE_ROW_ICON_LOT_X = 560
BUY_PAGE_ROW_ICON_LOT_WIDTH = 92
BUY_PAGE_ROW_ICON_LOT_TOP_OFFSET = 38
BUY_PAGE_ROW_ICON_LOT_HEIGHT = 68
BUY_PAGE_ROW_ICON_LOT_MAX_BOTTOM = 712
BUY_PAGE_DIGIT_LOT_X = 578
BUY_PAGE_DIGIT_LOT_WIDTH = 56
BUY_PAGE_DIGIT_LOT_TOP_OFFSET = 54
BUY_PAGE_DIGIT_LOT_HEIGHT = 25
BUY_PAGE_DIGIT_LOT_SCALE = 6
BUY_SELECTION_TOP_ALL_BUY_TARGET = (1060, 126)
BUY_SELECTION_TOP_ALL_BUY_ROI = [860, 80, 400, 90]
PRODUCT_SCAN_LIST_ROI = [500, 105, 430, 585]
PRODUCT_SCAN_VISIBLE_FULL_ROWS = 4
PRODUCT_SCAN_RESET_TOP_MAX_SWIPES = 2
PRODUCT_SCAN_RESET_TOP_BEGIN = (690, 210)
PRODUCT_SCAN_RESET_TOP_END = (690, 560)
PRODUCT_SCAN_PAGE_SCROLL_BEGIN = (690, 560)
PRODUCT_SCAN_PAGE_SCROLL_END = (690, 430)
PRODUCT_SCAN_TARGET_NUDGE_END = (690, 470)
BUY_SELECTION_CARGO_FULL_RATIO = 0.995
POST_BUY_CARGO_VERIFY_PLANNED_RATIO = 0.95
POST_BUY_CARGO_VERIFY_PASS_RATIO = 0.98
POST_BUY_CARGO_VERIFY_PLANNED_LOAD_PASS_RATIO = 0.90
TRADE_SWITCH_TO_SELL_ROI = [0, 600, 430, 100]
TRADE_SWITCH_TO_SELL_TARGET = (336, 669)
TRADE_SWITCH_TO_BUY_ROI = [0, 600, 430, 100]
TRADE_SWITCH_TO_BUY_TARGET = (116, 669)
TRADE_STRENGTH_ENTRY_TARGET = (974, 32)
TRADE_STRENGTH_STATUS_ROI = [820, 0, 460, 70]
TRADE_STRENGTH_STATUS_TEXT = r"\d+\s*/\s*\d+"
RECOVERY_PAGE_BACK_TARGET = (83, 36)
PRE_BUY_CLEANUP_WARN_RATIO = 0.10
PRE_BUY_CLEANUP_RAISE_RATIO = 0.50
PRE_BUY_CLEANUP_RAISE_PERCENT = 20
PRE_BUY_SKIP_BUY_FULL_RATIO = 0.90
PRE_BUY_SKIP_RESTOCK_LOSS_RATIO = 0.50
SELL_CART_SELECTED_ROI = [860, 80, 400, 90]
SELL_CONFIRM_BUTTON_ROI = [880, 585, 360, 115]
SELL_CONFIRM_BUTTON_TARGET = (1056, 647)
SELL_PAGE_READY_TEXTS = ["预计卖出", "全部卖出", "全部出售", "卖出总价", "抬价幅度"]
SELL_ALL_TEXTS = ["全部卖出", "全部出售"]
SELL_CONFIRM_TEXTS = ["确认卖出", "确认出售", "卖出", "出售"]
SELL_REPORT_TEXTS = ["卖出结算报告", "出售结算报告", "触碰空白区域退出"]
SETTLEMENT_REPORT_TEXTS = ["买入结算报告", "卖出结算报告", "出售结算报告", "触碰空白区域退出", "SETTLEMENT REPORT"]
SETTLEMENT_REPORT_CLOSE_TARGETS = ((640, 680), (584, 680), (1080, 680), (640, 630))
TRADE_CONFIRM_POPUP_TEXTS = ["确认", "确定"]
TRADE_CONFIRM_POPUP_ROI = [820, 420, 420, 230]
MARKET_CHANGE_TEXTS = ["行情变动", "行情变化", "价格变动", "价格变化", "价格已变化", "市场行情"]
MARKET_CHANGE_CONFIRM_TEXTS = ["确认", "确定"]
MARKET_CHANGE_CONFIRM_ROI = [860, 430, 260, 230]
TRADE_PRODUCT_LOCK_TEXTS = ["需要解锁", "未解锁", "本城声望达到", "声望达到", "投资方案"]
TRADE_PRODUCT_LOCK_CHECK_ROI = [360, 95, 820, 520]
TRADE_PRODUCT_DETAIL_CLOSE_TARGET = (100, 100)
PRODUCT_STATUS_NORMAL = "normal"
PRODUCT_STATUS_LOCKED = "locked"
PRODUCT_STATUS_MISSING = "missing"
PRODUCT_STATUS_NEVER_SCANNED = "never_scanned"
PRODUCT_STATUSES = {
    PRODUCT_STATUS_NORMAL,
    PRODUCT_STATUS_LOCKED,
    PRODUCT_STATUS_MISSING,
    PRODUCT_STATUS_NEVER_SCANNED,
}
PRODUCT_STATUS_ALIASES = {
    "true": PRODUCT_STATUS_NORMAL,
    "1": PRODUCT_STATUS_NORMAL,
    "yes": PRODUCT_STATUS_NORMAL,
    "unlocked": PRODUCT_STATUS_NORMAL,
    "normal": PRODUCT_STATUS_NORMAL,
    "ok": PRODUCT_STATUS_NORMAL,
    "正常": PRODUCT_STATUS_NORMAL,
    "已解锁": PRODUCT_STATUS_NORMAL,
    "已出现": PRODUCT_STATUS_NORMAL,
    "false": PRODUCT_STATUS_LOCKED,
    "0": PRODUCT_STATUS_LOCKED,
    "no": PRODUCT_STATUS_LOCKED,
    "locked": PRODUCT_STATUS_LOCKED,
    "未解锁": PRODUCT_STATUS_LOCKED,
    "锁定": PRODUCT_STATUS_LOCKED,
    "missing": PRODUCT_STATUS_MISSING,
    "not_found": PRODUCT_STATUS_MISSING,
    "未扫描": PRODUCT_STATUS_MISSING,
    "没扫到": PRODUCT_STATUS_MISSING,
    "缺失": PRODUCT_STATUS_MISSING,
    "never_scanned": PRODUCT_STATUS_NEVER_SCANNED,
    "unknown": PRODUCT_STATUS_NEVER_SCANNED,
    "未扫描过": PRODUCT_STATUS_NEVER_SCANNED,
    "未知": PRODUCT_STATUS_NEVER_SCANNED,
}
PRODUCT_PLANNER_BLOCKED_STATUSES = {PRODUCT_STATUS_LOCKED, PRODUCT_STATUS_MISSING}
PRODUCT_SCAN_REQUIRED_STATUSES = {
    PRODUCT_STATUS_LOCKED,
    PRODUCT_STATUS_MISSING,
    PRODUCT_STATUS_NEVER_SCANNED,
}
PRODUCT_SCAN_MAX_PAGES = 8
PRODUCT_SCAN_OBSERVED_BUY_LOT_MAX = 99999
PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO = 1.5  # Triggers conflict checks only, not a lot size cap.
PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT = 2
PRODUCT_SCAN_SCALED_LOT_ROI_LIMIT = 3
PRODUCT_SCAN_SAVED_FALLBACK_MAX_MISSING = 1
PRODUCT_SCAN_SAVED_FALLBACK_MAX_DEVIATION_RATIO = 0.20
BUY_BOOK_MENU_TEXTS = ["使用进货书", "使用进货采购书", "进货采购书", "进货采买书", "进货书", "采购书", "采买书"]
BUY_BOOK_POPUP_TEXTS = ["是否使用", "增加交易品库存", "确认"]
BUY_HAGGLE_BUTTON_TEXTS = ["议价", "砍价", "降价", "抬价"]
HAGGLE_RETRY_BUTTON = r"^(?:再交涉|重新交涉)(?:\s*[xX×ｘＸ]\s*[1１])?$"
BUY_HAGGLE_UNAVAILABLE_TEXTS = ["议价次数不足", "砍价次数不足", "降价次数不足", "抬价次数不足"]
BUY_HAGGLE_BOOK_POPUP_TEXTS = [
    "议价次数不足",
    "砍价次数不足",
    "抬价次数不足",
    "是否使用",
    "重新议价",
    "请求书",
    "议价书",
    "确认",
]
BUY_HAGGLE_BOOK_POPUP_ROI = [250, 220, 780, 360]
BUY_HAGGLE_BOOK_CONFIRM_ROI = [880, 500, 200, 90]
BUY_HAGGLE_BOOK_CANCEL_ROI = [250, 500, 220, 90]
BUY_HAGGLE_BOOK_CANCEL_TARGET = (315, 537)
HAGGLE_ACTION_TIMEOUT_SECONDS = 180.0
HAGGLE_SETTLE_MAX_READS = 8
HAGGLE_BOOK_MAX_USES_PER_TRADE = 1
FATIGUE_MEDICINE_RESOURCES = {
    "提神棒棒糖": {"restore": 60, "limit_key": "lollipop_use_limit"},
    "提神口香糖": {"restore": 100, "limit_key": "gum_use_limit"},
    "仙人掌提神跳糖": {"restore": 900, "limit_key": "cactus_candy_use_limit"},
}
FATIGUE_RECOVERY_RESOURCE_LABELS = {
    "drink": "喝酒",
    "bento": "便当",
    "medicine": "疲劳药",
    "huashi": "桦石",
}
FATIGUE_MEDICINE_POPUP_MAX_STEPS = 30
HUASHI_MAX_USE_LIMIT = 8
HUASHI_RESTORE_DEFAULT = 150
MXU_WEB_API_DEFAULT_PORT = 12701
MXU_WEB_API_MAX_PORT_ATTEMPTS = 10
_MXU_CONFIG_API_BASE_URL: str | None = None
FATIGUE_DRINK_MAX_ATTEMPTS = 6
FATIGUE_DRINK_ACTION_TEXTS = ["前往休息区", "喝一杯", "喝酒", "饮酒", "小酌"]
FATIGUE_DRINK_SELECT_TEXTS = ["银枝气泡水", "本次免费", "喝一杯吗"]
FATIGUE_DRINK_REST_AREA_TEXTS = ["休息区", "喝一杯", "所有城市合计每日提供"]
FATIGUE_DRINK_CONFIRM_TEXTS = ["确认", "确定", "喝一杯", "喝酒", "饮用", "再喝一杯", "再来一杯"]
FATIGUE_DRINK_REPEAT_TEXTS = ["再喝一杯", "再来一杯"]
FATIGUE_DRINK_REPEAT_CONFIRM_TEXTS = ["还没有到失效时间", "还没到失效时间", "还要再喝一杯吗", "还要再喝", "当前生效", "当天不再提醒"]
FATIGUE_DRINK_SKIP_TEXTS = ["SKIP", "Skip", "skip", "跳过"]
FATIGUE_DRINK_SKIP_CONFIRM_TEXTS = ["是否跳过该段演出", "是否跳过演出", "跳过该段演出"]
FATIGUE_DRINK_COST_CONFIRM_TEXTS = ["使用银枝", "消耗银枝", "是否使用银枝", "使用银枝气泡水", "消耗银枝气泡水"]
FATIGUE_DRINK_RESULT_TEXTS = ["疲劳值已消除", "疲劳已消除", "已消除", "当前生效", "剩余30分钟", "心意"]
FATIGUE_DRINK_UNAVAILABLE_TEXTS = [
    "不在范围内",
    "今日已饮",
    "已经喝",
    "次数不足",
    "无法饮酒",
    "不可饮酒",
    "次数已用完",
    "没有可用次数",
    "今日次数已用完",
    "每日次数已用完",
]
FATIGUE_NO_REMIND_TEXTS = [
    "不再提示",
    "不再提醒",
    "不再弹出",
    "下次跳过",
    "下次不提示",
    "下次不再",
    "当天不再",
    "当日不再",
    "今日不再",
    "本日不再",
]
FATIGUE_STRENGTH_PAGE_TEXTS = ["FATIGUE", "疲劳值", "请选择恢复疲劳值方式", "前往便当柜"]
FATIGUE_BENTO_ENTRY_TEXTS = ["前往便当柜", "便当柜"]
FATIGUE_BENTO_ENTRY_ROI = [900, 480, 360, 200]
FATIGUE_BENTO_PAGE_TEXTS = ["BENTOCABINET", "BOXMEAL", "工作餐", "全部使用", "爱心便当"]
FATIGUE_BENTO_ALL_TEXTS = ["全部使用", "全都使用", "全部使"]
FATIGUE_BENTO_ALL_ROI = [780, 360, 420, 130]
FATIGUE_BENTO_SHORTAGE_TEXTS = ["便当余量不足", "余量不足", "数量不足", "不足"]
FATIGUE_CONFIRM_TEXTS = ["补充", "确认", "确定"]
FATIGUE_BENTO_SUCCESS_TEXTS = ["疲劳值已消除", "已消除", "恢复成功", "疲劳已恢复"]
FATIGUE_BENTO_CONFIRM_PROMPT_TEXTS = ["确定", "确认", "完成", "关闭", "知道了"]
FATIGUE_MEDICINE_POPUP_TEXTS = ["请选择补充次数", "当前疲劳值", "补充后疲劳值", "持有数量", "拥有数量", "补充"]
FATIGUE_MEDICINE_POPUP_ROI = [430, 90, 720, 560]
FATIGUE_MEDICINE_MAX_TEXTS = ["最多", "最大", "MAX", "Max", "max"]
FATIGUE_MEDICINE_PLUS_TARGET = (827, 479)
FATIGUE_MEDICINE_MAX_TARGET = (892, 479)
FATIGUE_MEDICINE_CONFIRM_TARGET = (1000, 585)
FATIGUE_MEDICINE_CANCEL_TARGET = (320, 585)
FATIGUE_MEDICINE_CARD_ROIS = {
    "提神棒棒糖": [540, 190, 230, 220],
    "提神口香糖": [780, 190, 250, 220],
    "仙人掌提神跳糖": [540, 450, 240, 210],
}
FATIGUE_MEDICINE_COUNT_ROIS = {
    "提神棒棒糖": [[658, 284, 87, 30], [658, 282, 84, 34]],
    "提神口香糖": [[898, 284, 87, 30], [898, 282, 84, 34]],
    "仙人掌提神跳糖": [[658, 541, 87, 30], [658, 539, 84, 34]],
}
FATIGUE_MEDICINE_CARD_UNAVAILABLE_TEXTS = ["获取途径", "不在范围内", "库存不足", "数量不足", "无库存", "没有可用"]
FATIGUE_HUASHI_ROI = [760, 420, 260, 235]
FATIGUE_HUASHI_SHOP_PROMPT_TEXTS = ["购买次数不足", "月度商会支援礼包", "商会支援礼包", "前往购买"]
FATIGUE_HUASHI_NOTICE_TEXTS = ["消耗", "桦石", "恢复", "疲劳", *FATIGUE_CONFIRM_TEXTS]
FATIGUE_DRINK_INFO_ANCHOR_TEXTS = ["前往休息区", "REST AREA", "RESTAREA", "休息区"]
FATIGUE_DRINK_INFO_DISMISS_TARGET = (640, 650)
FATIGUE_DRINK_INFO_TEXTS = ["剩余次数", "剩余", "次数", "今日", "每日", "喝酒", "饮酒", r"\d+\s*/\s*\d+"]
FATIGUE_DRINK_INFO_COUNT_KEYWORDS = ["银枝气泡水", "气泡水", "免材料次数", "材料次数", "免费次数", "剩余次数", "休息区"]
FATIGUE_DRINK_INFO_RATIO_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[/／|｜丨\\lI]\s*(\d{1,2})(?!\d)")
MANUAL_TWO_CITY_TRAVEL_STALL_SECONDS = 75.0
MANUAL_TWO_CITY_TRAVEL_STALL_MIN_HITS = 8
MANUAL_TWO_CITY_TRAVEL_STALL_MAX_RESTARTS = 1
TRAVEL_ROUTE_EVENT_TEXTS = ["护卫队迎击", "敌方等级", "诱饵气球", "立即返航", "应对方式", "请选择"]
TRAVEL_HUD_TEXTS = ["目的地", "剩余行程", "巡航"]
ROUTE_SPEED_PROJECTILE_COUNT_ROI = [1010, 650, 125, 70]
ROUTE_SPEED_PROJECTILE_UNAVAILABLE_ROI = [220, 120, 840, 460]
ROUTE_SPEED_PROJECTILE_UNAVAILABLE_TEXTS = [
    "急行弹丸不足",
    "加速弹丸不足",
    "道具不足",
    "数量不足",
    "库存不足",
    "已经用完",
    "已用完",
    "已耗尽",
    "没有可用",
    "无法使用",
]
FATIGUE_DRINK_OCR_EXPECTED = list(
    dict.fromkeys(
        FATIGUE_DRINK_ACTION_TEXTS
        + FATIGUE_DRINK_SELECT_TEXTS
        + FATIGUE_DRINK_REST_AREA_TEXTS
        + FATIGUE_DRINK_CONFIRM_TEXTS
        + FATIGUE_DRINK_SKIP_TEXTS
        + FATIGUE_DRINK_SKIP_CONFIRM_TEXTS
        + FATIGUE_DRINK_REPEAT_CONFIRM_TEXTS
        + FATIGUE_DRINK_COST_CONFIRM_TEXTS
        + FATIGUE_DRINK_RESULT_TEXTS
        + FATIGUE_DRINK_UNAVAILABLE_TEXTS
        + FATIGUE_NO_REMIND_TEXTS
        + FATIGUE_STRENGTH_PAGE_TEXTS
        + ["跳过演出"]
    )
)
CREW_SCROLL_STALE_LIMIT = 2
CREW_SCAN_PAGE_COUNT = 24
CITY_UNLOCK_TARGETS = (
    "7号自由港",
    "武林源",
    "阿妮塔战备工厂",
    "阿妮塔能源研究所",
    "阿妮塔发射中心",
    "汇流塔",
    "海角城",
    "远星大桥",
    "贡露城",
    "澄明数据中心",
    "修格里城",
    "铁盟哨站",
    "曼德矿场",
    "淘金乐园",
    "荒原站",
    "云岫桥基地",
    "栖羽站",
    "岚心城",
    "黑月游乐城",
    "维蒂林场",
    "塔图站",
)
CITY_UNLOCK_STATUS_LABELS = {
    "available": "开放",
    "unavailable": "未开放",
    "unknown": "未知",
}
CITY_PANEL_NAMES = {
    alias: city
    for city in CITY_UNLOCK_TARGETS
    for alias in DESTINATION_TITLE_ALIASES.get(city, [city])
}

_PRESTIGE_STATE: dict[str, Any] = {}
_CITY_UNLOCK_STATE: dict[str, Any] = {}
_ROLE_RESONANCE_STATE: dict[str, Any] = {}
_CARGO_STATE: dict[str, Any] = {}
_MANUAL_TWO_CITY_STATE: dict[str, Any] = {}
_FATIGUE_RECOVERY_STATE: dict[str, Any] = {}
_STATE_RECOVERY_STATE: dict[str, Any] = {}
_FATIGUE_DRINK_LOG_TASK_ENTRY = MANUAL_TWO_CITY_TASK_ENTRY
_PROFILE_UID = ""
_STDOUT_LOG_TASK_HEADERS: set[str] = set()

_TASK_STDOUT_LABELS = {
    TASK_ENTRY: "读取账号配置",
    CITY_UNLOCK_TASK_ENTRY: "城市开放读取",
    ROLE_RESONANCE_TASK_ENTRY: "乘员共振读取",
    CARGO_TASK_ENTRY: "货仓大小读取",
    ACCOUNT_PROFILE_TASK_ENTRY: "账号配置读取",
    LAUNCH_GAME_TASK_ENTRY: "启动游戏",
    MANUAL_TWO_CITY_TASK_ENTRY: "手动双城跑商",
    AUTO_TWO_CITY_TASK_ENTRY: "自动双城跑商",
}


def _append_debug_payload(event: str, payload: dict[str, Any]) -> None:
    if event != "profile_city_unlock_move_to_city":
        return
    try:
        debug_dir = PROJECT_ROOT / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
        with (debug_dir / "city_unlock_move_debug.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str))
            handle.write("\n")
    except Exception:
        pass


def _json_payload(event: str, payload: dict[str, Any]) -> None:
    stdout = _env_truthy("MAA_RESONANCE_DEBUG_STDOUT_JSON")
    if not stdout and event != "profile_city_unlock_move_to_city":
        return
    safe = redact_task_record(payload, _PROFILE_UID, _MANUAL_TWO_CITY_STATE.get("account_identity_uid"))
    _append_debug_payload(event, safe)
    if stdout:
        print(json.dumps({"event": event, **safe}, ensure_ascii=False, default=str), flush=True)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_truthy_default(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _stdout_user_log(task_entry: str, level: str, message: str) -> None:
    if os.environ.get("MAA_RESONANCE_LOG_STDOUT", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    style = os.environ.get("MAA_RESONANCE_LOG_STDOUT_STYLE", "compact").strip().lower()
    if style == "full":
        print(f"[MaaResonance][{task_entry}][{level}] {message}", flush=True)
        return
    if style == "message":
        print(message, flush=True)
        return
    if task_entry not in _STDOUT_LOG_TASK_HEADERS:
        print(f"--- {_TASK_STDOUT_LABELS.get(task_entry, task_entry)} ---", flush=True)
        _STDOUT_LOG_TASK_HEADERS.add(task_entry)
    print(f"[{level}] {message}", flush=True)


def _task_dir(task_entry: str) -> Path:
    return PROJECT_ROOT / "config" / "tasks" / task_entry


def _task_log_jsonl_path(task_entry: str) -> Path:
    return _task_dir(task_entry) / "run_log.jsonl"


def _task_log_text_path(task_entry: str) -> Path:
    return _task_dir(task_entry) / "run_log.txt"


def _reset_user_log(task_entry: str) -> None:
    _STDOUT_LOG_TASK_HEADERS.discard(task_entry)
    log_dir = _task_dir(task_entry)
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        rotate_task_logs(log_dir)
    except OSError:
        # Preserve the current file if a log viewer holds it open.
        print("[MaaResonance] 无法轮转任务日志，将继续追加当前记录。", flush=True)


def _append_user_log(
    task_entry: str,
    message: str,
    *,
    run_id: str = "",
    level: str = "info",
    event: str = "task_log",
    data: dict[str, Any] | None = None,
) -> None:
    try:
        # The two entries share the downstream trade pipeline. An explicit
        # startup run ID takes precedence over the preceding task's state.
        if task_entry == MANUAL_TWO_CITY_TASK_ENTRY and (
            not run_id or run_id == _MANUAL_TWO_CITY_STATE.get("run_id")
        ):
            task_entry = _manual_two_city_current_task_entry()
            run_id = run_id or str(_MANUAL_TWO_CITY_STATE.get("run_id") or "")
        log_dir = _task_dir(task_entry)
        log_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "level": level,
            "event": event,
            "task_entry": task_entry,
            "message": message,
        }
        if run_id:
            record["run_id"] = run_id
        if data:
            record["data"] = data
        if event == "task_started":
            record["uid_masked"] = True
        record = redact_task_record(record, _PROFILE_UID, _MANUAL_TWO_CITY_STATE.get("account_identity_uid"))
        message = record["message"]
        with _task_log_jsonl_path(task_entry).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str))
            handle.write("\n")
        with _task_log_text_path(task_entry).open("a", encoding="utf-8") as handle:
            handle.write(f"[{record['time']}] {message}\n")
        _stdout_user_log(task_entry, level, message)
    except Exception:
        pass


def _start_user_log(task_entry: str, run_id: str, message: str) -> None:
    _reset_user_log(task_entry)
    _append_user_log(task_entry, message, run_id=run_id, event="task_started")


@AgentServer.custom_action("launch_game_start")
class LaunchGameStartAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        run_id = f"launch-{int(time.time())}"
        _start_user_log(LAUNCH_GAME_TASK_ENTRY, run_id, "启动游戏：正在检查游戏画面。")
        _json_payload("launch_game_start", {"ok": True, "run_id": run_id})
        return True




@AgentServer.custom_action("pc_launch_game_recover")
class PcLaunchGameRecoverAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        started = time.monotonic()
        deadline = started + 60.0
        hard_deadline = started + 3600.0
        prompts = {"title": "已点击进入游戏的标题提示。", "download": "已点击游戏内资源更新确认。",
                   "notice": "已点击公告退出区域。", "reward": "已点击登录奖励的退出区域。",
                   "promotion": "已点击活动宣传页退出区域，等待确认主界面。"}
        attempts = dict.fromkeys(prompts, 0)
        high_water = {}
        waiting_for_update = False
        download_started = False
        received_frame = False
        activity_returns = 0
        awaiting_lobby_confirmation = False
        while time.monotonic() < min(deadline, hard_deadline):
            # The generic screenshot guard may click network dialogs. LaunchGame only handles
            # its own recognised prompts after checking the same frame for authentication.
            image = _raw_screencap(context)
            if image is not None and image.shape[:2] != (720, 1280):
                height, width = image.shape[:2]
                _append_user_log(
                    LAUNCH_GAME_TASK_ENTRY,
                    f"PC 控制器输出 {width}×{height}，请将游戏客户区调整为 16:9 并保持短边缩放到 720。",
                    level="error", event="pc_launch_game_frame_failed",
                )
                return False
            delay = 1.0
            saw_lobby = False
            if image is not None and image.any():
                received_frame = True
                entries = ocr_roi(context, image, "PcLaunchGameScreenOcr", [0, 0, 1280, 720], include_score=True)
                screen = classify_launch_screen(entries)
                if screen.kind == "auth":
                    _append_user_log(LAUNCH_GAME_TASK_ENTRY, "请在游戏窗口手工完成账号登录或身份验证，然后重新运行启动游戏。",
                                     level="error", event="pc_launch_game_manual_login")
                    return False
                if screen.kind == "manual":
                    _append_user_log(LAUNCH_GAME_TASK_ENTRY, "游戏提示需要人工处理客户端更新、下载异常或退出，请查看当前窗口。",
                                     level="error", event="pc_launch_game_manual_update")
                    return False
                if screen.kind == "progress":
                    download_started |= screen.past_download_prompt
                    previous = high_water.get(screen.stage)
                    if previous is None or any(now > old for now, old in zip(screen.progress, previous)):
                        deadline = time.monotonic() + 300.0
                        high_water[screen.stage] = screen.progress if previous is None else tuple(
                            max(now, old) for now, old in zip(screen.progress, previous)
                        )
                        if not waiting_for_update:
                            _append_user_log(LAUNCH_GAME_TASK_ENTRY, "游戏正在下载、安装或校验资源，等待更新完成。",
                                             event="pc_launch_game_update_progress")
                    waiting_for_update = True
                    delay = 2.0
                # The prompt can linger over a loading transition. Exhausting the
                # input budget only stops further clicks, not observation. Never
                # extend the existing deadline for an exhausted prompt.
                elif (screen.point is not None and attempts[screen.kind] < 3
                      and not (screen.kind == "download" and download_started)):
                    attempts[screen.kind] += 1
                    if not run_guarded_click(context, "PcLaunchGamePromptClick", *screen.point):
                        return False
                    if attempts[screen.kind] == 1:
                        _append_user_log(LAUNCH_GAME_TASK_ENTRY, prompts[screen.kind],
                                         event=f"pc_launch_game_clicked_{screen.kind}")
                    if screen.kind == "download":
                        download_started = True
                        deadline = time.monotonic() + 300.0
                        waiting_for_update = True
                    else:
                        deadline = time.monotonic() + 60.0
                        waiting_for_update = False
                    delay = 4.0 if screen.kind == "download" else 2.0
                elif screen.kind == "activity":
                    from maa_resonance.logic.daily_routine import (
                        TOP_HOME_POINT, is_top_back_button_visible, is_top_home_button_visible,
                    )
                    if (activity_returns < 2 and is_top_home_button_visible(image)
                            and is_top_back_button_visible(image)):
                        activity_returns += 1
                        if not run_guarded_click(context, "PcLaunchActivityHome", *TOP_HOME_POINT):
                            return False
                        delay = 2.0
                elif screen.kind == "exchange":
                    # Already in-game. WakeUp owns navigation out of the exchange.
                    return True
                elif screen.kind == "observe":
                    saw_lobby = any(getattr(context.run_recognition(node, image), "hit", False) for node in
                                    ("StateRecoveryMainMapReadyByTemplate", "StateRecoveryMainMapReadyByOcr"))
                    if saw_lobby:
                        if awaiting_lobby_confirmation:
                            return True
                        # A cold login can briefly show the lobby before the daily calendar covers it.
                        delay = 3.0
                    elif any(getattr(context.run_recognition(node, image), "hit", False) for node in (
                            "LaunchGameAlreadyRunningTravelEvent", "LaunchGameAlreadyRunningTravelHud",
                            "LaunchGameAlreadyRunningBattleSelector", "LaunchGameAlreadyRunningFightActive")):
                        return True
            awaiting_lobby_confirmation = saw_lobby
            if not sleep_with_stop(context, delay):
                return False
        if waiting_for_update:
            _append_user_log(LAUNCH_GAME_TASK_ENTRY, "游戏资源更新未在限定时间内完成，请检查下载进度、网络和可用空间。",
                             level="error", event="pc_launch_game_update_timeout")
        elif received_frame:
            _append_user_log(LAUNCH_GAME_TASK_ENTRY, "未能确认游戏已进入主界面、行车或战斗，请检查当前窗口并手工处理。",
                             level="error", event="pc_launch_game_unrecognized")
        else:
            _append_user_log(LAUNCH_GAME_TASK_ENTRY, "等待 PC 游戏画面超时，一直没有截图或仅收到纯黑截图，请还原游戏窗口并重试。",
                             level="error", event="pc_launch_game_frame_failed")
        return False


@AgentServer.custom_action("launch_game_already_running")
class LaunchGameAlreadyRunningAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        source = str(params.get("source") or "unknown").strip()
        if source == "battle_selector":
            message = "启动游戏：当前在作战选关页，跳过启动应用。"
        elif source.startswith("travel"):
            message = "启动游戏：检测到游戏已在行车途中，跳过启动应用。"
        else:
            message = "启动游戏：检测到游戏已在运行，跳过启动应用，直接进入状态恢复。"
        _append_user_log(
            LAUNCH_GAME_TASK_ENTRY,
            message,
            event="launch_game_already_running",
            data={"source": source, "texts": _ocr_texts(argv)[:30]},
        )
        _json_payload("launch_game_already_running", {"ok": True, "source": source})
        return True


@AgentServer.custom_action("launch_game_start_app")
class LaunchGameStartAppAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _append_user_log(
            LAUNCH_GAME_TASK_ENTRY,
            "启动游戏：未检测到现有游戏界面，正在打开应用。",
            event="launch_game_start_app",
        )
        _json_payload("launch_game_start_app", {"ok": True})
        return True


@AgentServer.custom_action("launch_game_complete")
class LaunchGameCompleteAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _append_user_log(
            LAUNCH_GAME_TASK_ENTRY,
            "启动游戏完成：已确认游戏处于可识别运行状态。",
            event="launch_game_complete",
        )
        _json_payload("launch_game_complete", {"ok": True})
        return True


@AgentServer.custom_action("launch_game_failed")
class LaunchGameFailedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _append_user_log(
            LAUNCH_GAME_TASK_ENTRY,
            "启动游戏失败：未能在限定流程内到达主界面。",
            level="error",
            event="launch_game_failed",
        )
        _json_payload("launch_game_failed", {"ok": False})
        return False


@AgentServer.custom_action("state_recovery_travel_detected")
class StateRecoveryTravelDetectedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        global _STATE_RECOVERY_STATE
        params = _argv_param(argv)
        kind = str(params.get("kind") or "unknown").strip()
        texts = _ocr_texts(argv)
        _STATE_RECOVERY_STATE["travel_detected"] = {
            "kind": kind,
            "texts": texts[:30],
            "time": time.time(),
        }
        _json_payload("state_recovery_travel_detected", {"ok": True, "kind": kind, "texts": texts[:30]})
        return True


@AgentServer.custom_action("account_profile_read_failed")
class AccountProfileReadFailedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        travel_detected = _STATE_RECOVERY_STATE.pop("travel_detected", None)
        if travel_detected:
            message = "读取账号配置失败：当前处于行车途中或行车事件界面，无法从主界面开始读取。"
            data = {"reason": "travel_detected", **travel_detected}
        else:
            message = "读取账号配置失败：状态恢复未能回到主界面。"
            data = None
        _append_user_log(
            ACCOUNT_PROFILE_TASK_ENTRY,
            message,
            level="error",
            event="account_profile_read_failed",
            data=data,
        )
        _json_payload("account_profile_read_failed", {"ok": False, "travel_detected": bool(travel_detected)})
        return False


def _json_param_from_attr(argv: Any, attr_name: str) -> dict[str, Any]:
    raw = getattr(argv, attr_name, None)
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def _argv_param(argv: CustomAction.RunArg) -> dict[str, Any]:
    return _json_param_from_attr(argv, "custom_action_param")


def _custom_recognition_param(argv: CustomRecognition.AnalyzeArg) -> dict[str, Any]:
    return _json_param_from_attr(argv, "custom_recognition_param")


def _box_xywh(box: Any) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    if isinstance(box, dict):
        try:
            return (
                int(box.get("x", box.get(0, 0)) or 0),
                int(box.get("y", box.get(1, 0)) or 0),
                int(box.get("w", box.get("width", box.get(2, 0))) or 0),
                int(box.get("h", box.get("height", box.get(3, 0))) or 0),
            )
        except (TypeError, ValueError):
            return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return int(box[0]), int(box[1]), int(box[2]), int(box[3])
        except (TypeError, ValueError):
            return None
    try:
        return (
            int(getattr(box, "x")),
            int(getattr(box, "y")),
            int(getattr(box, "w")),
            int(getattr(box, "h")),
        )
    except (TypeError, ValueError, AttributeError):
        return None


def _collect_ocr_result_objects(detail: Any) -> list[Any]:
    if detail is None:
        return []
    results: list[Any] = []
    for attr in ("all_results", "filtered_results"):
        results.extend(getattr(detail, attr, None) or [])
    best = getattr(detail, "best_result", None)
    if best is not None:
        results.append(best)
    raw_sources = []
    if isinstance(detail, dict):
        raw_sources.extend([detail, detail.get("detail"), detail.get("raw_detail")])
    else:
        raw_sources.extend([getattr(detail, "detail", None), getattr(detail, "raw_detail", None)])
    for raw in raw_sources:
        if not isinstance(raw, dict):
            continue
        results.extend(raw.get("all") or [])
        results.extend(raw.get("filtered") or [])
        raw_best = raw.get("best")
        if raw_best:
            results.append(raw_best)
    return results


def _ocr_texts_from_detail(detail: Any) -> list[str]:
    texts: list[str] = []

    def visit(value: Any) -> None:
        if value is None:
            return
        text = getattr(value, "text", None)
        if text is None and isinstance(value, dict):
            text = value.get("text")
        if text is not None:
            normalized = str(text).strip()
            if normalized:
                texts.append(normalized)
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for result in _collect_ocr_result_objects(detail):
        visit(result)
    return list(dict.fromkeys(texts))


def _ocr_texts(argv: CustomAction.RunArg) -> list[str]:
    return _ocr_texts_from_detail(getattr(argv, "reco_detail", None))


def _texts_contain_any(texts: list[str], expected: list[str]) -> bool:
    cleaned = [clean_text(text) for text in texts if str(text).strip()]
    return any(clean_text(item) and clean_text(item) in text for item in expected for text in cleaned)


def _ocr_entries_from_detail(
    detail: Any, *, verified: bool = False, include_score: bool = False,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen: dict[tuple[str, int, int, int, int], int] = {}

    def add_result(result: Any) -> None:
        score = result.get("score") if isinstance(result, dict) else getattr(result, "score", None)
        if verified:
            # all_results also contains candidates rejected by MaaFramework.
            # A hit elsewhere in the frame does not qualify this individual box.
            if not trusted_entry({"score": score}, min_score=0.7):
                return
        text = getattr(result, "text", None)
        if text is None and isinstance(result, dict):
            text = result.get("text")
        if text is None:
            return
        box = getattr(result, "box", None)
        if box is None and isinstance(result, dict):
            box = result.get("box")
        position = result.get("position") if isinstance(result, dict) else None
        xywh = _box_xywh(box)
        if xywh is None and isinstance(position, list) and position:
            points = [
                (float(point[0] or 0), float(point[1] or 0))
                for point in position
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if points:
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                xywh = (int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys)))
        if xywh is None:
            return
        x, y, w, h = xywh
        item = {
            "text": str(text),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "center_x": x + w / 2,
            "center_y": y + h / 2,
        }
        if include_score:
            item["score"] = entry_score({"score": score})
        key = (item["text"], x, y, w, h)
        if key not in seen:
            seen[key] = len(entries)
            entries.append(item)
        elif include_score and item["score"] is not None:
            # Maa returns a box in all/filtered/best. A repeated box is one
            # observation. Keep different texts at that position for vetoes.
            old = entries[seen[key]]
            if old["score"] is None or item["score"] > old["score"]:
                old["score"] = item["score"]

    def visit(value: Any) -> None:
        if value is None:
            return
        if getattr(value, "text", None) is not None or (isinstance(value, dict) and "text" in value):
            add_result(value)
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for result in _collect_ocr_result_objects(detail):
        visit(result)
    return entries


def _ocr_entries(argv: CustomAction.RunArg, *, include_score: bool = False) -> list[dict[str, Any]]:
    return _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=include_score)


def _int_param(params: dict[str, Any], key: str, default: int, *, minimum: int | None = None) -> int:
    try:
        value = int(params.get(key) if params.get(key) not in (None, "") else default)
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        return max(minimum, value)
    return value


def _trade_wulinyuan_enabled(state: dict[str, Any] | None = None) -> bool:
    if not TRADE_WULINYUAN_DEFAULT_ENABLED:
        return False
    current_state = state if isinstance(state, dict) and "wulinyuan_enabled" in state else _MANUAL_TWO_CITY_STATE
    if not isinstance(current_state, dict) or "wulinyuan_enabled" not in current_state:
        return True
    value = current_state.get("wulinyuan_enabled")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled", "启用", "开启", "是"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled", "禁用", "关闭", "否"}:
        return False
    return True


def _trade_wulinyuan_disabled(state: dict[str, Any] | None = None) -> bool:
    return not _trade_wulinyuan_enabled(state)


def _initial_state() -> dict[str, Any]:
    return {
        "ok": False,
        "task_entry": TASK_ENTRY,
        "uid": _current_profile_uid(),
        "profile_read_run_id": time.strftime("%Y%m%d_%H%M%S"),
        "completed_parts": [],
        "prestige_by_city": {},
        "prestige_value_by_city": {},
        "prestige_texts": [],
        "prestige_pages": [],
    }


def _state_for_page(page_index: int) -> dict[str, Any]:
    global _PRESTIGE_STATE
    if page_index <= 1 or not _PRESTIGE_STATE:
        _PRESTIGE_STATE = _initial_state()
        _start_user_log(
            TASK_ENTRY,
            str(_PRESTIGE_STATE["profile_read_run_id"]),
            "开始读取账号配置-城市声望",
        )
    return _PRESTIGE_STATE


def _initial_cargo_state() -> dict[str, Any]:
    return {
        "ok": False,
        "task_entry": CARGO_TASK_ENTRY,
        "uid": _current_profile_uid(),
        "profile_read_run_id": time.strftime("%Y%m%d_%H%M%S"),
        "completed_parts": [],
        "cargo_capacity": None,
        "cargo_texts": [],
    }


def _cargo_state(*, reset: bool = False) -> dict[str, Any]:
    global _CARGO_STATE
    if reset or not _CARGO_STATE:
        _CARGO_STATE = _initial_cargo_state()
        _start_user_log(
            CARGO_TASK_ENTRY,
            str(_CARGO_STATE["profile_read_run_id"]),
            "开始读取账号配置-货仓大小",
        )
    return _CARGO_STATE


def _record_profile_uid(texts: list[str]) -> dict[str, Any]:
    global _PROFILE_UID
    uid = parse_account_uid(texts)
    identity_state = _MANUAL_TWO_CITY_STATE or {}
    if identity_state.get("account_identity_confirmed") and uid != identity_state.get("account_identity_uid"):
        _manual_two_city_account_identity_failed(
            identity_state, "账号资料读取时 UID 与本轮已确认账号不一致或无法识别，已停止，未写入账号配置。"
        )
        return {"ok": False, "uid": "unknown", "observed_uid": uid, "config_path": "", "texts": texts[:12]}
    _PROFILE_UID = uid or ""
    if not uid:
        _append_user_log(
            ACCOUNT_PROFILE_TASK_ENTRY,
            "账号 UID 识别失败，已清除上次账号标识，本次不写入账号配置。",
            level="error",
            event="account_profile_uid_read_failed",
            data={"texts": texts[:8]},
        )
        return {"ok": False, "uid": "unknown", "config_path": "", "texts": texts[:12]}
    state = {
        "ok": bool(uid),
        "task_entry": ACCOUNT_PROFILE_TASK_ENTRY,
        "uid": _current_profile_uid(),
        "uid_texts": texts[:20],
        "profile_read_run_id": time.strftime("%Y%m%d_%H%M%S"),
        "completed_parts": ["read_uid"],
    }
    path = _save_profile_result(copy.deepcopy(state), task_entry=ACCOUNT_PROFILE_TASK_ENTRY)
    level = "info" if uid else "warning"
    _append_user_log(
        ACCOUNT_PROFILE_TASK_ENTRY,
        f"账号 UID 识别{'完成' if uid else '失败'}：{_current_profile_uid()}",
        run_id=str(state["profile_read_run_id"]),
        level=level,
        event="account_profile_uid_read",
        data={"uid": _current_profile_uid(), "config_path": path, "texts": texts[:8]},
    )
    return {"ok": bool(uid), "uid": _current_profile_uid(), "config_path": path, "texts": texts[:12]}


def _record_cargo_capacity(texts: list[str]) -> dict[str, Any]:
    state = _cargo_state(reset=not _CARGO_STATE)
    run_id = str(state.get("profile_read_run_id") or "")
    capacity = parse_cargo_capacity(texts)
    state["uid"] = _current_profile_uid()
    state["cargo_capacity"] = capacity
    state["cargo_texts"] = texts[:20]
    state["ok"] = capacity is not None
    completed = state.setdefault("completed_parts", [])
    if "read_cargo" not in completed:
        completed.append("read_cargo")
    config_path = _save_profile_result(copy.deepcopy(state), task_entry=CARGO_TASK_ENTRY)
    level = "info" if capacity is not None else "warning"
    _append_user_log(
        CARGO_TASK_ENTRY,
        f"货仓大小读取{'完成' if capacity is not None else '失败'}：{capacity if capacity is not None else '未识别'}",
        run_id=run_id,
        level=level,
        event="cargo_capacity_read",
        data={"cargo_capacity": capacity, "config_path": config_path, "texts": texts[:12]},
    )
    return {
        "ok": capacity is not None,
        "cargo_capacity": capacity,
        "config_path": config_path,
        "texts": texts[:12],
    }


def _task_config_path(task_entry: str) -> Path:
    return _task_dir(task_entry) / "account_profile.json"


def _safe_account_uid(uid: Any) -> str:
    text = str(uid or "").strip()
    match = re.search(r"\d{4,}", text)
    return match.group(0) if match else "unknown"


def _account_config_path(uid: Any) -> Path:
    return PROJECT_ROOT / "config" / "accounts" / f"{_safe_account_uid(uid)}.json"


def _is_real_account_config_path(path: Path) -> bool:
    name = path.name.lower()
    if name == "unknown.json":
        return False
    if name.endswith(".product_status_report.json"):
        return False
    if name.endswith(".corrupted_report_backup.json"):
        return False
    return path.suffix.lower() == ".json"


def _current_profile_uid() -> str:
    return _safe_account_uid(_PROFILE_UID)


def _load_profile_result(task_entry: str) -> dict[str, Any]:
    config_path = _task_config_path(task_entry)
    if not config_path.exists():
        return {}
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    result = payload.get("profile_read_result") if isinstance(payload, dict) else {}
    return result if isinstance(result, dict) else {}


def _load_account_config(uid: Any) -> dict[str, Any]:
    path = _account_config_path(uid)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_json_file(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


_TRADE_PRODUCTS_BY_CITY_CACHE: dict[str, list[str]] | None = None
_TRADE_BUY_LOTS_BY_CITY_CACHE: dict[str, dict[str, int]] | None = None


def _all_buy_goods_by_city() -> dict[str, list[str]]:
    global _TRADE_PRODUCTS_BY_CITY_CACHE
    if _TRADE_PRODUCTS_BY_CITY_CACHE is not None:
        return {city: list(goods) for city, goods in _TRADE_PRODUCTS_BY_CITY_CACHE.items()}
    local_market = _read_json_file(COLUMBA_LOCAL_MARKET_DATA_PATH, {})
    trade_data = _read_json_file(COLUMBA_TRADE_DATA_PATH, {})
    local_buy_prices = local_market.get("buy_prices") if isinstance(local_market, dict) else {}
    products = trade_data.get("products") if isinstance(trade_data, dict) else []
    by_city: dict[str, dict[str, tuple[int, int]]] = {}
    sequence = 0
    if isinstance(local_buy_prices, dict):
        for city, goods in local_buy_prices.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name or not isinstance(goods, dict):
                continue
            city_goods = by_city.setdefault(city_name, {})
            for name, info in goods.items():
                good_name = str(name or "").strip()
                if not good_name or not isinstance(info, dict):
                    continue
                try:
                    price = int(info.get("base_price") or info.get("price") or 0)
                except (TypeError, ValueError):
                    price = 0
                if price <= 0:
                    continue
                city_goods.setdefault(good_name, (price, sequence))
                sequence += 1
    for product in (products if isinstance(products, list) else []):
        if not isinstance(product, dict):
            continue
        name = str(product.get("name") or "").strip()
        buy_prices = product.get("buyPrices") if isinstance(product.get("buyPrices"), dict) else {}
        if not name:
            continue
        for city, raw_price in buy_prices.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name:
                continue
            try:
                price = int(raw_price or 0)
            except (TypeError, ValueError):
                price = 0
            by_city.setdefault(city_name, {}).setdefault(name, (price, sequence))
            sequence += 1
    _TRADE_PRODUCTS_BY_CITY_CACHE = {
        city: [
            name
            for name, _meta in sorted(
                goods.items(),
                key=lambda item: (-int(item[1][0] or 0), int(item[1][1]), item[0]),
            )
        ]
        for city, goods in sorted(by_city.items())
        if goods
    }
    return {city: list(goods) for city, goods in _TRADE_PRODUCTS_BY_CITY_CACHE.items()}


def _all_buy_lots_by_city() -> dict[str, dict[str, int]]:
    global _TRADE_BUY_LOTS_BY_CITY_CACHE
    if _TRADE_BUY_LOTS_BY_CITY_CACHE is not None:
        return {
            city: dict(goods)
            for city, goods in _TRADE_BUY_LOTS_BY_CITY_CACHE.items()
        }
    trade_data = _read_json_file(COLUMBA_TRADE_DATA_PATH, {})
    products = trade_data.get("products") if isinstance(trade_data, dict) else []
    by_city: dict[str, dict[str, int]] = {}
    for product in (products if isinstance(products, list) else []):
        if not isinstance(product, dict):
            continue
        name = str(product.get("name") or "").strip()
        buy_lots = product.get("buyLot") if isinstance(product.get("buyLot"), dict) else {}
        if not name:
            continue
        for city, raw_lot in buy_lots.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name:
                continue
            try:
                lot = int(raw_lot)
            except (TypeError, ValueError):
                continue
            if lot > 0:
                by_city.setdefault(city_name, {})[name] = lot
    _TRADE_BUY_LOTS_BY_CITY_CACHE = {
        city: {good: lot for good, lot in sorted(goods.items())}
        for city, goods in sorted(by_city.items())
        if goods
    }
    return {
        city: dict(goods)
        for city, goods in _TRADE_BUY_LOTS_BY_CITY_CACHE.items()
    }


def _normalize_product_status(value: Any) -> str:
    if isinstance(value, bool):
        return PRODUCT_STATUS_NORMAL if value else PRODUCT_STATUS_LOCKED
    if isinstance(value, (int, float)):
        return PRODUCT_STATUS_NORMAL if int(value) else PRODUCT_STATUS_LOCKED
    text = str(value or "").strip()
    if text in PRODUCT_STATUSES:
        return text
    normalized = PRODUCT_STATUS_ALIASES.get(text.lower()) or PRODUCT_STATUS_ALIASES.get(clean_text(text))
    if normalized:
        return normalized
    return PRODUCT_STATUS_NEVER_SCANNED


def _product_status_by_city(value: Any) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, dict[str, str]] = {}
    for city, goods in value.items():
        city_name = normalize_city_name(str(city or "").strip())
        if not city_name or not isinstance(goods, dict):
            continue
        city_status: dict[str, str] = {}
        for good, status in goods.items():
            good_name = str(good or "").strip()
            if not good_name:
                continue
            city_status[good_name] = _normalize_product_status(status)
        if city_status:
            result[city_name] = city_status
    return result


def _complete_product_status_by_city(value: Any) -> dict[str, dict[str, str]]:
    merged = _product_status_by_city(value)
    full: dict[str, dict[str, str]] = {
        city: {good: PRODUCT_STATUS_NEVER_SCANNED for good in goods}
        for city, goods in _all_buy_goods_by_city().items()
    }
    for city, goods in merged.items():
        city_status = full.setdefault(city, {})
        for good, status in goods.items():
            city_status[good] = status
    return {
        city: {good: status for good, status in sorted(goods.items())}
        for city, goods in sorted(full.items())
        if goods
    }


def _merge_product_status_by_city(*values: Any, include_defaults: bool = False) -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for value in values:
        for city, goods in _product_status_by_city(value).items():
            city_status = merged.setdefault(city, {})
            for good, status in goods.items():
                normalized = _normalize_product_status(status)
                previous = city_status.get(good)
                if previous and previous != PRODUCT_STATUS_NEVER_SCANNED and normalized == PRODUCT_STATUS_NEVER_SCANNED:
                    continue
                if (
                    isinstance(status, bool)
                    and status is False
                    and previous
                    and previous != PRODUCT_STATUS_NEVER_SCANNED
                ):
                    continue
                city_status[good] = normalized
    if include_defaults:
        return _complete_product_status_by_city(merged)
    return {
        city: {good: status for good, status in sorted(goods.items())}
        for city, goods in sorted(merged.items())
        if goods
    }


def _product_unlock_status_by_city(value: Any) -> dict[str, dict[str, bool]]:
    status = _product_status_by_city(value)
    return {
        city: {good: status_text not in PRODUCT_PLANNER_BLOCKED_STATUSES for good, status_text in goods.items()}
        for city, goods in status.items()
        if goods
    }


def _locked_product_status_by_city(value: Any) -> dict[str, dict[str, bool]]:
    status = _product_status_by_city(value)
    return {
        city: {good: False for good, status_text in goods.items() if status_text in PRODUCT_PLANNER_BLOCKED_STATUSES}
        for city, goods in status.items()
        if any(status_text in PRODUCT_PLANNER_BLOCKED_STATUSES for status_text in goods.values())
    }


def _merge_product_unlock_status_by_city(*values: Any) -> dict[str, dict[str, bool]]:
    return _locked_product_status_by_city(
        _merge_product_status_by_city(*values)
    )


def _city_tax_rate_by_city(*values: Any) -> dict[str, float]:
    rates: dict[str, float] = {}
    for value in values:
        if not isinstance(value, dict):
            continue
        for city, raw_rate in value.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name:
                continue
            try:
                rate = float(raw_rate)
            except (TypeError, ValueError):
                continue
            if rate > 1:
                rate /= 100
            if 0 <= rate <= 1:
                rates[city_name] = rate
    return {
        city: rates[city]
        for city in sorted(rates)
    }


def _product_buy_lot_by_city(*values: Any) -> dict[str, dict[str, int]]:
    lots: dict[str, dict[str, int]] = {}
    for value in values:
        if not isinstance(value, dict):
            continue
        for city, goods in value.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name or not isinstance(goods, dict):
                continue
            city_lots = lots.setdefault(city_name, {})
            for good, raw_lot in goods.items():
                good_name = str(good or "").strip()
                if not good_name:
                    continue
                try:
                    lot = int(raw_lot)
                except (TypeError, ValueError):
                    continue
                if lot > 0:
                    city_lots[good_name] = lot
    return {
        city: {good: lot for good, lot in sorted(goods.items())}
        for city, goods in sorted(lots.items())
        if goods
    }


def _city_trade_read_meta_by_city(*values: Any) -> dict[str, dict[str, Any]]:
    meta_by_city: dict[str, dict[str, Any]] = {}
    for value in values:
        if not isinstance(value, dict):
            continue
        for city, raw_meta in value.items():
            city_name = normalize_city_name(str(city or "").strip())
            if not city_name or not isinstance(raw_meta, dict):
                continue
            meta = meta_by_city.setdefault(city_name, {})
            for key, item in raw_meta.items():
                if item not in ({}, [], None, ""):
                    meta[str(key)] = copy.deepcopy(item)
    return {
        city: meta
        for city, meta in sorted(meta_by_city.items())
        if meta
    }


def _city_panel_titles(texts: list[str]) -> set[str]:
    return {CITY_PANEL_NAMES[name] for text in texts if (name := clean_text(text)) in CITY_PANEL_NAMES}


def _city_panel_texts(detail: Any, city: str) -> list[str]:
    """Bind the status to one title from the same OCR frame, never the map or description."""
    entries = _ocr_entries_from_detail(detail, verified=True)
    titles = _city_panel_titles([
        item["text"] for item in entries
        if 720 <= item["center_x"] <= 1060 and 90 <= item["center_y"] <= 150
    ])
    if titles != {normalize_city_name(city)}:
        return []
    return [item["text"] for item in entries]


def _city_unlock_probe_map(value: Any) -> dict[str, dict[str, Any]]:
    probes: dict[str, dict[str, Any]] = {}
    if not isinstance(value, dict):
        return probes
    for city, raw_item in value.items():
        city_name = normalize_city_name(str(city or "").strip())
        if not city_name or not isinstance(raw_item, dict):
            continue
        status = str(raw_item.get("status") or "").strip().lower()
        if status not in {"available", "unavailable", "unknown"}:
            continue
        item: dict[str, Any] = {
            "status": status,
            "texts": [str(text) for text in (raw_item.get("texts") or []) if str(text).strip()][:40],
        }
        # Legacy scans can contain evidence from a different city's panel.
        # Only invalidate an explicit conflict, not older status-only caches.
        titles = _city_panel_titles(item["texts"])
        if titles and city_name not in titles:
            continue
        for key in ("observed_at", "source"):
            if str(raw_item.get(key) or "").strip():
                item[key] = str(raw_item[key]).strip()
        probes[city_name] = item
    return probes


def _profile_result_from_account_config(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    trade = payload.get("trade") if isinstance(payload.get("trade"), dict) else {}
    planner = payload.get("planner") if isinstance(payload.get("planner"), dict) else {}
    result: dict[str, Any] = {
        "uid": payload.get("uid"),
        "completed_parts": list(payload.get("completed_parts") or []),
    }
    if isinstance(payload.get("account_profile_read"), dict):
        result["account_profile_read"] = copy.deepcopy(payload.get("account_profile_read") or {})
    if trade.get("cargo_capacity") is not None:
        result["cargo_capacity"] = trade.get("cargo_capacity")
    if isinstance(trade.get("prestige_by_city"), dict):
        result["prestige_by_city"] = dict(trade.get("prestige_by_city") or {})
    if isinstance(trade.get("prestige_value_by_city"), dict):
        result["prestige_value_by_city"] = dict(trade["prestige_value_by_city"])
    if isinstance(trade.get("role_resonance"), dict):
        result["role_resonance"] = dict(trade.get("role_resonance") or {})
    if isinstance(trade.get("available_cities"), list):
        result["available_cities"] = list(trade.get("available_cities") or [])
    if isinstance(trade.get("unavailable_cities"), list):
        result["unavailable_cities"] = list(trade.get("unavailable_cities") or [])
    if isinstance(trade.get("unknown_cities"), list):
        result["unknown_cities"] = list(trade.get("unknown_cities") or [])
    city_unlock_probe = _city_unlock_probe_map(trade.get("city_unlock_probe"))
    if city_unlock_probe:
        result["city_unlock_probe"] = city_unlock_probe
    product_status_by_city = _merge_product_status_by_city(
        trade.get("product_status_by_city"),
        planner.get("product_status_by_city"),
        trade.get("product_unlock_status_by_city"),
        planner.get("product_unlock_status_by_city"),
        include_defaults=True,
    )
    if product_status_by_city:
        result["product_status_by_city"] = product_status_by_city
        result["product_unlock_status_by_city"] = _locked_product_status_by_city(product_status_by_city)
    city_tax_rate_by_city = _city_tax_rate_by_city(
        trade.get("city_tax_rate_by_city"),
        planner.get("city_tax_rate_by_city"),
    )
    if city_tax_rate_by_city:
        result["city_tax_rate_by_city"] = city_tax_rate_by_city
    product_buy_lot_by_city = _product_buy_lot_by_city(
        trade.get("product_buy_lot_by_city"),
        planner.get("product_buy_lot_by_city"),
    )
    if product_buy_lot_by_city:
        result["product_buy_lot_by_city"] = product_buy_lot_by_city
    city_trade_read = _city_trade_read_meta_by_city(
        trade.get("city_trade_read"),
        planner.get("city_trade_read"),
        payload.get("city_trade_read"),
    )
    if city_trade_read:
        result["city_trade_read"] = city_trade_read
    return result


def _planner_overrides(result: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    try:
        cargo_capacity = int(result.get("cargo_capacity") or 0)
    except (TypeError, ValueError):
        cargo_capacity = 0
    if cargo_capacity > 0:
        overrides["max_goods_num"] = cargo_capacity
    prestige = result.get("prestige_by_city") or {}
    if prestige:
        overrides["prestige_by_city"] = prestige
    unavailable = result.get("unavailable_cities") or []
    if unavailable:
        overrides["exclude_cities"] = unavailable
    role_resonance = result.get("role_resonance") or {}
    if role_resonance:
        overrides["roles"] = {
            str(role): {"resonance": planner_role_resonance_level(level)}
            for role, level in role_resonance.items()
            if str(role).strip()
        }
    product_unlock_status_by_city = _locked_product_status_by_city(
        result.get("product_status_by_city") or result.get("product_unlock_status_by_city")
    )
    if product_unlock_status_by_city:
        overrides["product_unlock_status_by_city"] = product_unlock_status_by_city
    city_tax_rate_by_city = _city_tax_rate_by_city(result.get("city_tax_rate_by_city"))
    if city_tax_rate_by_city:
        overrides["city_tax_rate_by_city"] = city_tax_rate_by_city
    product_buy_lot_by_city = _product_buy_lot_by_city(result.get("product_buy_lot_by_city"))
    if product_buy_lot_by_city:
        overrides["product_buy_lot_by_city"] = product_buy_lot_by_city
    events = result.get("events")
    if isinstance(events, dict) and events:
        overrides["events"] = copy.deepcopy(events)
    return overrides


def _merge_profile_result(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(previous or {})
    completed = set(current.get("completed_parts") or [])
    if "read_uid" in completed:
        for key in ("uid", "uid_texts"):
            if key in current:
                merged[key] = copy.deepcopy(current[key])
    if "read_cargo" in completed:
        for key in ("cargo_capacity", "cargo_texts"):
            if key in current:
                merged[key] = copy.deepcopy(current[key])
    if "read_prestige" in completed:
        for key in ("prestige_by_city", "prestige_value_by_city"):
            if key in current:
                merged[key] = copy.deepcopy(current[key])
    if "read_unavailable_cities" in completed:
        for key in ("available_cities", "unavailable_cities", "unknown_cities", "city_unlock_probe"):
            if key in current:
                merged[key] = copy.deepcopy(current[key])
    if "read_role_resonance" in completed:
        for key in ("role_resonance",):
            if key in current:
                merged[key] = copy.deepcopy(current[key])
    if "read_product_status" in completed or "read_product_unlock_status" in completed:
        merged["product_status_by_city"] = _complete_product_status_by_city(
            _merge_product_status_by_city(
                merged.get("product_status_by_city"),
                merged.get("product_unlock_status_by_city"),
                current.get("product_status_by_city"),
                current.get("product_unlock_status_by_city"),
            )
        )
        merged["product_unlock_status_by_city"] = _locked_product_status_by_city(merged["product_status_by_city"])
    if "read_city_trade" in completed:
        merged["city_tax_rate_by_city"] = _city_tax_rate_by_city(
            merged.get("city_tax_rate_by_city"),
            current.get("city_tax_rate_by_city"),
        )
        merged["product_buy_lot_by_city"] = _product_buy_lot_by_city(
            merged.get("product_buy_lot_by_city"),
            current.get("product_buy_lot_by_city"),
        )
        merged["city_trade_read"] = _city_trade_read_meta_by_city(
            merged.get("city_trade_read"),
            current.get("city_trade_read"),
        )
    if isinstance(current.get("account_profile_read"), dict):
        merged["account_profile_read"] = copy.deepcopy(current.get("account_profile_read") or {})
    elif isinstance(merged.get("account_profile_read"), dict):
        merged["account_profile_read"] = copy.deepcopy(merged.get("account_profile_read") or {})
    merged["completed_parts"] = sorted(set(merged.get("completed_parts") or []) | completed)
    merged["profile_read_run_id"] = current.get("profile_read_run_id") or merged.get("profile_read_run_id")
    return merged


def _compact_account_profile(result: dict[str, Any], *, uid: str) -> dict[str, Any]:
    prestige = {
        str(city): int(level)
        for city, level in (result.get("prestige_by_city") or {}).items()
        if str(city).strip()
    }
    role_resonance = {
        str(role): normalize_role_resonance_level(level)
        for role, level in (result.get("role_resonance") or {}).items()
        if str(role).strip()
    }
    unavailable = sorted(str(city) for city in (result.get("unavailable_cities") or []) if str(city).strip())
    unknown = sorted(str(city) for city in (result.get("unknown_cities") or []) if str(city).strip())
    available = sorted(str(city) for city in (result.get("available_cities") or []) if str(city).strip())
    city_unlock_probe = _city_unlock_probe_map(result.get("city_unlock_probe"))
    product_status_by_city = _complete_product_status_by_city(
        _merge_product_status_by_city(
            result.get("product_status_by_city"),
            result.get("product_unlock_status_by_city"),
        )
    )
    product_unlock_status_by_city = _locked_product_status_by_city(product_status_by_city)
    city_tax_rate_by_city = _city_tax_rate_by_city(result.get("city_tax_rate_by_city"))
    product_buy_lot_by_city = _product_buy_lot_by_city(result.get("product_buy_lot_by_city"))
    city_trade_read = _city_trade_read_meta_by_city(result.get("city_trade_read"))
    cargo_capacity = result.get("cargo_capacity")
    try:
        cargo_capacity = int(cargo_capacity) if cargo_capacity is not None else None
    except (TypeError, ValueError):
        cargo_capacity = None
    planner = {
        "max_goods_num": cargo_capacity,
        "prestige_by_city": prestige,
        "exclude_cities": unavailable,
        "roles": {role: {"resonance": level} for role, level in role_resonance.items()},
        "product_status_by_city": product_status_by_city,
        "product_unlock_status_by_city": product_unlock_status_by_city,
        "city_tax_rate_by_city": city_tax_rate_by_city,
        "product_buy_lot_by_city": product_buy_lot_by_city,
        "city_trade_read": city_trade_read,
    }
    planner = {
        key: value
        for key, value in planner.items()
        if value not in ({}, [], None)
    }
    payload = {
        "version": 1,
        "uid": uid,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "completed_parts": list(result.get("completed_parts") or []),
        "trade": {
            "cargo_capacity": cargo_capacity,
            "prestige_by_city": prestige,
            "prestige_value_by_city": dict(result.get("prestige_value_by_city") or {}),
            "available_cities": available,
            "unavailable_cities": unavailable,
            "unknown_cities": unknown,
            "city_unlock_probe": city_unlock_probe,
            "role_resonance": role_resonance,
            "product_status_by_city": product_status_by_city,
            "product_unlock_status_by_city": product_unlock_status_by_city,
            "city_tax_rate_by_city": city_tax_rate_by_city,
            "product_buy_lot_by_city": product_buy_lot_by_city,
            "city_trade_read": city_trade_read,
        },
        "planner": planner,
    }
    if isinstance(result.get("account_profile_read"), dict):
        payload["account_profile_read"] = copy.deepcopy(result.get("account_profile_read") or {})
    return payload


def _save_unified_account_profile(partial_result: dict[str, Any], *, task_entry: str) -> str:
    uid = _safe_account_uid(partial_result.get("uid") or _PROFILE_UID)
    previous_config = _load_account_config(uid)
    previous_result = _profile_result_from_account_config(previous_config)
    merged_result = _merge_profile_result(previous_result, partial_result)
    uid = _safe_account_uid(merged_result.get("uid") or uid)
    path = _account_config_path(uid)
    payload = _compact_account_profile(merged_result, uid=uid)
    payload["_source"] = {
        "last_task_entry": task_entry,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(path)


def _save_profile_result(result: dict[str, Any], *, task_entry: str = TASK_ENTRY) -> str:
    config_path = _task_config_path(task_entry)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    unified_path = _save_unified_account_profile(result, task_entry=task_entry)
    payload = {
        "version": 1,
        "task_entry": task_entry,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile_read_result": result,
        "planner_overrides": _planner_overrides(result),
        "account_profile_path": unified_path,
    }
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(config_path)


def _record_prestige_page(page_index: int, values: dict[str, int], texts: list[str]) -> dict[str, Any]:
    state = _state_for_page(page_index)
    run_id = str(state.get("profile_read_run_id") or "")
    stored_texts = state.setdefault("prestige_texts", [])
    for text in texts[:80]:
        if text not in stored_texts:
            stored_texts.append(text)

    stored_values = state.setdefault("prestige_value_by_city", {})
    before = dict(stored_values)
    stored_values.update(values)
    new_count = len(set(stored_values) - set(before))
    levels = prestige_values_to_levels({city: int(value) for city, value in stored_values.items()})
    state["prestige_by_city"] = levels
    state["ok"] = bool(levels)
    completed = state.setdefault("completed_parts", [])
    if "read_prestige" not in completed:
        completed.append("read_prestige")
    expected_cities = list(load_city_names())
    missing_cities = [city for city in expected_cities if city not in levels]
    state.setdefault("prestige_pages", []).append(
        {
            "page_index": page_index,
            "value_count": len(values),
            "new_count": new_count,
            "texts": texts[:24],
        }
    )
    config_path = _save_profile_result(copy.deepcopy(state))
    level = "info" if values else "warning"
    _append_user_log(
        TASK_ENTRY,
        f"城市声望第 {page_index} 页识别完成：本页 {len(values)} 个，新增 {new_count} 个，累计 {len(levels)} 个",
        run_id=run_id,
        level=level,
        event="prestige_page_read",
        data={
            "page_index": page_index,
            "page_value_count": len(values),
            "new_count": new_count,
            "city_count": len(levels),
            "missing_count": len(missing_cities),
        },
    )
    return {
        "ok": bool(values),
        "page_index": page_index,
        "page_value_count": len(values),
        "city_count": len(levels),
        "expected_city_count": len(expected_cities),
        "missing_cities": missing_cities,
        "prestige_value_by_city": dict(stored_values),
        "prestige_by_city": levels,
        "config_path": config_path,
        "texts": texts[:20],
    }


def _complete_prestige_read() -> dict[str, Any]:
    state = _PRESTIGE_STATE or _initial_state()
    levels = dict(state.get("prestige_by_city") or {})
    values = dict(state.get("prestige_value_by_city") or {})
    expected_cities = list(load_city_names())
    missing_cities = [city for city in expected_cities if city not in levels]
    state["ok"] = bool(levels)
    state["status"] = "PrestigePipelineSucceeded" if state["ok"] else "PrestigePipelineIncomplete"
    config_path = _save_profile_result(copy.deepcopy(state))
    run_id = str(state.get("profile_read_run_id") or "")
    level = "info" if state["ok"] else "warning"
    _append_user_log(
        TASK_ENTRY,
        f"城市声望读取完成：识别 {len(levels)}/{len(expected_cities)} 个城市，缺失 {len(missing_cities)} 个",
        run_id=run_id,
        level=level,
        event="prestige_completed",
        data={
            "status": state["status"],
            "city_count": len(levels),
            "expected_city_count": len(expected_cities),
            "missing_cities": missing_cities,
            "config_path": config_path,
        },
    )
    return {
        "ok": state["ok"],
        "status": state["status"],
        "city_count": len(levels),
        "value_count": len(values),
        "expected_city_count": len(expected_cities),
        "missing_cities": missing_cities,
        "config_path": config_path,
        "run_log_path": str(_task_log_text_path(TASK_ENTRY)),
    }


def _initial_city_unlock_state() -> dict[str, Any]:
    return {
        "ok": False,
        "task_entry": CITY_UNLOCK_TASK_ENTRY,
        "check_initial_zoom": True,
        "uid": _current_profile_uid(),
        "profile_read_run_id": time.strftime("%Y%m%d_%H%M%S"),
        "completed_parts": [],
        "available_cities": [],
        "unavailable_cities": [],
        "unknown_cities": [],
        "city_unlock_probe": {},
        "unavailable_city_texts": [],
    }


def _mark_wulinyuan_disabled_for_city_unlock(state: dict[str, Any]) -> None:
    if not _trade_wulinyuan_disabled(state):
        return
    state.setdefault("city_unlock_probe", {})[WULINYUAN_CITY_NAME] = {
        "status": "unavailable",
        "texts": [TRADE_WULINYUAN_DISABLED_REASON],
    }
    texts = state.setdefault("unavailable_city_texts", [])
    if TRADE_WULINYUAN_DISABLED_REASON not in texts:
        texts.append(TRADE_WULINYUAN_DISABLED_REASON)


def _initial_city_unlock_state_from_saved() -> dict[str, Any]:
    state = _initial_city_unlock_state()
    current_uid = _current_profile_uid()
    saved = _profile_result_from_account_config(_load_account_config(current_uid))
    probes = saved.get("city_unlock_probe") if isinstance(saved.get("city_unlock_probe"), dict) else {}
    for city, item in probes.items():
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").strip()
        texts = item.get("texts") if isinstance(item.get("texts"), list) else []
        if (
            normalize_city_name(str(city)) == WULINYUAN_CITY_NAME
            and _trade_wulinyuan_enabled()
            and status == "unavailable"
            and any(reason in str(text) for reason in TRADE_WULINYUAN_LEGACY_DISABLED_REASONS for text in texts)
        ):
            continue
        if status:
            state.setdefault("city_unlock_probe", {})[str(city)] = {
                "status": status,
                "texts": texts,
            }
    _mark_wulinyuan_disabled_for_city_unlock(state)
    _update_city_unlock_lists(state)
    return state


def _city_unlock_state(*, reset: bool = False) -> dict[str, Any]:
    global _CITY_UNLOCK_STATE
    if reset or not _CITY_UNLOCK_STATE:
        _CITY_UNLOCK_STATE = _initial_city_unlock_state()
        _mark_wulinyuan_disabled_for_city_unlock(_CITY_UNLOCK_STATE)
        _update_city_unlock_lists(_CITY_UNLOCK_STATE)
        _start_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            str(_CITY_UNLOCK_STATE["profile_read_run_id"]),
            "开始读取账号配置-城市开放",
        )
    return _CITY_UNLOCK_STATE


def _city_unlock_missing_state(*, reset: bool = False) -> dict[str, Any]:
    global _CITY_UNLOCK_STATE
    if reset or not _CITY_UNLOCK_STATE:
        _CITY_UNLOCK_STATE = _initial_city_unlock_state_from_saved()
        _start_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            str(_CITY_UNLOCK_STATE["profile_read_run_id"]),
            "开始读取账号配置-城市开放（仅缺失/未知）",
        )
    return _CITY_UNLOCK_STATE


def _update_city_unlock_lists(state: dict[str, Any]) -> None:
    probes = state.get("city_unlock_probe") or {}
    state["available_cities"] = sorted(
        city for city, item in probes.items() if (item or {}).get("status") == "available"
    )
    state["unavailable_cities"] = sorted(
        city for city, item in probes.items() if (item or {}).get("status") == "unavailable"
    )
    state["unknown_cities"] = sorted(
        city for city, item in probes.items() if (item or {}).get("status") == "unknown"
    )


def _city_unlock_should_probe(city: str, *, reset: bool = False, probe_mode: str = "missing_unknown") -> dict[str, Any]:
    state = _city_unlock_missing_state(reset=reset)
    run_id = str(state.get("profile_read_run_id") or "")
    city_name = str(city or "").strip()
    current = (state.get("city_unlock_probe") or {}).get(city_name) or {}
    status = str(current.get("status") or "").strip()
    if normalize_city_name(city_name) == WULINYUAN_CITY_NAME and _trade_wulinyuan_disabled():
        _mark_wulinyuan_disabled_for_city_unlock(state)
        _update_city_unlock_lists(state)
        _append_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            f"城市开放增量扫描：跳过 {WULINYUAN_CITY_NAME}（{TRADE_WULINYUAN_DISABLED_REASON}）。",
            run_id=run_id,
            event="city_unlock_increment_probe_skipped_wulinyuan_disabled",
            data={"city": WULINYUAN_CITY_NAME, "status": "unavailable", "reason": "wulinyuan_disabled"},
        )
        return {
            "ok": False,
            "city": WULINYUAN_CITY_NAME,
            "status": "unavailable",
            "reason": "wulinyuan_disabled",
            "probe_count": len(state.get("city_unlock_probe") or {}),
        }
    if probe_mode == "unavailable_missing":
        should_probe = status != "available"
    else:
        should_probe = status not in {"available", "unavailable"}
    reason = "missing" if not status else f"status_{status}"
    if should_probe:
        try:
            city_index = CITY_UNLOCK_TARGETS.index(city_name) + 1
        except ValueError:
            city_index = 0
        _append_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            f"城市开放增量扫描：{city_name} 需要识别（{reason}）",
            run_id=run_id,
            event="city_unlock_increment_probe_needed",
            data={"city": city_name, "city_index": city_index, "status": status, "reason": reason},
        )
    else:
        _append_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            f"城市开放增量扫描：跳过 {city_name}（已有 {CITY_UNLOCK_STATUS_LABELS.get(status, status)}）",
            run_id=run_id,
            event="city_unlock_increment_probe_skipped",
            data={"city": city_name, "status": status},
        )
    return {
        "ok": should_probe,
        "city": city_name,
        "status": status,
        "reason": reason,
        "probe_count": len(state.get("city_unlock_probe") or {}),
    }


def _record_city_unlock_probe(city: str, texts: list[str], *, reset: bool = False) -> dict[str, Any]:
    state = _city_unlock_state(reset=reset)
    state.pop("select_city_label", None)
    run_id = str(state.get("profile_read_run_id") or "")
    city_name = str(city or "").strip()
    if normalize_city_name(city_name) == WULINYUAN_CITY_NAME and _trade_wulinyuan_disabled():
        _mark_wulinyuan_disabled_for_city_unlock(state)
        _update_city_unlock_lists(state)
        state["ok"] = bool(state.get("city_unlock_probe"))
        config_path = _save_profile_result(copy.deepcopy(state), task_entry=CITY_UNLOCK_TASK_ENTRY)
        _append_user_log(
            CITY_UNLOCK_TASK_ENTRY,
            f"城市开放识别：{WULINYUAN_CITY_NAME} -> 未开放（{TRADE_WULINYUAN_DISABLED_REASON}）",
            run_id=run_id,
            event="city_unlock_probe_wulinyuan_disabled",
            data={"city": WULINYUAN_CITY_NAME, "status": "unavailable", "config_path": config_path},
        )
        return {
            "ok": True,
            "city": WULINYUAN_CITY_NAME,
            "status": "unavailable",
            "raw_status": "unavailable",
            "probe_count": len(state.get("city_unlock_probe") or {}),
            "target_count": len(CITY_UNLOCK_TARGETS),
            "missing_cities": [
                target
                for target in CITY_UNLOCK_TARGETS
                if target not in (state.get("city_unlock_probe") or {})
            ],
            "available_cities": list(state.get("available_cities") or []),
            "unavailable_cities": list(state.get("unavailable_cities") or []),
            "unknown_cities": list(state.get("unknown_cities") or []),
            "config_path": config_path,
            "texts": [TRADE_WULINYUAN_DISABLED_REASON],
        }
    status = classify_city_unlock_probe(texts)
    probe_key = city_name or f"probe_{len(state.get('city_unlock_probe') or {}) + 1}"
    previous = (state.get("city_unlock_probe") or {}).get(probe_key) or {}
    previous_status = str(previous.get("status") or "").strip()
    effective_status = status
    if status == "unknown" and previous_status in {"available", "unavailable"}:
        effective_status = previous_status
    if effective_status == status:
        state.setdefault("city_unlock_probe", {})[probe_key] = {
            "status": effective_status,
            "texts": texts[:20],
        }
    stored_texts = state.setdefault("unavailable_city_texts", [])
    for text in texts[:20]:
        if text not in stored_texts:
            stored_texts.append(text)
    _update_city_unlock_lists(state)
    state["ok"] = bool(state.get("city_unlock_probe"))
    config_path = _save_profile_result(copy.deepcopy(state), task_entry=CITY_UNLOCK_TASK_ENTRY)
    missing_cities = [
        city
        for city in CITY_UNLOCK_TARGETS
        if city not in (state.get("city_unlock_probe") or {})
    ]
    status_label = CITY_UNLOCK_STATUS_LABELS.get(effective_status, effective_status)
    level = "warning" if status == "unknown" and effective_status == "unknown" else "info"
    if status == "unknown" and effective_status != status:
        message = f"城市开放识别：{probe_key} 本轮未确认，保留已有 {status_label}"
    else:
        message = (
            f"城市开放识别：{probe_key} -> {status_label} "
            f"({len(state.get('city_unlock_probe') or {})}/{len(CITY_UNLOCK_TARGETS)})"
        )
    _append_user_log(
        CITY_UNLOCK_TASK_ENTRY,
        message,
        run_id=run_id,
        level=level,
        event="city_unlock_probe",
        data={
            "city": probe_key,
            "status": effective_status,
            "raw_status": status,
            "probe_count": len(state.get("city_unlock_probe") or {}),
            "target_count": len(CITY_UNLOCK_TARGETS),
            "missing_count": len(missing_cities),
        },
    )
    return {
        "ok": True,
        "city": probe_key,
        "status": effective_status,
        "raw_status": status,
        "probe_count": len(state.get("city_unlock_probe") or {}),
        "target_count": len(CITY_UNLOCK_TARGETS),
        "missing_cities": missing_cities,
        "available_cities": list(state.get("available_cities") or []),
        "unavailable_cities": list(state.get("unavailable_cities") or []),
        "unknown_cities": list(state.get("unknown_cities") or []),
        "config_path": config_path,
        "texts": texts[:12],
    }


def _complete_city_unlock_read() -> dict[str, Any]:
    state = _city_unlock_state()
    run_id = str(state.get("profile_read_run_id") or "")
    completed = state.setdefault("completed_parts", [])
    if "read_unavailable_cities" not in completed:
        completed.append("read_unavailable_cities")
    _mark_wulinyuan_disabled_for_city_unlock(state)
    _update_city_unlock_lists(state)
    missing_cities = [
        city
        for city in CITY_UNLOCK_TARGETS
        if city not in (state.get("city_unlock_probe") or {})
    ]
    unknown_cities = list(state.get("unknown_cities") or [])
    state["ok"] = not missing_cities and not unknown_cities and bool(state.get("city_unlock_probe"))
    state["status"] = "CityUnlockPipelineSucceeded" if state["ok"] else "CityUnlockPipelineIncomplete"
    config_path = _save_profile_result(copy.deepcopy(state), task_entry=CITY_UNLOCK_TASK_ENTRY)
    auto_exclude_sync = _sync_auto_two_city_exclude_cities_from_unavailable(
        state.get("unavailable_cities") or [],
        run_id=run_id,
    )
    level = "info" if state["ok"] else "warning"
    _append_user_log(
        CITY_UNLOCK_TASK_ENTRY,
        (
            "城市开放读取完成："
            f"开放 {len(state.get('available_cities') or [])}，"
            f"未开放 {len(state.get('unavailable_cities') or [])}，"
            f"未知 {len(unknown_cities)}，"
            f"缺失 {len(missing_cities)}"
        ),
        run_id=run_id,
        level=level,
        event="city_unlock_completed",
        data={
            "status": state["status"],
            "probe_count": len(state.get("city_unlock_probe") or {}),
            "target_count": len(CITY_UNLOCK_TARGETS),
            "missing_cities": missing_cities,
            "unknown_cities": unknown_cities,
            "config_path": config_path,
            "auto_two_city_exclude_sync": auto_exclude_sync,
        },
    )
    return {
        "ok": state["ok"],
        "status": state["status"],
        "probe_count": len(state.get("city_unlock_probe") or {}),
        "target_count": len(CITY_UNLOCK_TARGETS),
        "missing_cities": missing_cities,
        "available_cities": list(state.get("available_cities") or []),
        "unavailable_cities": list(state.get("unavailable_cities") or []),
        "unknown_cities": unknown_cities,
        "config_path": config_path,
        "auto_two_city_exclude_sync": auto_exclude_sync,
        "run_log_path": str(_task_log_text_path(CITY_UNLOCK_TASK_ENTRY)),
    }


def _role_targets_from_params(params: dict[str, Any] | None = None) -> tuple[str, ...]:
    params = params or {}
    raw = params.get("role_targets") or params.get("role_resonance_targets")
    requested: list[str] = []
    if isinstance(raw, str):
        requested = [part.strip() for part in re.split(r"[,，;；\n]+", raw) if part.strip()]
    elif isinstance(raw, (list, tuple, set)):
        requested = [str(part).strip() for part in raw if str(part).strip()]
    all_roles = load_role_names()
    if not requested:
        return all_roles
    valid = set(all_roles)
    result: list[str] = []
    for role in requested:
        if role in valid and role not in result:
            result.append(role)
    return tuple(result or requested)


def _configured_role_resonance_roles(uid: Any) -> set[str]:
    payload = _load_account_config(uid)
    trade = payload.get("trade") if isinstance(payload.get("trade"), dict) else {}
    raw = trade.get("role_resonance") if isinstance(trade.get("role_resonance"), dict) else {}
    configured: set[str] = set()
    for role, level in raw.items():
        role_name = str(role or "").strip()
        if not role_name:
            continue
        if level is None or level == "":
            continue
        configured.add(role_name)
    return configured


def _role_catalog_fingerprint(role_names: tuple[str, ...] | None = None) -> str:
    """Refresh earlier badge readings once when smart scanning is enabled."""
    roles = sorted(set(load_role_names() if role_names is None else role_names))
    catalog = [(role, role_resonance_max(role)) for role in roles]
    payload = json.dumps(["corner-v1", catalog], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _initial_role_resonance_state() -> dict[str, Any]:
    role_names = load_role_names()
    fingerprint = _role_catalog_fingerprint(role_names)
    account = _load_account_config(_current_profile_uid())
    previous_meta = _manual_two_city_account_profile_read_meta(account)
    return {
        "ok": False,
        "task_entry": ROLE_RESONANCE_TASK_ENTRY,
        "uid": _current_profile_uid(),
        "profile_read_run_id": time.strftime("%Y%m%d_%H%M%S"),
        "completed_parts": [],
        "role_resonance": {},
        "role_resonance_votes": {},
        "role_resonance_seen_roles": [],
        "role_resonance_page_signatures": [],
        "role_resonance_texts": [],
        "role_resonance_pages": [],
        "role_resonance_sort_state": {},
        "role_resonance_scan_mode": "full",
        "role_catalog_roles": list(role_names),
        "role_catalog_fingerprint": fingerprint,
        "role_catalog_refresh_required": previous_meta.get("role_catalog_fingerprint") != fingerprint,
    }


def _role_resonance_state(*, reset: bool = False) -> dict[str, Any]:
    global _ROLE_RESONANCE_STATE
    if reset or not _ROLE_RESONANCE_STATE:
        _ROLE_RESONANCE_STATE = _initial_role_resonance_state()
        _start_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            str(_ROLE_RESONANCE_STATE["profile_read_run_id"]),
            "开始读取账号配置-角色共振",
        )
    return _ROLE_RESONANCE_STATE


def _resolve_role_resonance_votes(votes: dict[str, Any]) -> dict[str, int]:
    resolved: dict[str, int] = {}
    for role, role_votes in votes.items():
        if not isinstance(role_votes, list):
            continue
        level = resolve_resonance_votes(role_votes)
        if level is not None:
            resolved[role] = level
    return resolved


def _parse_role_resonance_page(
    *,
    page_index: int,
    role_names: tuple[str, ...],
    texts: list[str],
    entries: list[dict[str, Any]],
    image: Any = None,
    context: Context | None = None,
) -> dict[str, Any]:
    visible_roles = visible_role_names_from_entries(entries, role_names)
    page_roles = parse_role_resonance_from_entries(entries, role_names, weighted=True)

    badge_roles: dict[str, Any] = {}
    if image is not None and entries:
        try:
            badge_roles = parse_role_badges_from_image(image, entries, role_names, weighted=True)
            # Re-read visible cards once before swiping. Use name boxes and
            # badges from the same fresh frame so a settling list cannot pair
            # an old name with the portrait now occupying that position.
            uncertain = {role for role in visible_roles if badge_roles.get(role, (0, 0))[1] < 8}
            if uncertain and context is not None:
                fresh = _manual_two_city_screencap(context)
                detail = _manual_two_city_ocr_detail_from_image(
                    context, f"RoleBadgeRecheck{page_index:03d}", ".+", fresh,
                )
                fresh_entries = _ocr_entries_from_detail(detail, verified=True)
                if fresh_entries:
                    fresh_badges = parse_role_badges_from_image(
                        fresh, fresh_entries, role_names, weighted=True,
                    )
                    for role in uncertain & fresh_badges.keys():
                        if fresh_badges[role][1] > badge_roles.get(role, (0, 0))[1]:
                            badge_roles[role] = fresh_badges[role]
        except Exception as exc:
            _append_user_log(
                ROLE_RESONANCE_TASK_ENTRY,
                f"角色共振模板识别跳过：{type(exc).__name__}: {exc}",
                run_id=str(_role_resonance_state().get("profile_read_run_id") or ""),
                level="warning",
                event="role_resonance_badge_scan_skipped",
            )

    for role, level in badge_roles.items():
        current = page_roles.get(role)
        badge_weight = level[1] if isinstance(level, tuple) else 1
        current_weight = current[1] if isinstance(current, tuple) else (1 if current is not None else 0)
        if current is None or badge_weight >= current_weight:
            page_roles[role] = level

    text_roles: dict[str, Any] = {}
    text_fallback_needed = not page_roles or bool(visible_roles - set(page_roles))
    if text_fallback_needed:
        text_roles = {
            role: (level, 1)
            for role, level in parse_role_resonance_texts(texts, role_names).items()
        }
        if not page_roles:
            page_roles = dict(text_roles)
        else:
            for role, level in text_roles.items():
                page_roles.setdefault(role, level)

    if visible_roles:
        allowed_roles = set(visible_roles) | set(text_roles)
        page_roles = {role: level for role, level in page_roles.items() if role in allowed_roles}
        badge_roles = {role: level for role, level in badge_roles.items() if role in visible_roles}
    signature = crew_page_signature(entries, role_names)
    missing_visible_roles = sorted(role for role in visible_roles if role not in page_roles)
    debug_crop_paths: list[str] = []
    save_missing_crops = _env_truthy_default(
        "MAA_RESONANCE_ROLE_MISSING_CROP_DEBUG",
        _env_truthy_default("MAA_RESONANCE_ROLE_CROP_DEBUG", False),
    )
    if image is not None and entries and missing_visible_roles and save_missing_crops:
        try:
            debug_crop_paths = save_role_badge_debug_crops(
                image,
                entries,
                role_names,
                roles=missing_visible_roles,
                page_index=page_index,
                run_id=str(_role_resonance_state().get("profile_read_run_id") or ""),
            )
        except Exception as exc:
            _append_user_log(
                ROLE_RESONANCE_TASK_ENTRY,
                f"角色共振诊断裁剪保存失败：{type(exc).__name__}: {exc}",
                run_id=str(_role_resonance_state().get("profile_read_run_id") or ""),
                level="warning",
                event="role_resonance_debug_crop_failed",
            )
    return _record_role_resonance_page(
        page_index,
        page_roles,
        badge_roles,
        visible_roles,
        signature,
        texts,
        debug_crop_paths=debug_crop_paths,
    )


def _image_size(image: Any) -> int:
    try:
        return int(getattr(image, "size", 0) or 0)
    except Exception:
        return 0


def _role_page_image_from_context(context: Context, page_index: int, detail: Any, run_id: str) -> Any:
    image = None
    if detail is not None:
        try:
            image = getattr(detail, "raw_image", None)
        except Exception as exc:
            _append_user_log(
                ROLE_RESONANCE_TASK_ENTRY,
                f"角色共振第 {page_index} 页 reco_detail 截图读取失败：{type(exc).__name__}: {exc}",
                run_id=run_id,
                level="warning",
                event="role_resonance_detail_image_failed",
                data={"page_index": page_index},
            )
    if _image_size(image) > 0:
        return image

    try:
        image = context.tasker.controller.cached_image
        if _image_size(image) > 0:
            return image
    except Exception as exc:
        _append_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            f"角色共振第 {page_index} 页读取控制器缓存截图失败：{type(exc).__name__}: {exc}",
            run_id=run_id,
            level="warning",
            event="role_resonance_cached_image_failed",
            data={"page_index": page_index},
        )

    try:
        image = _raw_screencap(context)
        if _image_size(image) > 0:
            return image
    except Exception as exc:
        _append_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            f"角色共振第 {page_index} 页主动截图失败：{type(exc).__name__}: {exc}",
            run_id=run_id,
            level="warning",
            event="role_resonance_screencap_failed",
            data={"page_index": page_index},
        )

    node_name = f"AccountProfileRoleResonancePageOcr{page_index:03d}"
    try:
        node_detail = context.tasker.get_latest_node(node_name)
        recognition = getattr(node_detail, "recognition", None) if node_detail is not None else None
        image = getattr(recognition, "raw_image", None) if recognition is not None else None
        if _image_size(image) > 0:
            return image
        _append_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            f"角色共振第 {page_index} 页未取得截图，模板识别将跳过",
            run_id=run_id,
            level="warning",
            event="role_resonance_page_image_missing",
            data={
                "page_index": page_index,
                "node_name": node_name,
                "has_node_detail": node_detail is not None,
                "has_recognition": recognition is not None,
            },
        )
    except Exception as exc:
        _append_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            f"角色共振第 {page_index} 页回查截图失败：{type(exc).__name__}: {exc}",
            run_id=run_id,
            level="warning",
            event="role_resonance_context_image_failed",
            data={"page_index": page_index, "node_name": node_name, "traceback": traceback.format_exc()},
        )
    return None


def _record_crew_warehouse_ready(readiness: dict[str, Any]) -> dict[str, Any]:
    state = _role_resonance_state(reset=True)
    run_id = str(state.get("profile_read_run_id") or "")
    ready = bool(readiness.get("ready"))
    level = "info" if ready else "warning"
    message = (
        "已打开乘员仓库，准备扫描角色共振"
        if ready
        else "乘员仓库确认失败：未识别到足够的标题或角色信息"
    )
    _append_user_log(
        ROLE_RESONANCE_TASK_ENTRY,
        message,
        run_id=run_id,
        level=level,
        event="role_resonance_warehouse_ready",
        data={
            "ready": ready,
            "header_hits": readiness.get("header_hits"),
            "role_hit_count": readiness.get("role_hit_count"),
            "lv_hits": readiness.get("lv_hits"),
            "star_hits": readiness.get("star_hits"),
        },
    )
    return {"ok": ready, **readiness}


def _record_crew_sort_ready(
    *,
    attempt: int,
    max_attempts: int,
    clicked: bool,
    arrow_down: bool | None,
    tap_point: tuple[int, int] | None,
    reason: str,
    error: str = "",
) -> dict[str, Any]:
    state = _role_resonance_state()
    run_id = str(state.get("profile_read_run_id") or "")
    ok = bool(arrow_down is True or (not clicked and reason in {"arrow_unconfirmed_skip", "sort_entry_missing"}))
    sort_state = {
        "ok": ok,
        "attempt": attempt,
        "max_attempts": max_attempts,
        "clicked": clicked,
        "arrow_down": arrow_down,
        "tap_point": list(tap_point) if tap_point else None,
        "reason": reason,
    }
    if error:
        sort_state["error"] = error
    state["role_resonance_sort_state"] = sort_state

    if arrow_down is True:
        message = "乘员仓库排序确认：获取时间降序"
        level = "info"
    elif clicked:
        message = "乘员仓库排序未就绪，已点击获取时间排序控件后复查"
        level = "info"
    else:
        message = f"乘员仓库排序未能确认：{reason}，按当前排序继续"
        level = "warning"
    _append_user_log(
        ROLE_RESONANCE_TASK_ENTRY,
        message,
        run_id=run_id,
        level=level,
        event="role_resonance_sort_ready",
        data=sort_state,
    )
    return sort_state


def _record_role_resonance_page(
    page_index: int,
    page_roles: dict[str, Any],
    badge_roles: dict[str, Any],
    visible_roles: set[str],
    signature: tuple[str, ...],
    texts: list[str],
    *,
    debug_crop_paths: list[str] | None = None,
) -> dict[str, Any]:
    state = _role_resonance_state()
    run_id = str(state.get("profile_read_run_id") or "")
    stored_texts = state.setdefault("role_resonance_texts", [])
    for text in texts[:80]:
        if text not in stored_texts:
            stored_texts.append(text)

    seen_roles = state.setdefault("role_resonance_seen_roles", [])
    for role in sorted(set(visible_roles) | set(page_roles)):
        if role not in seen_roles:
            seen_roles.append(role)

    signatures = state.setdefault("role_resonance_page_signatures", [])
    if signature:
        signatures.append(list(signature))

    votes = state.setdefault("role_resonance_votes", {})
    for role, vote in page_roles.items():
        votes.setdefault(role, []).append(list(vote) if isinstance(vote, tuple) else vote)

    resolved = _resolve_role_resonance_votes(votes)
    state["role_resonance"] = resolved
    state["ok"] = bool(resolved or seen_roles)
    missing_visible_roles = sorted(role for role in visible_roles if role not in page_roles)
    debug_crop_paths = debug_crop_paths or []
    state.setdefault("role_resonance_pages", []).append(
        {
            "page_index": page_index,
            "page_role_count": len(page_roles),
            "badge_role_count": len(badge_roles),
            "visible_role_count": len(visible_roles),
            "missing_visible_count": len(missing_visible_roles),
            "resolved_count": len(resolved),
            "page_roles": page_roles,
            "badge_roles": badge_roles,
            "visible_roles": sorted(visible_roles),
            "missing_visible_roles": missing_visible_roles,
            "debug_crop_count": len(debug_crop_paths),
            "debug_crop_paths": debug_crop_paths[:40],
            "signature": list(signature),
            "texts": texts[:24],
        }
    )
    log_level = "info" if page_roles or visible_roles else "warning"
    _append_user_log(
        ROLE_RESONANCE_TASK_ENTRY,
        (
            f"角色共振第 {page_index} 页扫描完成："
            f"模板 {len(badge_roles)} 个，合并解析 {len(page_roles)} 个，"
            f"看到 {len(visible_roles)} 个，累计解析 {len(resolved)} 个"
            + (f"，诊断裁剪 {len(debug_crop_paths)} 个" if debug_crop_paths else "")
        ),
        run_id=run_id,
        level=log_level,
        event="role_resonance_page_read",
        data={
            "page_index": page_index,
            "page_role_count": len(page_roles),
            "badge_role_count": len(badge_roles),
            "visible_role_count": len(visible_roles),
            "missing_visible_count": len(missing_visible_roles),
            "missing_visible_roles": missing_visible_roles[:12],
            "debug_crop_count": len(debug_crop_paths),
            "resolved_count": len(resolved),
            "signature_count": len(signature),
        },
    )
    return {
        "ok": True,
        "page_index": page_index,
        "page_role_count": len(page_roles),
        "badge_role_count": len(badge_roles),
        "visible_role_count": len(visible_roles),
        "resolved_count": len(resolved),
        "visible_roles": sorted(visible_roles)[:20],
        "page_roles": page_roles,
        "badge_roles": badge_roles,
        "role_resonance": resolved,
        "debug_crop_count": len(debug_crop_paths),
        "config_path": "",
        "texts": texts[:12],
    }


def _role_resonance_has_page_progress(state: dict[str, Any]) -> bool:
    first_roles: set[str] = set()
    for page in state.get("role_resonance_pages") or []:
        roles = (
            set(page.get("visible_roles") or [])
            | set((page.get("page_roles") or {}).keys())
            | set((page.get("badge_roles") or {}).keys())
        )
        if len(roles) < 2:
            continue
        if not first_roles:
            first_roles = roles
        elif roles - first_roles and first_roles - roles:
            # Require roles to enter and leave the page. Reordering, OCR loss,
            # or recovering a missing name on the same page is not progress.
            return True
    return False


def _role_resonance_continue_state(
    page_index: int,
    *,
    role_names: tuple[str, ...],
    stale_limit: int,
    max_pages: int,
    scan_mode: str = "full",
) -> dict[str, Any]:
    state = _role_resonance_state()
    run_id = str(state.get("profile_read_run_id") or "")
    scan_mode = str(scan_mode or state.get("role_resonance_scan_mode") or "full").strip()
    if scan_mode == "missing_roles" and state.get("role_catalog_refresh_required"):
        # An updated catalog requires looking beyond an already-known first page.
        scan_mode = "catalog_refresh"
    if scan_mode:
        state["role_resonance_scan_mode"] = scan_mode
    resonance = state.get("role_resonance") or {}
    unresolved = [role for role in role_names if role not in resonance]
    pages = state.get("role_resonance_pages") or []
    last_page = pages[-1] if pages else {}
    current_page_roles = sorted(
        set(last_page.get("visible_roles") or [])
        | set((last_page.get("page_roles") or {}).keys())
        | set((last_page.get("badge_roles") or {}).keys())
    )
    configured_roles = _configured_role_resonance_roles(state.get("uid") or _current_profile_uid())
    page_progressed = _role_resonance_has_page_progress(state)
    missing_config_roles_on_page = [
        role for role in current_page_roles if role and role not in configured_roles
    ]
    signatures = state.get("role_resonance_page_signatures") or []
    current_signature = signatures[-1] if signatures else []
    same_signature_count = 0
    if current_signature:
        for signature in reversed(signatures):
            if signature == current_signature:
                same_signature_count += 1
            else:
                break

    if scan_mode == "missing_roles":
        if missing_config_roles_on_page:
            should_continue = page_index < max_pages
            reason = "missing_config_roles_on_page" if should_continue else "max_pages_reached"
        else:
            should_continue = False
            reason = "no_missing_config_roles_on_page"
    elif role_names and not unresolved:
        should_continue = False
        reason = "all_targets_resolved"
    elif current_signature and len(current_signature) >= 2 and same_signature_count >= stale_limit:
        should_continue = False
        reason = "stale_page_signature" if page_progressed else "stale_without_page_progress"
    elif page_index >= max_pages:
        should_continue = False
        reason = "max_pages_reached"
    else:
        should_continue = True
        reason = "continue_scan"

    level = "info" if should_continue else "warning"
    message = (
        f"角色共振继续扫描：第 {page_index} 页后继续"
        if should_continue
        else f"角色共振停止扫描：{reason}"
    )
    _append_user_log(
        ROLE_RESONANCE_TASK_ENTRY,
        message,
        run_id=run_id,
        level=level,
        event="role_resonance_continue",
        data={
            "page_index": page_index,
            "should_continue": should_continue,
            "reason": reason,
            "resolved_count": len(resonance),
            "target_count": len(role_names),
            "same_signature_count": same_signature_count,
            "page_progressed": page_progressed,
            "scan_mode": scan_mode,
            "current_page_roles": current_page_roles[:20],
            "configured_role_count": len(configured_roles),
            "missing_config_roles_on_page": missing_config_roles_on_page[:20],
        },
    )
    state["role_resonance_continue_state"] = {
        "page_index": page_index,
        "should_continue": should_continue,
        "reason": reason,
        "resolved_count": len(resonance),
        "target_count": len(role_names),
        "same_signature_count": same_signature_count,
        "page_progressed": page_progressed,
        "current_signature": current_signature,
        "scan_mode": scan_mode,
        "current_page_roles": current_page_roles[:20],
        "configured_role_count": len(configured_roles),
        "missing_config_roles_on_page": missing_config_roles_on_page[:20],
    }
    return {
        "ok": should_continue,
        **state["role_resonance_continue_state"],
        "unresolved": unresolved[:20],
    }


def _complete_role_resonance_read(role_names: tuple[str, ...], *, scan_mode: str = "full") -> dict[str, Any]:
    state = _role_resonance_state()
    run_id = str(state.get("profile_read_run_id") or "")
    scan_mode = str(scan_mode or state.get("role_resonance_scan_mode") or "full").strip()
    if scan_mode == "missing_roles" and state.get("role_catalog_refresh_required"):
        scan_mode = "catalog_refresh"
    votes = state.setdefault("role_resonance_votes", {})
    resonance = _resolve_role_resonance_votes(votes)
    seen_roles = set(state.get("role_resonance_seen_roles") or [])
    scan_has_data = bool(resonance or seen_roles)
    partial_scan = scan_mode in {"missing_roles", "catalog_refresh"} or set(role_names) != set(
        state.get("role_catalog_roles") or load_role_names()
    )
    previous_account = _load_account_config(state.get("uid") or _current_profile_uid())
    previous = _profile_result_from_account_config(previous_account)
    previous_roles = dict(previous.get("role_resonance") or {})
    if partial_scan:
        unresolved_roles = sorted(role for role in seen_roles if role not in resonance)
    else:
        unresolved_roles = sorted(role for role in role_names if role not in resonance)
    if seen_roles:
        for role in unresolved_roles:
            # A missing badge on a visible card cannot disprove an earlier
            # result for this account. Leave it unresolved for the next scan.
            resonance[role] = previous_roles.get(role, -1) if partial_scan or role in seen_roles else -1
    if partial_scan:
        # A missing-role/catalog scan must not erase previously read roles or
        # invent ownership for catalog entries that were never seen.
        resonance = {**previous_roles, **resonance}
    state["role_resonance"] = resonance
    completed = state.setdefault("completed_parts", [])
    if "read_role_resonance" not in completed:
        completed.append("read_role_resonance")
    missing_seen_roles = sorted(role for role in seen_roles if role not in votes)
    missing_roles = sorted(set(missing_seen_roles) | set(unresolved_roles))
    state["missing_role_resonance"] = missing_roles
    state["unresolved_role_resonance"] = unresolved_roles
    state["ok"] = scan_has_data and not missing_roles
    stop = state.get("role_resonance_continue_state") or {}
    reliable_end = not stop.get("should_continue", True) and (
        stop.get("reason") == "all_targets_resolved"
        or (stop.get("reason") == "stale_page_signature" and _role_resonance_has_page_progress(state))
    )
    if scan_mode == "catalog_refresh" and not reliable_end:
        state["ok"] = False
    fingerprint = str(state.get("role_catalog_fingerprint") or "")
    catalog_roles = set(state.get("role_catalog_roles") or [])
    if (
        state["ok"]
        and reliable_end
        and set(role_names) == catalog_roles
        and fingerprint == _role_catalog_fingerprint()
    ):
        meta = copy.deepcopy(_manual_two_city_account_profile_read_meta(previous_account))
        meta["role_catalog_fingerprint"] = fingerprint
        meta["role_catalog_scanned_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["account_profile_read"] = meta
    state["status"] = "RoleResonancePipelineSucceeded" if state["ok"] else "RoleResonancePipelineIncomplete"
    config_path = _save_profile_result(copy.deepcopy(state), task_entry=ROLE_RESONANCE_TASK_ENTRY)
    log_level = "info" if state["ok"] else "warning"
    _append_user_log(
        ROLE_RESONANCE_TASK_ENTRY,
        (
            f"角色共振读取完成：记录 {len(resonance)} 名角色，扫描到 {len(seen_roles)} 名角色，"
            f"缺少 {len(missing_roles)} 名角色共振"
        ),
        run_id=run_id,
        level=log_level,
        event="role_resonance_completed",
        data={
            "status": state["status"],
            "role_count": len(resonance),
            "seen_count": len(seen_roles),
            "missing_count": len(missing_roles),
            "missing_role_resonance": missing_roles,
            "unresolved_role_resonance": unresolved_roles,
            "target_count": len(role_names),
            "scan_mode": scan_mode,
            "config_path": config_path,
        },
    )
    return {
        "ok": state["ok"],
        "status": state["status"],
        "role_count": len(resonance),
        "seen_count": len(seen_roles),
        "missing_count": len(missing_roles),
        "missing_role_resonance": missing_roles,
        "unresolved_role_resonance": unresolved_roles,
        "target_count": len(role_names),
        "role_resonance": resonance,
        "scan_mode": scan_mode,
        "config_path": config_path,
        "run_log_path": str(_task_log_text_path(ROLE_RESONANCE_TASK_ENTRY)),
    }


@AgentServer.custom_action("profile_prestige_read")
class ProfilePrestigeReadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        try:
            page_index = int(params.get("page_index") or 1)
        except (TypeError, ValueError):
            page_index = 1
        texts = _ocr_texts(argv)
        entries = _ocr_entries(argv)
        values = parse_city_prestige_values_from_entries(entries)
        if not values:
            values = parse_city_prestige_values(texts)
        payload = _record_prestige_page(page_index, values, texts)
        _json_payload("profile_prestige_read", payload)
        return True


@AgentServer.custom_action("profile_uid_read")
class ProfileUidReadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        identity_state = _MANUAL_TWO_CITY_STATE or {}
        expected_uid = (
            str(identity_state.get("account_identity_uid") or "").strip()
            if identity_state.get("account_identity_confirmed")
            else ""
        )
        texts = _resolve_account_uid_texts_with_drawer_fallback(
            context,
            argv,
            _ocr_texts(argv),
            prefix="ProfileUidDrawer",
            expected_uid=expected_uid,
        )
        payload = _record_profile_uid(texts)
        _json_payload("profile_uid_read", payload)
        return bool(payload.get("ok"))


@AgentServer.custom_action("profile_cargo_read")
class ProfileCargoReadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True)
        # Shared by the prestige drawer and the exchange. In particular the
        # exchange fallback is a full-frame OCR, also containing the wallet.
        left, top, width, height = ((500, 248, 180, 58)
                                    if getattr(argv, "node_name", "") == "AccountProfilePrestigeCargoOcr"
                                    else BUY_PAGE_CARGO_LOAD_PROBE_ROI)
        field = [e for e in entries if left <= e["center_x"] < left + width and top <= e["center_y"] < top + height
                 and re.search(r"\d", e["text"])]
        texts = [e["text"] for e in field] if all(trusted_entry(e, min_score=.7) for e in field) else []
        payload = _record_cargo_capacity(texts)
        _json_payload("profile_cargo_read", payload)
        return bool(payload.get("ok"))


@AgentServer.custom_action("profile_cargo_start")
class ProfileCargoStartAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _cargo_state(reset=True)
        payload = {
            "ok": True,
            "uid": _current_profile_uid(),
            "run_id": state.get("profile_read_run_id"),
        }
        _json_payload("profile_cargo_start", payload)
        return True


@AgentServer.custom_action("profile_prestige_complete")
class ProfilePrestigeCompleteAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        payload = _complete_prestige_read()
        _json_payload("profile_prestige_complete", payload)
        return True


@AgentServer.custom_action("profile_crew_warehouse_ready")
class ProfileCrewWarehouseReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        texts = _ocr_texts(argv)
        readiness = crew_warehouse_readiness(texts, load_role_names())
        payload = _record_crew_warehouse_ready(readiness)
        _json_payload("profile_crew_warehouse_ready", payload)
        return bool(payload.get("ok"))


@AgentServer.custom_action("profile_crew_sort_ready")
class ProfileCrewSortReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        attempt = _int_param(params, "attempt", 1, minimum=1)
        max_attempts = _int_param(params, "max_attempts", 3, minimum=1)
        detail = getattr(argv, "reco_detail", None)
        entries = _ocr_entries_from_detail(detail)
        entry = crew_sort_entry(entries)
        image = getattr(getattr(context.tasker, "controller", None), "cached_image", None)
        if image is None and detail is not None:
            image = getattr(detail, "raw_image", None)

        clicked = False
        tap_point: tuple[int, int] | None = None
        arrow_down: bool | None = None
        reason = "sort_entry_missing"
        error = ""

        if entry is not None:
            arrow_down = crew_sort_arrow_down(image, entry)
            if arrow_down is True:
                reason = "already_descending"
            else:
                tap_point = crew_sort_tap_point(image, entry)
                should_click = arrow_down is False or (arrow_down is None and attempt == 1)
                if should_click and tap_point:
                    try:
                        context.tasker.controller.post_click(int(tap_point[0]), int(tap_point[1])).wait()
                        clicked = True
                        reason = "clicked_to_descending" if arrow_down is False else "clicked_to_select_time"
                    except Exception as exc:
                        reason = "click_failed"
                        error = f"{type(exc).__name__}: {exc}"
                elif tap_point is None:
                    reason = "tap_point_unavailable"
                else:
                    reason = "arrow_unconfirmed_skip"

        payload = _record_crew_sort_ready(
            attempt=attempt,
            max_attempts=max_attempts,
            clicked=clicked,
            arrow_down=arrow_down,
            tap_point=tap_point,
            reason=reason,
            error=error,
        )
        _json_payload("profile_crew_sort_ready", payload)
        return not (clicked and attempt < max_attempts)


@AgentServer.custom_action("profile_role_resonance_page_read")
class ProfileRoleResonancePageReadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        page_index = _int_param(params, "page_index", 1, minimum=1)
        role_names = _role_targets_from_params(params)
        state = _role_resonance_state()
        run_id = str(state.get("profile_read_run_id") or "")
        started_at = time.perf_counter()
        _append_user_log(
            ROLE_RESONANCE_TASK_ENTRY,
            f"角色共振第 {page_index} 页开始解析",
            run_id=run_id,
            level="info",
            event="role_resonance_page_read_started",
            data={"page_index": page_index},
        )
        try:
            detail = getattr(argv, "reco_detail", None)
            texts = _ocr_texts_from_detail(detail)
            entries = _ocr_entries_from_detail(detail)
            image = _role_page_image_from_context(context, page_index, detail, run_id) if entries else None
            payload = _parse_role_resonance_page(
                page_index=page_index,
                role_names=role_names,
                texts=texts,
                entries=entries,
                image=image,
                context=context,
            )
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            payload["elapsed_ms"] = elapsed_ms
            _json_payload("profile_role_resonance_page_read", payload)
            if elapsed_ms >= 1800:
                _append_user_log(
                    ROLE_RESONANCE_TASK_ENTRY,
                    f"角色共振第 {page_index} 页解析耗时 {elapsed_ms}ms，Agent 超时过低时可能跳页",
                    run_id=run_id,
                    level="warning",
                    event="role_resonance_page_read_slow",
                    data={"page_index": page_index, "elapsed_ms": elapsed_ms},
                )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            payload = {
                "ok": False,
                "page_index": page_index,
                "elapsed_ms": elapsed_ms,
                "error": f"{type(exc).__name__}: {exc}",
            }
            _append_user_log(
                ROLE_RESONANCE_TASK_ENTRY,
                f"角色共振第 {page_index} 页解析异常：{payload['error']}",
                run_id=run_id,
                level="error",
                event="role_resonance_page_read_failed",
                data={"page_index": page_index, "elapsed_ms": elapsed_ms, "traceback": traceback.format_exc()},
            )
            _json_payload("profile_role_resonance_page_read_failed", payload)
        return True


@AgentServer.custom_action("profile_role_resonance_should_continue")
class ProfileRoleResonanceShouldContinueAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        try:
            page_index = int(params.get("page_index") or 1)
        except (TypeError, ValueError):
            page_index = 1
        try:
            stale_limit = max(1, int(params.get("stale_limit") or CREW_SCROLL_STALE_LIMIT))
        except (TypeError, ValueError):
            stale_limit = CREW_SCROLL_STALE_LIMIT
        try:
            max_pages = max(1, int(params.get("max_pages") or CREW_SCAN_PAGE_COUNT))
        except (TypeError, ValueError):
            max_pages = CREW_SCAN_PAGE_COUNT
        scan_mode = str(params.get("scan_mode") or "").strip()
        role_names = _role_targets_from_params(params)
        payload = _role_resonance_continue_state(
            page_index,
            role_names=role_names,
            stale_limit=stale_limit,
            max_pages=max_pages,
            scan_mode=scan_mode,
        )
        _json_payload("profile_role_resonance_should_continue", payload)
        return bool(payload.get("ok"))


@AgentServer.custom_action("profile_role_resonance_complete")
class ProfileRoleResonanceCompleteAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            params = _argv_param(argv)
            role_names = _role_targets_from_params(params)
            scan_mode = str(params.get("scan_mode") or "").strip()
            payload = _complete_role_resonance_read(role_names, scan_mode=scan_mode)
            _json_payload("profile_role_resonance_complete", payload)
            return True
        except Exception as exc:
            run_id = str(_role_resonance_state().get("profile_read_run_id") or "")
            _append_user_log(
                ROLE_RESONANCE_TASK_ENTRY,
                f"角色共振收尾异常：{type(exc).__name__}: {exc}",
                run_id=run_id,
                level="warning",
                event="role_resonance_complete_failed",
                data={"traceback": traceback.format_exc(limit=8)},
            )
            return False


@AgentServer.custom_action("profile_city_unlock_probe")
class ProfileCityUnlockProbeAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        city = str(params.get("city") or "").strip()
        reset = bool(params.get("reset"))
        texts = _city_panel_texts(getattr(argv, "reco_detail", None), city)
        payload = _record_city_unlock_probe(city, texts, reset=reset)
        _json_payload("profile_city_unlock_probe", payload)
        return True


@AgentServer.custom_action("profile_city_unlock_should_probe")
class ProfileCityUnlockShouldProbeAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        city = str(params.get("city") or "").strip()
        probe_mode = str(params.get("probe_mode") or "missing_unknown").strip()
        payload = _city_unlock_should_probe(city, reset=bool(params.get("reset")), probe_mode=probe_mode)
        _json_payload("profile_city_unlock_should_probe", payload)
        return bool(payload.get("ok"))


@AgentServer.custom_action("profile_city_unlock_move_to_city")
class ProfileCityUnlockMoveToCityAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        city = str(params.get("city") or params.get("destination_city") or "").strip()
        state = _city_unlock_state(reset=bool(params.get("reset")))
        state.pop("select_city_label", None)
        run_id = str(state.get("profile_read_run_id") or "")
        if normalize_city_name(city) == WULINYUAN_CITY_NAME and _trade_wulinyuan_disabled():
            _mark_wulinyuan_disabled_for_city_unlock(state)
            _update_city_unlock_lists(state)
            config_path = _save_profile_result(copy.deepcopy(state), task_entry=CITY_UNLOCK_TASK_ENTRY)
            payload = {
                "ok": True,
                "city": WULINYUAN_CITY_NAME,
                "reason": "wulinyuan_disabled",
                "status": "unavailable",
                "config_path": config_path,
            }
            _append_user_log(
                CITY_UNLOCK_TASK_ENTRY,
                f"跳过城市定位：{TRADE_WULINYUAN_DISABLED_REASON}。",
                run_id=run_id,
                event="city_unlock_locate_skipped_wulinyuan_disabled",
                data=payload,
            )
            _json_payload("profile_city_unlock_move_to_city", payload)
            return False
        try:
            city_index = CITY_UNLOCK_TARGETS.index(city) + 1
        except ValueError:
            city_index = len(state.get("city_unlock_probe") or {}) + 1
        if city:
            _append_user_log(
                CITY_UNLOCK_TASK_ENTRY,
                f"正在定位城市：{city} ({city_index}/{len(CITY_UNLOCK_TARGETS)})",
                run_id=run_id,
                event="city_unlock_locating",
                data={"city": city, "city_index": city_index, "target_count": len(CITY_UNLOCK_TARGETS)},
            )
        try:
            # Smart scans can skip the first N cities. Only the first actual
            # probe after opening this map can retry the pipeline's zoom click.
            payload = destination_map_vicinity_probe(context, {
                **params, "destination_city": city, "city_unlock_scan": True,
                "check_initial_zoom": state.pop("check_initial_zoom", False),
            })
        except Exception as exc:
            payload = {
                "ok": False,
                "city": city,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
            }
        if getattr(context.tasker, "stopping", False) is True or payload.get("reason") == "stopped":
            return False
        if payload.get("reason") == "city_overlay_unresolved":
            _append_user_log(
                CITY_UNLOCK_TASK_ENTRY, f"{city} 定位前地图仍被遮挡，停止本次扫描。",
                run_id=run_id, level="error", event="city_unlock_overlay_unresolved",
            )
            _json_payload("profile_city_unlock_move_to_city", payload)
            return False
        if (payload.get("reason") in {"locate_map_failed", "initial_zoom_unconfirmed",
                                      "map_drag_stalled", "drag_plan_unavailable", "max_steps_reached",
                                      "station_without_world_coordinate", "target_visible_not_verified"}
                and payload.get("zoom_retry") not in {"click_failed", "stopped", "screencap_failed"}
                and len(payload.get("clicked_points", [])) < _int_param(params, "click_count", 3)):
            # Permit at most one fallback and only within the station budget.
            state["select_city_label"] = city
        if city:
            if payload.get("ok"):
                _append_user_log(
                    CITY_UNLOCK_TASK_ENTRY,
                    f"已打开城市面板：{city}",
                    run_id=run_id,
                    event="city_unlock_panel_opened",
                    data={"city": city, "reason": payload.get("reason")},
                )
            else:
                _append_user_log(
                    CITY_UNLOCK_TASK_ENTRY,
                    f"城市定位未确认：{city}，将继续进入识别兜底",
                    run_id=run_id,
                    level="warning",
                    event="city_unlock_locate_unconfirmed",
                    data={"city": city, "reason": payload.get("reason"), "error": payload.get("error")},
                )
        _json_payload("profile_city_unlock_move_to_city", payload)
        return True


@AgentServer.custom_action("profile_city_unlock_select")
class ProfileCityUnlockSelectAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        city = _argv_param(argv).get("city")
        if not city or _city_unlock_state().pop("select_city_label", None) != city:
            return False
        return select_city_map_label(context, argv.box, city)


@AgentServer.custom_action("profile_city_unlock_close_detail")
class ProfileCityUnlockCloseDetailAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # The game may open a merchandise tooltip above a station. Confirm
        # the map even for the last station before returning to the lobby.
        ok = ensure_city_unlock_map_ready(context)
        if not ok:
            _append_user_log(
                CITY_UNLOCK_TASK_ENTRY, "城市详情关闭后未能确认地图，停止本次扫描。",
                level="error", event="city_unlock_close_detail_failed",
            )
        return ok


@AgentServer.custom_action("profile_city_unlock_complete")
class ProfileCityUnlockCompleteAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        payload = _complete_city_unlock_read()
        _json_payload("profile_city_unlock_complete", payload)
        return True


def _trade_market_log_suffix(result: dict[str, Any]) -> str:
    market = result.get("market") or {}
    if not market.get("refresh_time"):
        return ""
    stamp = time.strftime("%m-%d %H:%M", time.localtime(market["refresh_time"]))
    source = "本地缓存" if market["source"] == "cache" else "国服接口"
    return f" 行情来自{source}（{stamp}）。"


@AgentServer.custom_action("manual_two_city_business_calculate")
class ManualTwoCityBusinessCalculateAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = {**_manual_two_city_state(), **_argv_param(argv)}
        run_id = f"manual-two-city-{int(time.time())}"
        start_city = str(params.get("manual_start_city") or params.get("start_city") or "").strip()
        target_city = str(params.get("manual_target_city") or params.get("target_city") or "").strip()
        wulinyuan_enabled = _trade_wulinyuan_enabled()
        uid = str(params.get("uid") or "").strip()
        start_book = _int_param(params, "start_book", 4, minimum=0)
        target_book = _int_param(params, "target_book", 0, minimum=0)
        start_bargain_percent = _int_param(
            params,
            "start_bargain_percent",
            _int_param(params, "start_haggle_percent", 20, minimum=0),
            minimum=0,
        )
        start_raise_percent = _int_param(
            params,
            "start_raise_percent",
            _int_param(params, "start_haggle_percent", 20, minimum=0),
            minimum=0,
        )
        target_bargain_percent = _int_param(
            params,
            "target_bargain_percent",
            _int_param(params, "target_haggle_percent", 0, minimum=0),
            minimum=0,
        )
        target_raise_percent = _int_param(
            params,
            "target_raise_percent",
            _int_param(params, "target_haggle_percent", 0, minimum=0),
            minimum=0,
        )
        run_mode = _manual_two_city_run_mode(params.get("run_mode"))
        account_read_mode = _manual_two_city_account_read_mode(params.get("account_profile_read_mode"))
        smart_scan_interval = _manual_two_city_smart_scan_interval(params.get("account_profile_smart_scan_interval"))
        run_mode_label = "跑到疲劳耗尽" if run_mode == MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED else "跑 1 轮"
        account_read_mode_label = {
            MANUAL_TWO_CITY_ACCOUNT_READ_SMART: "智能读取",
            MANUAL_TWO_CITY_ACCOUNT_READ_FULL: "全部读取",
            MANUAL_TWO_CITY_ACCOUNT_READ_NONE: "不读取",
        }.get(account_read_mode, "智能读取")
        smart_scan_interval_label = _manual_two_city_smart_scan_interval_label(smart_scan_interval)
        manual_params = {
            "start_city": start_city,
            "target_city": target_city,
            "uid": uid,
            "start_book": start_book,
            "target_book": target_book,
            "start_bargain_percent": start_bargain_percent,
            "start_raise_percent": start_raise_percent,
            "target_bargain_percent": target_bargain_percent,
            "target_raise_percent": target_raise_percent,
            "wulinyuan_enabled": wulinyuan_enabled,
        }

        _start_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            run_id,
            (
                f"开始计算手动双城跑商（{run_mode_label}，账号配置{account_read_mode_label}）：{start_city or '-'} "
                f"(书 {start_book}，砍价 {start_bargain_percent}%，抬价 {start_raise_percent}%) -> "
                f"{target_city or '-'} (书 {target_book}，砍价 {target_bargain_percent}%，抬价 {target_raise_percent}%)"
            ),
        )
        try:
            result = calculate_manual_two_city_trade(
                start_city=start_city,
                target_city=target_city,
                uid=uid,
                start_book=start_book,
                target_book=target_book,
                start_bargain_percent=start_bargain_percent,
                start_raise_percent=start_raise_percent,
                target_bargain_percent=target_bargain_percent,
                target_raise_percent=target_raise_percent,
                wulinyuan_enabled=wulinyuan_enabled,
                allow_default_account=True,
                require_uid=True,
            )
            state = _manual_two_city_state()
            state["task_entry"] = MANUAL_TWO_CITY_TASK_ENTRY
            state["auto_route_enabled"] = False
            state["auto_route_params"] = {}
            state["wulinyuan_enabled"] = wulinyuan_enabled
            state["result"] = result
            state["active_leg_index"] = 0
            state["selected_buy_goods"] = []
            state["manual_params"] = manual_params
            state["run_id"] = run_id
            state["run_mode"] = run_mode
            state["account_profile_read_mode"] = account_read_mode
            state["account_profile_smart_scan_interval"] = smart_scan_interval
            state["completed_rounds"] = 0
            state["round_legs_completed"] = 0
            state["strength_recovery_stop_pending"] = False
            state["product_scan_completed_cities"] = []
            state["transient_product_status_by_city"] = {}
            _manual_two_city_reset_travel_stall_state(state, reset_restart_count=True)
            output_path = save_manual_two_city_result(result, task_entry=MANUAL_TWO_CITY_TASK_ENTRY)
            summary = result.get("summary") or {}
            profit = summary.get("profit")
            reference_profit = summary.get("reference_profit")
            tired = summary.get("tired")
            restock = summary.get("restock")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"手动双城预期收益：利润 {profit}，参考利润 {reference_profit}，"
                    f"疲劳 {tired}，进货书 {restock}。{_trade_market_log_suffix(result)}"
                ),
                run_id=run_id,
                event="manual_two_city_business_calculated",
                data={
                    "uid": result.get("uid"),
                    "start_city": result.get("start_city"),
                    "target_city": result.get("target_city"),
                    "output_path": str(output_path),
                    "summary": summary,
                },
            )
            if result.get("used_default_account_config"):
                suffix = "回到主界面后会确认当前 UID，再读取该账号配置并重算。" if account_read_mode != MANUAL_TWO_CITY_ACCOUNT_READ_NONE else "本轮已选择不扫描资料，确认当前 UID 后将使用该账号本地配置；缺失时使用默认配置。"
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"当前账号尚未确认或无本地配置，先使用默认配置临时计算：货仓 1016、城市商品全开、乘员共振按满级处理；{suffix}",
                    run_id=run_id,
                    level="warning",
                    event="manual_two_city_business_default_account_used",
                    data={
                        "default_account_cargo_capacity": result.get("default_account_cargo_capacity"),
                        "account_profile_read_mode": account_read_mode,
                        "account_profile_smart_scan_interval": smart_scan_interval,
                    },
                )
            if account_read_mode == MANUAL_TWO_CITY_ACCOUNT_READ_SMART:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"账号配置智能读取间隔：{smart_scan_interval_label}。",
                    run_id=run_id,
                    event="manual_two_city_account_profile_smart_scan_interval",
                    data={"interval": smart_scan_interval},
                )
            for index, leg in enumerate(summary.get("legs") or [], start=1):
                goods = "、".join(str(item) for item in leg.get("goods") or [])
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    (
                        f"第 {index} 段 {leg.get('buy_city')} -> {leg.get('sell_city')}："
                        f"利润 {leg.get('profit')}，货物 {goods or '-'}"
                    ),
                    run_id=run_id,
                    event="manual_two_city_business_leg",
                    data={"leg": leg},
                )
            _json_payload("manual_two_city_business_calculate", {"ok": True, "output_path": str(output_path)})
            return True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"手动双城跑商计算失败：{error}",
                run_id=run_id,
                level="error",
                event="manual_two_city_business_failed",
                data={"params": params, "traceback": traceback.format_exc(limit=8)},
            )
            _json_payload("manual_two_city_business_calculate_failed", {"ok": False, "error": error})
            return False


@AgentServer.custom_action("auto_two_city_business_calculate")
class AutoTwoCityBusinessCalculateAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = {**_manual_two_city_state(), **_argv_param(argv)}
        run_id = f"auto-two-city-{int(time.time())}"
        uid = str(params.get("uid") or "").strip()
        priority_cities = _manual_two_city_collect_city_options(params, "priority_city_", "priority_cities")
        exclude_cities = _manual_two_city_collect_city_options(params, "exclude_city_", "exclude_cities")
        max_restock = _int_param(params, "max_restock", 6, minimum=0)
        wulinyuan_priority = str(params.get("wulinyuan_priority") or "total").strip() or "total"
        wulinyuan_enabled = _trade_wulinyuan_enabled()
        if wulinyuan_enabled:
            exclude_cities = [city for city in exclude_cities if normalize_city_name(city) != WULINYUAN_CITY_NAME]
        else:
            priority_cities = [city for city in priority_cities if normalize_city_name(city) != WULINYUAN_CITY_NAME]
            if WULINYUAN_CITY_NAME not in {normalize_city_name(city) for city in exclude_cities}:
                exclude_cities.append(WULINYUAN_CITY_NAME)
        run_mode = _manual_two_city_run_mode(params.get("run_mode"))
        account_read_mode = _manual_two_city_account_read_mode(params.get("account_profile_read_mode"))
        smart_scan_interval = _manual_two_city_smart_scan_interval(params.get("account_profile_smart_scan_interval"))
        run_mode_label = "跑到疲劳耗尽" if run_mode == MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED else "跑 1 轮"
        account_read_mode_label = {
            MANUAL_TWO_CITY_ACCOUNT_READ_SMART: "智能读取",
            MANUAL_TWO_CITY_ACCOUNT_READ_FULL: "全部读取",
            MANUAL_TWO_CITY_ACCOUNT_READ_NONE: "不读取",
        }.get(account_read_mode, "智能读取")
        smart_scan_interval_label = _manual_two_city_smart_scan_interval_label(smart_scan_interval)
        auto_params = {
            "uid": uid,
            "priority_cities": priority_cities,
            "exclude_cities": exclude_cities,
            "max_restock": max_restock,
            "wulinyuan_priority": wulinyuan_priority,
            "wulinyuan_enabled": wulinyuan_enabled,
        }

        _start_user_log(
            AUTO_TWO_CITY_TASK_ENTRY,
            run_id,
            (
                f"开始计算自动双城跑商（{run_mode_label}，账号配置{account_read_mode_label}）："
                f"优先城市 {('、'.join(priority_cities) if priority_cities else '无')}，"
                f"排除城市 {('、'.join(exclude_cities) if exclude_cities else '无')}，"
                f"全程进货书上限 {max_restock}，武林源 {'已启用' if wulinyuan_enabled else '已关闭'}，"
                f"武林源优先级 {wulinyuan_priority}。"
            ),
        )
        try:
            result = calculate_auto_two_city_trade(
                uid=uid,
                priority_cities=priority_cities,
                exclude_cities=exclude_cities,
                max_restock=max_restock,
                wulinyuan_priority=wulinyuan_priority,
                wulinyuan_enabled=wulinyuan_enabled,
                allow_default_account=True,
                require_uid=True,
            )
            state = _manual_two_city_state()
            state["task_entry"] = AUTO_TWO_CITY_TASK_ENTRY
            state["auto_route_enabled"] = True
            state["auto_route_params"] = auto_params
            state["wulinyuan_enabled"] = wulinyuan_enabled
            state["result"] = result
            state["active_leg_index"] = 0
            state["selected_buy_goods"] = []
            state["manual_params"] = {
                "start_city": result.get("start_city"),
                "target_city": result.get("target_city"),
                "uid": result.get("uid") or uid,
                "start_book": result.get("start_book", 0),
                "target_book": result.get("target_book", 0),
                "start_bargain_percent": result.get("start_bargain_percent", 0),
                "start_raise_percent": result.get("start_raise_percent", 0),
                "target_bargain_percent": result.get("target_bargain_percent", 0),
                "target_raise_percent": result.get("target_raise_percent", 0),
                "wulinyuan_enabled": wulinyuan_enabled,
            }
            state["manual_start_city"] = result.get("start_city")
            state["manual_target_city"] = result.get("target_city")
            state["start_book"] = result.get("start_book", 0)
            state["target_book"] = result.get("target_book", 0)
            state["start_bargain_percent"] = result.get("start_bargain_percent", 0)
            state["start_raise_percent"] = result.get("start_raise_percent", 0)
            state["target_bargain_percent"] = result.get("target_bargain_percent", 0)
            state["target_raise_percent"] = result.get("target_raise_percent", 0)
            state["run_id"] = run_id
            state["run_mode"] = run_mode
            state["account_profile_read_mode"] = account_read_mode
            state["account_profile_smart_scan_interval"] = smart_scan_interval
            state["completed_rounds"] = 0
            state["round_legs_completed"] = 0
            state["strength_recovery_stop_pending"] = False
            state["product_scan_completed_cities"] = []
            state["transient_product_status_by_city"] = {}
            _manual_two_city_reset_travel_stall_state(state, reset_restart_count=True)
            output_path = save_manual_two_city_result(result, task_entry=AUTO_TWO_CITY_TASK_ENTRY)
            summary = result.get("summary") or {}
            _append_user_log(
                AUTO_TWO_CITY_TASK_ENTRY,
                (
                    f"自动双城规划完成：{result.get('start_city')} <-> {result.get('target_city')}，"
                    f"利润 {summary.get('profit')}，参考利润 {summary.get('reference_profit')}，"
                    f"疲劳 {summary.get('tired')}，进货书 {summary.get('restock')}。{_trade_market_log_suffix(result)}"
                ),
                run_id=run_id,
                event="auto_two_city_business_calculated",
                data={
                    "uid": result.get("uid"),
                    "output_path": str(output_path),
                    "auto_params": auto_params,
                    "summary": summary,
                },
            )
            if result.get("used_default_account_config"):
                suffix = "回到主界面后会确认当前 UID，再读取该账号配置并重新自动规划。" if account_read_mode != MANUAL_TWO_CITY_ACCOUNT_READ_NONE else "本轮已选择不扫描资料，确认当前 UID 后将使用该账号本地配置；缺失时使用默认配置。"
                _append_user_log(
                    AUTO_TWO_CITY_TASK_ENTRY,
                    f"当前账号尚未确认或无本地配置，先使用默认配置临时规划：货仓 1016、城市商品全开、乘员共振按满级处理；{suffix}",
                    run_id=run_id,
                    level="warning",
                    event="auto_two_city_business_default_account_used",
                    data={
                        "default_account_cargo_capacity": result.get("default_account_cargo_capacity"),
                        "account_profile_read_mode": account_read_mode,
                        "account_profile_smart_scan_interval": smart_scan_interval,
                    },
                )
            if account_read_mode == MANUAL_TWO_CITY_ACCOUNT_READ_SMART:
                _append_user_log(
                    AUTO_TWO_CITY_TASK_ENTRY,
                    f"账号配置智能读取间隔：{smart_scan_interval_label}。",
                    run_id=run_id,
                    event="manual_two_city_account_profile_smart_scan_interval",
                    data={"interval": smart_scan_interval},
                )
            for index, leg in enumerate(summary.get("legs") or [], start=1):
                goods = "、".join(str(item) for item in leg.get("goods") or [])
                _append_user_log(
                    AUTO_TWO_CITY_TASK_ENTRY,
                    (
                        f"规划第 {index} 段 {leg.get('buy_city')} -> {leg.get('sell_city')}："
                        f"书 {leg.get('restock')}，砍/抬价 {'开' if leg.get('uses_haggle') else '关'}，"
                        f"利润 {leg.get('profit')}，货物 {goods or '-'}"
                    ),
                    run_id=run_id,
                    event="auto_two_city_business_leg",
                    data={"leg": leg},
                )
            _json_payload("auto_two_city_business_calculate", {"ok": True, "output_path": str(output_path)})
            return True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _append_user_log(
                AUTO_TWO_CITY_TASK_ENTRY,
                f"自动双城跑商规划失败：{error}",
                run_id=run_id,
                level="error",
                event="auto_two_city_business_failed",
                data={"params": params, "traceback": traceback.format_exc(limit=8)},
            )
            _json_payload("auto_two_city_business_calculate_failed", {"ok": False, "error": error})
            return False


def _fatigue_recovery_defaults() -> dict[str, Any]:
    return {
        "use_drink": False,
        "use_bento": False,
        "use_fatigue_medicine": False,
        "lollipop_use_limit": 0,
        "gum_use_limit": 0,
        "cactus_candy_use_limit": 0,
        "huashi_use_limit": 0,
        "used": {},
        "unavailable": {},
        "pending": {},
        "skip_logged": {},
        "huashi_total_cost": 0,
        "huashi_unknown_cost_count": 0,
        "run_id": "",
    }


def _fatigue_recovery_state(reset: bool = False) -> dict[str, Any]:
    global _FATIGUE_RECOVERY_STATE
    if reset or not _FATIGUE_RECOVERY_STATE:
        _FATIGUE_RECOVERY_STATE = _fatigue_recovery_defaults()
    return _FATIGUE_RECOVERY_STATE


def _fatigue_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled", "启用", "开启", "是", "使用"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled", "禁用", "关闭", "否", "不使用"}:
        return False
    return default


def _fatigue_int(value: Any, default: int = 0) -> int:
    try:
        return int(value if value is not None and value != "" else default)
    except (TypeError, ValueError):
        return default


def _fatigue_normalize_limit(value: Any, *, huashi: bool = False) -> int:
    limit = _fatigue_int(value, 0)
    if limit < 0:
        return -1
    if huashi:
        return min(max(0, limit), HUASHI_MAX_USE_LIMIT)
    return max(0, limit)


def _fatigue_resource_used_count(state: dict[str, Any], resource: str) -> int:
    used = state.setdefault("used", {})
    return int(used.get(resource) or 0)


def _fatigue_resource_limit(state: dict[str, Any], resource: str, resource_type: str) -> int:
    if resource_type == "huashi":
        return _fatigue_normalize_limit(state.get("huashi_use_limit"), huashi=True)
    key = FATIGUE_MEDICINE_RESOURCES.get(resource, {}).get("limit_key")
    if key:
        return _fatigue_normalize_limit(state.get(key))
    return -1


def _fatigue_resource_maybe_allowed(state: dict[str, Any], resource: str, resource_type: str) -> bool:
    if resource_type in {"medicine", "huashi"}:
        if not state.get("use_fatigue_medicine"):
            return False
        if state.setdefault("unavailable", {}).get(resource):
            return False
        limit = _fatigue_resource_limit(state, resource, resource_type)
        used = _fatigue_resource_used_count(state, resource)
        if limit == 0:
            return False
        if resource_type == "huashi" and used >= HUASHI_MAX_USE_LIMIT:
            return False
        if limit > 0 and used >= limit:
            return False
        return True
    return False


def _fatigue_limit_text(limit: int, *, huashi: bool = False) -> str:
    if limit < 0:
        return "不限" if not huashi else f"不限（最高 {HUASHI_MAX_USE_LIMIT} 次）"
    if limit == 0:
        return "不使用"
    return f"{limit} 次"


def _fatigue_log_skip_once(state: dict[str, Any], resource: str, reason: str) -> None:
    skip_logged = state.setdefault("skip_logged", {})
    key = f"{resource}:{reason}"
    if skip_logged.get(key):
        return
    skip_logged[key] = True
    _append_user_log(
        _manual_two_city_current_task_entry(),
        f"跳过 {resource}：{reason}",
        event="fatigue_recovery_resource_skipped",
        data={"resource": resource, "reason": reason},
    )


def _fatigue_option_config_paths() -> list[Path]:
    # Only the running installation owns the current task. A sibling or nested
    # install may belong to a different account even if its task name matches.
    path = PROJECT_ROOT / "config" / "mxu-MaaResonance.json"
    try:
        if path.resolve() == PROJECT_ROOT.resolve() / "config" / path.name:
            return [path]
    except (OSError, RuntimeError):
        pass
    return []


def _mxu_config_api_ports() -> list[int]:
    ports: list[int] = []
    for option_path in _fatigue_option_config_paths():
        if not option_path.exists():
            continue
        try:
            data = json.loads(option_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        settings = data.get("settings", {}) if isinstance(data, dict) else {}
        if not isinstance(settings, dict):
            continue
        try:
            port = int(settings.get("webServerPort") or 0)
        except (TypeError, ValueError):
            port = 0
        if 0 < port <= 65535:
            ports.extend(range(port, min(65536, port + MXU_WEB_API_MAX_PORT_ATTEMPTS)))
    for offset in range(MXU_WEB_API_MAX_PORT_ATTEMPTS):
        port = MXU_WEB_API_DEFAULT_PORT + offset
        if port not in ports:
            ports.append(port)
    return ports


def _mxu_http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Any | None = None,
    timeout: float = 0.8,
) -> Any:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    if not body:
        return None
    return json.loads(body.decode("utf-8"))


def _mxu_interface_matches_project(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    interface = payload.get("interface")
    if not isinstance(interface, dict) or interface.get("name") != "MaaResonance":
        return False
    try:
        paths = [Path(payload[k]) for k in ("basePath", "dataPath") if payload.get(k)]
        return bool(paths) and all(p.is_absolute() and p.resolve() == PROJECT_ROOT.resolve() for p in paths)
    except (OSError, TypeError, ValueError, RuntimeError):
        return False


def _mxu_save_checked(endpoint: str, original: dict, data: dict) -> None:
    # MXU 2.3.0 replaces the whole snapshot. Refuse a stale write and check
    # that the new values are visible to subsequent requests in this process.
    if _mxu_http_json(endpoint) != original:
        raise ValueError("config_changed")
    receipt = _mxu_http_json(endpoint, method="PUT", payload=data, timeout=1.2)
    if not isinstance(receipt, dict) or receipt.get("ok") is not True or _mxu_http_json(endpoint) != data:
        raise ValueError("config_write_not_verified")


def _mxu_find_config_api() -> tuple[str | None, dict[str, Any]]:
    global _MXU_CONFIG_API_BASE_URL
    errors: list[dict[str, Any]] = []
    previously_connected = bool(_MXU_CONFIG_API_BASE_URL)
    candidate_bases: list[str] = []
    if _MXU_CONFIG_API_BASE_URL:
        candidate_bases.append(_MXU_CONFIG_API_BASE_URL)
    for port in _mxu_config_api_ports():
        base_url = f"http://127.0.0.1:{port}/api"
        if base_url not in candidate_bases:
            candidate_bases.append(base_url)

    for base_url in candidate_bases:
        try:
            payload = _mxu_http_json(f"{base_url}/interface", timeout=0.6)
        except Exception as exc:
            errors.append({"base_url": base_url, "error": f"{type(exc).__name__}: {exc}"})
            # Keep the last known host as a hint, never as authorization.
            # A transient outage must not switch later writes to the file.
            continue
        if _mxu_interface_matches_project(payload):
            _MXU_CONFIG_API_BASE_URL = base_url
            return base_url, {
                "available": True,
                "base_url": base_url,
                "interface": {
                    "basePath": payload.get("basePath") if isinstance(payload, dict) else "",
                    "dataPath": payload.get("dataPath") if isinstance(payload, dict) else "",
                    "project": ((payload.get("interface") or {}).get("name") if isinstance(payload, dict) else ""),
                },
                "errors": errors,
            }
        errors.append({"base_url": base_url, "error": "project_mismatch", "payload": payload})
    return None, {"available": False, "errors": errors, "previously_connected": previously_connected}


def _fatigue_read_option_config_values_from_payload(
    data: Any,
    *,
    task_name: str,
    option_name: str,
    path_label: str,
) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    instances = data.get("instances", []) if isinstance(data, dict) else []
    for instance in instances:
        tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
        for task in tasks:
            if not isinstance(task, dict) or task.get("taskName") != task_name:
                continue
            option_values = task.get("optionValues", {})
            option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
            values = option.get("values", {}) if isinstance(option, dict) else {}
            if isinstance(values, dict):
                snapshots.append({"path": path_label, "values": dict(values)})
    return snapshots


def _fatigue_read_option_config_values_via_mxu_api(
    *,
    task_name: str,
    option_name: str,
) -> dict[str, Any]:
    base_url, api_info = _mxu_find_config_api()
    if not base_url:
        return {
            "available": False,
            "paths": [],
            "snapshots": [],
            "errors": api_info.get("errors", []),
        }
    endpoint = f"{base_url}/config"
    try:
        data = _mxu_http_json(endpoint, timeout=0.8)
    except Exception as exc:
        return {
            "available": False,
            "paths": [endpoint],
            "snapshots": [],
            "errors": [{"path": endpoint, "error": f"{type(exc).__name__}: {exc}"}],
            "api": api_info,
        }
    return {
        "available": True,
        "via": "mxu_api",
        "paths": [endpoint],
        "snapshots": _fatigue_read_option_config_values_from_payload(
            data,
            task_name=task_name,
            option_name=option_name,
            path_label=endpoint,
        ),
        "errors": [],
        "api": api_info,
    }


def _fatigue_has_unique_task(data: Any, task_name: str) -> bool:
    # Maa task IDs are not MXU instance/selected-task UUIDs. Only a single
    # matching entry in the active configuration can be identified by name.
    instances = data.get("instances", []) if isinstance(data, dict) else []
    return sum(
        1 for instance in instances if isinstance(instance, dict)
        for task in instance.get("tasks", []) if isinstance(task, dict) and task.get("taskName") == task_name
    ) == 1


def _fatigue_decrement_option_config_limit_via_mxu_api(
    resource: str,
    resource_type: str,
    count: int,
    *,
    task_name: str,
    option_name: str,
) -> dict[str, Any]:
    key = _fatigue_limit_key_for_resource(resource, resource_type)
    decrement = max(1, int(count or 1))
    base_url, api_info = _mxu_find_config_api()
    if not base_url:
        return {
            "available": False,
            "updated": False,
            "reason": "mxu_api_unavailable",
            "resource": resource,
            "resource_type": resource_type,
            "count": decrement,
            "key": key,
            "paths": [],
            "updates": [],
            "observations": [],
            "errors": api_info.get("errors", []),
        }
    endpoint = f"{base_url}/config"
    if not key:
        return {
            "available": True,
            "via": "mxu_api",
            "updated": False,
            "reason": "no_limit_key",
            "resource": resource,
            "resource_type": resource_type,
            "count": decrement,
            "paths": [endpoint],
            "updates": [],
            "observations": [],
            "errors": [],
            "api": api_info,
        }
    try:
        original = _mxu_http_json(endpoint, timeout=0.8)
        data = copy.deepcopy(original)
    except Exception as exc:
        return {
            "available": True,
            "updated": False,
            "resource": resource,
            "resource_type": resource_type,
            "count": decrement,
            "key": key,
            "paths": [endpoint],
            "updates": [],
            "observations": [],
            "errors": [{"path": endpoint, "error": f"{type(exc).__name__}: {exc}"}],
            "api": api_info,
        }

    if not _fatigue_has_unique_task(data, task_name):
        return {"available": True, "updated": False, "reason": "task_not_uniquely_identified"}
    changed = False
    updates: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    instances = data.get("instances", []) if isinstance(data, dict) else []
    for instance in instances:
        tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
        for task in tasks:
            if not isinstance(task, dict) or task.get("taskName") != task_name:
                continue
            option_values = task.get("optionValues", {})
            option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
            values = option.get("values", {}) if isinstance(option, dict) else {}
            if not isinstance(values, dict) or key not in values:
                continue
            raw_value = str(values.get(key, "")).strip()
            try:
                current = int(raw_value)
            except ValueError:
                observations.append({"path": endpoint, "key": key, "value": raw_value, "reason": "not_int"})
                continue
            if current <= 0:
                observations.append({"path": endpoint, "key": key, "value": current, "reason": "unlimited_or_disabled"})
                continue
            new_value = max(0, current - decrement)
            if new_value != current:
                values[key] = str(new_value)
                changed = True
                updates.append(
                    {
                        "path": endpoint,
                        "task_name": task_name,
                        "option_name": option_name,
                        "key": key,
                        "old_value": current,
                        "new_value": new_value,
                    }
                )
    errors: list[dict[str, str]] = []
    if changed:
        try:
            _mxu_save_checked(endpoint, original, data)
        except Exception as exc:
            errors.append({"path": endpoint, "error": f"{type(exc).__name__}: {exc}"})
    return {
        "available": True,
        "via": "mxu_api",
        "updated": bool(updates) and not errors,
        "resource": resource,
        "resource_type": resource_type,
        "count": decrement,
        "key": key,
        "paths": [endpoint],
        "updates": [] if errors else updates,
        "pending_updates": updates if errors else [],
        "observations": observations,
        "errors": errors,
        "api": api_info,
    }


def _fatigue_write_option_config_values_via_mxu_api(
    *,
    task_name: str,
    option_name: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    normalized_values = {
        str(key): str(value)
        for key, value in (values or {}).items()
        if str(key).strip()
    }
    base_url, api_info = _mxu_find_config_api()
    if not base_url:
        return {
            "available": False,
            "updated": False,
            "reason": "mxu_api_unavailable",
            "paths": [],
            "updates": [],
            "observations": [],
            "errors": api_info.get("errors", []),
        }
    endpoint = f"{base_url}/config"
    if not normalized_values:
        return {
            "available": True,
            "via": "mxu_api",
            "updated": False,
            "reason": "empty_values",
            "paths": [endpoint],
            "updates": [],
            "observations": [],
            "errors": [],
            "api": api_info,
        }
    try:
        original = _mxu_http_json(endpoint, timeout=0.8)
        data = copy.deepcopy(original)
    except Exception as exc:
        return {
            "available": True,
            "updated": False,
            "paths": [endpoint],
            "updates": [],
            "observations": [],
            "errors": [{"path": endpoint, "error": f"{type(exc).__name__}: {exc}"}],
            "api": api_info,
        }

    if not _fatigue_has_unique_task(data, task_name):
        return {"available": True, "updated": False, "reason": "task_not_uniquely_identified"}
    changed = False
    matched = False
    updates: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    instances = data.get("instances", []) if isinstance(data, dict) else []
    for instance in instances:
        tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
        for task in tasks:
            if not isinstance(task, dict) or task.get("taskName") != task_name:
                continue
            option_values = task.get("optionValues", {})
            option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
            current_values = option.get("values", {}) if isinstance(option, dict) else {}
            if not isinstance(current_values, dict):
                continue
            matched = True
            for key, value in normalized_values.items():
                if key not in current_values:
                    observations.append({"path": endpoint, "key": key, "reason": "missing_key"})
                    continue
                old_value = str(current_values.get(key, "")).strip()
                if old_value == value:
                    continue
                current_values[key] = value
                changed = True
                updates.append(
                    {
                        "path": endpoint,
                        "task_name": task_name,
                        "option_name": option_name,
                        "key": key,
                        "old_value": old_value,
                        "new_value": value,
                    }
                )
    if not matched:
        observations.append({"path": endpoint, "option_name": option_name, "reason": "missing_option"})
    errors: list[dict[str, str]] = []
    if changed:
        try:
            _mxu_save_checked(endpoint, original, data)
        except Exception as exc:
            errors.append({"path": endpoint, "error": f"{type(exc).__name__}: {exc}"})
    return {
        "available": True,
        "via": "mxu_api",
        "updated": bool(updates) and not errors,
        "paths": [endpoint],
        "updates": [] if errors else updates,
        "pending_updates": updates if errors else [],
        "observations": observations,
        "errors": errors,
        "api": api_info,
    }


def _mxu_save_file_checked(path: Path, original: str, data: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if path.read_text(encoding="utf-8") != original:
            raise ValueError("config_changed")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    if json.loads(path.read_text(encoding="utf-8")) != data:
        raise ValueError("disk_write_not_verified")


def _fatigue_write_option_config_values_to_files(
    *,
    task_name: str,
    option_name: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    normalized_values = {
        str(key): str(value)
        for key, value in (values or {}).items()
        if str(key).strip()
    }
    existing_paths = [path for path in _fatigue_option_config_paths() if path.exists()]
    updates: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    if not normalized_values:
        return {
            "updated": False,
            "reason": "empty_values",
            "paths": [str(path) for path in existing_paths],
            "updates": [] if errors else updates,
            "observations": observations,
            "errors": errors,
        }

    if len(existing_paths) != 1:
        return {"updated": False, "reason": "config_not_uniquely_identified"}
    for option_path in existing_paths:
        try:
            original = option_path.read_text(encoding="utf-8")
            data = json.loads(original)
        except Exception as exc:
            errors.append({"path": str(option_path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not _fatigue_has_unique_task(data, task_name):
            return {"updated": False, "reason": "task_not_uniquely_identified"}
        changed = False
        matched = False
        for instance in data.get("instances", []):
            tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
            for task in tasks:
                if not isinstance(task, dict) or task.get("taskName") != task_name:
                    continue
                option_values = task.get("optionValues", {})
                option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
                current_values = option.get("values", {}) if isinstance(option, dict) else {}
                if not isinstance(current_values, dict):
                    continue
                matched = True
                for key, value in normalized_values.items():
                    if key not in current_values:
                        observations.append({"path": str(option_path), "key": key, "reason": "missing_key"})
                        continue
                    old_value = str(current_values.get(key, "")).strip()
                    if old_value == value:
                        continue
                    current_values[key] = value
                    changed = True
                    updates.append(
                        {
                            "path": str(option_path),
                            "task_name": task_name,
                            "option_name": option_name,
                            "key": key,
                            "old_value": old_value,
                            "new_value": value,
                        }
                    )
        if not matched:
            observations.append({"path": str(option_path), "option_name": option_name, "reason": "missing_option"})
        if changed:
            try:
                _mxu_save_file_checked(option_path, original, data)
            except Exception as exc:
                errors.append({"path": str(option_path), "error": f"{type(exc).__name__}: {exc}"})
    return {
        "updated": bool(updates) and not errors,
        "paths": [str(path) for path in existing_paths],
        "updates": [] if errors else updates,
        "observations": observations,
        "errors": errors,
    }


def _auto_two_city_normalize_city_cases(cities: Any) -> list[str]:
    valid_cities = set(load_city_names())
    normalized: list[str] = []
    for city in cities or []:
        name = normalize_city_name(str(city or "").strip())
        if not name or name not in valid_cities or name in normalized:
            continue
        normalized.append(name)
    return normalized


def _sync_auto_two_city_exclude_cities_from_unavailable(
    unavailable_cities: Any,
    *,
    run_id: str = "",
) -> dict[str, Any]:
    """City observations are already saved to the UID account by the caller.

    Frontend exclusions are user choices. Never copy account observations into
    those checkboxes, which may belong to other accounts or task instances.
    """
    return {
        "updated": False,
        "reason": "account_scoped_only",
        "case_names": _auto_two_city_normalize_city_cases(unavailable_cities),
    }


def _fatigue_limit_key_for_resource(resource: str, resource_type: str) -> str:
    if resource_type == "huashi":
        return "huashi_use_limit"
    if resource_type == "medicine":
        return str(FATIGUE_MEDICINE_RESOURCES.get(resource, {}).get("limit_key") or "")
    return ""


def _fatigue_decrement_option_config_limit(
    resource: str,
    resource_type: str,
    count: int,
    *,
    task_name: str,
    option_name: str,
) -> dict[str, Any]:
    api_result = _fatigue_decrement_option_config_limit_via_mxu_api(
        resource,
        resource_type,
        count,
        task_name=task_name,
        option_name=option_name,
    )
    if api_result.get("available"):
        # MXU owns persistence of its accepted update.
        return api_result
    if _MXU_CONFIG_API_BASE_URL:
        return {"updated": False, "reason": "mxu_disconnected"}

    key = _fatigue_limit_key_for_resource(resource, resource_type)
    decrement = max(1, int(count or 1))
    existing_paths = [path for path in _fatigue_option_config_paths() if path.exists()]
    if len(existing_paths) != 1:
        return {"updated": False, "reason": "config_not_uniquely_identified"}
    if not key:
        return {
            "updated": False,
            "reason": "no_limit_key",
            "resource": resource,
            "resource_type": resource_type,
            "count": decrement,
            "paths": [str(path) for path in existing_paths],
        }

    updates: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for option_path in existing_paths:
        try:
            original = option_path.read_text(encoding="utf-8")
            data = json.loads(original)
        except Exception as exc:
            errors.append({"path": str(option_path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not _fatigue_has_unique_task(data, task_name):
            return {"updated": False, "reason": "task_not_uniquely_identified"}
        changed = False
        for instance in data.get("instances", []):
            tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
            for task in tasks:
                if not isinstance(task, dict) or task.get("taskName") != task_name:
                    continue
                option_values = task.get("optionValues", {})
                option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
                values = option.get("values", {}) if isinstance(option, dict) else {}
                if not isinstance(values, dict) or key not in values:
                    continue
                raw_value = str(values.get(key, "")).strip()
                try:
                    current = int(raw_value)
                except ValueError:
                    observations.append({"path": str(option_path), "key": key, "value": raw_value, "reason": "not_int"})
                    continue
                if current <= 0:
                    observations.append({"path": str(option_path), "key": key, "value": current, "reason": "unlimited_or_disabled"})
                    continue
                new_value = max(0, current - decrement)
                if new_value != current:
                    values[key] = str(new_value)
                    changed = True
                    updates.append(
                        {
                            "path": str(option_path),
                            "task_name": task_name,
                            "option_name": option_name,
                            "key": key,
                            "old_value": current,
                            "new_value": new_value,
                        }
                    )
        if changed:
            try:
                _mxu_save_file_checked(option_path, original, data)
            except Exception as exc:
                errors.append({"path": str(option_path), "error": f"{type(exc).__name__}: {exc}"})
    return {
        "updated": bool(updates) and not errors,
        "resource": resource,
        "resource_type": resource_type,
        "count": decrement,
        "key": key,
        "paths": [str(path) for path in existing_paths],
        "updates": [] if errors else updates,
        "observations": observations,
        "errors": errors,
        "api_result": api_result,
    }


def _fatigue_config_decrement_note(result: dict[str, Any]) -> str:
    updates = result.get("updates") if isinstance(result.get("updates"), list) else []
    if not updates:
        return ""
    new_values: list[int] = []
    for item in updates:
        try:
            value = int(item.get("new_value"))
        except (TypeError, ValueError):
            continue
        if value not in new_values:
            new_values.append(value)
    if len(new_values) == 1:
        return f"，配置剩余 {new_values[0]} 次"
    return "，已同步递减配置"


def _fatigue_config_decrement_note_from_state_update(state_update: dict[str, Any] | None) -> str:
    if not isinstance(state_update, dict):
        return ""
    try:
        value = int(state_update.get("new_value"))
    except (TypeError, ValueError):
        return ""
    if value < 0:
        return ""
    return f"，配置剩余 {value} 次"


def _fatigue_read_option_config_values(
    *,
    task_name: str,
    option_name: str,
) -> dict[str, Any]:
    api_result = _fatigue_read_option_config_values_via_mxu_api(
        task_name=task_name,
        option_name=option_name,
    )
    if api_result.get("available"):
        return api_result

    existing_paths = [path for path in _fatigue_option_config_paths() if path.exists()]
    snapshots: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for option_path in existing_paths:
        try:
            data = json.loads(option_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append({"path": str(option_path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        for instance in data.get("instances", []):
            tasks = instance.get("tasks", []) if isinstance(instance, dict) else []
            for task in tasks:
                if not isinstance(task, dict) or task.get("taskName") != task_name:
                    continue
                option_values = task.get("optionValues", {})
                option = option_values.get(option_name, {}) if isinstance(option_values, dict) else {}
                values = option.get("values", {}) if isinstance(option, dict) else {}
                if isinstance(values, dict):
                    snapshots.append({"path": str(option_path), "values": dict(values)})
    return {
        "paths": [str(path) for path in existing_paths],
        "snapshots": snapshots,
        "errors": errors,
        "api_result": api_result,
    }


def _fatigue_write_option_config_values(
    *,
    task_name: str,
    option_name: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    normalized_values = {
        str(key): str(value)
        for key, value in (values or {}).items()
        if str(key).strip()
    }
    api_result = _fatigue_write_option_config_values_via_mxu_api(
        task_name=task_name,
        option_name=option_name,
        values=normalized_values,
    )
    if api_result.get("available"):
        return api_result

    if _MXU_CONFIG_API_BASE_URL:
        return {"updated": False, "reason": "mxu_disconnected"}
    file_result = _fatigue_write_option_config_values_to_files(
        task_name=task_name,
        option_name=option_name,
        values=normalized_values,
    )
    file_result["api_result"] = api_result
    return file_result




def _mxu_read_mode_option(data: Any, name: str) -> tuple[tuple[Any, Any], dict]:
    if not _fatigue_has_unique_task(data, name):
        raise ValueError("task_not_uniquely_identified")
    instance, task = next(
        (instance, task) for instance in data["instances"] if isinstance(instance, dict)
        for task in instance.get("tasks", []) if isinstance(task, dict) and task.get("taskName") == name
    )
    option = task.get("optionValues", {}).get("ManualTwoCityAccountProfileReadMode")
    if not isinstance(option, dict) or option.get("caseName") != MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
        raise ValueError("mode_no_longer_full")
    return (instance.get("id"), task.get("id")), option


def _manual_two_city_reset_account_read_mode_to_smart() -> dict[str, Any]:
    task_entry = _manual_two_city_current_task_entry()
    existing_paths = [path for path in _fatigue_option_config_paths() if path.is_file()]
    if len(existing_paths) != 1:
        return {"updated": False, "reason": "config_not_uniquely_identified"}
    path = existing_paths[0]
    try:
        original = path.read_text(encoding="utf-8")
        data = json.loads(original)
        identity, option = _mxu_read_mode_option(data, task_entry)
        base_url, info = _mxu_find_config_api()
        if base_url:
            endpoint = f"{base_url}/config"
            snapshot = _mxu_http_json(endpoint)
            data = copy.deepcopy(snapshot)
            live_identity, option = _mxu_read_mode_option(data, task_entry)
            if identity != live_identity:
                return {"updated": False, "reason": "task_changed"}
        elif info.get("previously_connected"):
            return {"updated": False, "reason": "mxu_disconnected"}
        option.update(type="select", caseName=MANUAL_TWO_CITY_ACCOUNT_READ_SMART)
        if path.read_text(encoding="utf-8") != original:
            return {"updated": False, "reason": "config_changed"}
        if base_url:
            _mxu_save_checked(endpoint, snapshot, data)
            if json.loads(path.read_text(encoding="utf-8")) != data:
                return {"updated": False, "reason": "disk_write_not_verified"}
        else:
            _mxu_save_file_checked(path, original, data)
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        return {"updated": False, "reason": "config_error", "error": str(exc)}
    return {"updated": True, "path": str(path), "task_name": task_entry, "via": "mxu_api" if base_url else "file"}


def _manual_two_city_defaults() -> dict[str, Any]:
    return {
        "task_entry": MANUAL_TWO_CITY_TASK_ENTRY,
        "auto_route_enabled": False,
        "auto_route_params": {},
        "wulinyuan_enabled": TRADE_WULINYUAN_DEFAULT_ENABLED,
        "manual_start_city": "修格里城",
        "manual_target_city": "7号自由港",
        "account_profile_read_mode": MANUAL_TWO_CITY_ACCOUNT_READ_SMART,
        "account_profile_smart_scan_interval": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "run_mode": MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND,
        "start_book": 4,
        "target_book": 0,
        "start_bargain_percent": 20,
        "start_raise_percent": 20,
        "target_bargain_percent": 0,
        "target_raise_percent": 0,
        "use_haggle_book": False,
        "buy_on_transfer": False,
        "trade_phase": "buy",
        "terminal_status": "",
        "terminal_reason": "",
        "recovery_target": "",
        "recovery_reason": "",
        "recovery_source": "",
        "recovery_attempt_counts": {},
        "auto_drink": False,
        "drink_fatigue_threshold": 300,
        "drink_unavailable": False,
        "drink_used_count": 0,
        "auto_use_impact_drill": False,
        "auto_use_speed_projectile": False,
        "speed_projectile_unavailable": False,
        "speed_projectile_unavailable_logged": False,
        "auto_pickup": False,
        "auto_pickup_tap_count": 0,
        "auto_pickup_last_tap_at": 0.0,
        "auto_pickup_next_point_index": 0,
        "auto_pickup_started_logged": False,
        "use_bento": False,
        "use_fatigue_medicine": False,
        "lollipop_use_limit": 0,
        "gum_use_limit": 0,
        "cactus_candy_use_limit": 0,
        "huashi_use_limit": 0,
        "completed_rounds": 0,
        "strength_recovery_unavailable": False,
        "strength_recovery_unavailable_logged": False,
        "strength_recovery_stop_pending": False,
        "strength_recovery": {
            "used": {},
            "unavailable": {},
            "skip_logged": {},
            "pending": {},
            "huashi_total_cost": 0,
            "huashi_unknown_cost_count": 0,
        },
    }


def _manual_two_city_state(reset: bool = False) -> dict[str, Any]:
    global _MANUAL_TWO_CITY_STATE, _PROFILE_UID
    if reset or not _MANUAL_TWO_CITY_STATE:
        _MANUAL_TWO_CITY_STATE = _manual_two_city_defaults()
        if reset:
            _PROFILE_UID = ""
    return _MANUAL_TWO_CITY_STATE


def _manual_two_city_current_task_entry(state: dict[str, Any] | None = None) -> str:
    current_state = state or _manual_two_city_state()
    task_entry = str(current_state.get("task_entry") or "").strip()
    return task_entry or MANUAL_TWO_CITY_TASK_ENTRY


def _manual_two_city_log_label(state: dict[str, Any] | None = None) -> str:
    return "自动双城跑商" if _manual_two_city_current_task_entry(state) == AUTO_TWO_CITY_TASK_ENTRY else "手动双城跑商"


def _manual_two_city_collect_city_options(params: dict[str, Any], prefix: str, fallback_key: str) -> list[str]:
    cities: list[str] = []
    raw = params.get(fallback_key)
    if isinstance(raw, str):
        cities.extend(item.strip() for item in raw.replace("，", ",").split(","))
    elif isinstance(raw, (list, tuple, set)):
        cities.extend(str(item).strip() for item in raw)
    for key in sorted(key for key in params if str(key).startswith(prefix)):
        value = params[key]
        if isinstance(value, bool) and not value:
            continue
        if value in (None, "", False):
            continue
        city = str(value if not isinstance(value, bool) else str(key)[len(prefix):]).strip()
        if city:
            cities.append(city)
    return list(dict.fromkeys(city for city in cities if city))


def _manual_two_city_calculate_params_from_state() -> dict[str, Any]:
    state = _manual_two_city_state()
    params = dict(state.get("manual_params") or {})
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    if not params:
        params = {
            "start_city": result.get("start_city") or state.get("manual_start_city"),
            "target_city": result.get("target_city") or state.get("manual_target_city"),
            "uid": result.get("uid") or state.get("uid"),
            "start_book": result.get("start_book", state.get("start_book", 0)),
            "target_book": result.get("target_book", state.get("target_book", 0)),
            "start_bargain_percent": result.get("start_bargain_percent", state.get("start_bargain_percent", 0)),
            "start_raise_percent": result.get("start_raise_percent", state.get("start_raise_percent", 0)),
            "target_bargain_percent": result.get("target_bargain_percent", state.get("target_bargain_percent", 0)),
            "target_raise_percent": result.get("target_raise_percent", state.get("target_raise_percent", 0)),
        }
    params["wulinyuan_enabled"] = _trade_wulinyuan_enabled(state)
    return params


def _manual_two_city_recalculate_after_account_profile(*, allow_default_account: bool = False) -> bool:
    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    task_label = _manual_two_city_log_label(state)
    params = _manual_two_city_calculate_params_from_state()
    old_index = int(state.get("active_leg_index") or 0)
    phase = str(state.get("trade_phase") or "buy").strip().lower()
    current_city = normalize_city_name(str(state.get("current_city") or state.get("travel_arrived_city") or "").strip())
    recalc_started_at = time.perf_counter()
    _append_user_log(
        task_entry,
        f"账号配置已读取，开始按真实配置重算{task_label}收益。",
        run_id=str(state.get("run_id") or ""),
        event="manual_two_city_account_profile_recalculate_started",
        data={
            "auto_route_enabled": bool(state.get("auto_route_enabled")),
            "current_city": current_city,
            "phase": phase,
        },
    )
    try:
        transient_status = state.get("transient_product_status_by_city")
        if state.get("auto_route_enabled"):
            params = dict(state.get("auto_route_params") or {})
            params["wulinyuan_enabled"] = _trade_wulinyuan_enabled(state)
            if isinstance(transient_status, dict) and transient_status:
                params["transient_product_status_by_city"] = transient_status
            params["allow_default_account"] = allow_default_account
            params["require_uid"] = True
            new_result = calculate_auto_two_city_trade(**params)
            state["manual_params"] = {
                "start_city": new_result.get("start_city"),
                "target_city": new_result.get("target_city"),
                "uid": new_result.get("uid") or params.get("uid"),
                "start_book": new_result.get("start_book", 0),
                "target_book": new_result.get("target_book", 0),
                "start_bargain_percent": new_result.get("start_bargain_percent", 0),
                "start_raise_percent": new_result.get("start_raise_percent", 0),
                "target_bargain_percent": new_result.get("target_bargain_percent", 0),
                "target_raise_percent": new_result.get("target_raise_percent", 0),
                "wulinyuan_enabled": params.get("wulinyuan_enabled"),
            }
        else:
            if isinstance(transient_status, dict) and transient_status:
                params["transient_product_status_by_city"] = transient_status
            params["allow_default_account"] = allow_default_account
            params["require_uid"] = True
            new_result = calculate_manual_two_city_trade(**params)
        state["result"] = new_result
        state["manual_start_city"] = new_result.get("start_city")
        state["manual_target_city"] = new_result.get("target_city")
        legs = (new_result.get("summary") or {}).get("legs") or []
        active_index = old_index if 0 <= old_index < len(legs) else 0
        if current_city:
            for index, leg in enumerate(legs):
                if not isinstance(leg, dict):
                    continue
                city_key = "sell_city" if phase == "sell" else "buy_city"
                if normalize_city_name(str(leg.get(city_key) or "").strip()) == current_city:
                    active_index = index
                    break
        state["active_leg_index"] = active_index
        if phase == "buy":
            state["selected_buy_goods"] = []
        output_path = save_manual_two_city_result(new_result, task_entry=task_entry)
        summary = new_result.get("summary") or {}
        elapsed_ms = int((time.perf_counter() - recalc_started_at) * 1000)
        _append_user_log(
            task_entry,
            (
                f"已按当前账号配置重算{task_label}收益："
                f"利润 {summary.get('profit')}，参考利润 {summary.get('reference_profit')}，"
                f"疲劳 {summary.get('tired')}，耗时 {elapsed_ms}ms。{_trade_market_log_suffix(new_result)}"
            ),
            run_id=str(state.get("run_id") or ""),
            event="manual_two_city_account_profile_recalculated",
            data={
                "active_leg_index": active_index,
                "current_city": current_city,
                "phase": phase,
                "summary": summary,
                "output_path": str(output_path),
                "elapsed_ms": elapsed_ms,
            },
        )
        return True
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - recalc_started_at) * 1000)
        _append_user_log(
            task_entry,
            f"按当前账号配置重算{task_label}失败：{type(exc).__name__}: {exc}，耗时 {elapsed_ms}ms",
            run_id=str(state.get("run_id") or ""),
            level="error",
            event="manual_two_city_account_profile_recalculate_failed",
            data={"params": params, "elapsed_ms": elapsed_ms, "traceback": traceback.format_exc(limit=8)},
        )
        return False


@AgentServer.custom_action("pc_manual_business_check_frame")
class PcManualBusinessCheckFrameAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        ok, reason = check_pc_game_frame(context)
        if ok or not reason:
            return ok

        state = _manual_two_city_state()
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = reason
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            f"PC {_manual_two_city_log_label(state)}已停止，{reason}。请确认已连接雷索纳斯游戏窗口，将游戏客户区设为 "
            "16:9（例如 1280×720 或 1920×1080），控制器缩放后的截图应为 1280×720。",
            level="error",
            event="pc_manual_business_check_frame_failed",
        )
        return False


@AgentServer.custom_action("manual_two_city_business_config")
class ManualTwoCityBusinessConfigAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        required_options = params.get("required_attached_trade_options")
        if required_options:
            try:
                node_data = context.get_node_data(argv.node_name)
            except Exception:
                node_data = None
            attached = node_data.get("attach") if isinstance(node_data, dict) else None
            if not isinstance(attached, dict) or not all(key in attached for key in required_options):
                _append_user_log(
                    AUTO_TWO_CITY_TASK_ENTRY, "无法读取本次自动跑商选项，已在规划前停止。",
                    level="error", event="auto_two_city_options_unavailable",
                )
                return False
            params = attached
        state = _manual_two_city_state(reset=bool(params.get("reset")))
        for key in (
            "task_entry",
            "auto_route_enabled",
            "auto_route_params",
            "priority_cities",
            "exclude_cities",
            "max_restock",
            "wulinyuan_priority",
            "wulinyuan_enabled",
            "manual_start_city",
            "manual_target_city",
            "account_profile_read_mode",
            "account_profile_smart_scan_interval",
            "run_mode",
            "start_book",
            "target_book",
            "start_haggle_percent",
            "target_haggle_percent",
            "start_bargain_percent",
            "start_raise_percent",
            "target_bargain_percent",
            "target_raise_percent",
            "use_haggle_book",
            "buy_on_transfer",
            "auto_drink",
            "drink_fatigue_threshold",
            "auto_use_impact_drill",
            "auto_use_speed_projectile",
            "auto_pickup",
            "use_bento",
            "use_fatigue_medicine",
            "lollipop_use_limit",
            "gum_use_limit",
            "cactus_candy_use_limit",
            "huashi_use_limit",
        ):
            if key in params:
                if key == "run_mode":
                    state[key] = _manual_two_city_run_mode(params[key])
                elif key == "account_profile_read_mode":
                    state[key] = _manual_two_city_account_read_mode(params[key])
                elif key == "account_profile_smart_scan_interval":
                    state[key] = _manual_two_city_smart_scan_interval(params[key])
                elif key == "wulinyuan_enabled":
                    state[key] = _manual_two_city_bool(params[key], TRADE_WULINYUAN_DEFAULT_ENABLED)
                elif key == "buy_on_transfer":
                    # A missing, stale or malformed override never authorizes spending.
                    state[key] = params[key] is True
                elif key == "use_haggle_book":
                    state[key] = _manual_two_city_bool(params[key], False)
                else:
                    state[key] = params[key]
        for key, value in params.items():
            if str(key).startswith("priority_city_") or str(key).startswith("exclude_city_"):
                state[str(key)] = value
        _json_payload("manual_two_city_business_config", {"ok": True, "state": dict(state)})
        return True


def _manual_two_city_account_identity_failed(state: dict[str, Any], reason: str) -> None:
    global _PROFILE_UID
    _PROFILE_UID = ""
    state["account_identity_confirmed"] = False
    state["account_identity_uid"] = ""
    state["account_identity_failed"] = True
    state["account_identity_pending"] = False
    state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
    state["terminal_reason"] = reason
    _append_user_log(
        _manual_two_city_current_task_entry(state),
        reason,
        level="error",
        event="manual_two_city_account_identity_failed",
    )


def _manual_two_city_confirm_account_identity(texts: list[str]) -> bool:
    global _PROFILE_UID
    state = _manual_two_city_state()
    uid = parse_account_uid(texts)
    if not uid:
        _manual_two_city_account_identity_failed(state, "未能确认当前账号 UID，已停止跑商，请回到游戏主界面后重试。")
        return False
    _PROFILE_UID = uid
    state["uid"] = uid
    state["account_identity_uid"] = uid
    state["account_identity_confirmed"] = True
    state["account_identity_failed"] = False
    state["account_identity_pending"] = False
    state.pop("account_identity_main_map_recoveries", None)
    for key in ("manual_params", "auto_route_params"):
        params = state.get(key)
        if isinstance(params, dict):
            params["uid"] = uid
    account = _load_account_config(uid)
    if account and _safe_account_uid(account.get("uid")) != uid:
        _manual_two_city_account_identity_failed(state, "当前 UID 对应的账号配置标识不一致，已停止跑商，请重新读取账号配置。")
        return False
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    result["uid"] = uid
    result["account_config"] = str(_account_config_path(uid)) if account else ""
    result["used_default_account_config"] = not bool(account)
    state["result"] = result
    _append_user_log(
        _manual_two_city_current_task_entry(state),
        f"已确认当前账号 UID：{uid}，本轮只使用该账号的配置。",
        event="manual_two_city_account_identity_confirmed",
        data={"uid": uid, "has_account_config": bool(account)},
    )
    return True


@AgentServer.custom_action("manual_two_city_business_account_identity_dispatch")
class ManualTwoCityBusinessAccountIdentityDispatchAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return bool(_manual_two_city_state().get("account_identity_pending"))


@AgentServer.custom_action("manual_two_city_business_account_identity_main_map_ready")
class ManualTwoCityBusinessAccountIdentityMainMapReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        reason = "page_changed"
        try:
            # A successful recovery may describe a frame captured several
            # seconds ago. Confirm the page again before authorizing UID OCR.
            for index in range(2):
                if context.tasker.stopping:
                    return False
                frame = _state_recovery_navigation_frame(context)
                if context.tasker.stopping:
                    return False
                reason = str(frame.get("reason") or "unknown")
                if not frame["ok"] or reason != "main_map":
                    break
                if time.monotonic() - frame["captured_at"] > 1.5:
                    reason = "stale_frame"
                    break
                if index == 1:
                    return True
                time.sleep(0.3)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        recoveries = int(state.get("account_identity_main_map_recoveries") or 0)
        if recoveries >= 2:
            _manual_two_city_account_identity_failed(
                state, "读取账号前未能稳定回到游戏主界面，恢复 2 次后仍未确认，已停止跑商。"
            )
            return False
        state["account_identity_main_map_recoveries"] = recoveries + 1
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            f"读取账号前页面尚未回到主界面，准备重新恢复（{recoveries + 1}/2）。",
            level="warning", event="manual_two_city_account_identity_page_recovery",
            data={"reason": reason, "attempt": recoveries + 1},
        )
        return False


def _extract_uid_digit_min_score(detail: Any, parsed_uid: str | None) -> float | None:
    """Only boxes containing the parsed UID can affect its confidence."""
    if not parsed_uid:
        return None
    scores: list[float] = []

    def visit(value: Any) -> None:
        if value is None:
            return
        text = getattr(value, "text", None)
        score = getattr(value, "score", None)
        if isinstance(value, dict):
            if text is None:
                text = value.get("text")
            if score is None:
                score = value.get("score")
        normalized = clean_text(str(text or ""))
        if normalized and (normalized == parsed_uid or parse_account_uid([normalized]) == parsed_uid):
            reading = entry_score({"score": score}, require_score=True)
            if reading is not None:
                scores.append(reading)
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for result in _collect_ocr_result_objects(detail):
        visit(result)
    return min(scores) if scores else None


def _read_uid_via_avatar_drawer(context: Context | None, prefix: str) -> str:
    """Open the left avatar drawer to read clear large-font UID, then return to lobby."""
    if context is None:
        return ""
    try:
        from agent.utils.lobby_nav import open_drawer, return_to_lobby
        from agent.utils.mall_nav import read_drawer_uid
    except ImportError:
        from utils.lobby_nav import open_drawer, return_to_lobby
        from utils.mall_nav import read_drawer_uid

    uid = ""
    try:
        drawer_img, _entries = open_drawer(context, prefix)
        if drawer_img is not None:
            uid = str(read_drawer_uid(context, prefix, drawer_img) or "").strip()
    finally:
        tasker = getattr(context, "tasker", None)
        returned_to_lobby = (
            getattr(tasker, "stopping", False) is not True
            and return_to_lobby(context, f"{prefix}BackLobby", max_steps=4)
        )
    return uid if returned_to_lobby and re.fullmatch(r"\d{6,14}", uid) else ""


def _resolve_account_uid_texts_with_drawer_fallback(
    context: Context | None,
    argv: Any,
    texts: list[str],
    *,
    prefix: str,
    expected_uid: str = "",
) -> list[str]:
    """Confirm UID via the avatar drawer when main-map tiny UID OCR fails or is low-confidence."""
    if context is None:
        return texts
    detail = getattr(argv, "reco_detail", None)
    if not texts:
        # Both UID entries reach this action even when the tiny label is blank.
        # A fresh frame keeps a prior account's cached UID out of the fast path.
        image = _raw_screencap(context)
        if image is not None:
            detail = context.run_recognition("AccountProfileMainMapUidOcr", image)
            texts = _ocr_texts_from_detail(detail)
    parsed = parse_account_uid(texts)
    has_local = bool(_load_account_config(parsed)) if parsed else False
    min_score = _extract_uid_digit_min_score(detail, parsed)
    if not should_confirm_uid_via_drawer(
        parsed,
        has_local_account=has_local,
        min_digit_score=min_score,
        expected_uid=expected_uid,
    ):
        return texts
    drawer_uid = _read_uid_via_avatar_drawer(context, prefix)
    if drawer_uid and drawer_matches_uid_hint(texts, drawer_uid, parsed, min_score):
        _append_user_log(
            _manual_two_city_current_task_entry(_manual_two_city_state()),
            f"主界面小字 UID 识别存疑，已通过头像抽屉确认账号 UID：{drawer_uid}。",
            event="account_uid_drawer_fallback_confirmed",
            data={
                "main_map_uid": parsed or "",
                "drawer_uid": drawer_uid,
                "min_digit_score": min_score,
            },
        )
        return [f"UID:{drawer_uid}"]
    return []


@AgentServer.custom_action("manual_two_city_business_account_identity_read")
class ManualTwoCityBusinessAccountIdentityReadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        texts = _resolve_account_uid_texts_with_drawer_fallback(
            context,
            argv,
            _ocr_texts(argv),
            prefix="TradeUidDrawer",
        )
        return _manual_two_city_confirm_account_identity(texts)


@AgentServer.custom_action("manual_two_city_business_account_identity_read_failed")
class ManualTwoCityBusinessAccountIdentityReadFailedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _manual_two_city_account_identity_failed(
            _manual_two_city_state(), "未能确认当前账号 UID，已停止跑商，请回到游戏主界面后重试。"
        )
        return True


@AgentServer.custom_recognition("manual_two_city_business_account_identity_failed")
class ManualTwoCityBusinessAccountIdentityFailedRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        failed = bool(_manual_two_city_state().get("account_identity_failed"))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if failed else None, detail={"ok": failed})


@AgentServer.custom_action("manual_two_city_business_account_profile_warmup_start")
class ManualTwoCityBusinessAccountProfileWarmupStartAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        if not state.get("account_identity_confirmed"):
            state["account_identity_pending"] = True
            state["account_identity_source"] = str(params.get("source") or "").strip()
            return True
        if state.get("account_profile_warmup_done"):
            _json_payload("manual_two_city_business_account_profile_warmup_start", {"ok": False, "reason": "already_done"})
            return False
        mode = _manual_two_city_account_read_mode(state.get("account_profile_read_mode"))
        interval = _manual_two_city_smart_scan_interval(state.get("account_profile_smart_scan_interval"))
        result = state.get("result") if isinstance(state.get("result"), dict) else {}
        if mode == MANUAL_TWO_CITY_ACCOUNT_READ_NONE:
            if not _manual_two_city_recalculate_after_account_profile(allow_default_account=True):
                _manual_two_city_account_identity_failed(state, "已确认当前 UID，但无法按该账号本地配置规划跑商，已停止。")
                return False
            state["account_profile_warmup_done"] = True
            _append_user_log(
                task_entry,
                "账号配置读取模式为不读取：已确认当前 UID，跳过资料扫描，使用该 UID 本地配置；本地缺失时使用默认配置。",
                run_id=str(state.get("run_id") or ""),
                event="manual_two_city_account_profile_warmup_skipped_none",
            )
            _json_payload("manual_two_city_business_account_profile_warmup_start", {"ok": False, "reason": "mode_none"})
            return False
        if mode == MANUAL_TWO_CITY_ACCOUNT_READ_SMART:
            scan_status = _manual_two_city_smart_scan_status(state, interval)
            if not scan_status.get("due"):
                if not _manual_two_city_recalculate_after_account_profile():
                    _manual_two_city_account_identity_failed(state, "已确认当前 UID，但无法按该账号缓存规划跑商，已停止。")
                    return False
                state["account_profile_warmup_pending"] = False
                state["account_profile_warmup_done"] = True
                _append_user_log(
                    task_entry,
                    (
                        "账号配置智能读取：上次智能扫描仍在间隔内，"
                        f"本轮跳过扫描（上次 {scan_status.get('last_smart_scan_date')}，"
                        f"下次 {scan_status.get('next_smart_scan_date')}）。"
                    ),
                    run_id=str(state.get("run_id") or ""),
                    event="manual_two_city_account_profile_warmup_skipped_interval",
                    data=scan_status,
                )
                _json_payload(
                    "manual_two_city_business_account_profile_warmup_start",
                    {"ok": False, "reason": "smart_scan_interval_not_elapsed", "scan_status": scan_status},
                )
                return False
            state["account_profile_smart_scan_status"] = scan_status
        state["account_profile_warmup_pending"] = True
        state["account_profile_warmup_started_at"] = time.time()
        if mode == MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
            mode_label = "全部读取"
            mode_detail = "会全量读取账号配置，完成后自动改回智能读取。"
        else:
            mode_label = "智能读取"
            mode_detail = f"间隔为{_manual_two_city_smart_scan_interval_label(interval)}，会在个人信息页读取货仓容量，并只检查未解锁/缺失城市与缺失乘员。"
        source = str(params.get("source") or "").strip()
        location_label = "已到主界面" if source == "main_map" else "账号配置读取"
        _append_user_log(
            task_entry,
            f"{location_label}：账号配置{mode_label}启动，{mode_detail}读取完成后会重算跑商收益再继续。",
            run_id=str(state.get("run_id") or ""),
            level="info",
            event="manual_two_city_account_profile_warmup_start",
            data={
                "account_profile_read_mode": mode,
                "account_profile_smart_scan_interval": interval,
                "used_default_account_config": bool(result.get("used_default_account_config")),
            },
        )
        _json_payload("manual_two_city_business_account_profile_warmup_start", {"ok": True})
        return True


@AgentServer.custom_action("manual_two_city_business_account_profile_warmup_fast_path_ready")
class ManualTwoCityBusinessAccountProfileWarmupFastPathReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        mode = _manual_two_city_account_read_mode(state.get("account_profile_read_mode"))
        result = state.get("result") if isinstance(state.get("result"), dict) else {}
        path, account, uid, has_context = _manual_two_city_known_account_context(result)
        current_city = normalize_city_name(str(state.get("current_city") or "").strip())
        _json_payload(
            "manual_two_city_business_account_profile_warmup_fast_path_ready",
            {
                "ok": False,
                "mode": mode,
                "uid": uid,
                "current_city": current_city,
                "account_config": str(path),
                "has_context": has_context,
                "reason": "cargo_capacity_is_read_from_profile_panel",
            },
        )
        return False


@AgentServer.custom_action("manual_two_city_business_state_recovery_complete_dispatch")
class ManualTwoCityBusinessStateRecoveryCompleteDispatchAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        pending = bool(state.get("account_profile_warmup_pending"))
        _json_payload("manual_two_city_business_state_recovery_complete_dispatch", {"ok": pending})
        return pending


@AgentServer.custom_action("manual_two_city_business_request_recovery")
class ManualTwoCityBusinessRequestRecoveryAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        target = str(params.get("target") or "trade_page").strip()
        if state.get("buy_book_confirmation_failed"):
            # UseBuyBooks shares the generic trade-entry failure route. A new
            # trip to the exchange cannot resolve a pending consumption.
            return False
        if target not in MANUAL_TWO_CITY_RECOVERY_TARGET_LABELS:
            target = "trade_page"
        max_attempts = _int_param(
            params,
            "max_attempts",
            MANUAL_TWO_CITY_RECOVERY_DEFAULT_MAX_ATTEMPTS,
            minimum=1,
        )
        counts = state.setdefault("recovery_attempt_counts", {})
        if not isinstance(counts, dict):
            counts = {}
            state["recovery_attempt_counts"] = counts
        attempt = int(counts.get(target) or 0) + 1
        label = MANUAL_TWO_CITY_RECOVERY_TARGET_LABELS.get(target, target)
        reason = str(params.get("reason") or "识别失败，准备状态恢复后重试。").strip()
        source = str(params.get("source") or getattr(argv, "node_name", "") or "").strip()
        if target == "buy_page":
            state["trade_phase"] = "buy"
        elif target == "sell_page":
            state["trade_phase"] = "sell"

        if attempt > max_attempts:
            state["recovery_target"] = ""
            state["recovery_resumed_target"] = target
            state["recovery_reason"] = reason
            state["recovery_source"] = source
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["terminal_reason"] = f"状态恢复到{label}超过 {max_attempts} 次仍失败"
            _append_user_log(
                task_entry,
                f"状态恢复：尝试回到{label}已超过 {max_attempts} 次，停止以避免循环。",
                run_id=str(state.get("run_id") or ""),
                level="error",
                event="manual_two_city_recovery_attempt_exhausted",
                data={"target": target, "label": label, "attempt": attempt, "max_attempts": max_attempts, "reason": reason, "source": source},
            )
            _json_payload(
                "manual_two_city_business_request_recovery",
                {"ok": False, "target": target, "attempt": attempt, "max_attempts": max_attempts, "reason": reason},
            )
            return False

        counts[target] = attempt
        state["recovery_target"] = target
        state["recovery_reason"] = reason
        state["recovery_source"] = source
        state["recovery_requested_at"] = time.time()
        _append_user_log(
            task_entry,
            f"状态恢复：{reason} 将先回到主界面，再尝试恢复到{label}（第 {attempt}/{max_attempts} 次）。",
            run_id=str(state.get("run_id") or ""),
            level="warning",
            event="manual_two_city_recovery_requested",
            data={"target": target, "label": label, "attempt": attempt, "max_attempts": max_attempts, "source": source},
        )
        _json_payload(
            "manual_two_city_business_request_recovery",
            {"ok": True, "target": target, "attempt": attempt, "max_attempts": max_attempts, "reason": reason, "source": source},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_recovery_resume")
class ManualTwoCityBusinessRecoveryResumeAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        target = str(params.get("target") or state.get("recovery_target") or "").strip()
        if not target:
            _json_payload("manual_two_city_business_recovery_resume", {"ok": False, "reason": "no_target"})
            return False
        label = MANUAL_TWO_CITY_RECOVERY_TARGET_LABELS.get(target, target)
        reason = str(state.get("recovery_reason") or "").strip()
        state["recovery_target"] = ""
        state["recovery_resumed_target"] = target
        state["recovery_resumed_at"] = time.time()
        if target == "buy_page":
            state["trade_phase"] = "buy"
        elif target == "sell_page":
            state["trade_phase"] = "sell"
        _append_user_log(
            task_entry,
            f"状态恢复：已回到主界面，准备重新进入{label}。",
            run_id=str(state.get("run_id") or ""),
            event="manual_two_city_recovery_resume",
            data={"target": target, "label": label, "reason": reason, "source": state.get("recovery_source")},
        )
        _json_payload("manual_two_city_business_recovery_resume", {"ok": True, "target": target, "label": label})
        return True


@AgentServer.custom_action("manual_two_city_business_recovery_failed")
class ManualTwoCityBusinessRecoveryFailedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        target = str(state.get("recovery_target") or state.get("recovery_resumed_target") or "").strip()
        label = MANUAL_TWO_CITY_RECOVERY_TARGET_LABELS.get(target, target or "目标页面")
        reason = str(state.get("recovery_reason") or "状态恢复失败").strip()
        state["recovery_target"] = ""
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = f"状态恢复到{label}失败：{reason}"
        _append_user_log(
            task_entry,
            f"状态恢复：未能回到主界面或恢复到{label}，已停止本轮跑商。",
            run_id=str(state.get("run_id") or ""),
            level="error",
            event="manual_two_city_recovery_failed",
            data={"target": target, "label": label, "reason": reason, "source": state.get("recovery_source")},
        )
        _json_payload("manual_two_city_business_recovery_failed", {"ok": True, "target": target, "label": label, "reason": reason})
        return True


@AgentServer.custom_action("manual_two_city_business_trade_outlet_open_done_dispatch")
class ManualTwoCityBusinessTradeOutletOpenDoneDispatchAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _json_payload(
            "manual_two_city_business_trade_outlet_open_done_dispatch",
            {"ok": False, "reason": "cargo_capacity_is_read_from_profile_panel"},
        )
        return False


@AgentServer.custom_action("manual_two_city_business_trade_outlet_open_failed_dispatch")
class ManualTwoCityBusinessTradeOutletOpenFailedDispatchAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        _json_payload(
            "manual_two_city_business_trade_outlet_open_failed_dispatch",
            {"ok": False, "reason": "cargo_capacity_is_read_from_profile_panel"},
        )
        return False


@AgentServer.custom_action("manual_two_city_business_account_profile_warmup_done")
class ManualTwoCityBusinessAccountProfileWarmupDoneAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        mode = _manual_two_city_account_read_mode(state.get("account_profile_read_mode"))
        interval = _manual_two_city_smart_scan_interval(state.get("account_profile_smart_scan_interval"))
        state["account_profile_warmup_pending"] = False
        ok = _manual_two_city_recalculate_after_account_profile()
        state["account_profile_warmup_done"] = ok
        config_update: dict[str, Any] | None = None
        read_meta_update: dict[str, Any] | None = None
        if ok:
            read_meta_update = _manual_two_city_mark_account_profile_read_completed(mode, interval)
            if read_meta_update.get("updated"):
                _append_user_log(
                    task_entry,
                    "账号配置读取日期已写入账号配置。",
                    run_id=str(state.get("run_id") or ""),
                    event="manual_two_city_account_profile_read_date_saved",
                    data={"read_meta_update": read_meta_update},
                )
        if ok and mode == MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
            config_update = _manual_two_city_reset_account_read_mode_to_smart()
            state["account_profile_read_mode"] = MANUAL_TWO_CITY_ACCOUNT_READ_SMART
            if config_update.get("updated"):
                _append_user_log(
                    task_entry,
                    "账号配置全部读取已完成，已将跑商任务读取模式自动改回智能读取。",
                    run_id=str(state.get("run_id") or ""),
                    event="manual_two_city_account_profile_full_reset_to_smart",
                    data={"config_update": config_update},
                )
            else:
                _append_user_log(
                    task_entry,
                    "账号配置全部读取已完成，本轮内已切回智能读取。未改动前端设置，请核对当前实例的读取模式。",
                    run_id=str(state.get("run_id") or ""),
                    event="manual_two_city_account_profile_full_reset_to_smart_noop",
                    data={"config_update": config_update},
                )
        _json_payload(
            "manual_two_city_business_account_profile_warmup_done",
            {"ok": ok, "config_update": config_update, "read_meta_update": read_meta_update},
        )
        return ok


@AgentServer.custom_action("manual_two_city_business_stage")
class ManualTwoCityBusinessStageAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        stage = str(params.get("stage") or "手动双城跑商").strip()
        detail = str(params.get("detail") or "").strip()
        should_fail = bool(params.get("fail"))
        terminal_status = str(params.get("terminal_status") or "").strip()
        state = _manual_two_city_state()
        if params.get("unverified_popup"):
            state["transaction_verification_required"] = True
            return _manual_two_city_stop_checkout(state, f"{stage}，{detail}")
        rejection_side = params.get("market_rejection_side")
        if rejection_side:
            order = state.get("trade_preview") or {}
            if (not _confirmed_market_rejection(argv) or not _manual_two_city_can_reprice(order, rejection_side)
                    or state.get("transaction_verification_required") or state.get("market_replan_failed")
                    or _is_stopping(context)):
                return _manual_two_city_stop_checkout(state, "拒单提示、原交易或付款前余额未能核实，不重复提交。")
            order["market_rejected"] = True
        if terminal_status == MANUAL_TWO_CITY_TERMINAL_FAILED and state.get("buy_book_confirmation_failed"):
            stage, detail = "进货书确认失败", state["buy_book_confirmation_failed"]
        if (
            "道中事件面板" in detail
            and _manual_two_city_bool(state.get("auto_use_impact_drill"), False)
        ):
            texts = _ocr_texts(argv)
            if _texts_contain_any(texts, [*IMPACT_DRILL_BUTTON_LABELS, "疲劳度+0"]) or (
                _texts_contain_any(texts, ["请选择", "应对方式"])
                and not _texts_contain_any(texts, ["敌方等级", "护卫队迎击"])
            ):
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "行车事件：检测到撞击脱离轮盘，跳过通用事件点击，改由撞击钻头节点处理。",
                    level="info",
                    event="manual_two_city_skip_generic_event_for_impact_drill",
                    data={"texts": texts[:30]},
                )
                _json_payload(
                    "manual_two_city_business_stage",
                    {"ok": False, "stage": stage, "detail": detail, "reason": "impact_drill_wheel"},
                )
                return False
        if terminal_status:
            state["terminal_status"] = terminal_status
            state["terminal_reason"] = detail or stage
        elif should_fail:
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["terminal_reason"] = detail or stage
        message = f"{stage}：{detail}" if detail else stage
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            message,
            level=str(params.get("level") or ("error" if should_fail else "info")),
            event="manual_two_city_business_stage",
            data={"stage": stage, "detail": detail},
        )
        _json_payload("manual_two_city_business_stage", {"ok": not should_fail, "stage": stage, "detail": detail})
        return not should_fail


def _manual_two_city_route_item_key(item: str) -> str | None:
    return {
        "impact_drill": "auto_use_impact_drill",
        "speed_projectile": "auto_use_speed_projectile",
    }.get(item)


def _manual_two_city_route_item_enabled(item: str) -> tuple[bool, str | None]:
    key = _manual_two_city_route_item_key(item)
    state = _manual_two_city_state()
    unavailable = bool(item and state.get(f"{item}_unavailable"))
    return bool(key and not unavailable and _manual_two_city_bool(state.get(key), False)), key


def _manual_two_city_reset_auto_pickup_state(state: dict[str, Any]) -> None:
    state["auto_pickup_tap_count"] = 0
    state["auto_pickup_last_tap_at"] = 0.0
    state["auto_pickup_next_point_index"] = 0
    state["auto_pickup_started_logged"] = False
    state.pop("auto_pickup_progress_checked_at", None)
    state.pop("auto_pickup_pending_detail", None)
    state.pop("auto_pickup_yield_monitor_once", None)


def _manual_two_city_auto_pickup_gate(state: dict[str, Any], now: float) -> dict[str, Any]:
    enabled = _manual_two_city_bool(state.get("auto_pickup"), False)
    if not enabled:
        reason = "disabled"
    elif state.get("auto_pickup_yield_monitor_once"):
        reason = "yield_to_travel_monitor"
    else:
        reason = "ready"
    return {
        "allowed": reason == "ready",
        "reason": reason,
        "enabled": enabled,
        # Count attempted clicks for diagnostics, never stop pickup after six attempts.
        "count": _fatigue_int(state.get("auto_pickup_tap_count"), 0),
    }


def _manual_two_city_speed_projectile_count_from_texts(texts: list[str]) -> int | None:
    for text in texts:
        normalized = str(text or "").strip().replace("O", "0").replace("o", "0")
        match = re.fullmatch(r"\D*(\d{1,3})\D*", normalized)
        if match:
            return int(match.group(1))
    return None


def _manual_two_city_speed_projectile_status(
    context: Context,
    image: Any,
    probe_prefix: str,
) -> dict[str, Any]:
    count: int | None = None
    count_texts: list[str] = []
    try:
        count_name = f"{probe_prefix}Count"
        count_detail = context.run_recognition(
            count_name,
            image,
            {
                count_name: {
                    "recognition": "OCR",
                    "expected": "",
                    "roi": ROUTE_SPEED_PROJECTILE_COUNT_ROI,
                    "action": "DoNothing",
                }
            },
        )
        count_texts = _ocr_texts_from_detail(count_detail)
        count = _manual_two_city_speed_projectile_count_from_texts(count_texts)
    except Exception:
        pass

    unavailable_hit = False
    unavailable_texts: list[str] = []
    try:
        unavailable_name = f"{probe_prefix}Unavailable"
        unavailable_detail = context.run_recognition(
            unavailable_name,
            image,
            {
                unavailable_name: {
                    "recognition": "OCR",
                    "expected": ROUTE_SPEED_PROJECTILE_UNAVAILABLE_TEXTS,
                    "roi": ROUTE_SPEED_PROJECTILE_UNAVAILABLE_ROI,
                    "action": "DoNothing",
                }
            },
        )
        unavailable_hit = bool(getattr(unavailable_detail, "hit", False))
        unavailable_texts = _ocr_texts_from_detail(unavailable_detail)
    except Exception:
        pass

    return {
        "unavailable": count == 0
        or unavailable_hit
        or _manual_two_city_texts_contain(unavailable_texts, ROUTE_SPEED_PROJECTILE_UNAVAILABLE_TEXTS),
        "count": count,
        "count_texts": count_texts[:20],
        "unavailable_texts": unavailable_texts[:20],
    }


def _manual_two_city_mark_speed_projectile_unavailable(
    state: dict[str, Any],
    status: dict[str, Any],
) -> None:
    state["speed_projectile_unavailable"] = True
    if state.get("speed_projectile_unavailable_logged"):
        return
    state["speed_projectile_unavailable_logged"] = True
    _append_user_log(
        _manual_two_city_current_task_entry(state),
        "行车道具：加速弹丸已用完，本轮不再继续点击。",
        level="warning",
        event="manual_two_city_speed_projectile_unavailable",
        data={"status": status, "leg": _manual_two_city_active_leg()},
    )


def _manual_two_city_reco_box(detail: Any, expected: list[str] | None = None) -> tuple[int, int, int, int] | None:
    xywh = _box_xywh(getattr(detail, "box", None))
    if xywh is not None:
        return xywh
    if expected:
        for entry in _ocr_entries_from_detail(detail):
            if _manual_two_city_entry_matches(entry, expected):
                return int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])
    for result in _collect_ocr_result_objects(detail):
        xywh = _box_xywh(getattr(result, "box", None))
        if xywh is None and isinstance(result, dict):
            xywh = _box_xywh(result.get("box"))
        if xywh is not None:
            return xywh
    return None


@AgentServer.custom_recognition("manual_two_city_business_recovery_target")
class ManualTwoCityBusinessRecoveryTargetRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        params = _custom_recognition_param(argv)
        raw_targets = params.get("targets", params.get("target"))
        if isinstance(raw_targets, str):
            targets = {raw_targets.strip()}
        elif isinstance(raw_targets, (list, tuple, set)):
            targets = {str(item).strip() for item in raw_targets}
        else:
            targets = set()
        targets.discard("")

        state = _manual_two_city_state()
        target = str(state.get("recovery_target") or "").strip()
        if not target:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "no_recovery_target"},
            )
        if targets and target not in targets:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "target_mismatch", "target": target, "expected": sorted(targets)},
            )
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1280, 720),
            detail={
                "ok": True,
                "target": target,
                "reason": state.get("recovery_reason"),
                "source": state.get("recovery_source"),
            },
        )


@AgentServer.custom_recognition("manual_two_city_business_haggle_exit_popup")
class ManualTwoCityBusinessHaggleExitPopupRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        # The reset warning uses wider buttons than ordinary dialogs. Scope
        # the extended ROI to the full prompt and its own confirm button.
        detail = _manual_two_city_ocr_detail_from_image(
            context, "ManualTwoCityHaggleExitDialog", r".+", getattr(argv, "image", None),
            roi=[224, 200, 860, 410],
        )
        entries = _ocr_entries_from_detail(detail, verified=True)
        prompt = "".join(clean_text(e["text"]) for e in sorted(entries, key=lambda e: e["center_x"])
                         if 250 <= e["center_y"] <= 440)
        buttons = [e for e in entries if 880 <= e["center_x"] <= 1060 and 445 <= e["center_y"] <= 595
                   and clean_text(e["text"]) in {"确认", "确定"}]
        raw = "".join(_ocr_texts_from_detail(detail))
        box = None
        if ("退出后议价幅度将重置是否继续" in prompt and len(buttons) == 1
                and not re.search(r"消耗|支付|花费|购买|扣除|使用道具|确认买入|确认卖出|再交涉", raw)):
            button = buttons[0]
            box = tuple(button[k] for k in ("x", "y", "w", "h"))
        return CustomRecognition.AnalyzeResult(box=box, detail={"ok": box is not None})


@AgentServer.custom_recognition("manual_two_city_business_daily_checkin_popup")
class ManualTwoCityBusinessDailyCheckinPopupRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        image = getattr(argv, "image", None)
        if image is None:
            image = _manual_two_city_screencap(context)
        if image is None:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "no_image"},
            )
        try:
            detail = context.run_recognition(
                f"{argv.node_name}DailyCheckinProbe",
                image,
                {
                    f"{argv.node_name}DailyCheckinProbe": {
                        "recognition": "OCR",
                        **daily_checkin_ocr(),
                        "action": "DoNothing",
                    }
                },
            )
        except Exception as exc:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "probe_error", "error": str(exc)},
            )
        texts = _ocr_texts_from_detail(detail)
        if not (detail and detail.hit):
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "not_daily_checkin", "texts": texts[:20]},
            )
        return CustomRecognition.AnalyzeResult(
            box=(610, 690, 60, 30),
            detail={"ok": True, "reason": "daily_checkin_popup", "texts": texts[:30]},
        )


@AgentServer.custom_recognition("manual_two_city_business_auto_pickup_available")
class ManualTwoCityBusinessAutoPickupAvailableRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        gate = _manual_two_city_auto_pickup_gate(state, time.monotonic())
        # Abnormal windows skip both the light branch and the full monitor entry.
        # A legacy True value still requests just one skipped entry.
        remaining_yields = _fatigue_int(state.get("auto_pickup_yield_monitor_once"), 0)
        if remaining_yields > 1:
            state["auto_pickup_yield_monitor_once"] = remaining_yields - 1
        else:
            state.pop("auto_pickup_yield_monitor_once", None)
        if not gate["allowed"]:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, **gate})
        try:
            ready = is_travel_hud(context, getattr(argv, "image", None))
        except Exception as exc:
            return CustomRecognition.AnalyzeResult(
                box=None, detail={**gate, "ok": False, "reason": "hud_probe_error", "error": str(exc)},
            )
        # This box only dispatches a Custom action; it is never a click target.
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1) if ready else None,
            detail={**gate, "ok": ready, "reason": "right_side_tapping" if ready else "not_cruising"},
        )


@AgentServer.custom_recognition("manual_two_city_business_pickup_progress_due")
class ManualTwoCityBusinessPickupProgressDueRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        now = time.monotonic()
        gate = _manual_two_city_auto_pickup_gate(state, now)
        if not gate["allowed"]:
            # Preserve any pending skips for the pickup entries themselves.
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, **gate})
        last_checked_at = state.get("auto_pickup_progress_checked_at")
        if last_checked_at is not None and now - float(last_checked_at) < 10.0:
            return CustomRecognition.AnalyzeResult(
                box=None, detail={"ok": False, "reason": "progress_check_interval"},
            )
        state["auto_pickup_progress_checked_at"] = now
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1), detail={"ok": True, "reason": "progress_check_due"},
        )


@AgentServer.custom_recognition("manual_two_city_business_route_item_available")
class ManualTwoCityBusinessRouteItemAvailableRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        params = _custom_recognition_param(argv)
        item = str(params.get("item") or "").strip()
        enabled, key = _manual_two_city_route_item_enabled(item)
        if not enabled:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "disabled", "item": item, "key": key},
            )

        probe_name = f"{argv.node_name}Probe"
        expected: list[str] | None = None
        fallback_box: tuple[int, int, int, int] | None = None
        if item == "impact_drill":
            expected = IMPACT_DRILL_BUTTON_LABELS
            fallback_box = (820, 250, 460, 300)
            node: dict[str, Any] = {
                "recognition": "OCR",
                "expected": expected,
                "roi": list(fallback_box),
                "action": "DoNothing",
            }
        elif item == "speed_projectile":
            fallback_box = (0, 540, 1280, 180)
            node = {
                "recognition": "TemplateMatch",
                "template": "stations/speed_up.png",
                "threshold": 0.82,
                "roi": list(fallback_box),
                "action": "DoNothing",
            }
        else:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "unknown_item", "item": item, "key": key},
            )

        try:
            detail = context.run_recognition(probe_name, argv.image, {probe_name: node})
        except Exception as exc:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "probe_error", "item": item, "error": str(exc)},
            )

        hit = bool(getattr(detail, "hit", False))
        box = _manual_two_city_reco_box(detail, expected)
        if not hit or box is None:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={
                    "ok": False,
                    "reason": "not_found",
                    "item": item,
                    "texts": _ocr_texts_from_detail(detail),
                },
            )
        if item == "speed_projectile":
            status = _manual_two_city_speed_projectile_status(context, argv.image, f"{probe_name}Inventory")
            if status.get("unavailable"):
                _manual_two_city_mark_speed_projectile_unavailable(_manual_two_city_state(), status)
                return CustomRecognition.AnalyzeResult(
                    box=None,
                    detail={"ok": False, "reason": "unavailable", "item": item, "status": status},
                )
        return CustomRecognition.AnalyzeResult(
            box=box or fallback_box,
            detail={"ok": True, "item": item, "key": key, "box": list(box), "click_box": list(box or fallback_box)},
        )


@AgentServer.custom_recognition("manual_two_city_business_fight_active")
class ManualTwoCityBusinessFightActiveRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        image = getattr(argv, "image", None)
        if image is None:
            image = _manual_two_city_screencap(context)
        if image is None:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "no_image"},
            )

        top_detail = None
        bottom_detail = None
        try:
            top_detail = context.run_recognition(
                f"{argv.node_name}TopProbe",
                image,
                {
                    f"{argv.node_name}TopProbe": {
                        "recognition": "OCR",
                        "expected": ["00:", "01:", "02:", "1/1", "1/2", "2/2", "1/3", "2/3", "3/3"],
                        "roi": [500, 0, 260, 60],
                        "action": "DoNothing",
                    }
                },
            )
        except Exception:
            top_detail = None
        try:
            bottom_detail = context.run_recognition(
                f"{argv.node_name}BottomProbe",
                image,
                {
                    f"{argv.node_name}BottomProbe": {
                        "recognition": "OCR",
                        "expected": ["COST不足", "COST", "费用", "弃牌", "MAX"],
                        "roi": [0, 420, 1280, 300],
                        "action": "DoNothing",
                    }
                },
            )
        except Exception:
            bottom_detail = None

        top_texts = _ocr_texts_from_detail(top_detail)
        bottom_texts = _ocr_texts_from_detail(bottom_detail)
        joined_top = " ".join(top_texts)
        joined_bottom = " ".join(bottom_texts)
        has_timer = bool(re.search(r"\b\d{1,2}\s*:\s*\d{2}\b", joined_top))
        has_wave = bool(re.search(r"\b[1-9]\s*/\s*[1-9]\b", joined_top))
        has_card_ui = _texts_contain_any(bottom_texts, ["COST不足", "COST", "弃牌", "MAX"])
        if (has_timer and has_wave) or (has_card_ui and (has_timer or has_wave)):
            return CustomRecognition.AnalyzeResult(
                box=[0, 0, 1280, 720],
                detail={
                    "ok": True,
                    "reason": "fight_active",
                    "top_texts": top_texts[:12],
                    "bottom_texts": bottom_texts[:12],
                    "has_timer": has_timer,
                    "has_wave": has_wave,
                    "has_card_ui": has_card_ui,
                },
            )
        return CustomRecognition.AnalyzeResult(
            box=None,
            detail={
                "ok": False,
                "reason": "not_fight_active",
                "top_texts": top_texts[:12],
                "bottom_texts": bottom_texts[:12],
                "has_timer": has_timer,
                "has_wave": has_wave,
                "has_card_ui": has_card_ui,
            },
        )


@AgentServer.custom_recognition("manual_two_city_business_strength_stop_pending")
class ManualTwoCityBusinessStrengthStopPendingRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        if not state.get("strength_recovery_stop_pending"):
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "not_pending"},
            )
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1),
            detail={
                "ok": True,
                "reason": "stop_pending",
                "phase": state.get("strength_recovery_stop_phase") or state.get("trade_phase"),
                "status": state.get("strength_recovery_stop_status"),
                "required": state.get("strength_recovery_stop_required"),
            },
        )


@AgentServer.custom_recognition("manual_two_city_business_destination_unavailable_replan_ready")
class ManualTwoCityBusinessDestinationUnavailableReplanReadyRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        if not state.get("destination_unavailable_replan_ready"):
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "replan_not_ready"},
            )
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1),
            detail={
                "ok": True,
                "destination_city": state.get("initial_transfer_destination_city")
                or _manual_two_city_travel_target_city(),
            },
        )


CITY_TRADE_OUTLET_WULIN_MARKET_ROI = [0, 80, 1100, 560]
CITY_TRADE_OUTLET_WULIN_CLICK_Y_OFFSET = 65


@AgentServer.custom_recognition("city_trade_outlet_wulin_market")
class CityTradeOutletWulinMarketRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        _hit, entries, texts = _manual_two_city_ocr_entries(
            context,
            "CityTradeOutletWulinMarket",
            ["交易所", "武林市集", "武林市"],
            roi=CITY_TRADE_OUTLET_WULIN_MARKET_ROI,
        )
        market_entries: list[dict[str, Any]] = []
        trade_entries: list[dict[str, Any]] = []
        for entry in entries:
            text = clean_text(entry.get("text"))
            if "武林市集" in text or "武林市" in text or ("武林" in text and "市集" in text):
                market_entries.append(entry)
            if "交易所" in text:
                trade_entries.append(entry)

        if not market_entries:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "market_missing", "texts": texts[:20]},
            )

        def entry_float(entry: dict[str, Any], key: str, fallback: float = 0.0) -> float:
            try:
                return float(entry.get(key) or fallback)
            except (TypeError, ValueError):
                return fallback

        market = min(market_entries, key=lambda item: entry_float(item, "y"))
        market_text = clean_text(market.get("text"))
        market_x = entry_float(market, "x")
        market_y = entry_float(market, "y")
        market_w = entry_float(market, "w")
        market_h = entry_float(market, "h")
        market_cx = entry_float(market, "center_x", market_x + market_w / 2)
        market_cy = entry_float(market, "center_y", market_y + market_h / 2)
        target_x = market_cx
        target_y = market_cy + CITY_TRADE_OUTLET_WULIN_CLICK_Y_OFFSET
        reason = "market_text"

        if "交易所" not in market_text:
            same_row_trade = [
                entry
                for entry in trade_entries
                if abs(entry_float(entry, "center_y") - market_cy) <= 38
            ]
            if same_row_trade:
                trade = min(same_row_trade, key=lambda item: abs(entry_float(item, "center_y") - market_cy))
                left = min(entry_float(trade, "x"), market_x)
                right = max(entry_float(trade, "x") + entry_float(trade, "w"), market_x + market_w)
                target_x = (left + right) / 2
                target_y = (
                    entry_float(trade, "center_y", entry_float(trade, "y") + entry_float(trade, "h") / 2)
                    + market_cy
                ) / 2 + CITY_TRADE_OUTLET_WULIN_CLICK_Y_OFFSET
                reason = "trade_and_market_text"
            else:
                target_x = market_cx - max(36.0, min(90.0, market_w * 0.55))
                reason = "market_text_estimated_prefix"
        else:
            reason = "full_text"

        target_x = max(20.0, min(1080.0, target_x))
        target_y = max(100.0, min(660.0, target_y))
        x = int(round(target_x)) - 6
        y = int(round(target_y)) - 6
        return CustomRecognition.AnalyzeResult(
            box=(x, y, 12, 12),
            detail={
                "ok": True,
                "reason": reason,
                "target": [int(round(target_x)), int(round(target_y))],
                "market_text": market.get("text"),
                "texts": texts[:20],
            },
        )


@AgentServer.custom_action("manual_two_city_business_route_item_enabled")
class ManualTwoCityBusinessRouteItemEnabledAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        item = str(params.get("item") or "").strip()
        enabled, key = _manual_two_city_route_item_enabled(item)
        _json_payload("manual_two_city_business_route_item_enabled", {"ok": enabled, "item": item, "key": key})
        return enabled


def _manual_two_city_route_item_still_visible(context: Context, item: str) -> bool | None:
    image = _manual_two_city_screencap(context)
    if image is None:
        return None
    probe_name = "ManualTwoCityBusinessRouteItemAfterClickProbe"
    if item == "impact_drill":
        node = {
            "recognition": "OCR",
            "expected": IMPACT_DRILL_BUTTON_LABELS,
            "roi": [820, 250, 460, 300],
            "action": "DoNothing",
        }
    elif item == "speed_projectile":
        node = {
            "recognition": "TemplateMatch",
            "template": "stations/speed_up.png",
            "threshold": 0.82,
            "roi": [0, 540, 1280, 180],
            "action": "DoNothing",
        }
    else:
        return None
    try:
        detail = context.run_recognition(probe_name, image, {probe_name: node})
    except Exception:
        return None
    return bool(getattr(detail, "hit", False))


@AgentServer.custom_action("manual_two_city_business_route_item_used")
class ManualTwoCityBusinessRouteItemUsedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        item = str(params.get("item") or "").strip()
        label = {
            "impact_drill": "撞击钻头",
            "speed_projectile": "加速弹丸",
        }.get(item, item or "行车道具")
        if item == "impact_drill":
            still_visible = _manual_two_city_route_item_still_visible(context, item)
            if still_visible is True:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "行车道具：已点击撞击钻头，但撞击轮盘仍可见，稍后重试。",
                    level="warning",
                    event="manual_two_city_route_item_click_unconfirmed",
                    data={"item": item, "label": label, "leg": _manual_two_city_active_leg()},
                )
                _json_payload("manual_two_city_business_route_item_used", {"ok": False, "item": item, "label": label, "reason": "still_visible"})
                return False
        elif item == "speed_projectile":
            image = _manual_two_city_screencap(context)
            if image is not None:
                status = _manual_two_city_speed_projectile_status(
                    context,
                    image,
                    "ManualTwoCityBusinessRouteSpeedProjectileAfterClick",
                )
                if status.get("unavailable"):
                    state = _manual_two_city_state()
                    _manual_two_city_mark_speed_projectile_unavailable(state, status)
                    _json_payload(
                        "manual_two_city_business_route_item_used",
                        {"ok": True, "item": item, "label": label, "reason": "unavailable", "status": status},
                    )
                    return True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"行车道具：已自动使用{label}。",
            event="manual_two_city_route_item_used",
            data={"item": item, "label": label, "leg": _manual_two_city_active_leg()},
        )
        _json_payload("manual_two_city_business_route_item_used", {"ok": True, "item": item, "label": label})
        return True


@AgentServer.custom_action("manual_two_city_business_auto_pickup_used")
class ManualTwoCityBusinessAutoPickupUsedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if not _manual_two_city_bool(state.get("auto_pickup"), False):
            return True

        first_click: dict[str, Any] | None = None

        def record_click(pickup: dict[str, Any]) -> None:
            nonlocal first_click
            count = _fatigue_int(state.get("auto_pickup_tap_count"), 0) + 1
            state["auto_pickup_tap_count"] = count
            state["auto_pickup_last_tap_at"] = time.monotonic()
            state["auto_pickup_next_point_index"] = _fatigue_int(pickup.get("next_point_index"), 0)
            if first_click is None:
                first_click = pickup

        result: dict[str, Any] = {"reason": "pickup_error"}
        try:
            result = run_pickup_window(
                context.tasker.controller,
                is_travel_hud=lambda image: is_travel_hud(context, image),
                should_stop=lambda: bool(context.tasker.stopping),
                on_click=record_click,
                start_index=_fatigue_int(state.get("auto_pickup_next_point_index"), 0),
                hud_interval=0,  # A popup can appear between consecutive pickup taps.
            )
            if "next_point_index" in result:
                state["auto_pickup_next_point_index"] = _fatigue_int(result.get("next_point_index"), 0)
        except Exception as exc:
            result = {"ok": False, "reason": "pickup_error", "error": str(exc)}
        finally:
            if result.get("reason") in {"duration_elapsed", "frame_limit", "click_limit"}:
                state.pop("auto_pickup_yield_monitor_once", None)
            else:
                # Skip the light branch's pickup entry, then the full monitor's
                # pickup entry so an error cannot bypass the recovery candidates.
                state["auto_pickup_yield_monitor_once"] = 2
        _json_payload("manual_two_city_business_auto_pickup_window", result)
        if first_click is not None and not state.get("auto_pickup_started_logged"):
            state["auto_pickup_started_logged"] = True
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                "行车自动拾取：已开始右侧连续点击（固定单点）。",
                event="manual_two_city_auto_pickup_started",
                data={"pickup": first_click, "leg": _manual_two_city_active_leg()},
            )
        return True


def _manual_two_city_active_leg() -> dict[str, Any]:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    legs = summary.get("legs") if isinstance(summary.get("legs"), list) else []
    try:
        index = int(state.get("active_leg_index") or 0)
    except (TypeError, ValueError):
        index = 0
    if 0 <= index < len(legs) and isinstance(legs[index], dict):
        return legs[index]
    return {}


def _manual_two_city_legs() -> list[dict[str, Any]]:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    legs = summary.get("legs") if isinstance(summary.get("legs"), list) else []
    return [leg for leg in legs if isinstance(leg, dict)]


def _manual_two_city_detect_current_city(
    texts: list[str], legs: list[dict[str, Any]], *, when_absent: str = "",
) -> str:
    cleaned_texts = [normalize_city_name(clean_text(text)) for text in texts if str(text).strip()]
    candidates: list[str] = []
    for leg in legs:
        for key in ("buy_city", "sell_city"):
            city = str(leg.get(key) or "").strip()
            if city and city not in candidates:
                candidates.append(city)
    for city in list(load_city_names()) + list(_all_buy_goods_by_city().keys()):
        city_name = normalize_city_name(str(city or "").strip())
        if city_name and city_name not in candidates:
            candidates.append(city_name)
    # Dialogue and mission text frequently mention other stations.
    matches = {city for city in candidates if clean_text(city) in cleaned_texts}
    if not matches:
        return when_absent
    return matches.pop() if len(matches) == 1 else ""


def _manual_two_city_opening_transfer_allowed(state: dict[str, Any]) -> bool:
    # The first paid leg can start at either endpoint. Its index is not a
    # completion counter. A deliberate replan has its own transfer state.
    return not any(state.get(key) for key in (
        "initial_transfer_done", "initial_transfer_in_progress", "round_legs_completed", "completed_rounds",
    ))


def _manual_two_city_set_active_leg_by_city(city: str) -> dict[str, Any]:
    state = _manual_two_city_state()
    legs = _manual_two_city_legs()
    for index, leg in enumerate(legs):
        if str(leg.get("buy_city") or "").strip() == city:
            if state.get("active_leg_index") != index:
                state["selected_buy_goods"] = []
            state["active_leg_index"] = index
            state["current_city"] = city
            return leg
    return _manual_two_city_active_leg()


def _manual_two_city_endpoint_cities() -> tuple[str, str]:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    start_city = normalize_city_name(str(result.get("start_city") or state.get("manual_start_city") or "").strip())
    target_city = normalize_city_name(str(result.get("target_city") or state.get("manual_target_city") or "").strip())
    return start_city, target_city


def _manual_two_city_route_required_fatigue(from_city: Any, to_city: Any) -> tuple[int, bool]:
    source = normalize_city_name(str(from_city or "").strip())
    target = normalize_city_name(str(to_city or "").strip())
    if not source or not target or source == target:
        return 0, False
    tired_map = load_default_tired_data()
    value = tired_map.get(f"{source}-{target}") or tired_map.get(f"{target}-{source}")
    if value is not None:
        try:
            return max(1, int(value)), False
        except (TypeError, ValueError):
            pass
    coords = load_station_world_coords()
    if source in coords and target in coords:
        ax, ay = coords[source]
        bx, by = coords[target]
        return max(1, int(round(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / 40.0))), True
    return 999, True


def _manual_two_city_choose_initial_transfer_destination(current_city: str) -> dict[str, Any]:
    start_city, target_city = _manual_two_city_endpoint_cities()
    state = _manual_two_city_state()
    profile = _manual_two_city_destination_profile(state)
    options: list[dict[str, Any]] = []
    for endpoint in (start_city, target_city):
        if not endpoint:
            continue
        status = _manual_two_city_destination_status(state, profile, endpoint)
        if endpoint != current_city and status in {"unavailable", "unconfirmed"}:
            continue
        fatigue, estimated = _manual_two_city_route_required_fatigue(current_city, endpoint)
        options.append({"city": endpoint, "fatigue": fatigue, "estimated": estimated, "status": status})
    if not options:
        return {}
    options.sort(key=lambda item: (
        item["fatigue"] != 0, item["status"] != "available", item["fatigue"], item["city"] != start_city,
    ))
    return {**options[0], "options": options, "start_city": start_city, "target_city": target_city}


def _manual_two_city_transfer_purchase_allowed(state: dict[str, Any], city: str) -> bool:
    if not city or state.get("buy_on_transfer") is not True:
        return False
    for source in (state, state.get("auto_route_params") or {}):
        excluded = _manual_two_city_collect_city_options(source, "exclude_city_", "exclude_cities")
        if city in {normalize_city_name(name) for name in excluded}:
            return False
    return True


def _manual_two_city_set_transfer(
    state: dict[str, Any], current_city: str, transfer: dict[str, Any], *, pending_buy: bool,
) -> None:
    base_required = int(transfer["fatigue"])
    state.update(
        initial_transfer_pending=pending_buy,
        initial_transfer_in_progress=not pending_buy,
        initial_transfer_source_city=current_city,
        initial_transfer_destination_city=transfer["city"],
        initial_transfer_required_fatigue=_manual_two_city_required_fatigue_with_buffer(base_required),
        initial_transfer_base_required_fatigue=base_required,
        initial_transfer_required_estimated=bool(transfer.get("estimated")),
        initial_transfer_needs_recovery=False,
    )


def _manual_two_city_known_city_names() -> list[str]:
    names: list[str] = []
    for city in list(load_city_names()) + list(_all_buy_goods_by_city().keys()):
        city_name = normalize_city_name(str(city or "").strip())
        if city_name and city_name not in names:
            names.append(city_name)
    return sorted(names, key=len, reverse=True)


def _manual_two_city_city_from_texts(texts: list[str], *, preferred_keywords: tuple[str, ...] = ()) -> str:
    cleaned = [clean_text(text) for text in texts if str(text).strip()]
    preferred = [
        text
        for text in cleaned
        if preferred_keywords and any(clean_text(keyword) in text for keyword in preferred_keywords)
    ]
    pools = [preferred, cleaned] if preferred else [cleaned]
    for pool in pools:
        for text in pool:
            for city in _manual_two_city_known_city_names():
                if clean_text(city) in text:
                    return city
    return ""


def _manual_two_city_startup_travel_destination(status: dict[str, Any]) -> str:
    texts = status["texts"]
    remaining_km = status["remaining_km"]
    if remaining_km is None:
        # A confirmed cruise badge can survive a missing distance row. An
        # unreadable or conflicting distance row cannot establish progress.
        cruise_badge = any(text in {"自动巡航中", "巡航中"} for text in texts)
        if not cruise_badge or any("剩余行程" in text for text in texts):
            return ""
    elif remaining_km <= 0:
        return ""

    raw_destination = str(status.get("destination") or "").strip()
    if raw_destination:
        return _manual_two_city_city_from_texts([normalize_city_name(raw_destination)])
    if not any(text.rstrip(":：") == "目的地" for text in texts):
        return ""
    # Split OCR can put the label and city in different boxes on this HUD.
    candidates = {normalize_city_name(text) for text in texts} & set(_manual_two_city_known_city_names())
    return candidates.pop() if len(candidates) == 1 else ""


def _manual_two_city_return_city_from_popup_texts(texts: list[str]) -> str:
    return (
        _manual_two_city_city_from_texts(texts, preferred_keywords=("回到", "返航"))
        or _manual_two_city_city_from_texts(texts)
    )


def _manual_two_city_distance_to_route_endpoint(city: str) -> dict[str, Any]:
    start_city, target_city = _manual_two_city_endpoint_cities()
    city = normalize_city_name(str(city or "").strip())
    options: list[dict[str, Any]] = []
    for endpoint in (start_city, target_city):
        if not city or not endpoint:
            continue
        fatigue, estimated = _manual_two_city_route_required_fatigue(city, endpoint)
        options.append({"endpoint": endpoint, "fatigue": fatigue, "estimated": estimated})
    if not options:
        return {"city": city, "endpoint": "", "fatigue": 999, "estimated": True, "options": []}
    options.sort(key=lambda item: item["fatigue"])
    return {**options[0], "city": city, "options": options}


def _manual_two_city_choose_startup_travel_direction(destination_city: str, return_city: str) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for direction, city in (("continue", destination_city), ("return", return_city)):
        city_name = normalize_city_name(str(city or "").strip())
        if not city_name:
            continue
        score = _manual_two_city_distance_to_route_endpoint(city_name)
        candidates.append(
            {
                "direction": direction,
                "city": city_name,
                "nearest_endpoint": score.get("endpoint") or "",
                "fatigue": score["fatigue"],
                "estimated": bool(score.get("estimated")),
                "options": score.get("options") or [],
            }
        )
    if not candidates:
        return {}
    # Equal distance prefers continuing forward, because an already-correct route should not be undone.
    candidates.sort(key=lambda item: (item["fatigue"], 0 if item.get("direction") == "continue" else 1))
    return {**candidates[0], "candidates": candidates}


def _manual_two_city_prepare_startup_travel_monitor(
    destination: str,
    *,
    return_city: str = "",
    choice: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = _manual_two_city_state()
    destination = normalize_city_name(str(destination or "").strip())
    return_city = normalize_city_name(str(return_city or "").strip())
    choice = dict(choice or {})
    chosen_direction = str(choice.get("direction") or "continue")
    chosen_city = normalize_city_name(str(choice.get("city") or destination).strip())
    state["startup_travel_pending"] = False
    state["startup_travel_in_progress"] = True
    state["startup_travel_destination_city"] = destination
    state["startup_travel_return_city"] = return_city
    state["startup_travel_direction"] = chosen_direction
    state["startup_travel_target_city"] = chosen_city
    state["startup_travel_decision"] = choice or {"direction": chosen_direction, "city": chosen_city}
    state["travel_arrived_city"] = ""
    state["trade_phase"] = "travel"
    return {
        "destination": destination,
        "return_city": return_city,
        "direction": chosen_direction,
        "target_city": chosen_city,
        "choice": state["startup_travel_decision"],
    }


def _manual_two_city_travel_target_city(leg: dict[str, Any] | None = None) -> str:
    state = _manual_two_city_state()
    if state.get("startup_travel_in_progress"):
        return str(state.get("startup_travel_target_city") or "").strip()
    if state.get("initial_transfer_in_progress") or state.get("initial_transfer_pending") or state.get("trade_phase") == "transfer":
        return str(state.get("initial_transfer_destination_city") or "").strip()
    leg = leg or _manual_two_city_active_leg()
    return str(leg.get("sell_city") or "").strip()


def _manual_two_city_buy_bargain_percent(leg: dict[str, Any]) -> int:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    try:
        index = int(state.get("active_leg_index") or 0)
    except (TypeError, ValueError):
        index = 0
    if index <= 0:
        return _manual_two_city_haggle_count(result.get("start_bargain_percent", result.get("start_haggle_percent")))
    return _manual_two_city_haggle_count(result.get("target_bargain_percent", result.get("target_haggle_percent")))


def _manual_two_city_sell_raise_percent(leg: dict[str, Any]) -> int:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    try:
        index = int(state.get("active_leg_index") or 0)
    except (TypeError, ValueError):
        index = 0
    if index <= 0:
        return _manual_two_city_haggle_count(result.get("start_raise_percent", result.get("start_haggle_percent")))
    return _manual_two_city_haggle_count(result.get("target_raise_percent", result.get("target_haggle_percent")))


def _manual_two_city_next_leg_index(state: dict[str, Any], legs: list[dict[str, Any]]) -> int:
    # A new round may start at either endpoint. Keep the original indices
    # for each city's goods, book allocation and haggle settings.
    try:
        index = int(state.get("active_leg_index") or 0)
    except (TypeError, ValueError):
        index = 0
    # Resuming a sale from a legacy state without a counter preserves its leg.
    completed = _int_param(state, "round_legs_completed", index, minimum=0)
    if not 0 <= index < len(legs) or completed + 1 >= len(legs):
        return -1
    return (index + 1) % len(legs)


def _manual_two_city_next_leg_after_current() -> tuple[int, dict[str, Any]]:
    legs = _manual_two_city_legs()
    index = _manual_two_city_next_leg_index(_manual_two_city_state(), legs)
    return (index, legs[index]) if index >= 0 else (-1, {})


def _manual_two_city_run_mode(value: Any) -> str:
    text = "" if value is None else str(value).strip().lower()
    # v1.5.5 的独立任务可能没有保存执行方式，仅明确选择连续跑商时才开始下一轮。
    if text in {
        MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED,
        "until_fatigue",
        "fatigue",
        "loop",
        "repeat",
        "continuous",
        "跑到疲劳耗尽",
        "疲劳耗尽",
        "一直跑",
    }:
        return MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED
    return MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND


def _manual_two_city_account_read_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"none", "skip", "no", "off", "不读取", "跳过读取"}:
        return MANUAL_TWO_CITY_ACCOUNT_READ_NONE
    if text in {"full", "all", "force", "全部读取", "全量读取"}:
        return MANUAL_TWO_CITY_ACCOUNT_READ_FULL
    return MANUAL_TWO_CITY_ACCOUNT_READ_SMART


def _manual_two_city_smart_scan_interval(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        MANUAL_TWO_CITY_SMART_SCAN_DAILY: MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "day": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "daily": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "every_day": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "每天": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        "每日": MANUAL_TWO_CITY_SMART_SCAN_DAILY,
        MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS: MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "3_days": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "three_days": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "every3days": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "每3天": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "每 3 天": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        "三天": MANUAL_TWO_CITY_SMART_SCAN_EVERY_3_DAYS,
        MANUAL_TWO_CITY_SMART_SCAN_WEEKLY: MANUAL_TWO_CITY_SMART_SCAN_WEEKLY,
        "week": MANUAL_TWO_CITY_SMART_SCAN_WEEKLY,
        "every_week": MANUAL_TWO_CITY_SMART_SCAN_WEEKLY,
        "每周": MANUAL_TWO_CITY_SMART_SCAN_WEEKLY,
        "每星期": MANUAL_TWO_CITY_SMART_SCAN_WEEKLY,
        MANUAL_TWO_CITY_SMART_SCAN_MONTHLY: MANUAL_TWO_CITY_SMART_SCAN_MONTHLY,
        "month": MANUAL_TWO_CITY_SMART_SCAN_MONTHLY,
        "every_month": MANUAL_TWO_CITY_SMART_SCAN_MONTHLY,
        "每月": MANUAL_TWO_CITY_SMART_SCAN_MONTHLY,
    }
    return aliases.get(text, MANUAL_TWO_CITY_SMART_SCAN_DAILY)


def _manual_two_city_smart_scan_interval_label(value: Any) -> str:
    interval = _manual_two_city_smart_scan_interval(value)
    return MANUAL_TWO_CITY_SMART_SCAN_INTERVAL_LABELS.get(interval, "每天")


def _parse_profile_read_date(value: Any) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).date()
        except ValueError:
            continue
    return None


def _manual_two_city_smart_scan_next_date(last_date: date, interval: Any) -> date:
    interval_key = _manual_two_city_smart_scan_interval(interval)
    if interval_key == MANUAL_TWO_CITY_SMART_SCAN_MONTHLY:
        month = last_date.month + 1
        year = last_date.year
        if month > 12:
            month = 1
            year += 1
        day = min(last_date.day, calendar.monthrange(year, month)[1])
        return date(year, month, day)
    days = MANUAL_TWO_CITY_SMART_SCAN_INTERVAL_DAYS.get(interval_key, 1)
    return last_date + timedelta(days=days)


def _manual_two_city_account_profile_read_meta(account: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(account, dict):
        return {}
    for key in ("account_profile_read", "profile_read", "scan_meta"):
        meta = account.get(key)
        if isinstance(meta, dict):
            return meta
    return {}


def _manual_two_city_smart_scan_status(state: dict[str, Any], interval: Any) -> dict[str, Any]:
    interval_key = _manual_two_city_smart_scan_interval(interval)
    confirmed_uid = _safe_account_uid(state.get("account_identity_uid"))
    if not state.get("account_identity_confirmed") or confirmed_uid == "unknown":
        return {"due": True, "reason": "account_identity_unconfirmed", "interval": interval_key}
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account, uid, has_context = _manual_two_city_known_account_context(result)
    if uid != confirmed_uid:
        return {"due": True, "reason": "account_identity_mismatch", "interval": interval_key, "uid": uid}
    if result.get("used_default_account_config"):
        return {
            "due": True,
            "reason": "default_account_config",
            "interval": interval_key,
            "uid": uid,
            "account_config": str(path),
        }
    if not has_context:
        return {
            "due": True,
            "reason": "missing_account_config",
            "interval": interval_key,
            "uid": uid,
            "account_config": str(path),
        }
    account_trade = account.get("trade") if isinstance(account.get("trade"), dict) else {}
    city_unlock_probe = _city_unlock_probe_map(account_trade.get("city_unlock_probe"))
    missing_city_unlock_cities = [
        city
        for city in CITY_UNLOCK_TARGETS
        if city not in city_unlock_probe or city_unlock_probe[city].get("status") == "unknown"
    ]
    if missing_city_unlock_cities:
        return {
            "due": True,
            "reason": "missing_uid_scoped_city_unlock_probe",
            "interval": interval_key,
            "uid": uid,
            "account_config": str(path),
            "missing_city_unlock_cities": missing_city_unlock_cities,
        }
    meta = _manual_two_city_account_profile_read_meta(account)
    # Old snapshots retained only one-based reward indices. Refresh them once
    # instead of subtracting one from potentially hand-edited player settings.
    if (account_trade.get("prestige_by_city") and "read_prestige" in (account.get("completed_parts") or [])
            and not account_trade.get("prestige_value_by_city")):
        return {"due": True, "reason": "missing_prestige_values", "interval": interval_key, "uid": uid}
    current_fingerprint = _role_catalog_fingerprint()
    if meta.get("role_catalog_fingerprint") != current_fingerprint:
        return {
            "due": True,
            "reason": "role_catalog_changed",
            "interval": interval_key,
            "uid": uid,
            "account_config": str(path),
            "role_catalog_fingerprint": current_fingerprint,
            "previous_role_catalog_fingerprint": meta.get("role_catalog_fingerprint"),
        }
    last_date = _parse_profile_read_date(
        meta.get("last_smart_scan_date")
        or meta.get("last_smart_scan_at")
        or meta.get("last_smart_read_date")
        or meta.get("last_smart_read_at")
    )
    if last_date is None:
        return {
            "due": True,
            "reason": "missing_last_smart_scan_date",
            "interval": interval_key,
            "uid": uid,
            "account_config": str(path),
        }
    today = date.today()
    next_date = _manual_two_city_smart_scan_next_date(last_date, interval_key)
    return {
        "due": today >= next_date,
        "reason": "interval_elapsed" if today >= next_date else "interval_not_elapsed",
        "interval": interval_key,
        "uid": uid,
        "account_config": str(path),
        "last_smart_scan_date": last_date.isoformat(),
        "next_smart_scan_date": next_date.isoformat(),
        "today": today.isoformat(),
    }


def _manual_two_city_mark_account_profile_read_completed(mode: Any, interval: Any) -> dict[str, Any]:
    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    interval_key = _manual_two_city_smart_scan_interval(interval)
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account, uid, has_context = _manual_two_city_known_account_context(result)
    if not has_context:
        return {
            "updated": False,
            "reason": "missing_account_config",
            "uid": uid,
            "account_config": str(path),
        }
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    today = date.today().isoformat()
    meta = account.setdefault("account_profile_read", {})
    if not isinstance(meta, dict):
        meta = {}
        account["account_profile_read"] = meta
    read_mode = _manual_two_city_account_read_mode(mode)
    meta["last_read_at"] = now
    meta["last_read_date"] = today
    meta["last_read_mode"] = read_mode
    meta["smart_scan_interval"] = interval_key
    if read_mode == MANUAL_TWO_CITY_ACCOUNT_READ_SMART:
        meta["last_smart_scan_at"] = now
        meta["last_smart_scan_date"] = today
    elif read_mode == MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
        meta["last_full_read_at"] = now
        meta["last_full_read_date"] = today
    account["updated_at"] = now
    source = account.setdefault("_source", {})
    if isinstance(source, dict):
        source["last_task_entry"] = task_entry
        source["last_account_profile_read_task_entry"] = task_entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(account, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {
        "updated": True,
        "uid": uid,
        "account_config": str(path),
        "mode": read_mode,
        "interval": interval_key,
        "last_read_date": today,
    }


def _manual_two_city_drink_allowed_cities() -> set[str]:
    return {
        normalize_city_name(city)
        for city in load_city_names()
        if normalize_city_name(city) and normalize_city_name(city) != "武林源"
    }


def _manual_two_city_drink_city(state: dict[str, Any], phase: str, leg: dict[str, Any]) -> str:
    current_city = normalize_city_name(
        str(state.get("current_city") or state.get("travel_arrived_city") or "").strip()
    )
    if current_city:
        return current_city
    leg_key = "sell_city" if phase == "sell" else "buy_city"
    return normalize_city_name(str(leg.get(leg_key) or "").strip())


def _manual_two_city_until_fatigue_exhausted(state: dict[str, Any] | None = None) -> bool:
    current_state = _manual_two_city_state() if state is None else state
    return _manual_two_city_run_mode(current_state.get("run_mode")) == MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED


def _manual_two_city_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enable", "enabled", "启用", "开启", "是"}:
        return True
    if text in {"0", "false", "no", "off", "disable", "disabled", "禁用", "关闭", "否"}:
        return False
    return default


def _manual_two_city_drink_remaining_from_texts(
    texts: list[str], entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    normalized_texts = [
        clean_text(text)
        .translate(str.maketrans("０１２３４５６７８９Ｏｏ", "012345678900"))
        .replace("O", "0")
        .replace("o", "0")
        for text in texts
        if str(text).strip()
    ]
    joined = " ".join(normalized_texts)
    if not joined:
        return None

    if any(keyword in joined for keyword in ("次数不足", "次数已用完", "没有可用次数", "今日次数已用完", "每日次数已用完")):
        return {"remaining": 0, "total": None, "texts": texts[:30]}
    # 银枝 0/1 (left) is the crafting ingredient. Only the right-hand
    # counter under 免材料次数 describes the six daily free drinks.
    if not any(key in joined.replace(" ", "") for key in FATIGUE_DRINK_INFO_COUNT_KEYWORDS):
        return None
    counter = joined
    if entries is not None:
        cells = sorted((e for e in entries if 933 <= e["center_x"] <= 1035
                        and 218 <= e["center_y"] <= 269), key=lambda e: e["center_x"])
        counter = " ".join(clean_text(e["text"]) for e in cells)
    counter = " ".join(normalize_ratio(cell.replace("O", "0").replace("o", "0"))
                       for cell in counter.split())
    counts = {int(m[1]) for m in FATIGUE_DRINK_INFO_RATIO_RE.finditer(counter)
              if int(m[2]) == FATIGUE_DRINK_MAX_ATTEMPTS and int(m[1]) <= int(m[2])}
    if len(counts) == 1:
        return {"remaining": counts.pop(), "total": FATIGUE_DRINK_MAX_ATTEMPTS,
                "texts": texts[:30], "context": counter}
    return None


def _manual_two_city_drink_info_target_from_entries(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    candidates: list[tuple[int, int, int]] = []
    for entry in entries:
        text = clean_text(entry.get("text"))
        if not text:
            continue
        cx = float(entry.get("center_x") or 0)
        cy = float(entry.get("center_y") or 0)
        if cx <= 0 or cy <= 0:
            continue
        if "前往休息区" in text:
            candidates.append((0, int(cx + 45), int(cy - 60)))
        elif "RESTAREA" in text or "休息区" in text:
            candidates.append((1, int(cx + 45), int(cy + 28)))
        elif "REST" in text or "AREA" in text:
            candidates.append((2, int(cx + 55), int(cy + 24)))
    if not candidates:
        return None
    _, x, y = sorted(candidates, key=lambda item: item[0])[0]
    return max(1020, min(1238, x)), max(150, min(430, y))


def _manual_two_city_leg_required_fatigue(leg: dict[str, Any]) -> int:
    if not isinstance(leg, dict):
        return 0
    for key in ("tired", "fatigue", "required_fatigue"):
        value = _fatigue_int(leg.get(key), 0)
        if value > 0:
            return value
    required, _ = _manual_two_city_route_required_fatigue(leg.get("buy_city"), leg.get("sell_city"))
    return required


def _manual_two_city_required_fatigue_with_buffer(required: int) -> int:
    required = _fatigue_int(required, 0)
    if required <= 0:
        return 0
    return required + MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER


def _manual_two_city_next_required_fatigue(
    state: dict[str, Any] | None = None,
    *,
    phase: str | None = None,
) -> int:
    current_state = state or _manual_two_city_state()
    override = _fatigue_int(current_state.get("strength_recovery_required"), 0)
    if override > 0:
        return override
    result = current_state.get("result") if isinstance(current_state.get("result"), dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    legs = summary.get("legs") if isinstance(summary.get("legs"), list) else []
    legs = [leg for leg in legs if isinstance(leg, dict)]
    if not legs:
        return 0
    try:
        active_index = int(current_state.get("active_leg_index") or 0)
    except (TypeError, ValueError):
        active_index = 0
    active_index = min(max(active_index, 0), len(legs) - 1)
    current_phase = str(phase or current_state.get("trade_phase") or "buy").strip().lower()
    if current_phase == "sell":
        next_index = _manual_two_city_next_leg_index(current_state, legs)
        if next_index < 0:
            if not _manual_two_city_until_fatigue_exhausted(current_state):
                return 0
            next_index = (active_index + 1) % len(legs)
        return _manual_two_city_required_fatigue_with_buffer(_manual_two_city_leg_required_fatigue(legs[next_index]))
    return _manual_two_city_required_fatigue_with_buffer(_manual_two_city_leg_required_fatigue(legs[active_index]))


def _manual_two_city_sell_haggle_required_fatigue(target_percent: Any) -> int:
    target = _manual_two_city_haggle_count(target_percent)
    if target <= 0:
        return 0
    return int(math.ceil(target / 10)) * 8 + 16


def _manual_two_city_pre_buy_cleanup_required_fatigue(
    state: dict[str, Any],
    leg: dict[str, Any],
    raise_percent: Any,
) -> int:
    route_required = _manual_two_city_next_required_fatigue(state, phase="buy")
    if route_required <= 0:
        route_required = _manual_two_city_required_fatigue_with_buffer(_manual_two_city_leg_required_fatigue(leg))
    haggle_required = _manual_two_city_sell_haggle_required_fatigue(raise_percent)
    if route_required <= 0 and haggle_required > 0:
        haggle_required += MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER
    return max(route_required, haggle_required)


def _manual_two_city_required_fatigue_for_strength_check(
    state: dict[str, Any],
    *,
    phase: str,
) -> int:
    current_phase = str(phase or state.get("trade_phase") or "buy").strip().lower()
    if current_phase == "sell" and state.get("pre_buy_cleanup"):
        required = _fatigue_int(state.get("pre_buy_cleanup_strength_required"), 0)
        if required > 0:
            return required
        return _manual_two_city_pre_buy_cleanup_required_fatigue(
            state,
            _manual_two_city_active_leg(),
            state.get("pre_buy_cleanup_raise_percent"),
        )
    return _manual_two_city_next_required_fatigue(state, phase=current_phase)


def _manual_two_city_strength_recovery_state(state: dict[str, Any] | None = None) -> dict[str, Any]:
    current_state = state or _manual_two_city_state()
    recovery = current_state.setdefault("strength_recovery", {})
    if not isinstance(recovery, dict):
        recovery = {}
        current_state["strength_recovery"] = recovery
    recovery.setdefault("used", {})
    recovery.setdefault("unavailable", {})
    recovery.setdefault("skip_logged", {})
    recovery.setdefault("pending", {})
    recovery.setdefault("huashi_total_cost", 0)
    recovery.setdefault("huashi_unknown_cost_count", 0)
    return recovery


def _manual_two_city_recovery_used_count(recovery: dict[str, Any], resource: str) -> int:
    used = recovery.setdefault("used", {})
    try:
        return int(used.get(resource) or 0)
    except (TypeError, ValueError):
        return 0


def _manual_two_city_recovery_mark_unavailable(recovery: dict[str, Any], resource: str, reason: str) -> None:
    recovery.setdefault("unavailable", {})[resource] = reason


def _manual_two_city_recovery_log_skip_once(
    state: dict[str, Any],
    resource: str,
    reason: str,
    *,
    level: str = "info",
) -> None:
    recovery = _manual_two_city_strength_recovery_state(state)
    skip_logged = recovery.setdefault("skip_logged", {})
    key = f"{resource}:{reason}"
    if skip_logged.get(key):
        return
    skip_logged[key] = True
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        f"跑商补疲劳：跳过 {resource}，{reason}。",
        level=level,
        event="manual_two_city_strength_resource_skipped",
        data={"resource": resource, "reason": reason},
    )


def _manual_two_city_medicine_limit_state(
    state: dict[str, Any],
    resource: str,
    *,
    huashi: bool = False,
) -> tuple[bool, str, int, int]:
    if not _fatigue_bool(state.get("use_fatigue_medicine"), False):
        return False, "疲劳药/桦石选项关闭", 0, 0
    recovery = _manual_two_city_strength_recovery_state(state)
    used = _manual_two_city_recovery_used_count(recovery, resource)
    if recovery.setdefault("unavailable", {}).get(resource):
        return False, "本轮已判定不可用", -1, used
    if huashi:
        limit = _fatigue_normalize_limit(state.get("huashi_use_limit"), huashi=True)
        if used >= HUASHI_MAX_USE_LIMIT:
            return False, f"已达最高 {HUASHI_MAX_USE_LIMIT} 次", limit, used
    else:
        key = FATIGUE_MEDICINE_RESOURCES.get(resource, {}).get("limit_key")
        limit = _fatigue_normalize_limit(state.get(key))
    if limit == 0:
        return False, "配置为不使用", limit, used
    return True, "", limit, used


def _manual_two_city_strength_recovery_methods(state: dict[str, Any]) -> list[str]:
    methods: list[str] = []
    if _fatigue_bool(state.get("use_bento"), False):
        methods.append("便当")
    if _fatigue_bool(state.get("use_fatigue_medicine"), False):
        methods.extend(["体力药", "桦石"])
    return methods


def _manual_two_city_strength_gap(status: dict[str, int] | None, required: int) -> tuple[int, int]:
    remaining = int(status.get("remaining") or 0) if isinstance(status, dict) else 0
    return remaining, max(0, int(required or 0) - remaining)


def _manual_two_city_resource_restore(resource: str, resource_type: str) -> int:
    if resource_type == "huashi":
        return HUASHI_RESTORE_DEFAULT
    return int(FATIGUE_MEDICINE_RESOURCES.get(resource, {}).get("restore") or 0)


def _manual_two_city_medicine_target_count(
    state: dict[str, Any],
    resource: str,
    *,
    required: int,
    status: dict[str, int] | None,
    inventory: int | None,
    limit: int,
    used: int,
) -> dict[str, Any]:
    restore = max(1, _manual_two_city_resource_restore(resource, "medicine"))
    remaining, gap = _manual_two_city_strength_gap(status, required)
    if gap > 0:
        target = int(math.ceil(gap / restore))
        reason = "gap"
    elif isinstance(status, dict):
        target = 0
        reason = "enough"
    else:
        target = 1
        reason = "unknown_status"

    remaining_limit: int | None
    if limit < 0:
        remaining_limit = None
    else:
        # The in-memory task option is decremented after each use, so a positive
        # finite limit is already the remaining use count for this run.
        remaining_limit = max(0, limit)
        target = min(target, remaining_limit)
    if inventory is not None:
        target = min(target, max(0, inventory))
    if target > FATIGUE_MEDICINE_POPUP_MAX_STEPS:
        target = FATIGUE_MEDICINE_POPUP_MAX_STEPS

    use_max = bool(
        target > 1
        and inventory is not None
        and target >= inventory
        and (remaining_limit is None or target <= remaining_limit)
    )
    return {
        "target_count": max(0, int(target)),
        "restore": restore,
        "remaining": remaining,
        "gap": gap,
        "reason": reason,
        "remaining_limit": remaining_limit,
        "inventory": inventory,
        "use_max": use_max,
    }


def _manual_two_city_config_remaining_count(
    state: dict[str, Any],
    resource: str,
    resource_type: str,
) -> tuple[int, dict[str, Any]]:
    huashi = resource_type == "huashi"
    allowed, skip_reason, limit, used = _manual_two_city_medicine_limit_state(state, resource, huashi=huashi)
    payload = {
        "resource": resource,
        "resource_type": resource_type,
        "allowed": allowed,
        "skip_reason": skip_reason,
        "limit": limit,
        "used": used,
        "count": 0,
    }
    if not allowed:
        return 0, payload
    if huashi:
        max_left = max(0, HUASHI_MAX_USE_LIMIT - used)
        count = max_left if limit < 0 else min(max_left, max(0, limit))
    elif limit < 0:
        # 无限配置只代表脚本不限制次数；理论预算按“足以补齐一次单程”处理。
        count = 999
    else:
        count = max(0, limit)
    payload["count"] = count
    return count, payload


def _manual_two_city_theoretical_medicine_restore_budget(
    state: dict[str, Any],
    *,
    gap: int,
) -> dict[str, Any]:
    total_restore = 0
    details: list[dict[str, Any]] = []
    for resource in FATIGUE_MEDICINE_RESOURCES:
        count, payload = _manual_two_city_config_remaining_count(state, resource, "medicine")
        restore = _manual_two_city_resource_restore(resource, "medicine")
        if payload["allowed"] and payload["limit"] < 0 and gap > 0 and restore > 0:
            count = max(1, math.ceil(gap / restore))
            payload["count_for_budget"] = count
        total_restore += count * restore
        payload["restore"] = restore
        payload["restore_budget"] = count * restore
        details.append(payload)
    count, payload = _manual_two_city_config_remaining_count(state, "桦石", "huashi")
    restore = _manual_two_city_resource_restore("桦石", "huashi")
    total_restore += count * restore
    payload["restore"] = restore
    payload["restore_budget"] = count * restore
    details.append(payload)
    return {"restore_budget": total_restore, "details": details}


def _manual_two_city_mark_recovery_budget_insufficient(
    state: dict[str, Any],
    *,
    phase: str,
    status: dict[str, int] | None,
    required: int,
    budget: dict[str, Any],
    reason: str,
) -> None:
    recovery = _manual_two_city_strength_recovery_state(state)
    state["strength_recovery_unavailable"] = True
    state["strength_recovery_unavailable_logged"] = True
    recovery.setdefault("unavailable", {})["体力药/桦石"] = reason
    remaining, gap = _manual_two_city_strength_gap(status, required)
    _append_user_log(
        _manual_two_city_current_task_entry(state),
        (
            f"跑商补疲劳：剩余疲劳 {remaining}，安全需求还差 {gap}，"
            f"体力药/桦石可补 {int(budget.get('restore_budget') or 0)}，不足以完成下一段，停止消耗恢复资源。"
        ),
        level="warning",
        event="manual_two_city_strength_recovery_budget_insufficient",
        data={
            "phase": phase,
            "status": status,
            "required": required,
            "remaining": remaining,
            "gap": gap,
            "reason": reason,
            "budget": budget,
            "recovery": _manual_two_city_strength_recovery_state(state),
        },
    )
    _manual_two_city_mark_strength_stop(
        state,
        phase=phase,
        status=status,
        required=required,
        reason=reason,
        leg=_manual_two_city_active_leg(),
    )


def _manual_two_city_medicine_count_roi(image: Any, roi: list[int]) -> list[int]:
    # Counts are right-aligned white digits next to a much larger colored
    # recovery amount. Crop blank space, keeping the full run of digits.
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return roi
    x, y, w, h = roi
    strip = image[y:y+h, x:x+w, :3]
    columns = np.flatnonzero((strip.min(axis=2) >= 218).sum(axis=0) >= 3)
    if not columns.size:
        return roi
    left = max(0, int(columns[0]) - 6)
    return [x+left, y, w-left, h]


@dataclass
class _MedicineBudget:
    available: dict[str, int | None] = field(default_factory=dict)
    huashi_daily: int | None = None
    huashi_conflict: bool = False


def _manual_two_city_probe_medicine_actual_budget(
    context: Context,
    state: dict[str, Any],
    *,
    status: dict[str, int] | None,
    required: int,
    phase: str,
    budget: _MedicineBudget | None = None,
) -> bool:
    remaining, gap = _manual_two_city_strength_gap(status, required)
    if gap <= 0:
        return True

    theoretical = _manual_two_city_theoretical_medicine_restore_budget(state, gap=gap)
    if int(theoretical.get("restore_budget") or 0) < gap:
        _manual_two_city_mark_recovery_budget_insufficient(
            state,
            phase=phase,
            status=status,
            required=required,
            budget={**theoretical, "kind": "configured"},
            reason="configured_budget_insufficient",
        )
        return False

    actual_restore = 0
    actual_details: list[dict[str, Any]] = []
    recovery = _manual_two_city_strength_recovery_state(state)

    def read_inventory_count(
        name: str,
        rois: list[list[int]],
    ) -> tuple[int | None, list[str], list[dict[str, Any]]]:
        all_texts: list[str] = []
        candidates: set[int] = set()
        roi_details: list[dict[str, Any]] = []
        image = _manual_two_city_screencap(context)
        for index, base in enumerate(rois):
            roi = _manual_two_city_medicine_count_roi(image, base) if index == 0 else base
            detail = _manual_two_city_ocr_detail_from_image(
                context, f"{name}Roi{index + 1}", r"^\d{1,6}$", image, roi=roi, only_rec=True,
            )
            roi_texts = _verified_texts(_ocr_entries_from_detail(detail, verified=True))
            values = [int(t.strip()) for t in roi_texts if re.fullmatch(r"\d{1,6}", t.strip())]
            all_texts.extend(roi_texts)
            candidates.update(values)
            roi_details.append(
                {
                    "roi": roi,
                    "texts": roi_texts[:20],
                    "values": values[:10],
                }
            )
        count = next(iter(candidates)) if len(candidates) == 1 else None
        return count, list(dict.fromkeys(all_texts)), roi_details

    for resource in FATIGUE_MEDICINE_RESOURCES:
        allowed, skip_reason, limit, used = _manual_two_city_medicine_limit_state(state, resource)
        restore = _manual_two_city_resource_restore(resource, "medicine")
        detail = {
            "resource": resource,
            "resource_type": "medicine",
            "allowed": allowed,
            "skip_reason": skip_reason,
            "limit": limit,
            "used": used,
            "restore": restore,
            "inventory": None,
            "actual_count": 0,
            "restore_budget": 0,
        }
        if not allowed:
            actual_details.append(detail)
            continue

        resource_key = {
            "提神棒棒糖": "Lollipop",
            "提神口香糖": "Gum",
            "仙人掌提神跳糖": "CactusCandy",
        }.get(resource, "Medicine")
        config_count, config_payload = _manual_two_city_config_remaining_count(state, resource, "medicine")
        inventory, inventory_texts, inventory_roi_details = read_inventory_count(
            f"ManualTwoCityStrengthBudget{resource_key}Count",
            FATIGUE_MEDICINE_COUNT_ROIS.get(resource, []),
        )
        detail["inventory"] = inventory
        detail["texts"] = inventory_texts[:20]
        detail["inventory_roi_details"] = inventory_roi_details
        card_unavailable, card_texts = _manual_two_city_medicine_card_unavailable(context, resource, resource_key)
        detail["card_texts"] = card_texts[:20]
        detail["config"] = config_payload
        if card_unavailable:
            reason = "卡片不可用"
            _manual_two_city_recovery_mark_unavailable(recovery, resource, reason)
            detail["reason"] = reason
            actual_details.append(detail)
            continue
        if inventory is None or inventory <= 0:
            reason = "页面数量为 0" if inventory == 0 else "未识别页面数量"
            if inventory == 0:
                _manual_two_city_recovery_mark_unavailable(recovery, resource, reason)
            detail["reason"] = reason
            actual_details.append(detail)
            continue

        actual_count = inventory if limit < 0 else min(config_count, inventory)
        restore_budget = max(0, actual_count) * restore
        actual_restore += restore_budget
        detail.update(
            {
                "actual_count": actual_count,
                "restore_budget": restore_budget,
            }
        )
        actual_details.append(detail)

    allowed, skip_reason, limit, used = _manual_two_city_medicine_limit_state(state, "桦石", huashi=True)
    restore = HUASHI_RESTORE_DEFAULT
    detail = {
        "resource": "桦石",
        "resource_type": "huashi",
        "allowed": allowed,
        "skip_reason": skip_reason,
        "limit": limit,
        "used": used,
        "restore": restore,
        "daily_remaining": None,
        "actual_count": 0,
        "restore_budget": 0,
    }
    if allowed:
        _, daily_entries, daily_raw = _manual_two_city_ocr_entries(
            context,
            "ManualTwoCityStrengthBudgetHuashiDaily",
            ["每日限购", "限购", r"\d+\s*/\s*8"],
            roi=[790, 385, 230, 90],
            verified=True,
        )
        daily_texts = _verified_texts(daily_entries)
        daily_remaining, conflict = huashi_daily_evidence(daily_texts, daily_raw)
        if budget is not None:
            budget.huashi_daily = daily_remaining
            budget.huashi_conflict = conflict
        detail["daily_remaining"] = daily_remaining
        detail["daily_texts"] = daily_texts[:20]
        if daily_remaining is None:
            detail["reason"] = "daily_remaining_missing"
        elif daily_remaining <= 0:
            _manual_two_city_recovery_mark_unavailable(recovery, "桦石", "次数不足")
            detail["reason"] = "exhausted"
        else:
            config_count, config_payload = _manual_two_city_config_remaining_count(state, "桦石", "huashi")
            actual_count = min(config_count, max(0, daily_remaining))
            restore_budget = max(0, actual_count) * restore
            actual_restore += restore_budget
            detail.update(
                {
                    "actual_count": actual_count,
                    "restore_budget": restore_budget,
                    "config": config_payload,
                }
            )
    actual_details.append(detail)

    budget_parts: list[str] = []
    for detail in actual_details:
        if budget is not None and detail["allowed"]:
            unknown = detail.get("reason") in {"未识别页面数量", "daily_remaining_missing"}
            budget.available[detail["resource"]] = None if unknown else detail["restore_budget"]
        try:
            detail_count = int(detail.get("actual_count") or 0)
            detail_restore = int(detail.get("restore") or 0)
        except (TypeError, ValueError):
            continue
        if detail_count <= 0 or detail_restore <= 0:
            continue
        budget_parts.append(f"{detail.get('resource')} {detail_count} 次×{detail_restore}={detail_count * detail_restore}")

    actual_budget = {
        "kind": "actual",
        "remaining": remaining,
        "gap": gap,
        "restore_budget": actual_restore,
        "summary": budget_parts,
        "details": actual_details,
        "theoretical": theoretical,
    }
    if actual_restore < gap:
        unknown_resources = [
            str(detail.get("resource"))
            for detail in actual_details
            if detail.get("allowed")
            and (
                (
                    str(detail.get("resource_type") or "") == "medicine"
                    and detail.get("inventory") is None
                )
                or (
                    str(detail.get("resource_type") or "") == "huashi"
                    and detail.get("daily_remaining") is None
                )
                or str(detail.get("reason") or "") in {"未识别页面数量", "daily_remaining_missing"}
            )
        ]
        if unknown_resources:
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                (
                    "跑商补疲劳：疲劳药/桦石页面次数未完全读到，"
                    "不按 0 次处理，继续逐个尝试可用恢复资源。"
                ),
                level="warning",
                event="manual_two_city_strength_recovery_budget_unknown",
                data={
                    "phase": phase,
                    "status": status,
                    "required": required,
                    "unknown_resources": unknown_resources,
                    "budget": actual_budget,
                },
            )
            return True
        _manual_two_city_mark_recovery_budget_insufficient(
            state,
            phase=phase,
            status=status,
            required=required,
            budget=actual_budget,
            reason="actual_budget_insufficient",
        )
        return False

    _append_user_log(
        _manual_two_city_current_task_entry(state),
        (
            f"跑商补疲劳：恢复资源可用总预算 {actual_restore}"
            f"{'（' + '；'.join(budget_parts) + '）' if budget_parts else ''}"
            f"，安全需求缺口 {gap}，将按顺序使用恢复资源。"
        ),
        event="manual_two_city_strength_recovery_budget_enough",
        data={"phase": phase, "status": status, "required": required, "budget": actual_budget},
    )
    return True


def _manual_two_city_resource_used(
    state: dict[str, Any],
    resource: str,
    resource_type: str,
    *,
    count: int = 1,
    pending: dict[str, Any] | None = None,
) -> None:
    recovery = _manual_two_city_strength_recovery_state(state)
    task_entry = _manual_two_city_current_task_entry(state)
    state["strength_recovery_unavailable"] = False
    state["strength_recovery_unavailable_logged"] = False
    used = recovery.setdefault("used", {})
    actual_count = max(1, int(count or 1))
    used[resource] = int(used.get(resource) or 0) + actual_count
    config_update = _fatigue_decrement_option_config_limit(
        resource,
        resource_type,
        actual_count,
        task_name=task_entry,
        option_name="ManualTwoCityMedicineLimits",
    )
    state_limit_update: dict[str, Any] | None = None
    limit_key = _fatigue_limit_key_for_resource(resource, resource_type)
    if limit_key and limit_key in state:
        current_limit = _fatigue_int(state.get(limit_key), 0)
        if current_limit > 0:
            new_limit = max(0, current_limit - actual_count)
            state[limit_key] = new_limit
            state_limit_update = {"key": limit_key, "old_value": current_limit, "new_value": new_limit}
    config_note = _fatigue_config_decrement_note_from_state_update(state_limit_update)
    if config_note and not config_update.get("updated"):
        config_note = config_note.replace("配置剩余", "本次运行剩余")
    if not config_note:
        config_note = _fatigue_config_decrement_note(config_update)
    if resource_type == "huashi":
        notice = pending or {}
        cost = notice.get("cost")
        if isinstance(cost, int):
            recovery["huashi_total_cost"] = int(recovery.get("huashi_total_cost") or 0) + cost
            suffix = f"，本次消耗 {cost}，累计消耗 {recovery['huashi_total_cost']} 桦石"
        else:
            recovery["huashi_unknown_cost_count"] = int(recovery.get("huashi_unknown_cost_count") or 0) + 1
            suffix = "，本次消耗未能精确读取"
    elif resource_type == "medicine":
        suffix = f" {actual_count} 次，本轮累计 {used[resource]} 次"
    else:
        suffix = f"，本轮累计 {used[resource]} 次"
    if config_note:
        suffix += config_note
    _append_user_log(
        task_entry,
        f"跑商补疲劳：已使用 {resource}{suffix}。",
        event="manual_two_city_strength_resource_used",
        data={
            "resource": resource,
            "resource_type": resource_type,
            "count": actual_count,
            "used": dict(used),
            "pending": pending or {},
            "config_update": config_update,
            "state_limit_update": state_limit_update,
        },
    )


def _strength_field_texts(detail: Any, *, picker: bool, verified: bool) -> list[str]:
    # Trade HUD shows the wallet on the right and the cargo fraction below.
    left, top, right, bottom = (20, 480, 450, 700) if picker else (935, 0, 1070, 58)
    return list(dict.fromkeys(
        e["text"] for e in _ocr_entries_from_detail(detail, verified=verified)
        if left <= e["center_x"] <= right and top <= e["center_y"] <= bottom
    ))


def _manual_two_city_strength_from_detail(
    detail: Any, *, picker: bool = False,
) -> tuple[dict[str, int] | None, list[str]]:
    texts = _strength_field_texts(detail, picker=picker, verified=False)
    status = strength_status_from_texts(_strength_field_texts(detail, picker=picker, verified=True))
    return (status if status == strength_status_from_texts(texts) else None), texts


def _manual_two_city_verify_merged_strength(
    context: Context, name: str, image: Any, detail: Any, texts: list[str],
) -> tuple[dict[str, int] | None, list[str]]:
    # MuMu can read 777/904+ as 7771904+. Do not infer a split from the
    # digits. Require a literal slash in a second, tightly cropped same-frame read.
    if getattr(image, "shape", ())[:2] != (720, 1280):
        return None, []
    raw = {normalize_number(text).removesuffix("+") for text in texts}
    if len(raw) != 1 or not re.fullmatch(r"[0-9]{4,9}", merged := next(iter(raw))):
        return None, []
    if not _strength_field_texts(detail, picker=False, verified=True):
        return None, []
    probe = _manual_two_city_ocr_detail_from_image(
        context, name + "Gauge", TRADE_STRENGTH_STATUS_TEXT, image, roi=[963, 18, 69, 19], only_rec=True,
    )
    status, values = _manual_two_city_strength_from_detail(probe)
    if not status or len(values) != 1:
        return None, values
    match = re.fullmatch(r"([0-9]{1,4})/([0-9]{3,4})", normalize_number(values[0]))
    if not match or merged not in (match[1] + match[2], match[1] + "1" + match[2]):
        return None, values
    return status, values


def _manual_two_city_read_strength_status(context: Context, name: str) -> tuple[dict[str, int] | None, list[str]]:
    seen = []
    top_patterns = [TRADE_STRENGTH_STATUS_TEXT, r"^[0-9]{4,9}\s*[+＋]?$"]
    for suffix, expected, roi in (
        ("", top_patterns, TRADE_STRENGTH_STATUS_ROI),
        ("Full", ["疲劳值", *top_patterns], [780, 0, 500, 95]),
        ("FatigueLine", TRADE_STRENGTH_STATUS_TEXT, [120, 579, 175, 52]),
        ("FatiguePage", ["列车长疲劳值", "疲劳值", TRADE_STRENGTH_STATUS_TEXT], [20, 480, 430, 220]),
    ):
        # On the picker the current and maximum use different font sizes.
        # Read the whole line before attempting separate boxes.
        image = _manual_two_city_screencap(context)
        detail = _manual_two_city_ocr_detail_from_image(
            context, name + suffix, expected, image,
            roi=roi, only_rec=suffix == "FatigueLine",
        )
        picker = suffix.startswith("Fatigue")
        status, texts = _manual_two_city_strength_from_detail(detail, picker=picker)
        seen.extend(texts)
        if status:
            return status, texts
        if not picker:
            status, values = _manual_two_city_verify_merged_strength(context, name + suffix, image, detail, texts)
            seen.extend(values)
            if status:
                return status, texts + values
    return None, list(dict.fromkeys(seen))


def _manual_two_city_read_strength_status_with_retry(
    context: Context,
    name: str,
    *,
    attempts: int = 3,
    delay: float = 0.45,
) -> tuple[dict[str, int] | None, list[str]]:
    all_texts: list[str] = []
    for index in range(max(1, attempts)):
        if index > 0:
            time.sleep(max(0.0, delay))
        status, texts = _manual_two_city_read_strength_status(context, f"{name}{index + 1:03d}")
        all_texts.extend(texts)
        if status:
            return status, list(dict.fromkeys(all_texts))
    return None, list(dict.fromkeys(all_texts))


def _manual_two_city_strength_enough(status: dict[str, int] | None, required: int) -> bool:
    return bool(status and required > 0 and int(status.get("remaining") or 0) >= required)


def _manual_two_city_cargo_capacity(cargo: dict[str, Any] | None) -> int:
    try:
        capacity = int((cargo or {}).get("capacity") or 0)
    except (ValueError, TypeError):
        return 0
    return capacity if 100 <= capacity <= 9999 else 0


def _manual_two_city_cargo_candidate_key(
    item: dict[str, Any],
    expected_capacity: int | None = None,
) -> tuple[bool, bool, int, int, int]:
    priority = int(item.get("priority", 0))
    capacity = int(item.get("capacity", 0))
    used = int(item.get("used", 0))
    # Prefer visible separators and split OCR fields over guessed digit boundaries.
    return (priority >= 3, capacity == expected_capacity, priority, capacity, used)


def _manual_two_city_parse_buy_page_cargo_load(
    entries: list[dict[str, Any]],
    *,
    roi: list[int] | None = None,
    expected_capacity: int | None = None,
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    roi_x, roi_y, roi_w, roi_h = roi or BUY_PAGE_CARGO_LOAD_ROI
    roi_entries: list[dict[str, Any]] = []
    used_fragments: list[tuple[int, dict[str, Any], str]] = []
    capacity_fragments: list[int] = []

    def cargo_text_variants(raw_text: str) -> set[str]:
        text = normalize_number(clean_text(raw_text)).replace("U", "0").replace("u", "0")
        normalized_digit_text = (
            text.replace("I", "1")
            .replace("l", "1")
        )
        return {
            normalize_ratio(text),
            text,
            text.replace(".", "").replace("·", "").replace("。", ""),
            text.replace("／", "/").replace("|", "/").replace("I", "/").replace("l", "/"),
            normalized_digit_text,
            normalized_digit_text.replace("／", "/").replace("|", "/"),
            normalized_digit_text.replace(".", "").replace("·", "").replace("。", ""),
        }

    def add_candidate(
        used: int,
        capacity: int,
        raw_text: str,
        normalized_text: str,
        entry: dict[str, Any],
        *,
        priority: int = 0,
    ) -> None:
        if not 100 <= capacity <= 9999 or used < 0:
            return
        if used > capacity * 2 or (used > capacity and "+" in normalize_number(raw_text)):
            return
        x = int(float(entry.get("x") or 0))
        y = int(float(entry.get("y") or 0))
        candidates.append(
            {
                "used": used,
                "capacity": capacity,
                "ratio": used / capacity,
                "text": raw_text,
                "normalized_text": normalized_text,
                "priority": priority,
                "box": [x, y, int(entry.get("w") or 0), int(entry.get("h") or 0)],
            }
        )

    for entry in entries:
        try:
            x = float(entry.get("x") or 0)
            y = float(entry.get("y") or 0)
        except (TypeError, ValueError):
            continue
        if not (roi_x <= x <= roi_x + roi_w and roi_y <= y <= roi_y + roi_h):
            continue
        roi_entries.append(entry)
        raw_text = str(entry.get("text") or "")
        if not trusted_entry(entry, min_score=.7):
            if x >= BUY_PAGE_CARGO_LOAD_PROBE_ROI[0] and re.search(r"[\d/＋+]", raw_text):
                return None
            continue
        for candidate_text in cargo_text_variants(raw_text):
            if "+" in candidate_text and "/" in candidate_text:
                # An impossible cart must not re-enter as an ordinary fraction
                # or supply a spurious capacity to a different box.
                cart = parse_cart(candidate_text.replace("/.", "/"), buying=True)
                if cart:
                    base, delta, capacity = cart
                    add_candidate(base + delta, capacity, raw_text, candidate_text, entry, priority=5)
                continue
            for match in re.finditer(r"(\d{1,5})\+(\d{1,5})(?!\d)", candidate_text):
                used_fragments.append((int(match.group(1)) + int(match.group(2)), entry, raw_text))
            for match in re.finditer(r"(?:^|[^\d])\+(\d{2,5})(?!\d)", candidate_text):
                used_fragments.append((int(match.group(1)), entry, raw_text))
            digits = re.sub(r"\D+", "", candidate_text)
            if "%" not in candidate_text:
                for match in re.finditer(r"(?<![\d+])(\d{3,5})(?!\d)", candidate_text):
                    capacity = int(match.group(1))
                    if 100 <= capacity <= 9999:
                        capacity_fragments.append(capacity)
            if digits and "%" not in candidate_text and "+" not in candidate_text:
                if len(digits) == 4 and 100 <= int(digits) <= 9999:
                    capacity_fragments.append(int(digits))
                elif len(digits) == 5 and digits[0] in {"0", "1"} and 100 <= int(digits[1:]) <= 9999:
                    capacity_fragments.append(int(digits[1:]))
                elif len(digits) == 6 and 100 <= int(digits[-4:]) <= 9999:
                    capacity_fragments.append(int(digits[-4:]))

            for match in re.finditer(r"(\d{1,5})\s*/\s*[^\d]{0,3}(\d{1,5})(?!\d)\+?", candidate_text):
                used = int(match.group(1))
                capacity = int(match.group(2))
                add_candidate(used, capacity, raw_text, candidate_text, entry, priority=3)
            digits = re.sub(r"\D+", "", candidate_text)
            if len(digits) < 4 or "%" in candidate_text:
                continue
            raw_has_separator = any(separator in raw_text for separator in ("/", "／", "|", "I", "l"))
            if not raw_has_separator and "+" not in candidate_text:
                for capacity_width in (4, 3):
                    if len(digits) <= capacity_width + 1:
                        continue
                    used_with_separator = digits[:-capacity_width]
                    capacity_text = digits[-capacity_width:]
                    if capacity_text.startswith("0") or not used_with_separator.endswith("1"):
                        continue
                    used_text = used_with_separator[:-1]
                    if not used_text:
                        continue
                    add_candidate(
                        int(used_text),
                        int(capacity_text),
                        raw_text,
                        f"{used_text}/{capacity_text}",
                        entry,
                        priority=1,
                    )
            if not raw_has_separator and "+" in candidate_text and "%" not in candidate_text:
                for match in re.finditer(r"(\d{1,5})\s*\+\s*(\d{4,9})", candidate_text):
                    base_text = match.group(1)
                    tail_digits = match.group(2)
                    for capacity_width in (4, 3):
                        if len(tail_digits) <= capacity_width + 1:
                            continue
                        selected_with_separator = tail_digits[:-capacity_width]
                        capacity_text = tail_digits[-capacity_width:]
                        if capacity_text.startswith("0") or not selected_with_separator.endswith("1"):
                            continue
                        selected_text = selected_with_separator[:-1]
                        if not selected_text:
                            continue
                        add_candidate(
                            int(base_text) + int(selected_text),
                            int(capacity_text),
                            raw_text,
                            f"{base_text}+{selected_text}/{capacity_text}",
                            entry,
                            priority=2,
                        )
                    if expected_capacity is not None and 100 <= expected_capacity <= 9999:
                        cap_str = str(expected_capacity)
                        if len(tail_digits) > len(cap_str) and tail_digits.endswith(cap_str):
                            selected_text = tail_digits[:-len(cap_str)]
                            if selected_text:
                                add_candidate(
                                    int(base_text) + int(selected_text),
                                    expected_capacity,
                                    raw_text,
                                    f"{base_text}+{selected_text}/{cap_str}",
                                    entry,
                                    priority=1,
                                )
            if digits.startswith("0") and "+" not in candidate_text:
                for start in (1, 2):
                    capacity_text = digits[start:]
                    if not capacity_text:
                        continue
                    capacity = int(capacity_text)
                    if 100 <= capacity <= 9999:
                        add_candidate(0, capacity, raw_text, f"0/{capacity_text}", entry, priority=1)
            if "+" not in candidate_text:
                for split in range(1, len(digits)):
                    used = int(digits[:split])
                    capacity = int(digits[split:])
                    if 100 <= capacity <= 9999:
                        add_candidate(used, capacity, raw_text, f"{digits[:split]}/{digits[split:]}", entry, priority=-1)

    row = sorted((e for e in roi_entries if in_exchange_cargo_row(e)),
                 key=lambda e: e.get("center_x", e.get("x", 0)))
    if cart_row_conflict(cart_parts(row), buying=True):
        return None
    if used_fragments and capacity_fragments:
        # Two different signed operands are conflicting observations, even
        # when they add up to the same total. Never choose the larger one.
        operands = {(count, normalize_number(text)) for count, _, text in used_fragments}
        if len(operands) != 1:
            return None
        used, entry, _ = used_fragments[0]
        valid_capacities = {capacity for capacity in capacity_fragments if capacity >= used}
        if len(valid_capacities) > 1:
            return None
        if valid_capacities:
            capacity = valid_capacities.pop()
            add_candidate(
                used,
                capacity,
                " ".join(str(item.get("text") or "") for item in roi_entries[:8]),
                f"{used}/{capacity}",
                entry,
                priority=4,
            )
    if not candidates:
        return None
    # Never let capacity or used as tie-breakers resolve contradictory
    # explicit readings in one frame. A narrower probe may resolve them.
    explicit = {(c["used"], c["capacity"]) for c in candidates if c["priority"] in (3, 5)}
    if len(explicit) > 1:
        return None
    if explicit and not used_fragments:
        # A detached "1+" or "1" alongside "941/1096" makes the apparent
        # fraction a possible suffix. Leave the decision to the other crop.
        # A complete base+delta and a repeated last digit use the merge above.
        complete = {tuple(c["box"]) for c in candidates if c["priority"] in (3, 5)}
        for item in roi_entries:
            if not in_exchange_cargo_row(item) or not trusted_entry(item, min_score=.7):
                continue
            box = tuple(int(item.get(k) or 0) for k in ("x", "y", "w", "h"))
            if box not in complete and re.search(r"[0-9+-]", normalize_ratio(item["text"])):
                return None
    best = max(candidates, key=lambda item: _manual_two_city_cargo_candidate_key(item, expected_capacity))
    if not expected_capacity and best["priority"] == 2:
        # e.g. 3+1111950 could mean 3+111/950 or 3+11/1950.
        if any(item["priority"] == 2 and item["capacity"] != best["capacity"] for item in candidates):
            return None
    return best


def _manual_two_city_read_buy_page_tax_rate(context: Context, name: str) -> tuple[float | None, list[str]]:
    _hit, entries, texts = _manual_two_city_ocr_entries(
        context,
        name,
        r"(税率|\d{1,2}(?:\.\d{1,2})?\s*%)",
        roi=BUY_PAGE_TAX_RATE_ROI, include_score=True,
    )
    return exchange_tax_rate(entries), texts


def _manual_two_city_initial_load_candidates(entries: list[dict[str, Any]]) -> set[tuple[int, int]]:
    # Before selection there must be an explicit used/capacity field. Guesses
    # useful for planning (e.g. treating a digit as a slash) are not evidence
    # for an opening transfer or an automatic sale.
    pairs = set()
    for item in verified_exchange_entries(entries):
        if not in_exchange_cargo_row(item):
            continue
        pair = parse_fraction(item["text"], max_digits=5)
        if pair and 100 <= pair[1] <= 9999 and pair[0] <= pair[1] * 2:
            pairs.add(pair)
        elif re.search(r"[0-9+-]", normalize_ratio(item["text"])):
            # OCR can split a selected cart into "5+703" and "3/1170".
            # Its suffix cannot authorize cleanup. Require a clean re-read.
            return set()
    return pairs


def _manual_two_city_pending_cart_strip(image: Any) -> bool:
    """Yellow digits mark an unsubmitted cart, even when OCR sees just its white suffix."""
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return False
    strip = image[385:406, 1100:1250]
    yellow = (strip[:, :, 0] < 100) & (strip[:, :, 1] > 115) & (strip[:, :, 2] > 160)
    cols = np.flatnonzero(yellow.any(axis=0))
    # At 720p the '+' in the captured cart is 8x9 (33 yellow pixels);
    # digits are about 8x13. Ignore isolated dots and thin gauge edges.
    for part in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
        if len(part) < 3:
            continue
        glyph = yellow[:, part]
        rows = np.flatnonzero(glyph.any(axis=1))
        if glyph.sum() >= 12 and np.any(rows[5:] - rows[:-5] == 5):
            return True
    return False


def _manual_two_city_reread_cargo_fraction(
    context: Context, image: Any, field: list[dict[str, Any]], *, route_map: bool = False,
) -> tuple[int, int] | None:
    """Recover a slash lost to OCR only when it is independently visible in this frame."""
    if len(field) != 1 or not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return None
    source = field[0]
    merged = normalize_ratio(source.get("text", ""))
    if ("score" not in source or not trusted_entry(source, min_score=.8)
            or not re.fullmatch(r"[0-9]{4,9}", merged)):
        return None

    # Inspect the entire number strip, including anything missed to the left
    # of the detected box. Yellow text is a pending cart, never a baseline.
    x, y, right = (950, 22, 1045) if route_map else (1100, 385, 1250)
    strip = image[y:y+21, x:right]
    if not route_map and _manual_two_city_pending_cart_strip(image):
        return None
    ink = strip.min(axis=2) > 128
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(cols):
        return None
    start, stop = int(cols[0]), int(cols[-1]) + 1
    if not (source.get("x", 1280) <= x + start and source.get("x", 0) + source.get("w", 0) >= x + stop
            and y <= source.get("center_y", 0) < y + 21):
        return None

    # A free-standing forward slash has a thin, continuous diagonal stroke.
    # A narrow '1', a broken stroke or more than one separator is ambiguous.
    separators = []
    for part in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
        if not 4 <= len(part) <= 7:
            continue
        stroke = ink[:, part]
        rows = np.flatnonzero(stroke.any(axis=1))
        if not (10 <= len(rows) <= 16 and rows[-1] - rows[0] + 1 == len(rows)
                and stroke.sum(axis=1).max() <= 3):
            continue
        centers = np.array([np.flatnonzero(stroke[r]).mean() for r in rows])
        if centers[:3].mean() - centers[-3:].mean() >= 2 and np.all(np.diff(centers) <= 0.5):
            separators.append((int(part[0]), int(part[-1]) + 1, int(rows[0]), int(rows[-1]) + 1))
    if len(separators) != 1:
        return None
    left, end, top, bottom = separators[0]
    before, after = cols[cols < left], cols[cols >= end]
    if not len(before) or not len(after):
        return None
    sides = ((start - 3, min(left, int(before[-1]) + 4), int(before[-1]) + 1 - start),
             (max(end, int(after[0]) - 3), stop + 3, stop - int(after[0])))
    digits = []
    for name, (a, b, width) in zip(("Used", "Capacity"), sides):
        roi = [x + a, y + top - 3, b - a, bottom - top + 6]
        detail = _manual_two_city_ocr_detail_from_image(
            context, "ManualTwoCityCargoDigits" + name, r".+", image, roi=roi, only_rec=True,
        )
        result = _ocr_entries_from_detail(detail, include_score=True)
        if (not getattr(detail, "hit", False) or len(result) != 1
                or not trusted_entry(result[0], min_score=.85)
                or not re.fullmatch(r"0|[1-9][0-9]{0,3}", result[0]["text"])):
            return None
        # At 720p the digit pitch is about 9 pixels. Even a high-score
        # '41' cannot fit in the single glyph to the left of the slash.
        value = result[0]["text"]
        if not 8 * len(value) - 4 <= width <= 10 * len(value):
            return None
        digits.append(value)
    # The original digits may only omit the slash or read it as '1'.
    # Neither the plan nor a remembered capacity can supply a missing digit.
    if merged not in ("".join(digits), "1".join(digits)):
        return None
    used, capacity = map(int, digits)
    return (used, capacity) if 100 <= capacity and used <= capacity else None


def _manual_two_city_read_buy_page_cargo_load(
    context: Context,
    entries: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[str], bool]:
    initial = _manual_two_city_initial_load_candidates(entries)
    pair = unique_value(initial)
    probe_texts = []
    probed = pair is None
    if probed:
        snapshots = []
        _, probe_entries, probe_texts = _manual_two_city_ocr_entries(
            context, "ManualTwoCityBuyPageCargoLoadProbe", r".+",
            roi=BUY_PAGE_CARGO_LOAD_PROBE_ROI, include_score=True, snapshots=snapshots,
        )
        pair = unique_value(_manual_two_city_initial_load_candidates(probe_entries))
        if pair and len(snapshots) == 1 and _manual_two_city_pending_cart_strip(snapshots[0]):
            return None, probe_texts, True
        if pair is None and not initial and len(snapshots) == 1:
            pair = _manual_two_city_reread_cargo_fraction(context, snapshots[0], probe_entries)
            if pair:
                probe_texts.append(f"{pair[0]}/{pair[1]}")
        if pair is None or (initial and pair not in initial):
            return None, probe_texts, True
    used, capacity = pair
    return {"used": used, "capacity": capacity, "ratio": used / capacity}, probe_texts, probed


def _manual_two_city_planned_goods_total(leg: dict[str, Any] | None) -> int:
    if not isinstance(leg, dict):
        return 0
    total = 0
    for item in leg.get("goods_detail") or []:
        if not isinstance(item, dict):
            continue
        try:
            total += max(0, int(item.get("num") or item.get("buyLot") or 0))
        except (TypeError, ValueError):
            continue
    return total


def _manual_two_city_planned_goods_loads(leg: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(leg, dict):
        return {}
    loads: dict[str, int] = {}
    for item in leg.get("goods_detail") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        try:
            value = int(item.get("num") or item.get("buyLot") or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            loads[name] = value
    return loads


def _manual_two_city_click_top_all_buy_target(
    context: Context,
) -> tuple[int, int]:
    roi_x, roi_y, roi_w, roi_h = BUY_SELECTION_TOP_ALL_BUY_ROI
    hit, entries, _ = _manual_two_city_ocr_entries(
        context, "ManualTwoCityConfirmTopAllBuyButton", ["全部买入"], roi=BUY_SELECTION_TOP_ALL_BUY_ROI
    )
    for entry in entries if hit else []:
        text = clean_text(entry.get("text"))
        if "全部买入" not in text:
            continue
        try:
            x = int(float(entry.get("center_x") or 0))
            y = int(float(entry.get("center_y") or 0))
        except (TypeError, ValueError):
            continue
        if roi_x <= x <= roi_x + roi_w and roi_y <= y <= roi_y + roi_h:
            _manual_two_city_click(context, (x, y), 0)
            return x, y
    raise RuntimeError("未在当前买入页确认全部买入按钮")


def _manual_two_city_clear_top_all_buy_selection(
    context: Context,
    probe_prefix: str,
    *,
    attempts: int = 4,
) -> tuple[bool, list[str]]:
    seen_texts: list[str] = []
    for attempt in range(max(1, attempts) + 1):
        _hit, entries, texts = _manual_two_city_ocr_entries(
            context,
            f"{probe_prefix}{attempt + 1:03d}",
            ["全部取消", "全部买入"],
            roi=BUY_SELECTION_TOP_ALL_BUY_ROI,
        )
        seen_texts.extend(texts)
        cancel_entry = next(
            (entry for entry in entries if _manual_two_city_entry_matches(entry, ["全部取消"])),
            None,
        )
        cancel_visible = bool(cancel_entry) or _manual_two_city_texts_contain(texts, ["全部取消"])
        buy_visible = _manual_two_city_texts_contain(texts, ["全部买入"])
        if not cancel_visible and buy_visible:
            return True, list(dict.fromkeys(seen_texts))
        if attempt >= max(1, attempts):
            break
        if isinstance(cancel_entry, dict):
            target = (
                int(float(cancel_entry.get("center_x") or BUY_SELECTION_TOP_ALL_BUY_TARGET[0])),
                int(float(cancel_entry.get("center_y") or BUY_SELECTION_TOP_ALL_BUY_TARGET[1])),
            )
            _manual_two_city_click(context, target, 0.55)
        elif cancel_visible:
            _manual_two_city_click(context, BUY_SELECTION_TOP_ALL_BUY_TARGET, 0.55)
        else:
            time.sleep(0.35)
    return False, list(dict.fromkeys(seen_texts))


def _manual_two_city_clear_top_all_sell_selection(
    context: Context,
    probe_prefix: str,
    *,
    attempts: int = 4,
) -> tuple[bool, list[str]]:
    """Confirm an empty sell cart before the pipeline selects all goods."""
    seen_texts: list[str] = []
    sell_all_texts = ["全部卖出", "全部出售"]
    roi_x, roi_y, roi_w, roi_h = SELL_CART_SELECTED_ROI
    for attempt in range(max(1, attempts) + 1):
        _hit, entries, texts = _manual_two_city_ocr_entries(
            context,
            f"{probe_prefix}{attempt + 1:03d}",
            ["全部取消", *sell_all_texts],
            roi=SELL_CART_SELECTED_ROI,
        )
        seen_texts.extend(texts)
        cancel_entries = [
            entry for entry in entries if _manual_two_city_entry_matches(entry, ["全部取消"])
        ]
        cancel_visible = bool(cancel_entries) or _manual_two_city_texts_contain(texts, ["全部取消"])
        if not cancel_visible and _manual_two_city_texts_contain(texts, sell_all_texts):
            return True, list(dict.fromkeys(seen_texts))
        if attempt >= max(1, attempts):
            break
        target = None
        for entry in cancel_entries:
            try:
                x = int(float(entry.get("center_x") or 0))
                y = int(float(entry.get("center_y") or 0))
            except (TypeError, ValueError, OverflowError):
                continue
            if roi_x <= x < roi_x + roi_w and roi_y <= y < roi_y + roi_h:
                target = (x, y)
                break
        if target is not None:
            _manual_two_city_click(context, target, 0.55)
        else:
            time.sleep(0.35)
    return False, list(dict.fromkeys(seen_texts))


def _manual_two_city_available_lots_for_leg(leg: dict[str, Any] | None) -> tuple[dict[str, int], dict[str, Any]]:
    if not isinstance(leg, dict):
        return {}, {"reason": "invalid_leg"}
    buy_city = normalize_city_name(str(leg.get("buy_city") or "").strip())
    planned_goods = [str(item) for item in (leg.get("goods") or []) if str(item).strip()]
    if not buy_city or not planned_goods:
        return {}, {"reason": "missing_city_or_goods", "buy_city": buy_city, "planned_goods": planned_goods}
    try:
        restock = max(0, int(leg.get("restock") or 0))
    except (TypeError, ValueError):
        restock = 0
    try:
        trade_data = load_columba_trade_data()
    except Exception as exc:
        return {}, {"reason": "load_trade_data_failed", "error": f"{type(exc).__name__}: {exc}"}

    products = {
        str(product.get("name") or ""): product
        for product in (trade_data.get("products") or [])
        if isinstance(product, dict) and str(product.get("name") or "").strip()
    }
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    options = _manual_two_city_product_scan_plan_options(result)
    available: dict[str, int] = {}
    detail: dict[str, Any] = {
        "restock": restock,
        "per_good": {},
        "observed_source": "account_config" if buy_city in options.verified_buy_lot_cities else "none",
    }
    for good in planned_goods:
        product = products.get(good)
        calculated = None
        if product:
            calculated = calculate_product_buy_lot(trade_data, product, buy_city, options)
        observed = get_observed_product_buy_lot(options, buy_city, good)
        base_lot = effective_product_buy_lot(options, buy_city, calculated, observed) or 0
        if base_lot > 0:
            available[good] = base_lot * (restock + 1)
        detail["per_good"][good] = {
            "calculated_buy_lot": calculated,
            "observed_buy_lot": observed,
            "base_buy_lot": base_lot,
            "available_lot": available.get(good),
        }
    return available, detail


def _manual_two_city_quick_buy_selection_plan(
    leg: dict[str, Any] | None,
    cargo_load: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(leg, dict):
        return {"ok": False, "reason": "invalid_leg"}
    buy_city = normalize_city_name(str(leg.get("buy_city") or "").strip())
    planned_goods = [str(item) for item in (leg.get("goods") or []) if str(item).strip()]
    if not buy_city or len(planned_goods) < 2:
        return {"ok": False, "reason": "not_enough_planned_goods", "buy_city": buy_city, "planned_goods": planned_goods}
    if not isinstance(cargo_load, dict):
        return {"ok": False, "reason": "cargo_unreadable", "planned_goods": planned_goods}
    try:
        used = int(cargo_load.get("used") or 0)
        capacity = int(cargo_load.get("capacity") or 0)
    except (TypeError, ValueError):
        return {"ok": False, "reason": "invalid_cargo_load", "cargo_load": cargo_load}
    if capacity <= 0:
        return {"ok": False, "reason": "invalid_capacity", "cargo_load": cargo_load}
    remaining_capacity = max(0, capacity - used)
    if remaining_capacity <= 0:
        return {"ok": False, "reason": "cargo_already_full", "cargo_load": cargo_load}

    planned_total = _manual_two_city_planned_goods_total(leg)
    if planned_total <= 0 or planned_total > capacity:
        return {
            "ok": False,
            "reason": "invalid_planned_total",
            "planned_total": planned_total,
            "capacity": capacity,
            "remaining_capacity": remaining_capacity,
        }
    if planned_total != remaining_capacity:
        return {
            "ok": False,
            "reason": "planned_total_differs_from_remaining_capacity",
            "planned_total": planned_total,
            "capacity": capacity,
            "used": used,
            "remaining_capacity": remaining_capacity,
        }

    ordered_goods = _known_buy_goods_for_city(buy_city)
    order_index = {good: index for index, good in enumerate(ordered_goods)}
    missing_order = [good for good in planned_goods if good not in order_index]
    if missing_order:
        return {"ok": False, "reason": "planned_goods_not_in_trade_order", "missing_order": missing_order}
    positions = sorted(order_index[good] for good in planned_goods)
    start, end = positions[0], positions[-1]
    block_goods = ordered_goods[start : end + 1]
    if block_goods != planned_goods:
        return {
            "ok": False,
            "reason": "trade_order_differs_from_plan",
            "planned_goods": planned_goods,
            "block_goods": block_goods,
        }

    status_by_good = _manual_two_city_product_status_for_city(buy_city)
    if "purchase_candidates" in leg:
        ranked = [item["name"] for item in leg["purchase_candidates"]]
        buyable = [
            good for good in ordered_goods
            if status_by_good.get(good) not in {PRODUCT_STATUS_LOCKED, PRODUCT_STATUS_MISSING}
        ]
        if buyable != [good for good in ranked if good in buyable]:
            return {"ok": False, "reason": "unpriced_or_out_of_order_stock"}
    unsafe_before = [
        good
        for good in ordered_goods[:start]
        if status_by_good.get(good, PRODUCT_STATUS_NEVER_SCANNED)
        not in {PRODUCT_STATUS_LOCKED, PRODUCT_STATUS_MISSING}
    ]
    if unsafe_before:
        return {
            "ok": False,
            "reason": "buyable_unplanned_goods_before_block",
            "unsafe_before": unsafe_before,
            "block_goods": block_goods,
        }
    unsafe_block = [
        good
        for good in block_goods
        if status_by_good.get(good, PRODUCT_STATUS_NEVER_SCANNED) != PRODUCT_STATUS_NORMAL
    ]
    if unsafe_block:
        return {
            "ok": False,
            "reason": "planned_block_not_all_normal",
            "unsafe_block": unsafe_block,
            "block_goods": block_goods,
        }

    planned_loads = _manual_two_city_planned_goods_loads(leg)
    available_lots, available_detail = _manual_two_city_available_lots_for_leg(leg)
    missing_available = [good for good in block_goods if available_lots.get(good, 0) <= 0]
    if missing_available:
        return {
            "ok": False,
            "reason": "missing_available_lots",
            "missing_available": missing_available,
            "available_detail": available_detail,
        }
    block_tail_good = block_goods[-1]
    partial_goods = [
        good
        for good in block_goods
        if 0 < planned_loads.get(good, 0) < available_lots.get(good, 0)
    ]
    if partial_goods and partial_goods != [block_tail_good]:
        return {
            "ok": False,
            "reason": "partial_good_not_at_end",
            "partial_goods": partial_goods,
            "block_tail_good": block_tail_good,
            "planned_loads": planned_loads,
            "available_lots": available_lots,
        }
    fill_good = partial_goods[0] if partial_goods else block_tail_good
    overflow_goods = [
        good
        for good in block_goods
        if planned_loads.get(good, 0) > available_lots.get(good, 0)
    ]
    if overflow_goods:
        overflow_detail = [
            {
                "good": good,
                "planned": planned_loads.get(good, 0),
                "available": available_lots.get(good, 0),
            }
            for good in overflow_goods
        ]
        return {
            "ok": False,
            "reason": "planned_load_exceeds_available",
            "overflow_goods": overflow_goods,
            "overflow_detail": overflow_detail,
            "planned_loads": planned_loads,
            "available_lots": available_lots,
            "available_detail": available_detail,
        }
    return {
        "ok": True,
        "buy_city": buy_city,
        "planned_goods": planned_goods,
        "block_goods": block_goods,
        "fill_good": fill_good,
        "block_tail_good": block_tail_good,
        "planned_total": planned_total,
        "capacity": capacity,
        "used": used,
        "remaining_capacity": remaining_capacity,
        "cargo_load": cargo_load,
        "planned_loads": planned_loads,
        "available_lots": available_lots,
        "partial_goods": partial_goods,
        "available_detail": available_detail,
    }


def _manual_two_city_quoted_restock(state: dict[str, Any]) -> bool:
    market = (state.get("result") or {}).get("market") or {}
    limited = (state.get("buy_selection_skip_restock_quick_buy") or state.get("buy_selection_had_cargo")
               or (state.get("buy_books_current_usage") or {}).get("previously_stocked"))
    return bool(limited) and market.get("source") in {"live", "cache"}


def _manual_two_city_market_stock_plan(
    state: dict[str, Any], leg: dict[str, Any], cargo: dict[str, Any] | None,
) -> dict[str, Any] | None:
    remaining = _manual_two_city_cargo_remaining_capacity(cargo)
    if remaining is None or remaining <= 0:
        return None
    usage = _manual_two_city_buy_book_usage(state, leg)
    books = max(0, int(usage.get("used") or 0))
    lots = {
        item["name"]: min(remaining, int(item["base_lot"]) * (1 + books))
        for item in leg.get("purchase_candidates") or []
        if item.get("name") and item.get("single_profit", 0) > 0 and item.get("base_lot", 0) > 0
    }
    if not lots:
        return None
    return {
        "lots": lots,
        "restock": books,
        "initial_used": int(cargo["used"]),
        "capacity": int(cargo["capacity"]),
        "expected_load": min(remaining, sum(lots.values())),
        "unseen_goods": [],
    }


def _manual_two_city_market_load_verified(state: dict[str, Any], cargo: dict[str, Any] | None) -> bool:
    plan = state.get("buy_selection_market_stock") or {}
    loads = _manual_two_city_selected_buy_actual_loads(state)
    actual = sum(loads.values())
    # Cargo deltas prove what was selected. They cannot explain a missing row.
    covered = set(loads) | set(state.get("buy_selection_locked_goods") or [])
    covered.update(state.get("buy_selection_no_delta_goods") or [])
    return bool(
        plan and cargo and actual > 0
        and (_manual_two_city_cargo_load_full(cargo) or set(plan["lots"]) <= covered)
        and int(cargo["capacity"]) == plan["capacity"]
        and int(cargo["used"]) == plan["initial_used"] + actual
    )


def _manual_two_city_cargo_load_full(cargo_load: dict[str, Any] | None) -> bool:
    if not isinstance(cargo_load, dict):
        return False
    try:
        capacity = int(cargo_load.get("capacity") or 0)
        used = int(cargo_load.get("used") or 0)
    except (TypeError, ValueError):
        return False
    if capacity <= 0:
        return False
    return used >= capacity or used / capacity >= BUY_SELECTION_CARGO_FULL_RATIO


def _manual_two_city_cargo_remaining_capacity(cargo_load: dict[str, Any] | None) -> int | None:
    if not isinstance(cargo_load, dict):
        return None
    try:
        capacity = int(cargo_load.get("capacity") or 0)
        used = int(cargo_load.get("used") or 0)
    except (TypeError, ValueError):
        return None
    if capacity <= 0 or used < 0:
        return None
    return max(0, capacity - used)


def _manual_two_city_cargo_full_message(cargo_load: dict[str, Any] | None) -> str:
    if not _manual_two_city_cargo_load_full(cargo_load):
        return ""
    free = _manual_two_city_cargo_remaining_capacity(cargo_load)
    if free:
        return f"载量已达 {BUY_SELECTION_CARGO_FULL_RATIO:.1%} 阈值，剩余 {free} 格，跳过剩余计划商品"
    return "载量已满，跳过剩余计划商品"


def _manual_two_city_cargo_blocks_missing_goods(
    leg: dict[str, Any] | None,
    cargo_load: dict[str, Any] | None,
    missing_goods: list[str],
) -> bool:
    remaining = _manual_two_city_cargo_remaining_capacity(cargo_load)
    if remaining is None or not missing_goods:
        return False
    loads = _manual_two_city_planned_goods_loads(leg)
    candidate_loads = [
        loads[good]
        for good in missing_goods
        if good in loads and loads[good] > 0
    ]
    return bool(candidate_loads) and remaining < min(candidate_loads)


def _manual_two_city_existing_cargo_restock_loss(
    leg: dict[str, Any] | None,
    cargo_load: dict[str, Any] | None,
) -> dict[str, Any]:
    planned_total = _manual_two_city_planned_goods_total(leg)
    remaining = _manual_two_city_cargo_remaining_capacity(cargo_load)
    planned_profit = 0.0
    effective_profit = 0.0
    remaining_for_profit = max(0, int(remaining or 0))
    if isinstance(leg, dict):
        for item in leg.get("goods_detail") or []:
            if not isinstance(item, dict):
                continue
            try:
                num = max(0, int(item.get("num") or item.get("buyLot") or 0))
                profit = max(0.0, float(item.get("profit") or 0))
            except (TypeError, ValueError):
                continue
            if num <= 0 or profit <= 0:
                continue
            planned_profit += profit
            if remaining_for_profit <= 0:
                continue
            take = min(num, remaining_for_profit)
            effective_profit += profit * (take / num)
            remaining_for_profit -= take
    if planned_total <= 0 or remaining is None:
        return {
            "skip_restock": False,
            "planned_total": planned_total,
            "remaining_capacity": remaining,
            "loss_ratio": 0.0,
            "capacity_loss_ratio": 0.0,
            "planned_profit": int(round(planned_profit)),
            "effective_profit": int(round(effective_profit)),
            "threshold": PRE_BUY_SKIP_RESTOCK_LOSS_RATIO,
        }
    effective_buy_capacity = min(planned_total, max(0, remaining))
    capacity_loss_ratio = 1.0 - (effective_buy_capacity / planned_total)
    profit_loss_ratio = (
        1.0 - (effective_profit / planned_profit)
        if planned_profit > 0
        else capacity_loss_ratio
    )
    return {
        "skip_restock": profit_loss_ratio >= PRE_BUY_SKIP_RESTOCK_LOSS_RATIO,
        "planned_total": planned_total,
        "remaining_capacity": remaining,
        "effective_buy_capacity": effective_buy_capacity,
        "loss_ratio": profit_loss_ratio,
        "capacity_loss_ratio": capacity_loss_ratio,
        "planned_profit": int(round(planned_profit)),
        "effective_profit": int(round(effective_profit)),
        "threshold": PRE_BUY_SKIP_RESTOCK_LOSS_RATIO,
    }


def _manual_two_city_existing_cargo_limited_buy(state: dict[str, Any]) -> bool:
    return bool(state.get("buy_selection_limited_by_existing_cargo"))


def _manual_two_city_clear_existing_cargo_limit(state: dict[str, Any]) -> None:
    state.pop("buy_selection_limited_by_existing_cargo", None)
    state.pop("buy_selection_existing_cargo_load", None)
    state.pop("buy_selection_existing_cargo_loss", None)
    state.pop("buy_selection_skip_restock_quick_buy", None)


def _manual_two_city_selected_buy_actual_loads(state: dict[str, Any]) -> dict[str, int]:
    raw = state.get("selected_buy_goods_actual_load")
    if not isinstance(raw, dict):
        return {}
    actual_loads: dict[str, int] = {}
    for key, value in raw.items():
        good = str(key).strip()
        if not good:
            continue
        try:
            actual_loads[good] = int(value)
        except (TypeError, ValueError):
            continue
    return actual_loads


def _manual_two_city_probe_buy_page_cargo_load(
    context: Context,
    name: str,
    expected_capacity: int | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    all_texts: list[str] = []
    candidates: list[dict[str, Any]] = []
    snapshots = []
    equations = set()
    for index, roi in enumerate((BUY_PAGE_CARGO_LOAD_PROBE_ROI, BUY_PAGE_CARGO_LOAD_ROI), start=1):
        if _is_stopping(context):
            return None, all_texts
        node = f"{name}{index:03d}"
        if snapshots:
            _hit, entries, texts = _manual_two_city_ocr_entries_from_image(
                context, node, r".+", snapshots[0], roi=roi, include_score=True,
            )
        else:
            _hit, entries, texts = _manual_two_city_ocr_entries(
                context, node, r".+", roi=roi, include_score=True, snapshots=snapshots,
            )
        all_texts.extend(texts)
        if _is_stopping(context) or (not snapshots and not entries):
            return None, all_texts
        row = sorted((e for e in entries if in_exchange_cargo_row(e)),
                     key=lambda e: e.get("center_x", e.get("x", 0)))
        if row and all(trusted_entry(e, min_score=.7) for e in row):
            parts = cart_parts(row)
            equation = explicit_cart(parts, buying=True) or repeated_digit_cart(parts, buying=True)
            if equation:
                equations.add(equation)
                if len(equations) > 1:
                    return None, all_texts
        cargo_load = _manual_two_city_parse_buy_page_cargo_load(
            entries,
            roi=roi,
            expected_capacity=expected_capacity,
        )
        if cargo_load is not None:
            cargo_load = dict(cargo_load)
            cargo_load["probe_index"] = index
            candidates.append(cargo_load)
    if not candidates:
        return None, all_texts
    rank = lambda item: _manual_two_city_cargo_candidate_key(item, expected_capacity)[:3]
    if equations:
        base, delta, cap = next(iter(equations))
        if any(c["priority"] >= 3 and (c["used"], c["capacity"]) != (base + delta, cap) for c in candidates):
            return None, all_texts
    best = max(candidates, key=rank)
    if any(rank(c) == rank(best) and (c["used"], c["capacity"]) != (best["used"], best["capacity"])
           for c in candidates):
        return None, all_texts
    return best, all_texts


def _manual_two_city_probe_buy_page_cargo_load_with_retry(
    context: Context,
    name: str,
    *,
    expected_capacity: int = 0,
    minimum_used: int = 0,
    attempts: int = 4,
    delay: float = 0.4,
) -> tuple[dict[str, Any] | None, list[str], list[dict[str, Any]]]:
    all_texts: list[str] = []
    samples: list[dict[str, Any]] = []
    expected_capacity = max(0, int(expected_capacity or 0))
    minimum_used = max(0, int(minimum_used or 0))
    for attempt in range(max(1, attempts)):
        if attempt > 0 and delay > 0:
            time.sleep(delay)
        cargo_load, texts = _manual_two_city_probe_buy_page_cargo_load(
            context,
            f"{name}{attempt + 1:03d}",
            expected_capacity or None,
        )
        all_texts.extend(texts)
        if not isinstance(cargo_load, dict):
            continue
        sample = dict(cargo_load)
        sample["attempt"] = attempt + 1
        samples.append(sample)
        try:
            used = int(sample.get("used") or 0)
            capacity = int(sample.get("capacity") or 0)
        except (TypeError, ValueError):
            continue
        capacity_matches = expected_capacity <= 0 or capacity == expected_capacity
        if capacity_matches and used >= minimum_used:
            return sample, list(dict.fromkeys(all_texts)), samples
    matching_samples = [item for item in samples if not expected_capacity or item["capacity"] == expected_capacity]
    if not matching_samples:
        return None, list(dict.fromkeys(all_texts)), samples
    best = max(
        matching_samples,
        key=lambda item: (
            int(item.get("priority") or 0),
            int(item.get("used") or 0),
        ),
    )
    return best, list(dict.fromkeys(all_texts)), samples


def _known_buy_goods_for_city(city_name: Any) -> list[str]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return []
    return _all_buy_goods_by_city().get(city, [])


def _known_buy_lots_for_city(city_name: Any) -> dict[str, int]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return {}
    return dict(_all_buy_lots_by_city().get(city, {}))


def _manual_two_city_product_status_by_city_for_account(account: dict[str, Any]) -> dict[str, dict[str, str]]:
    trade = account.get("trade") if isinstance(account.get("trade"), dict) else {}
    planner = account.get("planner") if isinstance(account.get("planner"), dict) else {}
    return _merge_product_status_by_city(
        trade.get("product_status_by_city"),
        planner.get("product_status_by_city"),
        trade.get("product_unlock_status_by_city"),
        planner.get("product_unlock_status_by_city"),
        include_defaults=True,
    )


def _manual_two_city_persist_account_product_status_defaults(path: Path, account: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(account, dict) or not account:
        return account if isinstance(account, dict) else {}
    trade = account.setdefault("trade", {})
    if not isinstance(trade, dict):
        trade = {}
        account["trade"] = trade
    planner = account.setdefault("planner", {})
    if not isinstance(planner, dict):
        planner = {}
        account["planner"] = planner
    status_by_city = _manual_two_city_product_status_by_city_for_account(account)
    locked_only = _locked_product_status_by_city(status_by_city)
    if (
        trade.get("product_status_by_city") == status_by_city
        and planner.get("product_status_by_city") == status_by_city
        and trade.get("product_unlock_status_by_city") == locked_only
        and planner.get("product_unlock_status_by_city") == locked_only
    ):
        return account
    trade["product_status_by_city"] = copy.deepcopy(status_by_city)
    trade["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    planner["product_status_by_city"] = copy.deepcopy(status_by_city)
    planner["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    completed_parts = set(account.get("completed_parts") or [])
    completed_parts.add("read_product_status")
    account["completed_parts"] = sorted(completed_parts)
    account["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    account.setdefault("_source", {})["product_status_migrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(account, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass
    return account


def _manual_two_city_product_status_for_city(city_name: Any) -> dict[str, str]:
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    account = _manual_two_city_load_account_config_for_result(result)[1]
    city = normalize_city_name(str(city_name or "").strip())
    return (_manual_two_city_product_status_by_city_for_account(account).get(city) or {}) if city else {}


def _manual_two_city_city_trade_data_for_account(account: dict[str, Any]) -> tuple[
    dict[str, float],
    dict[str, dict[str, int]],
    dict[str, dict[str, Any]],
]:
    trade = account.get("trade") if isinstance(account.get("trade"), dict) else {}
    planner = account.get("planner") if isinstance(account.get("planner"), dict) else {}
    return (
        _city_tax_rate_by_city(
            trade.get("city_tax_rate_by_city"),
            planner.get("city_tax_rate_by_city"),
        ),
        _product_buy_lot_by_city(
            trade.get("product_buy_lot_by_city"),
            planner.get("product_buy_lot_by_city"),
        ),
        _city_trade_read_meta_by_city(
            trade.get("city_trade_read"),
            planner.get("city_trade_read"),
            account.get("city_trade_read"),
        ),
    )


def _manual_two_city_required_buy_lot_goods(
    city_name: Any,
    status_by_good: dict[str, Any] | None = None,
) -> list[str]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return []
    status = (
        {
            str(good): _normalize_product_status(value)
            for good, value in (status_by_good or {}).items()
            if str(good).strip()
        }
        if isinstance(status_by_good, dict)
        else _manual_two_city_product_status_for_city(city)
    )
    return [
        good
        for good in _known_buy_goods_for_city(city)
        if status.get(good, PRODUCT_STATUS_NEVER_SCANNED) == PRODUCT_STATUS_NORMAL
    ]


def _manual_two_city_city_trade_completion(
    city_name: Any,
    *,
    status_by_good: dict[str, Any] | None = None,
    product_buy_lots: dict[str, Any] | None = None,
    city_tax_rate: Any = None,
    require_observed_buy_lots: bool = False,
) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return {"complete": False, "reason": "missing_city"}
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    _path, account, _uid, _has_context = _manual_two_city_known_account_context(result)
    tax_rates, saved_lots, _meta_by_city = _manual_two_city_city_trade_data_for_account(account)
    observed_lots = _product_buy_lot_by_city({city: product_buy_lots or {}}).get(city, {})
    effective_lots = dict(saved_lots.get(city) or {})
    effective_lots.update(observed_lots)
    effective_tax_rate = _city_tax_rate_by_city({city: city_tax_rate}).get(city)
    if effective_tax_rate is None:
        effective_tax_rate = tax_rates.get(city)
    required_goods = _manual_two_city_required_buy_lot_goods(city, status_by_good)
    missing_observed_buy_lots = [good for good in required_goods if good not in observed_lots]
    missing_effective_buy_lots = [good for good in required_goods if good not in effective_lots]
    missing_buy_lots = missing_observed_buy_lots if require_observed_buy_lots else missing_effective_buy_lots
    saved_fallback_buy_lots = [
        good
        for good in missing_observed_buy_lots
        if good in (saved_lots.get(city) or {})
    ]
    missing_tax_rate = effective_tax_rate is None
    return {
        "complete": not missing_tax_rate and not missing_buy_lots,
        "city": city,
        "required_buy_lot_goods": required_goods,
        "missing_buy_lot_goods": missing_buy_lots,
        "missing_observed_buy_lot_goods": missing_observed_buy_lots,
        "missing_effective_buy_lot_goods": missing_effective_buy_lots,
        "saved_fallback_buy_lot_goods": saved_fallback_buy_lots,
        "require_observed_buy_lots": require_observed_buy_lots,
        "observed_product_buy_lots": observed_lots,
        "saved_product_buy_lots": saved_lots.get(city) or {},
        "effective_product_buy_lots": {
            good: effective_lots[good]
            for good in required_goods
            if good in effective_lots
        },
        "missing_tax_rate": missing_tax_rate,
        "observed_city_tax_rate": _city_tax_rate_by_city({city: city_tax_rate}).get(city),
        "saved_city_tax_rate": tax_rates.get(city),
        "effective_city_tax_rate": effective_tax_rate,
    }


def _manual_two_city_city_trade_read_status(city_name: Any) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    state = _manual_two_city_state()
    mode = _manual_two_city_account_read_mode(state.get("account_profile_read_mode"))
    interval = _manual_two_city_smart_scan_interval(state.get("account_profile_smart_scan_interval"))
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account, uid, has_context = _manual_two_city_known_account_context(result)
    if not city:
        return {"due": False, "reason": "missing_city", "mode": mode, "interval": interval}
    if mode == MANUAL_TWO_CITY_ACCOUNT_READ_NONE:
        return {
            "due": False,
            "reason": "mode_none",
            "city": city,
            "mode": mode,
            "interval": interval,
            "uid": uid,
            "account_config": str(path),
        }
    if not has_context:
        return {
            "due": False,
            "reason": "missing_account_config",
            "city": city,
            "mode": mode,
            "interval": interval,
            "uid": uid,
            "account_config": str(path),
        }
    _tax_rates, _lots, meta_by_city = _manual_two_city_city_trade_data_for_account(account)
    meta = meta_by_city.get(city) or {}
    if mode == MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
        return {
            "due": True,
            "reason": "full_read_mode",
            "city": city,
            "mode": mode,
            "interval": interval,
            "uid": uid,
            "account_config": str(path),
            "last_read_date": meta.get("last_read_date"),
        }
    completion = _manual_two_city_city_trade_completion(city)
    if not completion.get("complete"):
        missing_lots = completion.get("missing_buy_lot_goods") or []
        missing_tax = bool(completion.get("missing_tax_rate"))
        if missing_tax and missing_lots:
            reason = "missing_city_tax_rate_and_product_buy_lots"
        elif missing_tax:
            reason = "missing_city_tax_rate"
        else:
            reason = "missing_product_buy_lots"
        return {
            "due": True,
            "reason": reason,
            "city": city,
            "mode": mode,
            "interval": interval,
            "uid": uid,
            "account_config": str(path),
            "last_read_date": meta.get("last_read_date"),
            "missing_tax_rate": missing_tax,
            "missing_buy_lot_goods": missing_lots,
            "required_buy_lot_goods": completion.get("required_buy_lot_goods") or [],
            "saved_product_buy_lots": completion.get("saved_product_buy_lots") or {},
            "saved_city_tax_rate": completion.get("saved_city_tax_rate"),
        }
    # Old builds assigned icon quantities to unobserved rows by catalogue
    # position. The planner rejects an inconsistent count, but the smart
    # scanner also needs to invalidate the observation, even on the same day.
    required = set(completion.get("required_buy_lot_goods") or [])
    if required and (set(_lots.get(city) or {}) != required or meta.get("product_buy_lot_count") != len(required)):
        return {"due": True, "reason": "inconsistent_saved_product_rows", "city": city,
                "mode": mode, "interval": interval, "uid": uid, "account_config": str(path)}
    last_date = _parse_profile_read_date(
        meta.get("last_smart_scan_date")
        or meta.get("last_smart_scan_at")
        or meta.get("last_read_date")
        or meta.get("last_read_at")
    )
    if last_date is None:
        return {
            "due": True,
            "reason": "missing_last_city_trade_read_date",
            "city": city,
            "mode": mode,
            "interval": interval,
            "uid": uid,
            "account_config": str(path),
        }
    today = date.today()
    next_date = _manual_two_city_smart_scan_next_date(last_date, interval)
    # Older builds could accept an extra trailing digit on a single OCR pass.
    # Recheck a large cached lot, but never replace it solely on model distance.
    if today < next_date:
        expected = _manual_two_city_calculated_buy_lots_for_city(city, result)
        if any(value > PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO * expected.get(good, 0) > 0
               for good, value in (_lots.get(city) or {}).items()):
            return {"due": True, "reason": "verify_large_saved_lot", "city": city,
                    "mode": mode, "interval": interval, "uid": uid, "account_config": str(path)}
    return {
        "due": today >= next_date,
        "reason": "interval_elapsed" if today >= next_date else "interval_not_elapsed",
        "city": city,
        "mode": mode,
        "interval": interval,
        "uid": uid,
        "account_config": str(path),
        "last_read_date": last_date.isoformat(),
        "next_read_date": next_date.isoformat(),
        "today": today.isoformat(),
    }


PRODUCT_STATUS_LABELS = {
    PRODUCT_STATUS_NORMAL: "正常",
    PRODUCT_STATUS_LOCKED: "未解锁",
    PRODUCT_STATUS_MISSING: "未扫描到",
    PRODUCT_STATUS_NEVER_SCANNED: "未扫描过",
}


def _latest_account_config() -> tuple[Path | None, dict[str, Any]]:
    accounts_dir = PROJECT_ROOT / "config" / "accounts"
    if not accounts_dir.exists():
        return None, {}
    candidates = [
        path
        for path in accounts_dir.glob("*.json")
        if path.is_file() and _is_real_account_config_path(path)
    ]
    if not candidates:
        candidates = [
            path
            for path in accounts_dir.glob("*.json")
            if path.is_file() and _is_real_account_config_path(path)
        ]
    if not candidates:
        return None, {}
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return path, {}
    account = payload if isinstance(payload, dict) else {}
    if account:
        account = _manual_two_city_persist_account_product_status_defaults(path, account)
    return path, account


def _product_status_counts(status_by_city: dict[str, dict[str, str]]) -> dict[str, int]:
    counts = {status: 0 for status in PRODUCT_STATUSES}
    for goods in status_by_city.values():
        for status in goods.values():
            counts[_normalize_product_status(status)] = counts.get(_normalize_product_status(status), 0) + 1
    return counts


def _product_status_city_summary(status_by_city: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for city, goods in status_by_city.items():
        counts = {status: 0 for status in PRODUCT_STATUSES}
        for status in goods.values():
            counts[_normalize_product_status(status)] = counts.get(_normalize_product_status(status), 0) + 1
        summary.append(
            {
                "city": city,
                "total": len(goods),
                "normal": counts.get(PRODUCT_STATUS_NORMAL, 0),
                "locked": counts.get(PRODUCT_STATUS_LOCKED, 0),
                "missing": counts.get(PRODUCT_STATUS_MISSING, 0),
                "never_scanned": counts.get(PRODUCT_STATUS_NEVER_SCANNED, 0),
                "abnormal": (
                    counts.get(PRODUCT_STATUS_LOCKED, 0)
                    + counts.get(PRODUCT_STATUS_MISSING, 0)
                    + counts.get(PRODUCT_STATUS_NEVER_SCANNED, 0)
                ),
            }
        )
    return sorted(summary, key=lambda item: (-int(item["abnormal"]), str(item["city"])))


def _write_product_status_report(
    account_path: Path,
    account: dict[str, Any],
    *,
    operation: str,
    changed_count: int = 0,
    city_filter: str = "",
) -> dict[str, Any]:
    uid = _safe_account_uid(account.get("uid") or account_path.stem)
    status_by_city = _manual_two_city_product_status_by_city_for_account(account)
    counts = _product_status_counts(status_by_city)
    city_summary = _product_status_city_summary(status_by_city)
    markdown_path = account_path.with_name(f"{account_path.stem}.product_status_report.md")
    json_path = account_path.with_name(f"{account_path.stem}.product_status_report.json")
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 商品状态报告",
        "",
        f"- UID: {uid}",
        f"- 配置文件: {account_path}",
        f"- 生成时间: {generated_at}",
        f"- 操作: {operation}",
        f"- 本次修改: {changed_count}",
    ]
    if city_filter:
        lines.append(f"- 城市筛选: {city_filter}")
    lines.extend(
        [
            "",
            "## 汇总",
            "",
            "| 状态 | 数量 |",
            "| --- | ---: |",
            f"| 正常 | {counts.get(PRODUCT_STATUS_NORMAL, 0)} |",
            f"| 未解锁 | {counts.get(PRODUCT_STATUS_LOCKED, 0)} |",
            f"| 未扫描到 | {counts.get(PRODUCT_STATUS_MISSING, 0)} |",
            f"| 未扫描过 | {counts.get(PRODUCT_STATUS_NEVER_SCANNED, 0)} |",
            "",
            "## 城市概览",
            "",
            "| 城市 | 正常 | 未解锁 | 未扫描到 | 未扫描过 | 总数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in city_summary:
        lines.append(
            f"| {item['city']} | {item['normal']} | {item['locked']} | "
            f"{item['missing']} | {item['never_scanned']} | {item['total']} |"
        )

    lines.extend(["", "## 异常明细", ""])
    for city, goods in status_by_city.items():
        abnormal = {
            PRODUCT_STATUS_LOCKED: [],
            PRODUCT_STATUS_MISSING: [],
            PRODUCT_STATUS_NEVER_SCANNED: [],
        }
        for good, status in goods.items():
            normalized = _normalize_product_status(status)
            if normalized in abnormal:
                abnormal[normalized].append(good)
        if not any(abnormal.values()):
            continue
        lines.append(f"### {city}")
        for status in (PRODUCT_STATUS_LOCKED, PRODUCT_STATUS_MISSING, PRODUCT_STATUS_NEVER_SCANNED):
            goods_text = "、".join(abnormal[status]) if abnormal[status] else "-"
            lines.append(f"- {PRODUCT_STATUS_LABELS[status]}: {goods_text}")
        lines.append("")

    payload = {
        "uid": uid,
        "account_config": str(account_path),
        "generated_at": generated_at,
        "operation": operation,
        "changed_count": changed_count,
        "city_filter": city_filter,
        "counts": counts,
        "city_summary": city_summary,
        "status_by_city": status_by_city,
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
    }
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload


def _manual_two_city_configured_locked_goods(city_name: Any) -> list[str]:
    city = normalize_city_name(str(city_name or "").strip())
    city_status = _manual_two_city_product_status_for_city(city)
    known = set(_known_buy_goods_for_city(city))
    goods = [
        str(good)
        for good, status in city_status.items()
        if status in PRODUCT_PLANNER_BLOCKED_STATUSES
    ]
    return sorted(goods, key=lambda good: (good not in known, good))


def _manual_two_city_load_account_config_for_result(result: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any]]:
    current_result = result if isinstance(result, dict) else {}
    expected_uid = _safe_account_uid(current_result.get("uid") or _PROFILE_UID)
    identity_state = _MANUAL_TWO_CITY_STATE or {}
    if identity_state.get("account_identity_confirmed"):
        expected_uid = _safe_account_uid(identity_state.get("account_identity_uid"))
    account_path_text = str(current_result.get("account_config") or "").strip()
    if account_path_text:
        account_path = Path(account_path_text)
        if _is_real_account_config_path(account_path):
            try:
                account = json.loads(account_path.read_text(encoding="utf-8"))
                if (
                    isinstance(account, dict)
                    and account
                    and expected_uid != "unknown"
                    and _safe_account_uid(account.get("uid")) == expected_uid
                    and _safe_account_uid(account_path.stem) == expected_uid
                ):
                    return account_path, _manual_two_city_persist_account_product_status_defaults(account_path, account)
            except (OSError, json.JSONDecodeError):
                pass
    uid = expected_uid
    path = _account_config_path(uid)
    account = _load_account_config(uid)
    if account and _safe_account_uid(account.get("uid")) != uid:
        account = {}
    if account:
        account = _manual_two_city_persist_account_product_status_defaults(path, account)
    return path, account


def _manual_two_city_known_account_context(result: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any], str, bool]:
    current_result = result if isinstance(result, dict) else {}
    path, account = _manual_two_city_load_account_config_for_result(current_result)
    account_uid = account.get("uid") if isinstance(account, dict) else None
    uid = _safe_account_uid(account_uid or current_result.get("uid") or _PROFILE_UID or path.stem)
    has_context = bool(account) and uid != "unknown" and _is_real_account_config_path(path)
    return path, account, uid, has_context


def _manual_two_city_update_city_unlock_status(
    city_name: Any,
    status: str,
    *,
    texts: list[str] | None = None,
    reason: str,
) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    normalized_status = str(status or "").strip().lower()
    if not city or normalized_status not in {"available", "unavailable", "unknown"}:
        return {"changed": False, "reason": "invalid_city_or_status", "city": city, "status": normalized_status}

    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account, uid, has_context = _manual_two_city_known_account_context(result)
    if not has_context:
        return {
            "changed": False,
            "reason": "missing_account_config",
            "city": city,
            "status": normalized_status,
            "uid": uid,
            "account_config": str(path),
        }

    profile = _profile_result_from_account_config(account)
    probes = _city_unlock_probe_map(profile.get("city_unlock_probe"))
    previous_probe = copy.deepcopy(probes.get(city) or {})
    probes[city] = {
        "status": normalized_status,
        "texts": [str(text) for text in (texts or []) if str(text).strip()][:40],
        "observed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": reason,
    }

    city_lists = {
        "available": {
            normalize_city_name(str(item or "").strip())
            for item in (profile.get("available_cities") or [])
            if normalize_city_name(str(item or "").strip())
        },
        "unavailable": {
            normalize_city_name(str(item or "").strip())
            for item in (profile.get("unavailable_cities") or [])
            if normalize_city_name(str(item or "").strip())
        },
        "unknown": {
            normalize_city_name(str(item or "").strip())
            for item in (profile.get("unknown_cities") or [])
            if normalize_city_name(str(item or "").strip())
        },
    }
    for values in city_lists.values():
        values.discard(city)
    city_lists[normalized_status].add(city)
    profile["available_cities"] = sorted(city_lists["available"])
    profile["unavailable_cities"] = sorted(city_lists["unavailable"])
    profile["unknown_cities"] = sorted(city_lists["unknown"])
    profile["city_unlock_probe"] = probes
    profile["uid"] = uid
    completed_parts = set(profile.get("completed_parts") or [])
    completed_parts.add("read_unavailable_cities")
    profile["completed_parts"] = sorted(completed_parts)
    account_path = _save_unified_account_profile(profile, task_entry=task_entry)

    result["available_cities"] = list(profile["available_cities"])
    result["unavailable_cities"] = list(profile["unavailable_cities"])
    result["unknown_cities"] = list(profile["unknown_cities"])
    result["city_unlock_probe"] = copy.deepcopy(probes)
    result["account_config"] = account_path
    state["result"] = result
    changed = previous_probe.get("status") != normalized_status or city not in city_lists[normalized_status]
    return {
        "changed": changed,
        "city": city,
        "status": normalized_status,
        "uid": uid,
        "reason": reason,
        "account_config": account_path,
        "previous_probe": previous_probe,
    }


def _manual_two_city_drop_changed_row_lots(
    account: dict[str, Any], city: str, previous: dict[str, str], current: dict[str, str],
) -> None:
    # A formerly locked/missing good can become available midway through a
    # scan. Never let an old orphan quantity acquire a valid name this way.
    changed = {name for name, status in current.items() if previous.get(name) != status}
    if not changed:
        return
    for data in (account["trade"], account["planner"], account):
        by_city = data.get("product_buy_lot_by_city")
        lots = by_city.get(city) if isinstance(by_city, dict) else None
        if isinstance(lots, dict):
            for good in changed:
                lots.pop(good, None)
        metadata = data.get("city_trade_read")
        meta = metadata.get(city) if isinstance(metadata, dict) else None
        if isinstance(meta, dict):
            meta.pop("product_buy_lot_count", None)


def _manual_two_city_update_product_status(
    city_name: Any,
    good_name: Any,
    status: Any,
    *,
    reason: str,
) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    good = str(good_name or "").strip()
    product_status = _normalize_product_status(status)
    if not city or not good:
        return {"changed": False, "reason": "missing_city_or_good"}
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account = _manual_two_city_load_account_config_for_result(result)
    uid = _safe_account_uid(account.get("uid") or result.get("uid") or _PROFILE_UID)
    if not account:
        return {"changed": False, "reason": "missing_account_config", "uid": uid}

    trade = account.setdefault("trade", {})
    if not isinstance(trade, dict):
        trade = {}
        account["trade"] = trade
    planner = account.setdefault("planner", {})
    if not isinstance(planner, dict):
        planner = {}
        account["planner"] = planner

    status_by_city = _manual_two_city_product_status_by_city_for_account(account)
    before = copy.deepcopy(status_by_city)
    city_status = status_by_city.setdefault(city, {})
    city_status[good] = product_status

    status_by_city = _complete_product_status_by_city(status_by_city)
    locked_only = _locked_product_status_by_city(status_by_city)
    changed = status_by_city != _complete_product_status_by_city(before)
    if not changed:
        return {
            "changed": False,
            "city": city,
            "good": good,
            "status": product_status,
            "reason": reason,
        }

    _manual_two_city_drop_changed_row_lots(account, city, before.get(city, {}), {good: product_status})
    trade["product_status_by_city"] = copy.deepcopy(status_by_city)
    trade["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    planner["product_status_by_city"] = copy.deepcopy(status_by_city)
    planner["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    completed_parts = set(account.get("completed_parts") or [])
    completed_parts.add("read_product_status")
    account["completed_parts"] = sorted(completed_parts)
    account["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    account.setdefault("_source", {})["last_task_entry"] = _manual_two_city_current_task_entry()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(account, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    state_text = {
        PRODUCT_STATUS_NORMAL: "正常/已出现",
        PRODUCT_STATUS_LOCKED: "未解锁",
        PRODUCT_STATUS_MISSING: "已扫描但未出现",
        PRODUCT_STATUS_NEVER_SCANNED: "未扫描过",
    }.get(product_status, product_status)
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        f"交易品配置更新：{city}/{good} -> {state_text}（{reason}）。",
        level="info" if product_status == PRODUCT_STATUS_NORMAL else "warning",
        event="manual_two_city_product_status_updated",
        data={
            "uid": uid,
            "city": city,
            "good": good,
            "status": product_status,
            "reason": reason,
            "account_config": str(path),
            "product_status_by_city": status_by_city,
            "product_unlock_status_by_city": locked_only,
        },
    )
    state["product_status_changed"] = True
    return {
        "changed": True,
        "uid": uid,
        "city": city,
        "good": good,
        "status": product_status,
        "account_config": str(path),
    }


def _manual_two_city_update_product_unlock_state(
    city_name: Any,
    good_name: Any,
    unlocked: bool,
    *,
    reason: str,
) -> dict[str, Any]:
    return _manual_two_city_update_product_status(
        city_name,
        good_name,
        PRODUCT_STATUS_NORMAL if unlocked else PRODUCT_STATUS_LOCKED,
        reason=reason,
    )


def _manual_two_city_update_city_product_statuses(
    city_name: Any,
    statuses: dict[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    updates = {
        str(good or "").strip(): _normalize_product_status(status)
        for good, status in (statuses or {}).items()
        if str(good or "").strip()
    }
    if not city or not updates:
        return {"changed": False, "reason": "missing_city_or_statuses"}
    state = _manual_two_city_state()
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account = _manual_two_city_load_account_config_for_result(result)
    uid = _safe_account_uid(account.get("uid") or result.get("uid") or _PROFILE_UID)
    if not account:
        return {"changed": False, "reason": "missing_account_config", "uid": uid}

    trade = account.setdefault("trade", {})
    if not isinstance(trade, dict):
        trade = {}
        account["trade"] = trade
    planner = account.setdefault("planner", {})
    if not isinstance(planner, dict):
        planner = {}
        account["planner"] = planner

    status_by_city = _manual_two_city_product_status_by_city_for_account(account)
    before = copy.deepcopy(status_by_city)
    city_status = status_by_city.setdefault(city, {})
    city_status.update(updates)
    status_by_city = _complete_product_status_by_city(status_by_city)
    locked_only = _locked_product_status_by_city(status_by_city)
    changed = status_by_city != _complete_product_status_by_city(before)
    if not changed:
        return {"changed": False, "city": city, "updates": updates, "reason": reason}

    _manual_two_city_drop_changed_row_lots(account, city, before.get(city, {}), updates)
    trade["product_status_by_city"] = copy.deepcopy(status_by_city)
    trade["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    planner["product_status_by_city"] = copy.deepcopy(status_by_city)
    planner["product_unlock_status_by_city"] = copy.deepcopy(locked_only)
    completed_parts = set(account.get("completed_parts") or [])
    completed_parts.add("read_product_status")
    account["completed_parts"] = sorted(completed_parts)
    account["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    account.setdefault("_source", {})["last_task_entry"] = _manual_two_city_current_task_entry()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(account, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    counts = {
        status: sum(1 for value in updates.values() if value == status)
        for status in PRODUCT_STATUSES
    }
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        (
            f"交易品配置更新：{city} 扫描写入 {len(updates)} 个，"
            f"正常 {counts.get(PRODUCT_STATUS_NORMAL, 0)}，"
            f"未解锁 {counts.get(PRODUCT_STATUS_LOCKED, 0)}，"
            f"未出现 {counts.get(PRODUCT_STATUS_MISSING, 0)}。"
        ),
        level="warning" if counts.get(PRODUCT_STATUS_LOCKED, 0) or counts.get(PRODUCT_STATUS_MISSING, 0) else "info",
        event="manual_two_city_city_product_statuses_updated",
        data={
            "uid": uid,
            "city": city,
            "updates": updates,
            "reason": reason,
            "account_config": str(path),
            "counts": counts,
            "product_unlock_status_by_city": locked_only,
        },
    )
    state["product_status_changed"] = True
    return {
        "changed": True,
        "uid": uid,
        "city": city,
        "updates": updates,
        "account_config": str(path),
        "counts": counts,
    }


def _manual_two_city_update_city_trade_observation(
    city_name: Any,
    *,
    product_buy_lots: dict[str, Any] | None = None,
    city_tax_rate: Any = None,
    mark_read: bool = False,
    invalidate_lots: tuple[str, ...] = (),
    reason: str,
) -> dict[str, Any]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return {"changed": False, "reason": "missing_city"}
    lots_update = _product_buy_lot_by_city({city: product_buy_lots or {}}).get(city, {})
    tax_update = _city_tax_rate_by_city({city: city_tax_rate}).get(city) if city_tax_rate is not None else None
    if not lots_update and tax_update is None and not mark_read and not invalidate_lots:
        return {"changed": False, "city": city, "reason": "no_trade_observation"}

    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    path, account = _manual_two_city_load_account_config_for_result(result)
    uid = _safe_account_uid(account.get("uid") or result.get("uid") or _PROFILE_UID)
    if not account:
        return {"changed": False, "reason": "missing_account_config", "uid": uid, "city": city}

    trade = account.setdefault("trade", {})
    if not isinstance(trade, dict):
        trade = {}
        account["trade"] = trade
    planner = account.setdefault("planner", {})
    if not isinstance(planner, dict):
        planner = {}
        account["planner"] = planner

    tax_rates, buy_lots, read_meta = _manual_two_city_city_trade_data_for_account(account)
    before = {
        "city_tax_rate_by_city": copy.deepcopy(tax_rates),
        "product_buy_lot_by_city": copy.deepcopy(buy_lots),
        "city_trade_read": copy.deepcopy(read_meta),
    }
    if tax_update is not None:
        tax_rates[city] = tax_update
    if mark_read:
        # A complete scan replaces this city. Merging would retain historical
        # quantities for missing/locked rows, ready to reappear on unlock.
        buy_lots[city] = dict(lots_update)
    elif lots_update or invalidate_lots:
        city_lots = buy_lots.setdefault(city, {})
        for good in invalidate_lots:
            city_lots.pop(good, None)
        city_lots.update(lots_update)
        if city in read_meta:
            # A partial refresh may reuse an older row. Do not let an old
            # full-scan count certify a mixture of different observations.
            read_meta[city].pop("product_buy_lot_count", None)
    if mark_read:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        today = date.today().isoformat()
        mode = _manual_two_city_account_read_mode(state.get("account_profile_read_mode"))
        interval = _manual_two_city_smart_scan_interval(state.get("account_profile_smart_scan_interval"))
        city_meta = read_meta.setdefault(city, {})
        city_meta.update(
            {
                "last_read_at": now,
                "last_read_date": today,
                "last_read_mode": mode,
                "smart_scan_interval": interval,
                "tax_rate_read": tax_update is not None,
                "product_buy_lot_count": len(lots_update),
                "reason": reason,
            }
        )
        if mode == MANUAL_TWO_CITY_ACCOUNT_READ_SMART:
            city_meta["last_smart_scan_at"] = now
            city_meta["last_smart_scan_date"] = today
        elif mode == MANUAL_TWO_CITY_ACCOUNT_READ_FULL:
            city_meta["last_full_read_at"] = now
            city_meta["last_full_read_date"] = today

    tax_rates = _city_tax_rate_by_city(tax_rates)
    buy_lots = _product_buy_lot_by_city(buy_lots)
    read_meta = _city_trade_read_meta_by_city(read_meta)
    after = {
        "city_tax_rate_by_city": tax_rates,
        "product_buy_lot_by_city": buy_lots,
        "city_trade_read": read_meta,
    }
    changed = after != before
    if not changed:
        return {
            "changed": False,
            "city": city,
            "reason": reason,
            "city_tax_rate": tax_update,
            "product_buy_lots": lots_update,
        }

    trade["city_tax_rate_by_city"] = copy.deepcopy(tax_rates)
    trade["product_buy_lot_by_city"] = copy.deepcopy(buy_lots)
    trade["city_trade_read"] = copy.deepcopy(read_meta)
    planner["city_tax_rate_by_city"] = copy.deepcopy(tax_rates)
    planner["product_buy_lot_by_city"] = copy.deepcopy(buy_lots)
    planner["city_trade_read"] = copy.deepcopy(read_meta)
    # Older profiles can also carry a top-level duplicate which takes
    # precedence on read. Keep this city's timestamp and count consistent.
    legacy = account.get("city_trade_read")
    if isinstance(legacy, dict) and city in legacy:
        legacy[city] = copy.deepcopy(read_meta.get(city, {}))
    completed_parts = set(account.get("completed_parts") or [])
    completed_parts.add("read_city_trade")
    account["completed_parts"] = sorted(completed_parts)
    account["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    account.setdefault("_source", {})["last_task_entry"] = task_entry

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(account, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    _append_user_log(
        task_entry,
        (
            f"城市交易数据更新：{city} 税率 "
            f"{tax_update * 100:.1f}%" if tax_update is not None else f"城市交易数据更新：{city} 税率未识别"
        )
        + f"，商品可购入量 {len(lots_update)} 个（{reason}）。",
        run_id=str(state.get("run_id") or ""),
        level="info" if tax_update is not None and lots_update else "warning",
        event="manual_two_city_city_trade_observation_updated",
        data={
            "uid": uid,
            "city": city,
            "city_tax_rate": tax_update,
            "product_buy_lots": lots_update,
            "mark_read": mark_read,
            "invalidated_lots": list(invalidate_lots),
            "reason": reason,
            "account_config": str(path),
            "city_trade_read": read_meta.get(city, {}),
        },
    )
    state["city_trade_observation_changed"] = True
    return {
        "changed": True,
        "uid": uid,
        "city": city,
        "city_tax_rate": tax_update,
        "product_buy_lots": lots_update,
        "account_config": str(path),
    }


def _manual_two_city_product_scan_plan_options(result: dict[str, Any]) -> RoutePlanOptions:
    current_result = result if isinstance(result, dict) else {}
    try:
        _path, account = _manual_two_city_load_account_config_for_result(current_result)
    except Exception:
        account = {}
    if not account and current_result.get("used_default_account_config"):
        account = build_default_account_config(str(current_result.get("uid") or ""))
    account_result = _profile_result_from_account_config(account) if isinstance(account, dict) else {}
    merged_result = copy.deepcopy(account_result)
    for key, value in current_result.items():
        merged_result[key] = copy.deepcopy(value)
    overrides = _planner_overrides(merged_result)
    verified_lots = _complete_product_buy_lot_by_city(account or {})
    return RoutePlanOptions(
        max_goods_num=overrides.get("max_goods_num"),
        prestige_by_city=overrides.get("prestige_by_city"),
        roles=overrides.get("roles"),
        use_default_roles=False,
        product_unlock_status_by_city=overrides.get("product_unlock_status_by_city"),
        city_tax_rate_by_city=overrides.get("city_tax_rate_by_city"),
        product_buy_lot_by_city=verified_lots,
        verified_buy_lot_cities=frozenset(verified_lots),
        events=overrides.get("events"),
        use_columba_onegraph=True,
    )


def _manual_two_city_positive_int(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def _manual_two_city_calculated_buy_lots_for_city(
    city_name: Any,
    result: dict[str, Any] | None = None,
) -> dict[str, int]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return {}
    known_goods = _known_buy_goods_for_city(city)
    if not known_goods:
        return {}
    current_result = result if isinstance(result, dict) else {}
    if not current_result:
        state = _manual_two_city_state()
        current_result = state.get("result") if isinstance(state.get("result"), dict) else {}
    try:
        trade_data = load_columba_trade_data()
    except Exception:
        return _known_buy_lots_for_city(city)
    products = {
        str(product.get("name") or ""): product
        for product in (trade_data.get("products") or [])
        if isinstance(product, dict) and str(product.get("name") or "").strip()
    }
    options = _manual_two_city_product_scan_plan_options(current_result)
    calculated_lots: dict[str, int] = {}
    for good in known_goods:
        product = products.get(good)
        if not product:
            continue
        calculated = calculate_product_buy_lot(trade_data, product, city, options)
        lot = _manual_two_city_positive_int(calculated)
        if lot > 0:
            calculated_lots[good] = lot
    return calculated_lots or _known_buy_lots_for_city(city)


def _manual_two_city_product_scan_buy_lot_trusted(observed: Any, expected_lot: Any) -> bool:
    return product_buy_lot_trusted(
        _manual_two_city_positive_int(observed), _manual_two_city_positive_int(expected_lot),
    )


def _manual_two_city_product_scan_buy_lot_plausible(observed: Any, expected_lot: Any) -> bool:
    observed_lot = _manual_two_city_positive_int(observed)
    if not _manual_two_city_product_scan_observed_buy_lot_acceptable(observed_lot):
        return False
    expected = _manual_two_city_positive_int(expected_lot)
    if expected <= 0:
        return True
    min_plausible = int(math.floor(expected * PRODUCT_SCAN_BUY_LOT_MIN_TRUST_RATIO))
    return min_plausible <= 0 or observed_lot > min_plausible


def _manual_two_city_product_scan_observed_buy_lot_acceptable(observed: Any) -> bool:
    observed_lot = _manual_two_city_positive_int(observed)
    return 0 < observed_lot <= PRODUCT_SCAN_OBSERVED_BUY_LOT_MAX


def _manual_two_city_select_product_lot_candidates(
    candidates: list[dict[str, Any]],
    expected_lot: Any,
    *,
    allow_single_expected: bool = False,
) -> dict[str, Any]:
    expected = _manual_two_city_positive_int(expected_lot)
    grouped: dict[int, dict[str, Any]] = {}
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        value = _manual_two_city_positive_int(candidate.get("value"))
        if not _manual_two_city_product_scan_observed_buy_lot_acceptable(value):
            continue
        source = str(candidate.get("source") or f"candidate:{index}").strip() or f"candidate:{index}"
        group = grouped.setdefault(
            value,
            {
                "value": value,
                "sources": [],
                "expected_trusted": _manual_two_city_product_scan_buy_lot_trusted(value, expected),
            },
        )
        if source not in group["sources"]:
            group["sources"].append(source)

    summaries = list(grouped.values())
    for summary in summaries:
        summary["votes"] = len(summary.get("sources") or [])
        # Contrast, threshold and colour variants of a single digit crop are
        # correlated. They cannot independently resolve a low/high conflict.
        summary["independent_votes"] = len({
            src.rsplit(":", 1)[0] if src.startswith("scaled:") else src
            for src in summary["sources"]
        })
        summary["expected_distance_ratio"] = (
            abs(int(summary["value"]) - expected) / expected
            if expected > 0
            else None
        )
    summaries.sort(
        key=lambda item: (
            -int(item.get("votes") or 0),
            not bool(item.get("expected_trusted")),
            float(item.get("expected_distance_ratio") or 0.0),
            int(item.get("value") or 0),
        )
    )

    # A partial batch is not a normal lot. Keep the observations as evidence
    # against a stray high reading, even when only one crop returns a full lot.
    low = [item for item in summaries
           if not _manual_two_city_product_scan_buy_lot_plausible(item["value"], expected)]
    summaries = [item for item in summaries if item not in low]
    selected: dict[str, Any] | None = None
    reason = "no_plausible_candidate"
    if summaries:
        top = summaries[0]
        runner_up = summaries[1] if len(summaries) > 1 else None
        top_votes = int(top.get("votes") or 0)
        runner_votes = int(runner_up.get("votes") or 0) if runner_up else 0
        if low and top["independent_votes"] == 1 and top["value"] > expected * PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO:
            reason = "conflicting_low_stock"
        elif top_votes >= 2 and top_votes > runner_votes:
            selected = top
            reason = "candidate_consensus"
        elif (
            allow_single_expected
            and len(summaries) == 1
            and (expected <= 0 or bool(top.get("expected_trusted")))
        ):
            selected = top
            reason = "single_expected_candidate"
        else:
            reason = "candidate_conflict" if len(summaries) > 1 else "insufficient_candidate_evidence"

    return {
        "buy_lot": int(selected["value"]) if selected else None,
        "reason": reason,
        "expected_lot": expected or None,
        "selected": copy.deepcopy(selected) if selected else None,
        "candidates": copy.deepcopy(summaries),
        "low_candidates": low,
    }


def _manual_two_city_reject_conflicting_lots(
    pages: list[dict[str, Any]], buy_lots: dict[str, int], expected_lots: dict[str, int],
) -> None:
    """A position match cannot override contrary evidence from a named row."""
    for good in unresolved_stock_conflicts(pages):
        buy_lots.pop(good, None)
    suspect = {good for good, lot in buy_lots.items()
               if lot > PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO * _manual_two_city_positive_int(expected_lots.get(good)) > 0}
    if not suspect:
        return
    opposed, confirmed = set(), set()
    for page in pages:
        for record in page.get("records") or []:
            good = record.get("good")
            if good not in suspect:
                continue
            selection = (record.get("row_lot_ocr") or {}).get("candidate_selection") or {}
            selected = selection.get("selected") or {}
            if selected.get("value") == buy_lots[good] and selected.get("independent_votes", 0) >= 2:
                confirmed.add(good)
            if selection.get("low_candidates"):
                opposed.add(good)
    for good in opposed - confirmed:
        buy_lots.pop(good, None)


def _manual_two_city_confirmed_partial_stock(
    pages: list[dict[str, Any]], expected_lots: dict[str, int],
) -> dict[str, int]:
    """Require the same positive remainder in two positions and two OCR paths."""
    positions: dict[tuple[str, int], set[int]] = {}
    excluded: set[str] = set()
    for page in pages:
        for record in page.get("records") or []:
            good = record.get("good")
            expected = _manual_two_city_positive_int(expected_lots.get(good))
            if not expected:
                continue
            if record.get("locked") or record.get("out_of_stock"):
                excluded.add(good)
                continue
            center = int(float(record.get("center_y") or 0))
            if not 125 <= center <= 600:
                continue
            selection = (record.get("row_lot_ocr") or {}).get("candidate_selection") or {}
            lot = _manual_two_city_positive_int(record.get("buy_lot"))
            if _manual_two_city_product_scan_buy_lot_plausible(lot, expected) and (
                lot <= expected * PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO
                or (selection.get("selected") or {}).get("independent_votes", 0) >= 2
            ):
                # A complete number may have been truncated in the narrower crops.
                excluded.add(good)
                continue
            for candidate in selection.get("low_candidates") or []:
                value = _manual_two_city_positive_int(candidate.get("value"))
                if not value or _manual_two_city_product_scan_buy_lot_plausible(value, expected):
                    continue
                sources = {src.split(":")[0] for src in candidate["sources"]}
                if len(sources) >= 2 and sources.intersection({"direct", "row_ocr"}):
                    positions.setdefault((good, value), set()).add(center)
    confirmed: dict[str, int] = {}
    for (good, value), centers in positions.items():
        if max(centers) - min(centers) >= 12:
            if good in confirmed:
                excluded.add(good)
            confirmed[good] = value
    return {good: value for good, value in confirmed.items() if good not in excluded}


def _manual_two_city_icon_lot_candidates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep per-row evidence separate. Discard weak or conflicting rows as a unit."""
    rows = [e for e in entries if re.search(r"\d", str(e.get("text") or ""))]
    candidates = []
    for entry in sorted(rows, key=lambda e: float(e.get("center_y") or 0)):
        cy = float(entry.get("center_y") or 0)
        group = [e for e in rows if abs(float(e.get("center_y") or 0) - cy) <= 22]
        value = _manual_two_city_parse_icon_lot_entries(group, max_width=120, max_height=70)
        if value is None or (candidates and cy - candidates[-1]["center_y"] <= 22):
            continue
        candidates.append({
            "value": value, "text": entry["text"], "score": entry.get("score"),
            "center_x": float(entry.get("center_x") or 0), "center_y": cy,
            "box": [int(entry.get(k) or 0) for k in ("x", "y", "w", "h")],
        })
    return candidates


def _manual_two_city_named_icon_lots(
    icon_lot_entries: list[dict[str, Any]],
    expected_buy_lots: dict[str, Any],
    visible_records: list[dict[str, Any]],
    focus_targets: list[str],
    existing_buy_lots: dict[str, Any],
) -> list[dict[str, Any]]:
    """An icon can complete the named card above it, never a projected neighbour."""
    candidates = _manual_two_city_icon_lot_candidates(icon_lot_entries)
    assignments = []
    for row in visible_records:
        good = row["good"]
        y = float(row.get("center_y") or 0)
        expected = _manual_two_city_positive_int(expected_buy_lots.get(good))
        if (not expected or row.get("status") != PRODUCT_STATUS_NORMAL or row.get("out_of_stock")
                or ((row.get("row_lot_ocr") or {}).get("candidate_selection") or {}).get("truncated")
                or ((row.get("row_lot_ocr") or {}).get("candidate_selection") or {}).get("digit_conflict")
                or not 132 <= y <= 610 or (focus_targets and good not in focus_targets)
                or _manual_two_city_product_scan_buy_lot_plausible(existing_buy_lots.get(good), expected)):
            continue
        matches = [
            c for c in candidates
            if 555 <= c["center_x"] <= 640 and 40 <= c["center_y"] - y <= 84
        ]
        if len(matches) != 1 or not _manual_two_city_product_scan_buy_lot_plausible(matches[0]["value"], expected):
            continue
        assignments.append({
            "good": good, "buy_lot": matches[0]["value"], "expected_buy_lot": expected,
            "center_y": y, "candidate": matches[0], "source": "named_card_icon",
        })
    return assignments


def _manual_two_city_filter_product_scan_buy_lots(
    city_name: Any,
    product_buy_lots: dict[str, Any],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    city = normalize_city_name(str(city_name or "").strip())
    normalized = _product_buy_lot_by_city({city: product_buy_lots or {}}).get(city, {}) if city else {}
    if not city or not normalized:
        return {}, {}

    trusted: dict[str, int] = {}
    rejected: dict[str, dict[str, Any]] = {}

    for good, observed in sorted(normalized.items()):
        if not _manual_two_city_product_scan_observed_buy_lot_acceptable(observed):
            rejected[good] = {
                "reason": "outside_observed_range",
                "observed": observed,
                "max_observed": PRODUCT_SCAN_OBSERVED_BUY_LOT_MAX,
            }
            continue
        trusted[good] = observed
    return trusted, rejected


def _manual_two_city_safe_saved_buy_lot_fallbacks(
    trade_completion: dict[str, Any],
    expected_buy_lots: dict[str, Any],
) -> dict[str, int]:
    if not isinstance(trade_completion, dict) or trade_completion.get("missing_tax_rate"):
        return {}
    missing = [
        str(item)
        for item in (trade_completion.get("missing_observed_buy_lot_goods") or [])
        if str(item).strip()
    ]
    if not missing or len(missing) > PRODUCT_SCAN_SAVED_FALLBACK_MAX_MISSING:
        return {}
    saved = trade_completion.get("saved_product_buy_lots")
    if not isinstance(saved, dict):
        return {}

    fallback: dict[str, int] = {}
    for good in missing:
        saved_value = _manual_two_city_positive_int(saved.get(good))
        expected_value = _manual_two_city_positive_int(expected_buy_lots.get(good))
        if expected_value <= 0:
            return {}
        if not _manual_two_city_product_scan_buy_lot_trusted(saved_value, expected_value):
            return {}
        if abs(saved_value - expected_value) / expected_value > PRODUCT_SCAN_SAVED_FALLBACK_MAX_DEVIATION_RATIO:
            return {}
        fallback[good] = saved_value
    return fallback


def _manual_two_city_product_icon_lot_row_roi(center_y: Any) -> list[int] | None:
    try:
        row_center_y = float(center_y)
    except (TypeError, ValueError):
        return None
    top = max(120, int(round(row_center_y + BUY_PAGE_ROW_ICON_LOT_TOP_OFFSET)))
    bottom = min(BUY_PAGE_ROW_ICON_LOT_MAX_BOTTOM, top + BUY_PAGE_ROW_ICON_LOT_HEIGHT)
    height = bottom - top
    if height < 24:
        return None
    return [BUY_PAGE_ROW_ICON_LOT_X, top, BUY_PAGE_ROW_ICON_LOT_WIDTH, height]


def _manual_two_city_product_icon_lot_digit_roi(center_y: Any) -> list[int] | None:
    try:
        row_center_y = float(center_y)
    except (TypeError, ValueError):
        return None
    top = max(120, int(round(row_center_y + BUY_PAGE_DIGIT_LOT_TOP_OFFSET)))
    return [
        BUY_PAGE_DIGIT_LOT_X,
        top,
        BUY_PAGE_DIGIT_LOT_WIDTH,
        BUY_PAGE_DIGIT_LOT_HEIGHT,
    ]


def _manual_two_city_product_icon_lot_digit_rois(center_y: Any, expected_lot: Any = None) -> list[list[int]]:
    roi = _manual_two_city_product_icon_lot_digit_roi(center_y)
    if roi is None:
        return []
    rois = [roi]
    _x, top, _width, height = roi
    rois.extend(
        [
            [BUY_PAGE_DIGIT_LOT_X - 6, top - 18, BUY_PAGE_DIGIT_LOT_WIDTH + 18, height + 10],
            [BUY_PAGE_DIGIT_LOT_X - 8, top - 10, BUY_PAGE_DIGIT_LOT_WIDTH + 22, height + 8],
            [BUY_PAGE_ROW_ICON_LOT_X, top - 22, BUY_PAGE_ROW_ICON_LOT_WIDTH, height + 24],
            [BUY_PAGE_ROW_ICON_LOT_X, top - 30, BUY_PAGE_ROW_ICON_LOT_WIDTH, BUY_PAGE_ROW_ICON_LOT_HEIGHT],
            [BUY_PAGE_DIGIT_LOT_X, top + 6, BUY_PAGE_DIGIT_LOT_WIDTH, height],
        ]
    )
    unique: list[list[int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for item in rois:
        x, y, width, item_height = [int(value) for value in item]
        x = max(0, x)
        y = max(120, y)
        width = max(1, width)
        bottom = min(BUY_PAGE_ROW_ICON_LOT_MAX_BOTTOM, y + max(1, item_height))
        item_height = bottom - y
        if item_height < 16:
            continue
        key = (x, y, width, item_height)
        if key not in seen:
            seen.add(key)
            unique.append([x, y, width, item_height])
    return unique


def _manual_two_city_parse_icon_lot_entries(
    entries: list[dict[str, Any]],
    *,
    max_width: int = 48,
    max_height: int = 32,
) -> int | None:
    """A cropped lot is one numeric field. Do not concatenate competing OCR boxes."""
    values = set()
    for entry in entries:
        text = normalize_number(entry.get("text"))
        if not re.search(r"\d", text):
            continue
        if not trusted_entry(entry, min_score=.7):
            return None
        try:
            if float(entry.get("w") or 0) > max_width or float(entry.get("h") or 0) > max_height:
                return None
        except (TypeError, ValueError):
            return None
        value = parse_integer(re.sub(r"^[×xX]", "", text), max_digits=5)
        if not value:
            return None
        values.add(value)
    return unique_value(values)


def _manual_two_city_scaled_digit_lot_ocr(
    context: Context,
    name: str,
    image: Any,
    roi: list[int],
    *,
    expected_lot: Any = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "roi": roi,
        "scale": BUY_PAGE_DIGIT_LOT_SCALE,
        "expected_lot": _manual_two_city_positive_int(expected_lot) or None,
        "buy_lot": None,
        "variants": [],
    }
    try:
        import numpy as np
    except Exception as exc:
        result["reason"] = "numpy_unavailable"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    try:
        raw_image = image.get() if hasattr(image, "get") and not isinstance(image, np.ndarray) else image
        array = np.asarray(raw_image)
        if array.ndim < 3:
            result["reason"] = "image_not_array"
            result["shape"] = list(array.shape)
            return result
        image_height, image_width = array.shape[:2]
        x, y, width, height = [int(value) for value in roi]
        x = max(0, min(image_width, x))
        y = max(0, min(image_height, y))
        right = max(x, min(image_width, x + max(1, width)))
        bottom = max(y, min(image_height, y + max(1, height)))
        if right <= x or bottom <= y:
            result["reason"] = "empty_crop"
            result["shape"] = [image_height, image_width]
            return result
        crop = array[y:bottom, x:right, :3]
        if crop.size <= 0:
            result["reason"] = "empty_crop"
            return result
        if crop.dtype != np.uint8:
            crop = np.clip(crop, 0, 255).astype(np.uint8)
        crop = np.ascontiguousarray(crop)
        scale = max(1, int(BUY_PAGE_DIGIT_LOT_SCALE))

        def scaled_rgb(image: Any) -> Any:
            return np.ascontiguousarray(np.repeat(np.repeat(image, scale, axis=0), scale, axis=1))

        def gray_to_rgb(mask: Any) -> Any:
            return np.ascontiguousarray(np.stack([mask, mask, mask], axis=2).astype(np.uint8))

        def dilate_mask(mask: Any, radius: int = 1) -> Any:
            radius = max(0, int(radius))
            if radius <= 0:
                return mask
            mask_height, mask_width = mask.shape[:2]
            padded = np.pad(mask, radius, mode="constant", constant_values=0)
            output = np.zeros_like(mask)
            for y_offset in range(radius * 2 + 1):
                for x_offset in range(radius * 2 + 1):
                    output = np.maximum(
                        output,
                        padded[y_offset : y_offset + mask_height, x_offset : x_offset + mask_width],
                    )
            return output

        scaled = scaled_rgb(crop)
        variants: list[tuple[str, Any]] = [("scaled", scaled)]
        gray = crop.astype(np.float32).mean(axis=2)
        threshold = min(235.0, max(145.0, float(gray.mean() + gray.std() * 0.25)))
        white_mask = np.zeros(gray.shape, dtype=np.uint8)
        white_mask[gray >= threshold] = 255
        contrast = gray_to_rgb(white_mask)
        variants.append(("contrast", scaled_rgb(contrast)))
        variants.append(("black_on_white", scaled_rgb(255 - contrast)))
        dilated = gray_to_rgb(dilate_mask(white_mask, radius=1))
        variants.append(("dilated_black_on_white", scaled_rgb(255 - dilated)))

        ys, xs = np.where(white_mask > 0)
        if len(xs) and len(ys):
            x0 = max(0, int(xs.min()) - 3)
            x1 = min(white_mask.shape[1], int(xs.max()) + 4)
            y0 = max(0, int(ys.min()) - 3)
            y1 = min(white_mask.shape[0], int(ys.max()) + 4)
            tight = white_mask[y0:y1, x0:x1]
            if tight.size and tight.shape[0] >= 4 and tight.shape[1] >= 4:
                padded_height = max(24, tight.shape[0] + 10)
                padded_width = max(28, tight.shape[1] + 10)
                canvas = np.zeros((padded_height, padded_width), dtype=np.uint8)
                top = max(0, (padded_height - tight.shape[0]) // 2)
                left = max(0, (padded_width - tight.shape[1]) // 2)
                canvas[top : top + tight.shape[0], left : left + tight.shape[1]] = tight
                tight_rgb = gray_to_rgb(dilate_mask(canvas, radius=1))
                variants.append(("tight_black_on_white", scaled_rgb(255 - tight_rgb)))
    except Exception as exc:
        result["reason"] = "crop_failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    max_width = max(256, int(roi[2]) * max(1, int(BUY_PAGE_DIGIT_LOT_SCALE)) + 16)
    max_height = max(160, int(roi[3]) * max(1, int(BUY_PAGE_DIGIT_LOT_SCALE)) + 16)
    first_positive_value: int | None = None
    first_positive_source = ""
    expected_value = _manual_two_city_positive_int(expected_lot)
    lot_candidates: list[dict[str, Any]] = []
    for variant_name, variant_image in variants:
        _hit, entries, texts = _manual_two_city_ocr_entries_from_image(
            context,
            f"{name}{variant_name.title()}",
            r"\d{1,5}",
            variant_image,
            include_score=True,
        )
        value = _manual_two_city_parse_icon_lot_entries(entries, max_width=max_width, max_height=max_height)
        # A weak numeral vetoes a fallback. A box covering the entire padded
        # canvas is outside the size limits of the field, even at this scale.
        if not value and any(re.search(r"\d", e["text"]) and e["w"] <= max_width
                             and e["h"] <= max_height for e in entries):
            result["unresolved_digits"] = True
        variant_result = {
            "variant": variant_name,
            "texts": texts[:20],
            "entries": [
                {
                    "text": str(entry.get("text") or ""),
                    "box": [
                        int(entry.get("x") or 0),
                        int(entry.get("y") or 0),
                        int(entry.get("w") or 0),
                        int(entry.get("h") or 0),
                    ],
                }
                for entry in entries[:12]
            ],
            "buy_lot": value,
        }
        expected_trusted = _manual_two_city_product_scan_buy_lot_trusted(value, expected_value)
        trusted = _manual_two_city_product_scan_observed_buy_lot_acceptable(value)
        plausible = _manual_two_city_product_scan_buy_lot_plausible(value, expected_value)
        variant_result["trusted"] = trusted
        variant_result["expected_trusted"] = expected_trusted
        variant_result["plausible"] = plausible
        result["variants"].append(variant_result)
        if value is not None and value > 0:
            if first_positive_value is None:
                first_positive_value = value
                first_positive_source = variant_name
            if trusted:
                lot_candidates.append(
                    {
                        "value": value,
                        "source": f"scaled:{variant_name}",
                    }
                )
    selection = _manual_two_city_select_product_lot_candidates(
        lot_candidates,
        expected_value,
        allow_single_expected=True,
    )
    result["candidate_selection"] = selection
    selected_value = _manual_two_city_positive_int(selection.get("buy_lot"))
    if selected_value > 0:
        selected = selection.get("selected") if isinstance(selection.get("selected"), dict) else {}
        selected_sources = [str(item) for item in (selected.get("sources") or []) if str(item).strip()]
        result["buy_lot"] = selected_value
        result["source"] = selected_sources[0].removeprefix("scaled:") if selected_sources else "scaled_consensus"
        result["trusted"] = True
        result["expected_trusted"] = _manual_two_city_product_scan_buy_lot_trusted(
            selected_value,
            expected_value,
        )
        result["plausible"] = True
        return result
    if first_positive_value is not None:
        result["raw_buy_lot"] = first_positive_value
        result["raw_source"] = first_positive_source
        result["reason"] = "no_trusted_digit_ocr"
        return result
    result["reason"] = "no_digit_ocr"
    return result


def _manual_two_city_direct_digit_lot_ocr(
    context: Context,
    name: str,
    image: Any,
    roi: list[int],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "roi": roi,
        "buy_lot": None,
        "texts": [],
        "entries": [],
    }
    if image is None:
        result["reason"] = "image_missing"
        return result
    _hit, entries, texts = _manual_two_city_ocr_entries_from_image(
        context,
        name,
        r"\d{1,5}",
        image,
        roi=roi, include_score=True,
    )
    max_width = max(48, int(roi[2]) + 8)
    max_height = max(32, int(roi[3]) + 8)
    value = _manual_two_city_parse_icon_lot_entries(
        entries,
        max_width=max_width,
        max_height=max_height,
    )
    result["texts"] = texts[:20]
    result["entries"] = [
        {
            "text": str(entry.get("text") or ""),
            "box": [
                int(entry.get("x") or 0),
                int(entry.get("y") or 0),
                int(entry.get("w") or 0),
                int(entry.get("h") or 0),
            ],
        }
        for entry in entries[:12]
    ]
    if value is not None and value > 0:
        result["buy_lot"] = value
        result["source"] = "direct"
    else:
        result["reason"] = "no_digit_ocr"
    return result


def _manual_two_city_missing_stock_digit(
    context: Context, name: str, image: Any, good: str, center_y: float, field: ShelfLot, expected: int,
) -> int | None:
    """Recheck the title and recognize the complete line without a text detector."""
    if _is_stopping(context) or len(field.ends) != 1:
        return None
    _, entries, _ = _manual_two_city_ocr_entries_from_image(
        context, name + "Title", r".+", image, roi=PRODUCT_SCAN_LIST_ROI, include_score=True,
    )
    row = visible_product_unlock_status(entries, [good]).get(good)
    if (not row or not row["unlocked"] or abs(row["center_y"] - center_y) > 4
            or initial_stock_depleted(entries) or has_stock_digits(entries, center_y)):
        return None
    if not field.matches(expected):
        return None
    return _confirm_stock_line(context, name, image, StockLine(field.bottom, str(expected)))


def _stock_frame_entries(context: Context, name: str, image: Any) -> list[dict[str, Any]]:
    _, entries, _ = _manual_two_city_ocr_entries_from_image(
        context, name + "Title", r".+", image, roi=PRODUCT_SCAN_LIST_ROI, include_score=True,
    )
    return entries


def _confirm_stock_line(
    context: Context, name: str, image: Any, line: StockLine, *, detected: bool = False,
) -> int | None:
    """Pair the widest full-line read with either a verified detector box or a second margin."""
    rois = line.rois()
    for roi in (rois[:1] if detected else rois):
        if _is_stopping(context):
            return None
        detail = _manual_two_city_ocr_detail_from_image(
            context, f"{name}Line{roi[0]}", r".+", image, roi=roi, only_rec=True,
        )
        reading = line.check(_ocr_entries_from_detail(detail, include_score=True), roi)
        if (not getattr(detail, "hit", False) or reading.value is None
                or _ocr_texts_from_detail(detail) != [line.digits]):
            return None
    return None if _is_stopping(context) else reading.value


def _manual_two_city_read_product_icon_lot_by_row(
    context: Context,
    page_index: int,
    row_index: int,
    good: str,
    center_y: Any,
    *,
    image: Any = None,
    expected_lot: Any = None,
    page_has_digits: bool = False,
    prior_entries: list[dict[str, Any]] | None = None,
    recheck: bool = False,
    frame_entries: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    roi = _manual_two_city_product_icon_lot_row_roi(center_y)
    if roi is None:
        return {
            "good": good,
            "center_y": center_y,
            "buy_lot": None,
            "reason": "row_out_of_range",
        }
    page_image = image if image is not None else _manual_two_city_screencap(context)
    digit_rois = _manual_two_city_product_icon_lot_digit_rois(center_y, expected_lot)
    digit_roi = digit_rois[0] if digit_rois else None
    expected = _manual_two_city_positive_int(expected_lot)
    field = shelf_lot(image, digit_roi[1]) if digit_roi and 0 < expected < 10 else None
    line = verified_stock_line(page_image, digit_roi[1]) if digit_roi and expected > 0 else None
    line_name = f"ManualTwoCityStock{page_index:03d}_{row_index:02d}"
    confirmed_line = None
    truncated: set[str] = set()
    digit_roi_attempts: list[dict[str, Any]] = []
    direct_digit_ocr: dict[str, Any] | None = None
    scaled_digit_ocr: dict[str, Any] | None = None
    lot_candidates: list[dict[str, Any]] = []
    candidate_selection: dict[str, Any] = {
        "buy_lot": None,
        "reason": "no_candidate_attempted",
        "candidates": [],
    }

    def select(*, allow_single_expected: bool = False, wide_entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        # Rescaling or widening the crop can repeat the exact same suffix.
        result = _manual_two_city_select_product_lot_candidates(
            [c for c in lot_candidates if str(c["value"]) not in truncated] if truncated else lot_candidates,
            expected_lot, allow_single_expected=allow_single_expected,
        )
        if truncated and field:
            result["truncated"] = sorted(truncated)
            selected = result.get("selected")
            if selected and (selected["independent_votes"] < 2
                             or not field.covers_suffixes(selected["value"], truncated)):
                result.update(buy_lot=None, selected=None, reason="incomplete_icon_lot")
        if line and any(str(c["value"]) != line.digits for c in result["candidates"]):
            # Crop variants can hallucinate another plausible digit. Require
            # the final detector, full-field recognizer and glyphs to agree.
            selected = result.get("selected")
            score = line.detector_score(wide_entries or [])
            if (selected and selected["independent_votes"] >= 3 and str(result["buy_lot"]) == line.digits
                    and score is not None and score >= .7
                    and (confirmed_line or _confirm_stock_line(context, line_name, page_image, line, detected=score >= .9))):
                result.update(reason="confirmed_stock_line", verified_digits=line.digits)
            else:
                result.update(buy_lot=None, selected=None, digit_conflict=True, reason="stock_digit_conflict")
        elif line and confirmed_line and result["buy_lot"] == confirmed_line:
            result["verified_digits"] = line.digits
        return result

    def selected_digit_result(selection: dict[str, Any], selected_roi: list[int] | None) -> dict[str, Any]:
        value = _manual_two_city_positive_int(selection.get("buy_lot"))
        return {
            "good": good,
            "center_y": center_y,
            "roi": roi,
            "digit_roi": selected_roi or digit_roi,
            "digit_roi_attempts": digit_roi_attempts,
            "direct_digit_ocr": direct_digit_ocr,
            "scaled_digit_ocr": scaled_digit_ocr,
            "candidate_selection": selection,
            "texts": [],
            "entries": [],
            "raw_buy_lot": value or None,
            "trusted": value > 0,
            "buy_lot": value or None,
        }

    def reject_line(reason: str) -> dict[str, Any]:
        candidate_selection.update(buy_lot=None, selected=None, digit_conflict=True, reason=reason)
        return selected_digit_result(candidate_selection, digit_roi)

    if recheck and not line:
        return reject_line("unconfirmed_stock_line")
    if line:
        if _is_stopping(context) or line.conflicts(prior_entries or [], float(center_y)):
            return reject_line("stock_digit_conflict")
        current = frame_entries() if frame_entries else _stock_frame_entries(context, line_name, page_image)
        if _is_stopping(context) or not line.matches_card(current, good, float(center_y)):
            return reject_line("stock_card_conflict")
        if recheck:
            confirmed_line = _confirm_stock_line(context, line_name, page_image, line)
            if confirmed_line is None:
                return reject_line("unconfirmed_stock_line")

    if page_image is not None:
        for attempt_index, digit_roi_item in enumerate(digit_rois, start=1):
            direct_digit_ocr = _manual_two_city_direct_digit_lot_ocr(
                context,
                f"ManualTwoCityProductScanDigitLot{page_index:03d}_{row_index:02d}_{attempt_index:02d}Direct",
                page_image,
                digit_roi_item,
            )
            try:
                direct_value = int(direct_digit_ocr.get("buy_lot") or 0)
            except (TypeError, ValueError):
                direct_value = 0
            if field and _manual_two_city_product_scan_buy_lot_plausible(direct_value, expected):
                truncated.update(field.clipped_suffixes(direct_value, direct_digit_ocr.get("entries") or []))
            if str(direct_value) in truncated:
                # "8" and "08" from the same 108 are both suffixes. Leave
                # the complete amount to the existing independent crops.
                direct_digit_ocr["reason"] = "missing_prefix"
                direct_digit_ocr["truncated_value"] = direct_value
                direct_digit_ocr["buy_lot"] = None
                direct_value = 0
            direct_expected_trusted = _manual_two_city_product_scan_buy_lot_trusted(direct_value, expected_lot)
            direct_trusted = _manual_two_city_product_scan_observed_buy_lot_acceptable(direct_value)
            direct_plausible = _manual_two_city_product_scan_buy_lot_plausible(direct_value, expected_lot)
            direct_digit_ocr["attempt_index"] = attempt_index
            direct_digit_ocr["trusted"] = direct_trusted
            direct_digit_ocr["expected_trusted"] = direct_expected_trusted
            direct_digit_ocr["plausible"] = direct_plausible
            digit_roi_attempts.append({"roi": digit_roi_item, "direct_digit_ocr": direct_digit_ocr})
            if direct_trusted:
                lot_candidates.append(
                    {
                        "value": direct_value,
                        "source": f"direct:{attempt_index}",
                    }
                )
            candidate_selection = select()
            if _manual_two_city_positive_int(candidate_selection.get("buy_lot")) > 0:
                return selected_digit_result(candidate_selection, digit_roi_item)

        # A full row is cheaper than repeated thresholded crops. Do not let
        # it overrule a competing direct reading, a partial lot or a large
        # outlier that requires the ordinary independent confirmation.
        if (line and not lot_candidates and not truncated
                and int(line.digits) <= expected * PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO
                and _manual_two_city_product_scan_buy_lot_plausible(int(line.digits), expected)):
            if confirmed_line is None:
                confirmed_line = _confirm_stock_line(context, line_name, page_image, line)
            if confirmed_line is not None:
                lot_candidates.append({"value": confirmed_line, "source": "icon_line"})
                return selected_digit_result(select(allow_single_expected=True), digit_roi)
            # A failed same-frame check must not be rescued by a weaker
            # OCR variant or a position-only icon from a different frame.
            return reject_line("unconfirmed_stock_line")

        scaled_attempts = sorted(
            list(enumerate(digit_roi_attempts, start=1)),
            key=lambda item: not bool((item[1].get("direct_digit_ocr") or {}).get("plausible")),
        )[:PRODUCT_SCAN_SCALED_LOT_ROI_LIMIT]
        for attempt_index, attempt in scaled_attempts:
            digit_roi_item = list(attempt.get("roi") or [])
            scaled_digit_ocr = _manual_two_city_scaled_digit_lot_ocr(
                context,
                f"ManualTwoCityProductScanDigitLot{page_index:03d}_{row_index:02d}_{attempt_index:02d}",
                page_image,
                digit_roi_item,
                expected_lot=expected_lot,
            )
            try:
                scaled_value = int(scaled_digit_ocr.get("buy_lot") or 0)
            except (TypeError, ValueError):
                scaled_value = 0
            scaled_expected_trusted = _manual_two_city_product_scan_buy_lot_trusted(scaled_value, expected_lot)
            scaled_trusted = _manual_two_city_product_scan_observed_buy_lot_acceptable(scaled_value)
            scaled_plausible = _manual_two_city_product_scan_buy_lot_plausible(scaled_value, expected_lot)
            scaled_digit_ocr["attempt_index"] = attempt_index
            scaled_digit_ocr["trusted"] = scaled_trusted
            scaled_digit_ocr["expected_trusted"] = scaled_expected_trusted
            scaled_digit_ocr["plausible"] = scaled_plausible
            attempt["scaled_digit_ocr"] = scaled_digit_ocr
            scaled_variant_added = False
            for variant in scaled_digit_ocr.get("variants") or []:
                variant_value = _manual_two_city_positive_int(variant.get("buy_lot"))
                if not _manual_two_city_product_scan_observed_buy_lot_acceptable(variant_value):
                    continue
                variant_name = str(variant.get("variant") or "unknown")
                lot_candidates.append(
                    {
                        "value": variant_value,
                        "source": f"scaled:{attempt_index}:{variant_name}",
                    }
                )
                scaled_variant_added = True
            if scaled_trusted and not scaled_variant_added:
                lot_candidates.append(
                    {
                        "value": scaled_value,
                        "source": f"scaled:{attempt_index}:selected",
                    }
                )
            candidate_selection = select()
            if _manual_two_city_positive_int(candidate_selection.get("buy_lot")) > 0:
                return selected_digit_result(candidate_selection, digit_roi_item)

        candidate_selection = select(allow_single_expected=True)
        if _manual_two_city_positive_int(candidate_selection.get("buy_lot")) > 0:
            return selected_digit_result(candidate_selection, digit_roi)

    if page_image is not None:
        _hit, entries, texts = _manual_two_city_ocr_entries_from_image(
            context,
            f"ManualTwoCityProductScanRowLot{page_index:03d}_{row_index:02d}",
            r"\d{1,5}",
            page_image,
            roi=roi, include_score=True,
        )
    else:
        _hit, entries, texts = _manual_two_city_ocr_entries(
            context,
            f"ManualTwoCityProductScanRowLot{page_index:03d}_{row_index:02d}",
            r"\d{1,5}",
            roi=roi, include_score=True,
        )
    value = _manual_two_city_parse_icon_lot_entries(entries)
    raw_value = _manual_two_city_positive_int(value)
    if _manual_two_city_product_scan_observed_buy_lot_acceptable(raw_value):
        lot_candidates.append({"value": raw_value, "source": "row_ocr"})
    if (field and not page_has_digits and not lot_candidates and not any(re.search(r"\d", s) for s in texts)
            and not any((a.get("scaled_digit_ocr") or {}).get("unresolved_digits")
                        or any(re.search(r"\d", s) for s in a["direct_digit_ocr"].get("texts", []))
                        for a in digit_roi_attempts)):
        raw_value = _manual_two_city_missing_stock_digit(
            context, f"ManualTwoCityStock{page_index:03d}_{row_index:02d}", image, good, float(center_y),
            field, expected,
        )
        if raw_value:
            lot_candidates.append({"value": raw_value, "source": "icon_line"})
    candidate_selection = select(allow_single_expected=True, wide_entries=entries)
    selected_value = _manual_two_city_positive_int(candidate_selection.get("buy_lot"))
    return {
        "good": good,
        "center_y": center_y,
        "roi": roi,
        "digit_roi": digit_roi,
        "digit_roi_attempts": digit_roi_attempts,
        "direct_digit_ocr": direct_digit_ocr,
        "scaled_digit_ocr": scaled_digit_ocr,
        "candidate_selection": candidate_selection,
        "texts": texts[:20],
        "entries": [
            {
                "text": str(entry.get("text") or ""),
                "box": [
                    int(entry.get("x") or 0),
                    int(entry.get("y") or 0),
                    int(entry.get("w") or 0),
                    int(entry.get("h") or 0),
                ],
            }
            for entry in entries[:12]
        ],
        "raw_buy_lot": raw_value or None,
        "trusted": selected_value > 0,
        "buy_lot": selected_value or None,
        "reason": candidate_selection.get("reason"),
    }


def _manual_two_city_product_locked_after_click(
    context: Context,
    name: str,
    *,
    center_y: int | None = None,
    good: str = "",
    catalogue: list[str] | None = None,
) -> tuple[bool | None, list[str]]:
    roi = TRADE_PRODUCT_LOCK_CHECK_ROI
    if center_y is not None:
        top = max(90, int(center_y) - 48)
        bottom = min(690, int(center_y) + 76)
        roi = [500, top, 360, max(42, bottom - top)]
    # Keep the unfiltered neighbours for vetoes only. A single trailing
    # dot from the selection animation cannot authorize a new purchase.
    _, raw, texts = _manual_two_city_ocr_entries(
        context, name, r".+", roi=roi, include_score=True,
    )
    entries = [e for e in raw if trusted_entry(e, min_score=.7)]
    if any(keyword in clean_text(e["text"]) for e in entries for keyword in TRADE_PRODUCT_LOCK_TEXTS):
        return True, texts
    if center_y is None:
        return False, texts
    goods = catalogue or [good]
    longer = [name for name in goods if good and good != name and good in name]
    names = []
    for item in raw:
        if abs(item["center_y"] - center_y) > 45:
            continue
        title = clean_text(item["text"])
        if title.endswith((".", "．", "。", "·")) and title not in goods:
            title = title[:-1]
        match = match_trade_good(title, goods)
        reliable = trusted_entry(item, min_score=.7)
        if longer and 680 <= item["center_x"] <= 850 and abs(item["center_y"] - center_y) <= 16:
            # A weak piece of a longer name can contradict the selected row
            # even if the short title was also returned with a high score.
            if match != good and title and (
                good in title or any(title in name for name in longer) or (reliable and match)
            ):
                return None, texts
        if reliable and match == good:
            names.append(item)
    # The bottom row can move as scrolling settles. Re-anchor the lock.
    if good and len(names) != 1:
        return False, texts
    row_y = names[0]["center_y"] if good else center_y
    return trade_good_row_locked(entries, row_y, []), texts


def _manual_two_city_close_product_detail_if_needed(context: Context) -> None:
    try:
        _manual_two_city_click(context, TRADE_PRODUCT_DETAIL_CLOSE_TARGET, 0.25)
    except Exception:
        pass


def _manual_two_city_log_travel_progress(status: dict[str, Any], leg: dict[str, Any]) -> None:
    state = _manual_two_city_state()
    now = time.monotonic()
    last = float(state.get("travel_progress_last_log_at") or 0.0)
    if now - last < 15:
        return
    state["travel_progress_last_log_at"] = now
    remaining = status.get("remaining_km")
    destination = str(status.get("destination") or "").strip() or _manual_two_city_travel_target_city(leg)
    target = f"前往 {destination}" if destination else "目的地未识别"
    distance = f"，剩余 {remaining} km" if remaining is not None else ""
    message = f"行车中：{target}{distance}。"
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        message,
        event="manual_two_city_travel_progress",
        data={"status": status, "leg": leg},
    )


def _manual_two_city_reset_travel_stall_state(state: dict[str, Any], *, reset_restart_count: bool = False) -> None:
    for key in (
        "travel_stall_remaining_km",
        "travel_stall_destination",
        "travel_stall_since",
        "travel_stall_hit_count",
        "travel_stall_failed_pending",
        "travel_stall_restart_pending",
    ):
        state.pop(key, None)
    if reset_restart_count:
        state["travel_stall_restart_count"] = 0


def _manual_two_city_travel_stall_watchdog(context: Context) -> tuple[bool, dict[str, Any]]:
    state = _manual_two_city_state()
    _hit, _entries, texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityBusinessTravelStallWatchdogProbe",
        ["目的地", "剩余行程", "巡航"],
        roi=[460, 16, 380, 145],
    )
    status = travel_status_from_texts(texts)
    remaining = status.get("remaining_km")
    if not isinstance(remaining, int):
        event_hit, _event_entries, event_texts = _manual_two_city_ocr_entries(
            context,
            "ManualTwoCityBusinessTravelStallRouteEventProbe",
            TRAVEL_ROUTE_EVENT_TEXTS,
        )
        if event_hit or _texts_contain_any(event_texts, TRAVEL_ROUTE_EVENT_TEXTS):
            _manual_two_city_reset_travel_stall_state(state)
            return False, {"reason": "route_event_visible", "texts": event_texts[:20]}
        _manual_two_city_reset_travel_stall_state(state)
        return False, {"reason": "no_remaining", "status": status, "texts": texts[:20]}

    now = time.monotonic()
    destination = str(status.get("destination") or _manual_two_city_travel_target_city() or "").strip()
    last_remaining = state.get("travel_stall_remaining_km")
    if last_remaining != remaining:
        state["travel_stall_remaining_km"] = remaining
        state["travel_stall_destination"] = destination
        state["travel_stall_since"] = now
        state["travel_stall_hit_count"] = 1
        return False, {
            "reason": "progress_changed",
            "remaining_km": remaining,
            "destination": destination,
            "status": status,
            "texts": texts[:20],
        }

    since = float(state.get("travel_stall_since") or now)
    hit_count = int(state.get("travel_stall_hit_count") or 0) + 1
    state["travel_stall_hit_count"] = hit_count
    elapsed = now - since
    payload = {
        "remaining_km": remaining,
        "destination": destination,
        "elapsed": elapsed,
        "hit_count": hit_count,
        "status": status,
        "texts": texts[:20],
    }
    if elapsed < MANUAL_TWO_CITY_TRAVEL_STALL_SECONDS or hit_count < MANUAL_TWO_CITY_TRAVEL_STALL_MIN_HITS:
        payload["reason"] = "below_threshold"
        return False, payload

    restart_count = int(state.get("travel_stall_restart_count") or 0)
    if restart_count >= MANUAL_TWO_CITY_TRAVEL_STALL_MAX_RESTARTS:
        state["travel_stall_failed_pending"] = True
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = (
            f"行车状态停滞：剩余 {remaining} km 已持续 {int(elapsed)} 秒，"
            "重启后仍未恢复"
        )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"行车异常：剩余 {remaining} km 已停滞 {int(elapsed)} 秒，且本段已重启过，判定任务失败。",
            level="error",
            event="manual_two_city_travel_stall_failed",
            data={**payload, "restart_count": restart_count},
        )
        return True, {**payload, "reason": "restart_limit_reached", "restart_count": restart_count}

    state["travel_stall_restart_count"] = restart_count + 1
    state["travel_stall_restart_pending"] = True
    state["travel_recovering_from_stall"] = True
    state["startup_travel_pending"] = False
    state["startup_travel_in_progress"] = False
    state["trade_phase"] = "travel"
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        f"行车异常：剩余 {remaining} km 已停滞 {int(elapsed)} 秒，准备重启游戏后重新判断行车状态。",
        level="warning",
        event="manual_two_city_travel_stall_restart_needed",
        data={**payload, "restart_count": restart_count + 1},
    )
    return True, {**payload, "reason": "restart_needed", "restart_count": restart_count + 1}


def _manual_two_city_set_active_leg_by_visible_goods(entries: list[dict[str, Any]]) -> dict[str, Any]:
    state = _manual_two_city_state()
    legs = _manual_two_city_legs()
    city = state.get("current_city")
    if city and any(leg.get("buy_city") == city for leg in legs):
        # Shared products and NPC dialogue must not rewind a verified return
        # leg (or clear the cart and make book purchase eligible again).
        return _manual_two_city_set_active_leg_by_city(city)
    best_index = -1
    best_score = 0
    for index, leg in enumerate(legs):
        labels = trade_good_labels(entries, _known_buy_goods_for_city(leg.get("buy_city")))
        score = len(set(leg.get("goods") or []).intersection(labels))
        if score > best_score:
            best_score = score
            best_index = index
    if best_index >= 0 and best_score > 0:
        if state.get("active_leg_index") != best_index:
            state["selected_buy_goods"] = []
        state["active_leg_index"] = best_index
        return legs[best_index]
    return _manual_two_city_active_leg()


def _manual_two_city_book_batches(count: Any) -> list[int]:
    try:
        remaining = max(0, int(count or 0))
    except (TypeError, ValueError):
        return []
    batches: list[int] = []
    while remaining > 0:
        batch = min(remaining, BUY_BOOK_MAX_PER_BATCH)
        batches.append(batch)
        remaining -= batch
    return batches


def _manual_two_city_leg_run_marker(
    state: dict[str, Any] | None = None,
    leg: dict[str, Any] | None = None,
) -> str:
    current_state = state or _manual_two_city_state()
    current_leg = leg or _manual_two_city_active_leg()
    try:
        round_index = max(0, int(current_state.get("completed_rounds") or 0))
    except (TypeError, ValueError):
        round_index = 0
    try:
        leg_index = max(0, int(current_state.get("active_leg_index") or 0))
    except (TypeError, ValueError):
        leg_index = 0
    buy_city = normalize_city_name(str(current_leg.get("buy_city") or "").strip())
    sell_city = normalize_city_name(str(current_leg.get("sell_city") or "").strip())
    return f"{round_index}|{leg_index}|{buy_city}|{sell_city}"


def _manual_two_city_buy_book_usage(
    state: dict[str, Any] | None = None,
    leg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_state = state or _manual_two_city_state()
    marker = _manual_two_city_leg_run_marker(current_state, leg)
    usage_by_leg = current_state.get("buy_book_usage_by_leg")
    if not isinstance(usage_by_leg, dict):
        return {}
    usage = usage_by_leg.get(marker)
    return dict(usage) if isinstance(usage, dict) else {}


def _manual_two_city_buy_book_shortfall(
    state: dict[str, Any] | None = None,
    leg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    usage = _manual_two_city_buy_book_usage(state, leg)
    try:
        requested = max(0, int(usage.get("requested") or 0))
        used = max(0, int(usage.get("used") or 0))
    except (TypeError, ValueError):
        return {}
    return usage if (usage.get("attempted") and usage.get("inventory_shortfall")
                     and not usage.get("error") and requested > used) else {}


def _manual_two_city_book_popup_counts_from_texts(
    texts: list[str], entries: list[dict[str, Any]] | None = None,
) -> dict[str, int | None]:
    """One picker frame. Raw text can veto a reading but cannot replace a scored box."""
    unknown = {"owned": None, "selected": None, "limit": None}
    owned = set()
    quantities = []
    rows = entries if entries is not None else [{"text": text} for text in texts]
    seen = set()
    for entry in rows:
        raw = normalize_ratio(clean_text(entry.get("text")))
        seen.add(raw)
        if raw.startswith("拥有") and re.search(r"\d", raw):
            value = parse_integer(raw.removeprefix("拥有").removeprefix(":"), max_digits=6)
            if value is None or not trusted_entry(entry, min_score=.7):
                return unknown
            owned.add(value)
        elif "/" in raw and re.search(r"\d", raw):
            quantities.append(dict(entry, text=raw))
    for text in texts:
        raw = normalize_ratio(clean_text(text))
        if raw not in seen and (raw.startswith("拥有") or "/" in raw) and re.search(r"\d", raw):
            return unknown
    if len(owned) > 1:
        return unknown
    inventory = unique_value(owned)
    selected = limit = None
    if quantities:
        pair = read_fraction(quantities, min_score=.7, max_digits=6, require_score=False).value
        if not pair or not 1 <= pair[0] <= min(pair[1], BUY_BOOK_MAX_PER_BATCH):
            return unknown
        selected, limit = pair
        if inventory is not None and selected > inventory:
            return unknown
    return {"owned": inventory, "selected": selected, "limit": limit}


def _manual_two_city_book_menu_row(entry: dict[str, Any]) -> bool:
    return (620 <= entry.get("center_x", 0) <= 875 and 115 <= entry.get("center_y", 0) <= 215
            and clean_text(entry["text"]) in BUY_BOOK_MENU_TEXTS)


def _manual_two_city_book_overlay(entries: list[dict[str, Any]]) -> str:
    """Distinguish the drawer and picker from the NPC mentioning a book."""
    # The prompt can split across several boxes. The NPC is on the left
    # and the normal 使用道具 button is at x=1082, outside the drawer.
    prompt = "".join(clean_text(e["text"]) for e in sorted(entries, key=lambda e: e["center_x"])
                     if 420 <= e["center_x"] <= 880 and 410 <= e["center_y"] <= 480)
    if "增加交易品库存" in prompt or ("是否使用" in prompt and any(t in prompt for t in BUY_BOOK_MENU_TEXTS)):
        return "picker"
    if any(_manual_two_city_book_menu_row(e) for e in entries):
        return "menu"
    if (any(575 <= e["center_x"] <= 815 and 60 <= e["center_y"] <= 115
            and clean_text(e["text"]) == "使用道具" for e in entries)
            and any(875 <= e["center_x"] <= 970 and 120 <= e["center_y"] <= 680
                    and clean_text(e["text"]) == "使用" for e in entries)):
        return "menu"
    return ""


def _manual_two_city_same_book_picker(
    entries: list[dict[str, Any]], texts: list[str], before: int, quantity: int, limit: int,
) -> bool:
    """A matching picker permits cancellation and a fresh inventory check only."""
    trusted = [e for e in entries if e.get("score") is not None and trusted_entry(e, min_score=.7)]
    if _manual_two_city_book_overlay(trusted) != "picker":
        return False
    for label, left, right in (("取消", 270, 430), ("确认", 880, 1080)):
        if sum(clean_text(e["text"]) == label and left <= e["center_x"] <= right
               and 500 <= e["center_y"] <= 580 for e in trusted) != 1:
            return False
    return _manual_two_city_book_popup_counts_from_texts(texts, trusted) == {
        "owned": before, "selected": quantity, "limit": limit,
    }


def _manual_two_city_restock_journal(state: dict[str, Any], city: str) -> RestockJournal:
    uid = state.get("account_identity_uid")
    # Key the checkpoint exactly like the route. The station sign may
    # display 七号自由港 while a saved route uses 7号自由港.
    origin = normalize_city_name(str(city or "").strip())
    if (state.get("account_identity_confirmed") is not True or not isinstance(uid, str) or not uid
            or normalize_city_name(str(state.get("current_city") or "").strip()) != origin
            or any(other and str(other) != uid for other in
                   (_PROFILE_UID, state.get("uid"), (state.get("result") or {}).get("uid")))):
        raise RestockError("进货书保护无法核实当前账号或城市，停止本次跑商")
    return RestockJournal(PROJECT_ROOT, uid, origin)


def _manual_two_city_stop_unconfirmed_book(state: dict[str, Any], reason: str = "") -> bool:
    reason = reason or "进货书使用结果未能核实，已停止本次跑商，避免重复消耗。"
    state["buy_book_confirmation_failed"] = reason
    return _manual_two_city_stop_checkout(state, reason)


def _manual_two_city_book_inventory_from_entries(entries: list[dict[str, Any]]) -> int | None:
    book_entries = [entry for entry in entries if _manual_two_city_book_menu_row(entry)]
    if not book_entries:
        return None
    book_entry = min(book_entries, key=lambda item: float(item.get("center_y") or 9999))
    book_y = float(book_entry.get("center_y") or 0)
    candidates = set()
    for entry in entries:
        center_x = float(entry.get("center_x") or 0)
        center_y = float(entry.get("center_y") or 0)
        if not (600 <= center_x <= 710 and book_y - 5 <= center_y <= book_y + 60):
            continue
        text = normalize_number(entry.get("text"))
        if not re.search(r"[0-9]", text):
            continue
        value = parse_integer(re.sub(r"^[×xX]", "", text), max_digits=4)
        if value is None or not trusted_entry(entry, min_score=.7):
            return None
        candidates.add(value)
    return unique_value(candidates)


def _manual_two_city_verify_book_inventory(context: Context, name: str, expected: int) -> None:
    opened, _ = _manual_two_city_click_ocr_text(
        context, f"{name}Open", ["使用道具"], roi=BUY_BOOK_TOOL_ROI, fallback=BUY_BOOK_TOOL_TARGET, delay=1.0
    )
    if not opened:
        raise RuntimeError("cannot reopen book inventory to verify confirmation")
    hit, entries, _ = _manual_two_city_ocr_entries(
        context, f"{name}Menu", BUY_BOOK_MENU_TEXTS, roi=BUY_BOOK_MENU_PANEL_ROI, include_score=True,
    )
    row = next((entry for entry in entries if _manual_two_city_book_menu_row(entry)), None)
    if not hit or row is None:
        raise RuntimeError("cannot verify buy book inventory row")
    remaining = _manual_two_city_book_inventory_from_entries(entries)
    if remaining is None:
        _, counted, digits = _manual_two_city_ocr_entries(
            context, f"{name}Counter", r"^\d{1,4}$", roi=[608, int(row["center_y"]) + 5, 96, 50], verified=True,
        )
        values = {int(text) for item in digits if re.fullmatch(r"\d{1,4}", text := clean_text(item))}
        verified = unique_value(parse_integer(e["text"], max_digits=4) for e in counted)
        if len(values) == 1 and verified in values:
            remaining = values.pop()
    if remaining is None and expected > 0:
        # The small menu counter can disappear at any stock level. Open the
        # quantity picker without confirming it to read the independent owned count.
        _manual_two_city_click(context, (BUY_BOOK_MENU_USE_BUTTON_X, int(row["center_y"])), 1.0)
        popup, picker, texts = _manual_two_city_ocr_entries(
            context, f"{name}Picker", BUY_BOOK_POPUP_TEXTS, roi=BUY_BOOK_POPUP_ROI, include_score=True,
        )
        if popup and _manual_two_city_texts_contain(texts, BUY_BOOK_POPUP_TEXTS):
            remaining = _manual_two_city_book_popup_counts_from_texts(texts, picker)["owned"]
    if remaining != expected:
        raise RuntimeError(f"buy book inventory after confirmation: expected={expected}, observed={remaining}")
    closed, _ = _manual_two_city_close_buy_book_menu(context, f"{name}Close")
    if not closed:
        raise RuntimeError("cannot close verified book inventory")


def _manual_two_city_clear_buy_selection_state(state: dict[str, Any]) -> None:
    state["selected_buy_goods"] = []
    state["selected_buy_goods_actual_load"] = {}
    state["buy_selection_locked_goods"] = []
    state["buy_selection_no_delta_goods"] = []
    state["buy_selection_capacity_limited_goods"] = []
    state["buy_selection_capacity_limited"] = False
    state["buy_selection_full_cargo"] = False
    for key in (
        "buy_selection_last_cargo_load",
        "buy_selection_initial_cargo_load",
        "buy_selection_rechecked_plan",
        "buy_selection_zero_stock",
        "buy_selection_verification_error",
        "buy_selection_verified_cargo_load",
        "buy_selection_quick_all_buy",
        "buy_selection_deferred_goods",
        "buy_selection_scan_start_count",
        "buy_selection_resume_priority_scan",
        "buy_selection_price_exclusions",
        "buy_selection_market_stock",
        "buy_selection_market_stock_error",
        "buy_selection_cargo_error",
        "buy_selection_had_cargo",
        "buy_selection_replan_pending",
        "buy_selection_replan_city",
        "buy_selection_replan_missing",
        "buy_selection_replan_locked",
        "buy_selection_replan_retry_count",
    ):
        state.pop(key, None)


def _manual_two_city_close_buy_book_menu(
    context: Context,
    probe_prefix: str,
) -> tuple[bool, list[str]]:
    seen_texts: list[str] = []
    for attempt in range(len(BUY_BOOK_MENU_CLOSE_TARGETS) + 1):
        _, entries, menu_texts = _manual_two_city_ocr_entries(
            context,
            f"{probe_prefix}Menu{attempt:03d}",
            r".+",
            verified=True,
        )
        seen_texts.extend(menu_texts)
        overlay = _manual_two_city_book_overlay(entries)
        if not overlay:
            if attempt and not entries:
                return False, seen_texts
            return True, seen_texts
        if attempt >= len(BUY_BOOK_MENU_CLOSE_TARGETS):
            break
        if overlay == "picker":
            cancel = [(int(e["center_x"]), int(e["center_y"])) for e in entries
                      if 270 <= e["center_x"] <= 430 and 490 <= e["center_y"] <= 580
                      and clean_text(e["text"]) == "取消"]
            if len(cancel) != 1:
                return False, seen_texts
            target = cancel[0]
        else:
            target = BUY_BOOK_MENU_CLOSE_TARGETS[attempt]
        _manual_two_city_click(context, target, 0.55)
    return False, seen_texts


def _manual_two_city_haggle_count(value: Any) -> int:
    try:
        count = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return min(max(count, 0), 20)


_manual_two_city_read_percent_from_texts = haggle_percent


def _manual_two_city_read_buy_haggle_percent(context: Context) -> float | None:
    snapshots = []
    _, entries, texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityReadBuyHagglePercent",
        "",
        roi=BUY_HAGGLE_PERCENT_ROI,
        verified=True,
        include_score=True,
        snapshots=snapshots,
    )
    percent = haggle_percent(_verified_texts(entries))
    if percent is not None:
        return percent if percent == haggle_percent(texts) else None
    if not snapshots or len(texts) > 2:
        return None
    detail = _manual_two_city_ocr_detail_from_image(
        context, "ManualTwoCityReadHaggleLabelledRow", r".+", snapshots[0], roi=[855, 440, 210, 47],
    )
    return labelled_haggle_percent(entries, texts, _ocr_entries_from_detail(detail, include_score=True))


def _manual_two_city_format_percent(value: float | int | None) -> str:
    if value is None:
        return "未识别"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}".rstrip("0").rstrip(".")


def _manual_two_city_haggle_book_inventory_from_texts(texts: list[str]) -> int | None:
    normalized = " ".join(texts).replace("／", "/")
    if normalized.count("/") != 1:
        return None
    match = re.search(r"(?<![\d.])(\d{1,5})\s*/\s*[1１](?![\d.])", normalized)
    if not match:
        return None
    # A trailing digit may be the second half of a split /12. Only an
    # explicitly labelled single book may coexist with the inventory ratio.
    extra = normalized[:match.start()] + " " + normalized[match.end():]
    extra = re.sub(r"(?:使用|消耗)\s*[1１一]\s*本", "", extra)
    if re.search(r"\d|[两二三四五六七八九十百千]\s*(?:本|张|个)", extra):
        return None
    return int(match.group(1))


def _manual_two_city_retry_target(entries: list[dict[str, Any]], texts: list[str]) -> tuple[int, int] | None:
    labels = [e for e in entries if re.fullmatch(HAGGLE_RETRY_BUTTON, e["text"].strip())]
    if len(labels) != 1:
        return None
    label = labels[0]
    # The multiplier can be a separate OCR box. A weak or conflicting multiplier
    # can veto a click but only a verified ×1 on this row can authorize one.
    candidates = [text for text in texts if not re.fullmatch(r"\s*\d+(?:\.\d+)?\s*[%％]\s*", text)]
    if re.findall(r"\d+", " ".join(candidates)) not in (["1"], ["１"]):
        return None
    row = sorted(
        (e for e in entries if abs(e["center_y"] - label["center_y"]) <= max(e["h"], label["h"]) * 0.6),
        key=lambda entry: entry["center_x"],
    )
    line = "".join(e["text"].strip() for e in row)
    if not re.fullmatch(r"(?:再交涉|重新交涉)\s*[xX×ｘＸ]\s*[1１]", line):
        return None
    return int(label["center_x"]), int(label["center_y"])


def _manual_two_city_haggle_book_budget(
    state: dict[str, Any],
    phase: str,
    *,
    settled: bool = False,
) -> dict[str, int]:
    """Keep each unsettled purchase/sale's book usage across page recovery.

    Only a recognized settlement report releases the corresponding budget.
    Route recalculation, page re-entry and cleanup flags do not start a trade.
    """
    budgets = state.setdefault("haggle_book_budgets", {})
    if not isinstance(budgets, dict):
        budgets = {}
        state["haggle_book_budgets"] = budgets
    if settled or not isinstance(budgets.get(phase), dict):
        budgets[phase] = {"used": 0}
    return budgets[phase]


def _manual_two_city_click_haggle_button(
    context: Context,
    name: str,
    current_percent: float | None,
    use_haggle_book: bool,
    budget: dict[str, int],
) -> str:
    """Return a normal stop reason or click one verified negotiation button."""
    if current_percent is None:
        raise RuntimeError("cannot verify current haggle percent")
    clicked, texts = _manual_two_city_click_ocr_text(
        context, name, BUY_HAGGLE_BUTTON_TEXTS,
        roi=BUY_HAGGLE_BUTTON_ROI, verified=True, delay=1.65,
    )
    if clicked:
        return ""
    if not any(re.fullmatch(HAGGLE_RETRY_BUTTON, t.strip()) for t in texts):
        raise RuntimeError(f"cannot verify haggle button and current percent: {texts[:12]}")
    if not use_haggle_book:
        return "book_disabled"
    if budget["used"] >= HAGGLE_BOOK_MAX_USES_PER_TRADE or budget.get("requested"):
        return "book_limit_reached"

    # An explicit re-negotiation can spend a book. Re-read the button, and
    # reserve this attempt across page recovery even if the click loses its receipt.
    hit, entries, retry_texts = _manual_two_city_ocr_entries(
        context, f"{name}Retry", ["再交涉", "重新交涉"], roi=BUY_HAGGLE_BUTTON_ROI, verified=True,
    )
    target = _manual_two_city_retry_target(entries, retry_texts)
    if not hit or not target or not _manual_two_city_retry_target(entries, texts):
        raise RuntimeError("cannot verify re-negotiation button")
    budget["requested"] = 1
    _manual_two_city_click(context, target, delay=1.65)
    return ""


def _manual_two_city_read_haggle_state(
    context: Context, *, leg: dict[str, Any], target_percent: int, current_percent: float | None,
    click_count: int, probe_name: str, allow_confirm: bool, book_budget: dict[str, int],
    deadline: float,
) -> tuple[dict[str, Any], float | None]:
    """Wait through the result overlay without repeating a tap or reserving a book."""
    success = False
    deadline = min(deadline, time.perf_counter() + 6.0)
    for attempt in range(HAGGLE_SETTLE_MAX_READS):
        _manual_two_city_require_input(context)
        if attempt:
            if time.perf_counter() + 0.3 >= deadline:
                break
            time.sleep(0.3)
        name = f"{probe_name}Wait{attempt}" if attempt else probe_name
        popup = _manual_two_city_confirm_buy_haggle_book_popup(
            context, leg=leg, target_percent=target_percent, current_percent=current_percent,
            click_count=click_count, probe_name=name, allow_confirm=allow_confirm and not attempt,
            book_budget=book_budget,
        )
        if popup.get("status") != "absent":
            return popup, current_percent
        # The center may still show “0.0%>13.0% 砍价成功”. It is not the
        # actionable percentage, and the right-hand button can be hidden.
        text = "".join(clean_text(t) for t in popup.get("texts", []))
        result = re.search(r"(?:砍价|降价|抬价|议价)(成功|失败)", text)
        if result or re.search(r"[%％](?:>|＞|→|->)\d", text):
            success = success or bool(result and result[1] == "成功")
            continue
        percent = _manual_two_city_read_buy_haggle_percent(context)
        if percent is None or (success and current_percent is not None and percent <= current_percent):
            continue
        if attempt and percent < target_percent:
            # A missing button may be the last frame of the animation. Only
            # retry observation here, never the click (which could have landed).
            hit, entries, texts = _manual_two_city_ocr_entries(
                context, f"{name}Button", BUY_HAGGLE_BUTTON_TEXTS, roi=BUY_HAGGLE_BUTTON_ROI, verified=True,
            )
            normal = [e for e in entries if clean_text(e["text"]) in BUY_HAGGLE_BUTTON_TEXTS]
            if not (hit and len(normal) == 1) and not any(
                re.fullmatch(HAGGLE_RETRY_BUTTON, t.strip()) for t in texts
            ):
                continue
        return popup, percent
    raise RuntimeError("议价动画后未能确认当前幅度或按钮")


def _manual_two_city_confirm_buy_haggle_book_popup(
    context: Context,
    *,
    leg: dict[str, Any],
    target_percent: int,
    current_percent: float | None,
    click_count: int,
    probe_name: str,
    allow_confirm: bool = True,
    book_budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    popup_hit, entries, popup_texts = _manual_two_city_ocr_entries(
        context,
        probe_name,
        BUY_HAGGLE_BOOK_POPUP_TEXTS,
        roi=BUY_HAGGLE_BOOK_POPUP_ROI,
        verified=True,
    )
    raw_prompt = "".join(clean_text(text) for text in popup_texts)
    if not popup_hit and not any(word in raw_prompt for word in ("请求书", "议价书", "是否使用")):
        # No confirmation dialog is not proof of spending the reserved book.
        return {"status": "absent", "texts": popup_texts[:20]}

    trusted = _verified_texts(entries)
    prompt = "".join(clean_text(text) for text in trusted)
    if not popup_hit or not (("请求书" in prompt or "议价书" in prompt) and ("交涉" in prompt or "议价" in prompt)):
        if any(word in raw_prompt for word in ("确认", "确定", "是否使用")):
            raise RuntimeError("cannot verify negotiation book dialog")
        return {"status": "absent", "texts": popup_texts[:20]}
    if not allow_confirm:
        return {"status": "skipped", "texts": popup_texts[:20]}

    inventory = _manual_two_city_haggle_book_inventory_from_texts(trusted)
    if current_percent is None:
        current_percent = _manual_two_city_read_buy_haggle_percent(context)
    if (not inventory or inventory != _manual_two_city_haggle_book_inventory_from_texts(popup_texts)
            or "桦石" in raw_prompt or current_percent is None or current_percent >= target_percent):
        return {"status": "unavailable", "inventory": inventory, "texts": popup_texts[:20]}

    # Sending the click can consume a book even if the controller or subsequent
    # verification fails. Keep this reservation until the trade settles.
    if book_budget is not None:
        book_budget["requested"] = 1
    confirmed, confirm_texts = _manual_two_city_click_ocr_text(
        context,
        f"{probe_name}Confirm",
        ["确认", "确定"],
        roi=BUY_HAGGLE_BOOK_CONFIRM_ROI,
        verified=True,
        delay=1.8,
    )
    if not confirmed:
        raise RuntimeError(f"haggle book confirm not found: popup={popup_texts[:12]}, confirm={confirm_texts[:12]}")

    still_open, _, verify_texts = _manual_two_city_ocr_entries(
        context,
        f"{probe_name}VerifyClosed",
        BUY_HAGGLE_BOOK_POPUP_TEXTS,
        roi=BUY_HAGGLE_BOOK_POPUP_ROI,
    )
    if still_open or _manual_two_city_texts_contain(verify_texts, BUY_HAGGLE_BOOK_POPUP_TEXTS):
        return {
            "status": "confirm_failed",
            "inventory": inventory,
            "texts": list(dict.fromkeys(popup_texts[:20] + verify_texts[:20])),
        }

    # A failed capture and an empty OCR result can both look like a closed
    # dialog. Require the negotiation view before reporting a confirmed use.
    if _manual_two_city_read_buy_haggle_percent(context) is None:
        raise RuntimeError("cannot verify return to negotiation after book confirmation")
    if book_budget is not None:
        book_budget["used"] = 1
        book_budget.pop("requested", None)
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        f"议价：检测到重新议价请求书弹窗，已确认使用，继续尝试达到 {target_percent}%。",
        event="manual_two_city_buy_haggle_book_used",
        data={
            "target_percent": target_percent,
            "current_percent": current_percent,
            "click_count": click_count,
            "book_inventory_before": inventory,
            "popup_texts": popup_texts[:20],
            "leg": leg,
        },
    )
    return {"status": "confirmed", "inventory": inventory, "texts": popup_texts[:20]}


def _manual_two_city_cancel_haggle_book_popup(
    context: Context,
    probe_name: str,
) -> tuple[bool, list[str]]:
    clicked, cancel_texts = _manual_two_city_click_ocr_text(
        context,
        f"{probe_name}Cancel",
        ["取消"],
        roi=BUY_HAGGLE_BOOK_CANCEL_ROI,
        fallback=BUY_HAGGLE_BOOK_CANCEL_TARGET,
        delay=0.8,
    )
    if not clicked:
        return False, cancel_texts
    still_open, _, verify_texts = _manual_two_city_ocr_entries(
        context,
        f"{probe_name}CancelVerify",
        BUY_HAGGLE_BOOK_POPUP_TEXTS,
        roi=BUY_HAGGLE_BOOK_POPUP_ROI,
    )
    return not still_open, list(dict.fromkeys(cancel_texts[:20] + verify_texts[:20]))


def _manual_two_city_require_input(context: Context) -> None:
    if _is_stopping(context):
        raise RuntimeError("任务正在停止，不再发送交易输入")
    if _MANUAL_TWO_CITY_STATE.get("transaction_verification_required"):
        raise RuntimeError("交易状态待核实，已停止点击")


def _manual_two_city_click(context: Context, target: tuple[int, int], delay: float = 0.35) -> None:
    x, y = int(target[0]), int(target[1])
    background = is_win32_bg_controller_info(get_effective_controller_info(context))
    _manual_two_city_require_input(context)
    if background:
        # Win32 may acknowledge a down/up pair before the game polls input.
        # Keep the pointer and press stable, and never replay a failed guard.
        if not callable(getattr(context, "run_action", None)):
            raise RuntimeError("后台交易点击缺少受保护的控制器动作")
        ok = run_guarded_click(context, "ManualTwoCityGuardedTap", x, y)
    else:
        job = context.tasker.controller.post_click(x, y).wait()
        ok = getattr(job, "succeeded", None)
    if ok is not True:
        raise RuntimeError("控制器未能完成交易点击")
    if delay > 0:
        time.sleep(delay)


def _navigation_loading_probe(context: Context, image: Any, name: str) -> Any:
    return _manual_two_city_ocr_detail_from_image(context, name, "^正在", image, roi=[200, 560, 880, 150])


def _state_recovery_frame_recognition(context: Context, image: Any, name: str, **node: Any) -> Any:
    detail = context.run_recognition(name, image, {name: {**node, "action": "DoNothing"}})
    if detail is None:
        raise RuntimeError(f"{name} recognition did not run")
    return detail


def _state_recovery_navigation_frame(context: Context) -> dict[str, Any]:
    """Capture and classify a fresh recovery frame without sending input."""
    image = _raw_screencap(context)
    if image is None:
        return {"ok": False, "reason": "screencap_failed"}
    captured_at = time.monotonic()
    if tuple(image.shape[:2]) != (720, 1280):
        return {"ok": False, "reason": "invalid_image"}
    result = {"ok": True, "image": image, "captured_at": captured_at, "reason": "other"}
    loading = _navigation_loading_probe(context, image, "StateRecoveryNavigationLoadingProbe")
    if loading is None:
        raise RuntimeError("StateRecoveryNavigationLoadingProbe recognition did not run")
    if getattr(loading, "hit", False):
        return {**result, "reason": "loading"}
    main_map = _state_recovery_frame_recognition(
        context, image, "StateRecoveryNavigationMainMapTemplateProbe", recognition="TemplateMatch",
        template="main_map.png", roi=[1100, 610, 180, 110], threshold=0.88,
    )
    if getattr(main_map, "hit", False):
        return {**result, "reason": "main_map"}
    main_map_ocr = _state_recovery_frame_recognition(
        context, image, "StateRecoveryNavigationMainMapOcrProbe", recognition="OCR",
        expected=["^整备列车$", "^客运管理$", "^START ?ENGINE$"],
        roi=[900, 620, 380, 100],
    )
    if getattr(main_map_ocr, "hit", False):
        return {**result, "reason": "main_map"}
    return result


def _state_recovery_safe_navigation(context: Context, kind: str) -> dict[str, Any]:
    """Recheck the current frame before a recovery home/back press.

    Recovery's candidate list can spend seconds in OCR before selecting a
    button. Neither that old match nor an unconditional fallback authorizes
    input; even fallback nodes must find the button again on this fresh frame.
    """
    result: dict[str, Any] = {"ok": True, "clicked": False, "kind": kind}

    def finish(reason: str, *, ok: bool = True) -> dict[str, Any]:
        return {**result, "ok": ok, "reason": reason}

    if kind not in ("home", "back"):
        return finish("invalid_kind", ok=False)
    try:
        if context.tasker.stopping:
            return finish("stopped")
        frame = _state_recovery_navigation_frame(context)
        if not frame["ok"] or frame["reason"] != "other":
            return finish(frame["reason"], ok=frame["ok"])
        image = frame["image"]

        if kind == "home":
            # On the exchange menu the train icon can remain inert. Its two
            # right-side rows are distinct from the lower-left buy/sell tabs.
            menu = _manual_two_city_ocr_detail_from_image(
                context, "StateRecoveryNavigationExchangeMenu", ["我要买", "我要卖"], image,
                roi=[724, 276, 224, 177],
            )
            rows = _ocr_entries_from_detail(menu, verified=True)
            if (any(clean_text(e["text"]) == "我要买" and 295 <= e["center_y"] <= 353 for e in rows)
                    and any(clean_text(e["text"]) == "我要卖" and 378 <= e["center_y"] <= 435 for e in rows)):
                kind = result["kind"] = "back"

        roi = [154, 9, 89, 58] if kind == "home" else [0, 0, 170, 80]
        button = _state_recovery_frame_recognition(
            context, image, f"StateRecoveryNavigation{kind.title()}Probe", recognition="TemplateMatch",
            template="go_home.png" if kind == "home" else "page_back.png",
            roi=roi, threshold=0.9,
        )
        if not getattr(button, "hit", False):
            return finish("button_absent")
        best = getattr(button, "best_result", None)
        box = best.get("box") if isinstance(best, dict) else getattr(best, "box", None)
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return finish("invalid_button_box", ok=False)
        values = [float(value) for value in box]
        if any(not math.isfinite(value) or not value.is_integer() for value in values):
            return finish("invalid_button_box", ok=False)
        x, y, width, height = [int(value) for value in values]
        left, top, roi_width, roi_height = roi
        if (width <= 0 or height <= 0 or x < left or y < top
                or x + width > left + roi_width or y + height > top + roi_height):
            return finish("invalid_button_box", ok=False)
        result["frame_age_ms"] = (time.monotonic() - frame["captured_at"]) * 1000
        if result["frame_age_ms"] > 1500:
            return finish("stale_frame")
        if context.tasker.stopping:
            return finish("stopped")
        point = [x + width // 2, y + height // 2]
        result["point"] = point
        if not context.tasker.controller.post_click(*point).wait().succeeded:
            return finish("click_failed", ok=False)
        result["clicked"] = True
        return finish("clicked")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return finish("navigation_error", ok=False)


@AgentServer.custom_action("state_recovery_safe_navigation")
class StateRecoverySafeNavigationAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        result = _state_recovery_safe_navigation(context, str(_argv_param(argv).get("kind") or ""))
        _json_payload("state_recovery_safe_navigation", result)
        return bool(result["ok"])


def _manual_two_city_navigation_observation(
    context: Context,
    *,
    probe_name: str,
    source_texts: list[str],
    source_roi: list[int],
    ready_nodes: list[str],
    allow_city_template: bool = False,
) -> dict[str, Any]:
    # A loading overlay leaves the old menu/HUD readable. Check it before any
    # destination or source recognition, using one newly captured frame.
    image = _raw_screencap(context)
    if image is None:
        raise RuntimeError("navigation screencap failed")
    if image is None or tuple(image.shape[:2]) != (720, 1280):
        raise RuntimeError("navigation requires a fresh 1280x720 frame")
    loading_name = f"{probe_name}Loading"
    loading = _navigation_loading_probe(context, image, loading_name)
    if loading is None:
        raise RuntimeError("navigation loading recognition did not run")
    if getattr(loading, "hit", False):
        return {"state": "loading", "texts": _ocr_texts_from_detail(loading)[:8]}
    for node in ready_nodes:
        ready = context.run_recognition(node, image)
        if getattr(ready, "hit", False):
            return {"state": "ready", "node": node}

    source_name = f"{probe_name}Source"
    source = context.run_recognition(source_name, image, {
        source_name: {
            "recognition": "OCR",
            "expected": [f"^{re.escape(text)}$" for text in source_texts],
            "roi": source_roi, "action": "DoNothing",
        },
    })
    if getattr(source, "hit", False):
        for entry in _ocr_entries_from_detail(source):
            if clean_text(entry.get("text")) not in source_texts:
                continue
            point = (int(entry["center_x"]), int(entry["center_y"]))
            x, y, w, h = source_roi
            if x <= point[0] < x + w and y <= point[1] < y + h:
                return {"state": "source", "point": point, "text": entry["text"]}
    if allow_city_template:
        fallback = context.run_recognition("ManualTwoCityBusinessOpenCurrentCityFallback", image)
        if getattr(fallback, "hit", False):
            return {"state": "source", "point": (1270, 494), "text": "main_map"}
    return {"state": "unknown"}


def _manual_two_city_open_navigation(
    context: Context, *, confirm_retry: bool = False, **observation_params: Any,
) -> dict[str, Any]:
    def click(point: tuple[int, int]) -> bool:
        try:
            _manual_two_city_click(context, point, delay=0)
            return True
        except (RuntimeError, OSError):
            return False

    return run_navigation_transition(
        observe=lambda: _manual_two_city_navigation_observation(context, **observation_params),
        confirm_retry=confirm_retry,
        click=click,
        should_stop=lambda: bool(context.tasker.stopping),
    )


@AgentServer.custom_action("manual_two_city_business_open_current_city")
class ManualTwoCityBusinessOpenCurrentCityAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        result = _manual_two_city_open_navigation(
            context,
            probe_name="ManualTwoCityBusinessEnterCityProbe",
            source_texts=["访问城市", "访问地区", "进入城市", "当前城市"],
            source_roi=[1000, 360, 280, 260],
            ready_nodes=["ManualTwoCityBusinessCurrentCityReady"],
            allow_city_template=getattr(argv, "node_name", "") == "ManualTwoCityBusinessOpenCurrentCityFallback",
        )
        if not result["ok"]:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"进入当前城市未完成：{result['reason']}（已点击 {result['clicks']} 次），准备恢复。",
                level="warning", event="manual_two_city_enter_city_failed", data=result,
            )
        _json_payload("manual_two_city_business_open_current_city", result)
        return bool(result["ok"])


@AgentServer.custom_action("pc_manual_business_enter_arrived_city")
class PcManualBusinessEnterArrivedCityAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        result = _manual_two_city_open_navigation(
            context,
            probe_name="PcManualBusinessArrivedCityProbe",
            # The PC button's right arrow can join the OCR box as an arrow or comma.
            source_texts=[
                text + suffix
                for text in ("访问城市", "访问地区")
                for suffix in ("", "→", "，", ",")
            ],
            source_roi=[1030, 450, 245, 105],
            ready_nodes=["ManualTwoCityBusinessDestinationCityReady"],
        )
        if not result["ok"]:
            _append_user_log(
                _manual_two_city_current_task_entry(),
                f"PC 到站进城失败：{result['reason']}，已点击 {result['clicks']} 次。",
                level="error", event="pc_manual_business_enter_arrived_city_failed", data=result,
            )
        _json_payload("pc_manual_business_enter_arrived_city", result)
        return bool(result["ok"])


def _manual_two_city_swipe(
    context: Context,
    begin: tuple[int, int],
    end: tuple[int, int],
    *,
    duration: int = 500,
    delay: float = 0.35,
) -> None:
    _manual_two_city_require_input(context)
    if not run_guarded_swipe(context, "ManualTwoCityShelfSwipe", begin, end,
                             duration_ms=duration, use_controller_post_swipe=True):
        raise RuntimeError("控制器未能完成交易滑动")
    if not sleep_with_stop(context, delay, sleep=time.sleep):
        raise RuntimeError("任务正在停止，已中断货架滑动")
    _manual_two_city_require_input(context)


def _manual_two_city_screencap(context: Context) -> Any:
    if _MANUAL_TWO_CITY_STATE.get("transaction_verification_required"):
        return None
    image = _manual_two_city_raw_screencap(context)
    phase = _MANUAL_TWO_CITY_STATE.get("trade_phase")
    if phase in ("buy", "sell", "travel") and hasattr(image, "shape") and is_network_poor_popup_pixels(image):
        from agent.utils.input_guard import _raw_screencap
        from agent.utils.network_guard import detect_network_poor_popup, handle_network_poor_popup, request_task_stop

        candidate = image
        image, status = handle_network_poor_popup(
            context, image, raw_screencap_fn=_raw_screencap if phase == "travel" else _manual_two_city_raw_screencap,
            prefix="TradeTravel" if phase == "travel" else "TradeTransaction",
            allow_restart_exception=False,
        )
        if phase in ("buy", "sell") and (
            status in ("reconnected", "restarted_to_lobby", "stopped")
            or detect_network_poor_popup(context, candidate, prefix="TradeTransaction")[0]
        ):
            state = _MANUAL_TWO_CITY_STATE
            reason = "交易期间连接中断，需核实当前城市、持货及上一笔订单后再启动"
            state.update(transaction_verification_required=True, terminal_status="failed", terminal_reason=reason)
            _append_user_log(_manual_two_city_current_task_entry(state), reason, level="error",
                             event="trade_network_verification_required")
            request_task_stop(context)
            return None
        # A lobby frame cannot verify a click or an OCR probe made in transit.
        if status in ("stopped", "restarted_to_lobby"):
            return None
    return image


def _manual_two_city_raw_screencap(context: Context) -> Any:
    return _raw_screencap(context)


def _manual_two_city_ocr_detail_from_image(
    context: Context,
    name: str,
    expected: str | list[str],
    image: Any,
    *,
    roi: list[int] | None = None,
    only_rec: bool = False,
) -> Any:
    if image is None:
        return None
    node: dict[str, Any] = {
        "recognition": "OCR",
        "expected": expected,
        "action": "DoNothing",
    }
    if roi is not None:
        node["roi"] = roi
    if only_rec:
        node["only_rec"] = True
    try:
        return context.run_recognition(name, image, {name: node})
    except Exception:
        return None


def _manual_two_city_ocr_detail(
    context: Context,
    name: str,
    expected: str | list[str],
    *,
    roi: list[int] | None = None,
    snapshots: list[Any] | None = None,
) -> Any:
    image = _manual_two_city_screencap(context)
    if snapshots is not None and image is not None:
        snapshots.append(image)
    return _manual_two_city_ocr_detail_from_image(context, name, expected, image, roi=roi)


def _manual_two_city_ocr_entries_from_image(
    context: Context,
    name: str,
    expected: str | list[str],
    image: Any,
    *,
    roi: list[int] | None = None,
    include_score: bool = False,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    detail = _manual_two_city_ocr_detail_from_image(context, name, expected, image, roi=roi)
    entries = _ocr_entries_from_detail(detail, include_score=include_score)
    texts = _ocr_texts_from_detail(detail)
    return bool(getattr(detail, "hit", False)), entries, texts


def _manual_two_city_ocr_entries(
    context: Context,
    name: str,
    expected: str | list[str],
    *,
    roi: list[int] | None = None,
    verified: bool = False,
    include_score: bool = False,
    snapshots: list[Any] | None = None,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    detail = _manual_two_city_ocr_detail(context, name, expected, roi=roi, snapshots=snapshots)
    # Keep raw texts for vetoes (e.g. a conflicting price), but require
    # independent scored entries for affirmative evidence.
    entries = _ocr_entries_from_detail(detail, verified=verified, include_score=include_score)
    texts = _ocr_texts_from_detail(detail)
    return bool(getattr(detail, "hit", False)), entries, texts


def _verified_texts(entries: list[dict[str, Any]]) -> list[str]:
    return [entry["text"] for entry in entries]


def _manual_two_city_raw_exchange_frame(
    context: Context, name: str, *, snapshots: list[Any] | None = None,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Keep weak digits and signs for checkout vetoes. Verify controls and wallet separately."""
    return _manual_two_city_ocr_entries(context, name, r".+", include_score=True, snapshots=snapshots)


def _manual_two_city_exchange_frame(
    context: Context, name: str, *, snapshots: list[Any] | None = None,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Retain scores and veto partial cargo before using a frame for financial decisions."""
    hit, entries, texts = _manual_two_city_raw_exchange_frame(context, name, snapshots=snapshots)
    return hit, verified_exchange_entries(entries), texts


def _manual_two_city_entry_matches(entry: dict[str, Any], expected: list[str]) -> bool:
    text = clean_text(entry.get("text"))
    return any(clean_text(item) and clean_text(item) in text for item in expected)


def _manual_two_city_texts_contain(texts: list[str], expected: list[str]) -> bool:
    cleaned = [clean_text(text) for text in texts if clean_text(text)]
    return any(clean_text(item) and clean_text(item) in text for item in expected for text in cleaned)


def _manual_two_city_medicine_card_unavailable(
    context: Context,
    resource: str,
    resource_key: str,
) -> tuple[bool, list[str]]:
    roi = FATIGUE_MEDICINE_CARD_ROIS.get(resource)
    if not roi:
        return False, []
    hit, entries, texts = _manual_two_city_ocr_entries(
        context,
        f"ManualTwoCityStrength{resource_key}CardUnavailable",
        FATIGUE_MEDICINE_CARD_UNAVAILABLE_TEXTS,
        roi=roi,
        verified=True,
    )
    return bool(hit and _manual_two_city_texts_contain(_verified_texts(entries), FATIGUE_MEDICINE_CARD_UNAVAILABLE_TEXTS)), texts


def _manual_two_city_adjust_medicine_popup_count(
    context: Context,
    resource_key: str,
    target_count: int,
    *,
    use_max: bool,
) -> dict[str, Any]:
    target_count = max(1, int(target_count or 1))
    if use_max:
        clicked, texts = _manual_two_city_click_ocr_text(
            context,
            f"ManualTwoCityStrength{resource_key}UseMax",
            FATIGUE_MEDICINE_MAX_TEXTS,
            roi=[560, 430, 390, 110],
            fallback=FATIGUE_MEDICINE_MAX_TARGET,
            delay=0.25,
        )
        return {
            "method": "max",
            "clicked": clicked,
            "target_count": target_count,
            "plus_clicks": 0,
            "texts": texts[:20],
        }

    plus_clicks = max(0, min(FATIGUE_MEDICINE_POPUP_MAX_STEPS, target_count) - 1)
    for index in range(plus_clicks):
        if index and index % 8 == 0:
            popup_hit, _, popup_texts = _manual_two_city_ocr_entries(
                context,
                f"ManualTwoCityStrength{resource_key}PopupStillOpen{index:03d}",
                FATIGUE_MEDICINE_POPUP_TEXTS,
                roi=FATIGUE_MEDICINE_POPUP_ROI,
            )
            if not popup_hit:
                return {
                    "method": "plus",
                    "clicked": False,
                    "target_count": target_count,
                    "plus_clicks": index,
                    "reason": "popup_lost",
                    "texts": popup_texts[:20],
                }
        _manual_two_city_click(context, FATIGUE_MEDICINE_PLUS_TARGET, 0.12)
    return {
        "method": "plus",
        "clicked": True,
        "target_count": target_count,
        "plus_clicks": plus_clicks,
    }


def _manual_two_city_click_ocr_text(
    context: Context,
    name: str,
    expected: list[str],
    *,
    roi: list[int] | None = None,
    fallback: tuple[int, int] | None = None,
    offset: tuple[int, int] = (0, 0),
    delay: float = 0.65,
    verified: bool = False,
    strict_bento: bool = False,
) -> tuple[bool, list[str]]:
    if verified:
        hit, entries, texts = _manual_two_city_ocr_entries(context, name, expected, roi=roi, verified=True)
        entries = [entry for entry in entries if clean_text(entry["text"]) in expected]
        if not hit or len(entries) != 1:
            return False, texts
    else:
        hit, entries, texts = _manual_two_city_ocr_entries(context, name, expected, roi=roi)
    if strict_bento and _manual_two_city_bento_stopping(context):
        raise _BentoInterrupted("便当补给已停止")
    for entry in entries:
        if not _manual_two_city_entry_matches(entry, expected):
            continue
        x = int(float(entry.get("center_x") or 0)) + int(offset[0])
        y = int(float(entry.get("center_y") or 0)) + int(offset[1])
        fallback = (x, y)
        break
    else:
        if not hit:
            return False, texts
    if fallback is not None:
        if strict_bento:
            _manual_two_city_bento_click(context, fallback, delay)
            return True, texts
        try:
            _manual_two_city_click(context, fallback, delay)
        except (RuntimeError, OSError):
            return False, texts
        return True, texts
    return False, texts


class _BentoInterrupted(RuntimeError):
    pass


def _manual_two_city_bento_stopping(context: Context) -> bool:
    return (getattr(getattr(context, "tasker", None), "stopping", False) is True
            or bool(_MANUAL_TWO_CITY_STATE.get("strength_recovery_stop_pending"))
            or bool(_MANUAL_TWO_CITY_STATE.get("transaction_verification_required")))


def _manual_two_city_bento_click(context: Context, target: tuple[int, int], delay: float) -> None:
    if _manual_two_city_bento_stopping(context):
        raise _BentoInterrupted("便当补给已停止")
    try:
        _manual_two_city_click(context, target, delay)
    except (RuntimeError, OSError) as exc:
        # A missing acknowledgement does not prove the game ignored the tap.
        raise _BentoInterrupted("便当补给点击结果未确认") from exc


def _manual_two_city_bento_frame(
    context: Context, name: str,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """One frame decides both destination and source. A fraction alone never permits Back."""
    _, entries, raw = _manual_two_city_ocr_entries(context, name, r".+", include_score=True)
    trusted = [e for e in entries if trusted_entry(e, min_score=.7)]
    texts = {clean_text(e["text"]).upper() for e in trusted}
    if _manual_two_city_bento_stopping(context):
        page = "stopped"
    elif _manual_two_city_texts_contain(raw, ["交易所", "我要买", "我要卖", "预计买入", "预计卖出", "载货量"]):
        page = "trade"
    elif _manual_two_city_texts_contain(raw, ["确认", "取消", "确定", "是否使用"]):
        page = "prompt"
    elif "请选择恢复疲劳值方式" in texts or (
        "列车长疲劳值" in texts and texts.intersection({"FATIGUE", "前往便当柜", "前往休息区"})
    ):
        page = "strength"
    elif texts.intersection({"便当柜", "BENTOCABINET", "全部使用", "全都使用"}):
        page = "cabinet"
    elif _manual_two_city_texts_contain(list(texts), FATIGUE_BENTO_SUCCESS_TEXTS) or (
        "触碰空白区域退出" in texts and any(re.fullmatch(r"\d{1,4}[》>→]\d{1,4}", t) for t in texts)
    ):
        page = "success"
    else:
        page = "unknown"
    return page, entries, raw


def _manual_two_city_dismiss_bento_success_notice(
    context: Context,
    name: str,
    *,
    attempts: int = 10,
    delay: float = 0.6,
) -> tuple[bool, list[str]]:
    seen_texts: list[str] = []
    dismissed = False
    for index in range(max(1, attempts)):
        page, _, texts = _manual_two_city_bento_frame(context, f"{name}Page{index + 1:03d}")
        seen_texts.extend(texts[:20])
        if page in ("cabinet", "strength"):
            return True, list(dict.fromkeys(seen_texts))
        if page in ("trade", "stopped") or index + 1 >= attempts:
            break
        if page == "success" and not dismissed:
            _manual_two_city_bento_click(context, (640, 650), delay)
            dismissed = True
        else:
            # The animated 812 > 631 counter alone cannot identify the final notice.
            if not sleep_with_stop(context, delay, sleep=time.sleep):
                break
    return False, list(dict.fromkeys(seen_texts))


def _manual_two_city_return_from_bento_to_strength_page(
    context: Context,
    name: str,
    *,
    attempts: int = 12,
    delay: float = 0.8,
    cabinet_status: list[dict[str, int]] | None = None,
) -> tuple[bool, list[str]]:
    seen_texts: list[str] = []
    taps = consecutive = 0
    for index in range(max(1, attempts)):
        page, entries, texts = _manual_two_city_bento_frame(context, f"{name}Page{index + 1:03d}")
        seen_texts.extend(texts[:20])
        if page == "strength":
            return True, list(dict.fromkeys(seen_texts))
        if page in ("trade", "stopped") or index + 1 >= attempts:
            break
        if page == "cabinet":
            # The cabinet gauge sits farther right than the exchange gauge.
            field = [e for e in entries if 935 <= e["center_x"] <= 1265 and 0 <= e["center_y"] <= 58
                     and re.search(r"[0-9/]", normalize_number(e["text"]))]
            pair = read_fraction(field, min_score=.8, max_digits=4, allow_split=True).value
            if pair and cabinet_status is not None:
                value = strength_status_from_texts([f"{pair[0]}/{pair[1]}"])
                if value:
                    cabinet_status.append(value)
            # MuMu can repeat five identical cabinet frames while Back is
            # in flight. Give it a read-only grace period. A single retry
            # needs a sustained cabinet title, with time to verify the exit.
            title = any(trusted_entry(e, min_score=.8) and e["center_y"] <= 80
                        and clean_text(e["text"]).upper() in ("便当柜", "BENTOCABINET") for e in entries)
            consecutive = consecutive + 1 if title else 0
            if not taps or (taps == 1 and consecutive >= 6 and index + 2 < attempts):
                _manual_two_city_bento_click(context, RECOVERY_PAGE_BACK_TARGET, delay)
                taps += 1
                consecutive = 0
                continue
        else:
            consecutive = 0
        if not sleep_with_stop(context, delay, sleep=time.sleep):
            break
    return False, list(dict.fromkeys(seen_texts))


def _settlement_side_matches(entries: list[dict[str, Any]], side: str, *, allow_missing: bool = False) -> bool:
    texts = [e["text"] for e in entries if trusted_entry(e, min_score=.7)]
    buying = _manual_two_city_texts_contain(texts, ["买入结算报告", "买入总价"])
    selling = _manual_two_city_texts_contain(texts, ["卖出结算报告", "出售结算报告", "卖出总价", "出售总价"])
    if not buying and not selling:
        return allow_missing
    return buying != selling and buying == (side == "buy")


def _manual_two_city_settlement_report_visible(context: Context, name: str) -> tuple[bool, list[str]]:
    hit, entries, texts = _manual_two_city_ocr_entries(
        context,
        name,
        SETTLEMENT_REPORT_TEXTS,
        roi=[0, 120, 1280, 600],
        include_score=True,
    )
    if hit and name in {"ManualTwoCityCloseBuyReportBefore", "ManualTwoCityCloseSellReportBefore"}:
        buying = "Buy" in name
        side = "buy" if buying else "sell"
        preview = _manual_two_city_state().get("trade_preview") or {}
        sale_frames = []
        # On a fast controller the title is readable well before the
        # animated counters stop. Only poll the open report, never resubmit.
        if preview.get("side") == side and preview.get("total"):
            for attempt in range(2):
                total = _manual_two_city_trade_amount(entries, 875 if buying else 555, 528, 235, 37)
                if total == preview["total"] and (
                    buying or preview.get("profit") is None
                    or _manual_two_city_trade_amount(entries, 975, 484, 170, 55) == preview["profit"]
                ):
                    break
                time.sleep(0.55)
                visible, fresh, new_texts = _manual_two_city_ocr_entries(
                    context, f"{name}Stable{attempt}", SETTLEMENT_REPORT_TEXTS,
                    roi=[0, 120, 1280, 600], include_score=True,
                )
                if not visible or not _settlement_side_matches(fresh, side):
                    continue
                if not buying and _settlement_side_matches(entries, side):
                    # Keep intermediate reports local to this close operation.
                    # The last crop can merge an amount into its product name.
                    sale_frames.append([e for e in entries if trusted_entry(e, min_score=.7)])
                entries, texts = fresh, new_texts
        # The generic dismissal hint identifies a popup, not which receipt it is.
        # Keep the existing close flow independent of whether it is safe to log.
        if _settlement_side_matches(entries, side):
            _manual_two_city_record_settlement(side, entries, sale_frames=sale_frames)
        else:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY, "结算报告买卖方向缺失或冲突，本帧金额未入账。",
                level="warning", event="manual_two_city_settlement_side_unverified", data={"side": side},
            )
    return hit, texts


def _manual_two_city_close_settlement_report(context: Context, *, probe_prefix: str) -> tuple[bool, list[str]]:
    visible, texts = _manual_two_city_settlement_report_visible(context, f"{probe_prefix}Before")
    if not visible:
        return True, texts
    last_texts = texts
    for index, target in enumerate(SETTLEMENT_REPORT_CLOSE_TARGETS, start=1):
        _manual_two_city_click(context, target, 0.75)
        visible, last_texts = _manual_two_city_settlement_report_visible(
            context,
            f"{probe_prefix}AfterTap{index:03d}",
        )
        if not visible:
            return True, last_texts
    return False, last_texts


def _manual_two_city_unverified_recovery(
    state: dict[str, Any], resource: str, phase: str, reason: str,
) -> dict[str, Any]:
    # Never retry an unknown payment or report it as a normal exhaustion exit.
    if resource == "便当" and state.get("strength_recovery_stop_pending"):
        return {"used": False, "resource": resource, "stop_pending": True}
    recovery = _manual_two_city_strength_recovery_state(state)
    _manual_two_city_recovery_mark_unavailable(recovery, resource, reason)
    code = "huashi_unverified" if resource == "桦石" else "recovery_unverified"
    state.update(
        strength_recovery_stop_pending=True,
        strength_recovery_stop_reason=code,
        strength_recovery_stop_status=state.get("strength_recovery_last_status"),
        strength_recovery_last_status=None,
        strength_recovery_stop_phase=phase,
        strength_recovery_stop_required=_manual_two_city_required_fatigue_for_strength_check(state, phase=phase),
        strength_recovery_stop_terminal_status=MANUAL_TWO_CITY_TERMINAL_FAILED,
        strength_recovery_stop_terminal_reason=reason,
    )
    _append_user_log(_manual_two_city_current_task_entry(state), reason, level="error",
                     event=f"manual_two_city_strength_{code}", data={"phase": phase, "resource": resource})
    return {"used": False, "resource": resource, "reason": code, "stop_pending": True}


def _manual_two_city_observe_recovery(
    context: Context, name: str, before: dict[str, int], restore: int | None = None,
) -> dict[str, int] | None:
    # Retry stale frames, but never re-send a confirmation.
    for attempt in range(3):
        if attempt:
            time.sleep(0.45)
        after, _ = _manual_two_city_read_strength_status(context, f"{name}{attempt}")
        if not after or after["total"] != before["total"] or after["current"] >= before["current"]:
            continue
        if restore is None or after["current"] == max(0, before["current"] - restore):
            return after
    return None


def _manual_two_city_try_bento_recovery(
    context: Context,
    state: dict[str, Any],
    *,
    required: int,
    phase: str,
) -> dict[str, Any]:
    try:
        if _manual_two_city_bento_stopping(context) or state.get("strength_recovery_stop_pending"):
            raise _BentoInterrupted("便当补给已停止")
        return _manual_two_city_run_bento_recovery(context, state, required=required, phase=phase)
    except _BentoInterrupted as exc:
        return _manual_two_city_unverified_recovery(state, "便当", phase, f"{exc}，已停止后续补给。")


def _manual_two_city_run_bento_recovery(
    context: Context, state: dict[str, Any], *, required: int, phase: str,
) -> dict[str, Any]:
    recovery = _manual_two_city_strength_recovery_state(state)
    if not _fatigue_bool(state.get("use_bento"), False):
        reason = "便当选项关闭"
        _manual_two_city_recovery_log_skip_once(state, "便当", reason)
        return {"used": False, "resource": "便当", "reason": "disabled"}
    if recovery.setdefault("unavailable", {}).get("便当"):
        return {"used": False, "resource": "便当", "reason": "unavailable"}

    pre_shortage_hit, _, pre_shortage_texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityStrengthBentoShortageBeforeEntry",
        FATIGUE_BENTO_SHORTAGE_TEXTS,
        roi=[980, 360, 270, 120],
    )
    if _manual_two_city_bento_stopping(context):
        raise _BentoInterrupted("便当补给已停止")
    if pre_shortage_hit or _manual_two_city_texts_contain(pre_shortage_texts, FATIGUE_BENTO_SHORTAGE_TEXTS):
        _manual_two_city_recovery_mark_unavailable(recovery, "便当", "余量不足")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：当前便当余量不足，继续尝试体力药。",
            level="warning",
            event="manual_two_city_strength_bento_shortage_before_entry",
            data={"phase": phase, "texts": pre_shortage_texts[:20]},
        )
        return {"used": False, "resource": "便当", "reason": "shortage"}

    clicked, entry_texts = _manual_two_city_click_ocr_text(
        context,
        "ManualTwoCityStrengthBentoEntry",
        FATIGUE_BENTO_ENTRY_TEXTS,
        roi=FATIGUE_BENTO_ENTRY_ROI,
        delay=0.9,
        strict_bento=True,
    )
    if not clicked:
        _manual_two_city_recovery_mark_unavailable(recovery, "便当", "未识别入口")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：未识别到便当柜入口，跳过便当。",
            level="warning",
            event="manual_two_city_strength_bento_entry_missing",
            data={"phase": phase, "texts": entry_texts[:20]},
        )
        return {"used": False, "resource": "便当", "reason": "entry_missing"}

    shortage_hit, _, shortage_texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityStrengthBentoShortage",
        FATIGUE_BENTO_SHORTAGE_TEXTS,
    )
    if shortage_hit or _manual_two_city_texts_contain(shortage_texts, FATIGUE_BENTO_SHORTAGE_TEXTS):
        _manual_two_city_recovery_mark_unavailable(recovery, "便当", "余量不足")
        returned, _ = _manual_two_city_return_from_bento_to_strength_page(context, "ManualTwoCityStrengthBentoShortageReturn")
        if not returned:
            return _manual_two_city_unverified_recovery(state, "便当", phase, "便当不足后未能确认疲劳页，已停止补给。")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：便当余量不足，继续尝试体力药。",
            level="warning",
            event="manual_two_city_strength_bento_shortage",
            data={"phase": phase, "texts": shortage_texts[:20]},
        )
        return {"used": False, "resource": "便当", "reason": "shortage"}

    page, entries, page_texts = _manual_two_city_bento_frame(context, "ManualTwoCityStrengthBentoPageReady")
    stocked = any("余量充足" in clean_text(text) for text in pre_shortage_texts + page_texts)
    if page == "strength" and stocked:
        # A swallowed cabinet tap is not proof of an empty cabinet. Recheck
        # the source on a new frame before retrying the entry, never Use All.
        for attempt in range(3):
            time.sleep(.4)
            page, entries, page_texts = _manual_two_city_bento_frame(
                context, f"ManualTwoCityStrengthBentoEntryCheck{attempt}",
            )
            if page in ("cabinet", "trade", "prompt", "success", "stopped"):
                break
            if attempt == 0 and page == "strength":
                targets = [e for e in entries if trusted_entry(e, min_score=.8)
                           and clean_text(e["text"]) == "前往便当柜"
                           and 980 <= e["center_x"] <= 1210 and 555 <= e["center_y"] <= 650]
                if (len(targets) == 1 and any("余量充足" in clean_text(e["text"]) for e in entries
                                             if trusted_entry(e, min_score=.8))
                        and not _manual_two_city_texts_contain(page_texts, FATIGUE_BENTO_SHORTAGE_TEXTS)):
                    button = targets[0]
                    _manual_two_city_bento_click(context, (int(button["center_x"]), int(button["center_y"])), .8)
        if page != "cabinet":
            return _manual_two_city_unverified_recovery(
                state, "便当", phase, "便当余量充足但未确认打开便当柜，已停止补给，未改用体力药或桦石。",
            )
    if page != "cabinet":
        if page != "strength":
            return _manual_two_city_unverified_recovery(state, "便当", phase, "点击便当柜后未确认页面，已停止补给。")
        _manual_two_city_recovery_mark_unavailable(recovery, "便当", "未进入便当页")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：点击便当柜后未识别到便当页，跳过便当。",
            level="warning",
            event="manual_two_city_strength_bento_page_missing",
            data={"phase": phase, "texts": page_texts[:20]},
        )
        return {"used": False, "resource": "便当", "reason": "page_missing"}

    clicked_all, all_texts = _manual_two_city_click_ocr_text(
        context,
        "ManualTwoCityStrengthBentoUseAll",
        FATIGUE_BENTO_ALL_TEXTS,
        roi=FATIGUE_BENTO_ALL_ROI,
        fallback=(1000, 421),
        delay=1.0,
        strict_bento=True,
    )
    if not clicked_all:
        _manual_two_city_recovery_mark_unavailable(recovery, "便当", "未识别全部使用")
        returned, _ = _manual_two_city_return_from_bento_to_strength_page(context, "ManualTwoCityStrengthBentoCancel")
        if not returned:
            return _manual_two_city_unverified_recovery(state, "便当", phase, "未能确认返回疲劳页，已停止补给。")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：未能点击便当全部使用，已返回疲劳页继续后续资源。",
            level="warning",
            event="manual_two_city_strength_bento_use_all_missing",
            data={"phase": phase, "texts": all_texts[:20]},
        )
        return {"used": False, "resource": "便当", "reason": "use_all_missing"}

    confirmed_restore = None
    for index in range(3):
        page, entries, _ = _manual_two_city_bento_frame(context, f"ManualTwoCityStrengthBentoSuccess{index + 1:03d}")
        if page == "prompt":
            labels = [clean_text(e["text"]) for e in entries if trusted_entry(e, min_score=.8)]
            buttons = [e for e in entries if trusted_entry(e, min_score=.8)
                       and clean_text(e["text"]) in FATIGUE_CONFIRM_TEXTS
                       and 880 <= e["center_x"] <= 1120 and 450 <= e["center_y"] <= 640]
            quote = unique_value(
                int(match[1]) for t in labels
                if (match := re.fullmatch(r"是否使用全部便当[，,]?以消除(\d{1,4})疲劳值[?？]?", t))
            )
            if len(buttons) == 1 and "取消" in labels and quote:
                confirmed_restore = quote
                button = buttons[0]
                _manual_two_city_bento_click(context, (int(button["center_x"]), int(button["center_y"])), .8)
                break
        elif page in ("trade", "stopped"):
            return _manual_two_city_unverified_recovery(state, "便当", phase, "便当提交后页面异常或任务已停止。")
        elif page in ("success", "strength"):
            break
        # The cabinet can stay visible until the confirmation opens. Never
        # repeat "use all" while waiting, even if its button is still visible.
        if index < 2:
            time.sleep(.35)

    before = state.pop("strength_recovery_last_status", None)
    dismissed, _ = _manual_two_city_dismiss_bento_success_notice(
        context,
        "ManualTwoCityStrengthBentoDismiss",
    )
    if not dismissed:
        return _manual_two_city_unverified_recovery(state, "便当", phase, "便当使用后未能确认关闭成功提示，已停止补给。")

    readings: list[dict[str, int]] = []
    returned, _ = _manual_two_city_return_from_bento_to_strength_page(
        context, "ManualTwoCityStrengthBentoReturn", cabinet_status=readings,
    )
    if not returned:
        return _manual_two_city_unverified_recovery(state, "便当", phase, "便当使用后未能回到疲劳页，已停止补给。")
    status = readings[-1] if readings else None
    if not before or not status or status["total"] != before["total"] or status["current"] >= before["current"]:
        status = None
    # A high-scoring picker crop can drop the leading digit (802 -> 102).
    # The confirmed amount and the cabinet gauge together are independent
    # evidence. Do not overwrite them with a contradictory single-line crop.
    if confirmed_restore and status and status["current"] != max(0, before["current"] - confirmed_restore):
        status = None
    if not status or (not confirmed_restore and not _manual_two_city_strength_enough(status, required)):
        latest = _manual_two_city_observe_recovery(
            context, "ManualTwoCityStrengthBentoReturned", before, confirmed_restore,
        ) if before else None
        if latest and status and latest["current"] > status["current"]:
            latest = None
        status = latest
    if _manual_two_city_bento_stopping(context):
        raise _BentoInterrupted("便当补给已停止")
    if not status:
        return _manual_two_city_unverified_recovery(state, "便当", phase, "便当使用后未能核实疲劳变化，已停止补给。")
    state["strength_recovery_last_status"] = status
    _manual_two_city_resource_used(state, "便当", "bento")
    _manual_two_city_recovery_mark_unavailable(recovery, "便当", "已全部使用")
    enough = _manual_two_city_strength_enough(status, required)
    message = "已满足需求，返回交易页。" if enough else "仍需补给，继续检查可用资源。"
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY,
        f"跑商补疲劳：便当后剩余疲劳 {status['remaining']}，安全需求 {required}，{message}",
        event="manual_two_city_strength_bento_enough" if enough else "manual_two_city_strength_bento_not_enough",
        data={"phase": phase, "status": status, "required": required},
    )
    if enough:
        # CloseStrengthPageForTrade checks the current page before leaving it.
        state["skip_next_drink_check"] = True
    return {
        "used": True,
        "resource": "便当",
        "enough": enough,
        "return_trade": enough,
        "strength_page_ready": True,
        "status": status,
    }


def _fatigue_preview_values(entries: list[dict[str, Any]], x: int) -> set[int]:
    return {
        value for entry in entries
        if abs(entry["center_x"] - x) <= 55 and 367 <= entry["center_y"] < 408
        and (value := parse_integer(entry["text"], max_digits=4)) is not None
    }


def _fatigue_recovery_baseline(
    status: dict[str, int], entries: list[dict[str, Any]], restore: int,
) -> dict[str, int] | None:
    # The exchange can lag one natural tick behind the refill sheet. Update
    # the baseline only with a matching pair on that sheet. A missing preview
    # keeps the old, exact post-click requirement for legacy layouts.
    current = _fatigue_preview_values(entries, 496)
    projected = _fatigue_preview_values(entries, 782)
    if len(current) > 1 or len(projected) > 1:
        return None
    if not current or not projected:
        if current and current != {status["current"]}:
            return None
        if projected and projected != {max(0, status["current"] - restore)}:
            return None
        return status
    value = next(iter(current))
    if (status["current"] - value not in (0, 1) or not 0 < value <= status["total"]
            or projected != {max(0, value - restore)}):
        return None
    return {**status, "current": value, "remaining": status["total"] - value}


def _fatigue_medicine_matches(resource: str, texts: list[str], *, require_identity: bool = False) -> bool:
    # A weak conflicting candidate vetoes payment. Only high-confidence labels
    # or an unambiguous before/after pair may authorize a specific item.
    joined = "".join(clean_text(text) for text in texts)
    if "桦石" in joined:
        return False
    other_names = [name.split("提神")[-1] for name in FATIGUE_MEDICINE_RESOURCES if name != resource]
    if any(name in joined for name in other_names):
        return False
    units = set(re.findall(r"(?:消除|恢复):?(\d+)点?疲劳", joined))
    if units and units != {str(FATIGUE_MEDICINE_RESOURCES[resource]["restore"])}:
        return False
    return not require_identity or resource in joined or bool(units)


def _manual_two_city_medicine_popup(
    context: Context, name: str,
) -> tuple[bool, list[dict[str, Any]], list[str], int | None]:
    image = _manual_two_city_screencap(context)
    detail = _manual_two_city_ocr_detail_from_image(
        context, name, FATIGUE_MEDICINE_POPUP_TEXTS + ["库存不足", "数量不足", "无库存", "没有可用"],
        image, roi=FATIGUE_MEDICINE_POPUP_ROI,
    )
    trusted = _ocr_entries_from_detail(detail, verified=True)
    # The quantity is the number between the +/- controls, not the inventory
    # or fatigue amount. Even the default value of one must be visible.
    amounts = [
        e for e in _ocr_entries_from_detail(detail)
        if 450 <= e["center_x"] <= 800 and 435 <= e["center_y"] <= 520
        and re.search(r"\d", e["text"])
    ]
    count = None
    inventory = medicine_inventory_count(_verified_texts(trusted))
    if inventory and len(amounts) == 1 and amounts[0] in trusted:
        raw = amounts[0]["text"]
        local = ""
        if (parse_integer(raw) or 0) > inventory:
            # OCR often reads the slash as 1. Re-read just the slider on
            # the same image, never a frame following another adjustment.
            cropped = _manual_two_city_ocr_detail_from_image(
                context, name + "Quantity", r".+", image, roi=[582, 449, 116, 32], only_rec=True,
            )
            local = unique_value(_verified_texts(_ocr_entries_from_detail(cropped, verified=True))) or ""
            merged = re.fullmatch(r"(\d{1,4})1" + str(inventory), normalize_number(raw))
            if merged and "/" not in normalize_number(local) and getattr(image, "shape", ())[:2] == (720, 1280):
                proposed = f"{merged[1]}/{inventory}"
                if matches_numeric_strip(image[452:477, 594:688], proposed):
                    local = proposed
        unit = unique_value(
            int(m[1]) for e in trusted if (m := re.search(r"消除(\d+)点疲劳", clean_text(e["text"])))
        )
        count = selection_count(raw, inventory, corroborated=local,
                                before=unique_value(_fatigue_preview_values(trusted, 496)),
                                after=unique_value(_fatigue_preview_values(trusted, 782)), unit=unit or 0)
    return bool(getattr(detail, "hit", False)), trusted, _ocr_texts_from_detail(detail), count


def _manual_two_city_try_medicine_recovery(
    context: Context,
    state: dict[str, Any],
    resource: str,
    *,
    required: int,
    status: dict[str, int] | None,
    phase: str,
    available: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    recovery = _manual_two_city_strength_recovery_state(state)
    allowed, skip_reason, limit, used = _manual_two_city_medicine_limit_state(state, resource)
    if not allowed:
        _manual_two_city_recovery_log_skip_once(state, resource, skip_reason)
        return {
            "used": False,
            "resource": resource,
            "reason": "not_allowed",
            "limit": limit,
            "used_count": used,
        }
    def stop_unverified(reason: str) -> dict[str, Any]:
        return _manual_two_city_unverified_recovery(state, resource, phase, f"{resource}{reason}，已停止补给，请核对使用次数。")

    if not status or not status.get("total") or not status.get("current"):
        return stop_unverified("使用前未能核实疲劳值")
    resource_key = {
        "提神棒棒糖": "Lollipop",
        "提神口香糖": "Gum",
        "仙人掌提神跳糖": "CactusCandy",
    }.get(resource, "Medicine")
    card_unavailable, card_texts = _manual_two_city_medicine_card_unavailable(context, resource, resource_key)
    if card_unavailable:
        _manual_two_city_recovery_mark_unavailable(recovery, resource, "卡片不可用")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"跑商补疲劳：{resource} 卡片不可用，跳过。",
            level="warning",
            event="manual_two_city_strength_medicine_card_unavailable",
            data={"phase": phase, "resource": resource, "texts": card_texts[:20]},
        )
        return {"used": False, "resource": resource, "reason": "card_unavailable"}

    clicked, _ = _manual_two_city_click_ocr_text(
        context,
        f"ManualTwoCityStrengthTap{resource_key}",
        [resource],
        roi=FATIGUE_MEDICINE_POPUP_ROI,
        verified=True,
        delay=0.8,
    )
    if not clicked:
        return stop_unverified("入口未核实")

    popup_hit, popup_entries, popup_texts, selected = _manual_two_city_medicine_popup(
        context, f"ManualTwoCityStrength{resource_key}Popup",
    )
    trusted = _verified_texts(popup_entries)
    inventory = medicine_inventory_count(trusted)
    if not popup_hit or "桦石" in "".join(popup_texts):
        return stop_unverified("使用弹窗未核实")
    if not _fatigue_medicine_matches(resource, popup_texts):
        return stop_unverified("弹窗药品或单份恢复量与所选不符")
    if medicine_no_inventory_seen(trusted) or inventory == 0:
        reason = "库存不足"
        _manual_two_city_recovery_mark_unavailable(recovery, resource, reason)
        _manual_two_city_click(context, FATIGUE_MEDICINE_CANCEL_TARGET, 0.8)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"跑商补疲劳：{resource} {reason}，继续尝试下一种资源。",
            level="warning",
            event="manual_two_city_strength_medicine_unavailable",
            data={
                "phase": phase,
                "resource": resource,
                "inventory": inventory,
                "cancel_clicked": True,
                "texts": popup_texts[:20],
            },
        )
        return {"used": False, "resource": resource, "reason": reason}

    if (inventory is None or inventory != medicine_inventory_count(popup_texts)
            or medicine_no_inventory_seen(popup_texts)):
        return stop_unverified("库存未核实")

    use_plan = _manual_two_city_medicine_target_count(
        state,
        resource,
        required=required,
        status=status,
        inventory=inventory,
        limit=limit,
        used=used,
    )
    target_count = int(use_plan.get("target_count") or 0)
    if target_count <= 0:
        _manual_two_city_click(context, FATIGUE_MEDICINE_CANCEL_TARGET, 0.8)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"跑商补疲劳：{resource} 本次无需使用，取消弹窗并继续检查。",
            level="warning",
            event="manual_two_city_strength_medicine_no_need",
            data={"phase": phase, "resource": resource, "use_plan": use_plan, "status": status, "required": required},
        )
        return {"used": False, "resource": resource, "reason": "target_count_zero", "use_plan": use_plan}

    # The picker may overread a count or miss it entirely. Replace its estimate
    # with the popup inventory before consuming even the first partial dose.
    others = {
        item: value for item, value in (available or {}).items()
        if item != resource and item not in recovery["unavailable"]
    }
    restore = use_plan["restore"] * target_count
    total_restore = restore + sum(value or 0 for value in others.values())
    if total_restore < use_plan["gap"]:
        if None in others.values():
            return stop_unverified("和其他已启用补给的库存不足以确认能完成行程")
        _manual_two_city_mark_recovery_budget_insufficient(
            state, phase=phase, status=status, required=required, reason="actual_budget_insufficient",
            budget={"kind": "popup", "resource": resource, "inventory": inventory,
                    "restore_budget": total_restore, "other_resources": others},
        )
        return {"used": False, "resource": resource, "stop_pending": True}

    adjust_result = _manual_two_city_adjust_medicine_popup_count(
        context,
        resource_key,
        target_count,
        use_max=bool(use_plan.get("use_max")),
    )
    if not adjust_result.get("clicked"):
        return stop_unverified("调整使用数量失败")

    if target_count > 1:
        popup_hit, popup_entries, popup_texts, selected = _manual_two_city_medicine_popup(
            context, f"ManualTwoCityStrength{resource_key}Adjusted",
        )
        trusted = _verified_texts(popup_entries)
    buttons = [
        (int(e["center_x"]), int(e["center_y"])) for e in popup_entries
        if clean_text(e["text"]) in FATIGUE_CONFIRM_TEXTS
        and abs(e["center_x"] - FATIGUE_MEDICINE_CONFIRM_TARGET[0]) <= 110
        and abs(e["center_y"] - FATIGUE_MEDICINE_CONFIRM_TARGET[1]) <= 55
    ]
    if (not popup_hit or "桦石" in "".join(popup_texts) or medicine_inventory_count(trusted) != inventory
            or medicine_inventory_count(popup_texts) != inventory
            or not _manual_two_city_texts_contain(trusted, ["当前疲劳值", "补充后疲劳值", "请选择补充次数"])
            or selected != target_count or len(buttons) != 1):
        return stop_unverified("使用数量或确认按钮未核实")

    if not _fatigue_medicine_matches(resource, popup_texts):
        return stop_unverified("弹窗药品或单份恢复量与所选不符")
    baseline = _fatigue_recovery_baseline(status, popup_entries, restore)
    if baseline is None:
        return stop_unverified("疲劳预览与恢复量不符")
    if not (_fatigue_medicine_matches(resource, trusted, require_identity=True)
            or (_fatigue_preview_values(popup_entries, 496) and _fatigue_preview_values(popup_entries, 782)
                and baseline["current"] >= restore)):
        return stop_unverified("未能核实药品名称或恢复量")
    pending = {"inventory_count": inventory, "use_plan": use_plan, "adjust_result": adjust_result}
    recovery["pending"][resource] = pending
    try:
        _manual_two_city_click(context, buttons[0], 1.2)
        after = _manual_two_city_observe_recovery(
            context, f"ManualTwoCityStrength{resource_key}After", baseline, restore,
        )
    except (OSError, RuntimeError):
        return stop_unverified("确认结果未知")
    if not after:
        return stop_unverified("确认后未能核实疲劳变化")
    recovery["pending"].pop(resource, None)
    state["strength_recovery_last_status"] = after
    _manual_two_city_resource_used(
        state,
        resource,
        "medicine",
        count=target_count,
        pending=pending,
    )
    state["skip_next_drink_check"] = True
    return {
        "used": True,
        "resource": resource,
        "return_trade": True,
        "inventory_count": inventory,
        "count": target_count,
        "use_plan": use_plan,
        "adjust_result": adjust_result,
    }


def _manual_two_city_try_huashi_recovery(
    context: Context,
    state: dict[str, Any],
    *,
    phase: str,
    budget: _MedicineBudget | None = None,
) -> dict[str, Any]:
    recovery = _manual_two_city_strength_recovery_state(state)
    resource = "桦石"
    allowed, skip_reason, limit, used = _manual_two_city_medicine_limit_state(state, resource, huashi=True)
    if not allowed:
        if "最高" in skip_reason:
            _manual_two_city_recovery_mark_unavailable(recovery, resource, skip_reason)
        _manual_two_city_recovery_log_skip_once(state, resource, skip_reason)
        return {
            "used": False,
            "resource": resource,
            "reason": "not_allowed",
            "limit": limit,
            "used_count": used,
        }

    before = state.get("strength_recovery_last_status") or {}

    def stop_unverified(reason: str) -> dict[str, Any]:
        return _manual_two_city_unverified_recovery(state, resource, phase, reason)

    if not before.get("total") or not before.get("current"):
        return stop_unverified("未能核实补给前的疲劳值，已停止使用桦石。")

    # No medicine is left to try. Its picker estimate may have been invalidated
    # by an empty inventory popup, so only count remaining Huashi uses here.
    required = _manual_two_city_required_fatigue_for_strength_check(state, phase=phase)
    if required <= 0 or _manual_two_city_strength_enough(before, required):
        return {"used": False, "resource": resource, "reason": "not_needed"}
    if budget and budget.huashi_conflict:
        return stop_unverified("桦石每日限购次数识别结果不一致，已停止补给。")
    picker_daily = budget.huashi_daily if budget else None
    configured, _ = _manual_two_city_config_remaining_count(state, resource, "huashi")

    def insufficient(status: dict[str, int], count: int, restore: int) -> bool:
        # Over-fatigue must be repaid before any restored amount is spendable.
        possible = min(status["total"], status["total"] - status["current"] + count * restore)
        if possible >= required:
            return False
        _manual_two_city_mark_recovery_budget_insufficient(
            state, phase=phase, status=status, required=required, reason="actual_budget_insufficient",
            budget={"kind": "huashi", "actual_count": count, "restore": restore,
                    "restore_budget": max(0, possible - status["remaining"])},
        )
        return True

    max_uses = configured if picker_daily is None else min(configured, picker_daily)
    if insufficient(before, max_uses, HUASHI_RESTORE_DEFAULT):
        return {"used": False, "resource": resource, "stop_pending": True}

    clicked, click_texts = _manual_two_city_click_ocr_text(
        context,
        "ManualTwoCityStrengthTapHuashi",
        [resource],
        roi=FATIGUE_HUASHI_ROI,
        verified=True,
        delay=1.0,
    )
    if not clicked:
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：未识别到桦石入口，停止补疲劳。",
            level="warning",
            event="manual_two_city_strength_huashi_entry_missing",
            data={"phase": phase, "texts": click_texts[:20]},
        )
        return stop_unverified("未能核实桦石补给入口或点击未生效，已停止补给。")

    def cancel_prompt(rows: list[dict[str, Any]]) -> bool:
        cancel = [(int(e["center_x"]), int(e["center_y"])) for e in rows
                  if clean_text(e["text"]) == "取消"
                  and 160 <= e["center_x"] <= 540 and 400 <= e["center_y"] <= 650]
        if len(cancel) != 1:
            return False
        _manual_two_city_click(context, cancel[0], 0.8)
        return True

    shop_hit, shop_entries, shop_texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityStrengthHuashiShopPrompt",
        FATIGUE_HUASHI_SHOP_PROMPT_TEXTS,
        verified=True,
    )
    if shop_hit:
        _manual_two_city_recovery_mark_unavailable(recovery, resource, "购买次数不足")
        if not cancel_prompt(shop_entries):
            return stop_unverified("未能核实桦石弹窗取消按钮，已停止补给。")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：桦石购买次数不足，停止补疲劳。",
            level="warning",
            event="manual_two_city_strength_huashi_shop_prompt",
            data={"phase": phase, "texts": shop_texts[:20]},
        )
        return {"used": False, "resource": resource, "reason": "shop_prompt"}

    notice_hit, entries, notice_texts = _manual_two_city_ocr_entries(
        context,
        "ManualTwoCityStrengthHuashiNotice",
        FATIGUE_HUASHI_NOTICE_TEXTS,
        verified=True,
    )
    if huashi_exhausted_seen(notice_texts):
        _manual_two_city_recovery_mark_unavailable(recovery, resource, "次数不足")
        if not cancel_prompt(entries):
            return stop_unverified("未能核实桦石弹窗取消按钮，已停止补给。")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：桦石今日次数不足或已达上限。",
            level="warning",
            event="manual_two_city_strength_huashi_exhausted",
            data={"phase": phase, "texts": notice_texts[:20]},
        )
        return {"used": False, "resource": resource, "reason": "exhausted"}
    notice = huashi_notice_from_texts(_verified_texts(entries))
    # Use the confirmation text on the SAME frame as the quote, never the
    # medicine dialog's fixed coordinates on an unchanged fatigue picker.
    # The fatigue refill sheet uses 补充, sometimes merged with the checkmark.
    # Only that sheet's lower button can authorize the new label.
    buttons = []
    for entry in entries:
        label = clean_text(entry["text"]).lstrip("√✓✔")
        x, y = int(entry["center_x"]), int(entry["center_y"])
        if label not in FATIGUE_CONFIRM_TEXTS or not (680 <= x <= 1120 and 400 <= y <= 650):
            continue
        if label == "补充" and (abs(x - FATIGUE_MEDICINE_CONFIRM_TARGET[0]) > 110
                              or abs(y - FATIGUE_MEDICINE_CONFIRM_TARGET[1]) > 55):
            continue
        buttons.append((x, y))
    if not notice_hit or not notice or notice != huashi_notice_from_texts(notice_texts) or len(buttons) != 1:
        return stop_unverified("未能核实桦石消耗、疲劳恢复量和确认按钮，已停止补给。")

    baseline = _fatigue_recovery_baseline(before, entries, notice["restore"])
    if baseline is None:
        return stop_unverified("桦石补给的疲劳预览与恢复量不符，已停止补给。")
    daily, conflict = huashi_daily_evidence(_verified_texts(entries), notice_texts)
    if conflict or (daily is not None and picker_daily is not None and daily != picker_daily):
        return stop_unverified("桦石补给前后的可用次数不一致，已停止补给。")
    if daily is None:
        daily = picker_daily
    if daily is None:
        return stop_unverified("未能核实桦石今日可用次数，已停止补给。")
    if insufficient(baseline, min(configured, daily), notice["restore"]):
        return {"used": False, "resource": resource, "stop_pending": True}
    recovery["pending"][resource] = notice
    try:
        _manual_two_city_click(context, buttons[0], 1.2)
        after = _manual_two_city_observe_recovery(context, "ManualTwoCityHuashiAfter", baseline, notice["restore"])
        if not after:
            return stop_unverified("桦石确认后未能核实疲劳变化，已停止跑商，请核对余额和使用次数。")
    except (OSError, RuntimeError):
        return stop_unverified("桦石确认结果未知，已停止跑商，请核对余额和使用次数。")
    recovery["pending"].pop(resource, None)
    state["strength_recovery_last_status"] = after
    _manual_two_city_resource_used(state, resource, "huashi", pending=notice)
    state["skip_next_drink_check"] = True
    return {"used": True, "resource": resource, "return_trade": True, "notice": notice}


def _fatigue_clean_texts(texts: list[str]) -> list[str]:
    return [clean_text(text) for text in texts if str(text).strip()]


def _fatigue_has_any_text(texts: list[str], expected: list[str]) -> bool:
    cleaned = _fatigue_clean_texts(texts)
    return any(clean_text(item) and clean_text(item) in text for item in expected for text in cleaned)


def _fatigue_drink_task_entry() -> str:
    return _FATIGUE_DRINK_LOG_TASK_ENTRY or _manual_two_city_current_task_entry()


def _fatigue_drink_ocr(
    context: Context,
    name: str,
    *,
    roi: list[int] | None = None,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    return _manual_two_city_ocr_entries(context, name, FATIGUE_DRINK_OCR_EXPECTED, roi=roi, verified=True)


def _fatigue_is_drink_cost_confirm(texts: list[str]) -> bool:
    joined = "".join(_fatigue_clean_texts(texts))
    if _fatigue_has_any_text(texts, FATIGUE_DRINK_COST_CONFIRM_TEXTS):
        return True
    # The item name itself contains 银枝. A material count does not mean
    # the drink is free; a numeric price may replace 本次免费 on the next cup.
    return any(token in joined.replace("银枝气泡水", "") for token in (
        "花费", "消耗", "支付", "购买", "扣除", "桦石", "铁盟币", "银枝",
    ))


def _fatigue_drink_button(
    context: Context,
    entries: list[dict[str, Any]],
    labels: list[str],
    roi: tuple[int, int, int, int],
) -> bool:
    left, top, right, bottom = roi
    points = [
        (int(e["center_x"]), int(e["center_y"])) for e in entries
        if left <= e["center_x"] <= right and top <= e["center_y"] <= bottom
        and clean_text(e["text"]).strip("√✓✔!！") in labels
    ]
    if len(points) != 1:
        return False
    _manual_two_city_click(context, points[0], 0.8)
    return True


def _fatigue_click_drink_select(context: Context, name: str) -> bool:
    # Use the same frame for modal vetoes and for the amount on the button.
    image = _manual_two_city_screencap(context)
    full = _manual_two_city_ocr_detail_from_image(context, name + "Full", FATIGUE_DRINK_OCR_EXPECTED, image)
    texts = _ocr_texts_from_detail(full)
    if _fatigue_drink_page_kind(texts) != "drink_select":
        return False
    detail = _manual_two_city_ocr_detail_from_image(
        context, name, FATIGUE_DRINK_SELECT_TEXTS, image, roi=[700, 330, 520, 170],
    )
    entries = _ocr_entries_from_detail(detail, verified=True)
    if (_fatigue_is_drink_cost_confirm(_ocr_texts_from_detail(detail))
            or not any(clean_text(e["text"]) == "银枝气泡水" for e in entries)):
        return False
    if any(960 <= e["center_x"] <= 1210 and 375 <= e["center_y"] <= 465
           and re.search(r"\d", e["text"])
           for frame in (full, detail) for e in _ocr_entries_from_detail(frame)):
        return False
    return _fatigue_drink_button(context, entries, ["本次免费"], (960, 375, 1210, 465))


def _fatigue_cancel_drink(context: Context, entries: list[dict[str, Any]]) -> None:
    # Never use a fixed-coordinate fallback on an unknown confirmation.
    _fatigue_drink_button(context, entries, ["取消", "关闭"], (160, 420, 540, 640))


def _fatigue_drink_page_kind(texts: list[str]) -> str:
    joined = "".join(_fatigue_clean_texts(texts))
    # Both 桦石 and 银枝 are normal labels on the recovery picker. This
    # branch only navigates to the bar and must not confirm any overlay.
    if ("前往休息区" in joined and any(k in joined for k in ("请选择恢复疲劳值方式", "前往便当柜", "FATIGUE"))
            and not any(k in joined for k in ("确认", "确定", "取消", "是否", "不再提醒"))):
        return "strength_page"
    if _fatigue_is_drink_cost_confirm(texts):
        return "cost_confirm"
    if _fatigue_has_any_text(texts, FATIGUE_DRINK_UNAVAILABLE_TEXTS):
        return "unavailable"
    if _fatigue_has_any_text(texts, FATIGUE_DRINK_SKIP_CONFIRM_TEXTS):
        return "skip_confirm"
    if "还要再喝" in joined or "再喝一杯" in joined or "再来一杯" in joined:
        return "repeat_confirm"
    if any(token in joined for token in ("确认", "确定", "取消", "是否", "不再提醒")):
        return "confirm_popup"
    if any(word in joined for word in FATIGUE_DRINK_SELECT_TEXTS):
        return "drink_select"
    if "休息区" in joined or "所有城市合计每日提供" in joined:
        return "rest_area"
    if ("疲劳值已消除" in joined or "疲劳已消除" in joined
            or ("心意" in joined and "剩余" in joined and "分钟" in joined and "当前生效" not in joined)):
        return "result_popup"
    if _fatigue_has_any_text(texts, FATIGUE_DRINK_SKIP_TEXTS):
        return "skip"
    return "unknown"


def _fatigue_finish_one_drink(context: Context, *, attempt: int, timeout: float = 16.0) -> str:
    # Called only after selecting an explicitly free cup. A delayed response
    # must not retransmit a confirmation or change the user's reminder setting.
    start = time.monotonic()
    sent: set[str] = set()
    while time.monotonic() - start < timeout:
        _, entries, texts = _fatigue_drink_ocr(context, f"FatigueDrinkFinishProbe{attempt:03d}")
        kind = _fatigue_drink_page_kind(texts)
        trusted = _verified_texts(entries)
        if kind == "cost_confirm":
            _fatigue_cancel_drink(context, entries)
            return kind
        if kind == "unavailable":
            return kind
        if kind in sent or kind != _fatigue_drink_page_kind(trusted):
            time.sleep(0.45)
            continue
        if kind == "result_popup":
            _manual_two_city_click(context, (640, 500), 0.8)
            return "done"
        if kind == "skip":
            if _fatigue_drink_button(context, entries, FATIGUE_DRINK_SKIP_TEXTS, (1040, 0, 1280, 120)):
                sent.add(kind)
                continue
        if kind in {"confirm_popup", "repeat_confirm", "skip_confirm"}:
            labels = ["确认", "确定"]
            joined = "".join(_fatigue_clean_texts(trusted))
            # The special repeat dialog warns about overwriting the previous
            # buff. It appears only after the explicitly free drink selection.
            if kind == "repeat_confirm":
                valid = ("失效时间" in joined and "还要再喝一杯" in joined and "当前生效" in joined)
                labels = FATIGUE_DRINK_REPEAT_TEXTS
            elif kind == "skip_confirm":
                valid = _fatigue_has_any_text(trusted, FATIGUE_DRINK_SKIP_CONFIRM_TEXTS)
                labels += FATIGUE_DRINK_SKIP_TEXTS
            else:
                valid = any(clean_text(e["text"]).strip("!！") == "本次免费"
                            and 300 <= e["center_x"] <= 920 and e["center_y"] < 410 for e in entries)
            if kind != "skip_confirm" and sent.intersection({"confirm_popup", "repeat_confirm", "skip"}):
                valid = False
            if not valid or not _fatigue_drink_button(context, entries, labels, (720, 430, 1130, 640)):
                _fatigue_cancel_drink(context, entries)
                return "unverified_confirmation"
            sent.add(kind)
            continue
        time.sleep(0.45)
    return "timeout"


def _fatigue_record_drink_used(state: dict[str, Any], count: int) -> None:
    if count <= 0:
        return
    used = state.setdefault("used", {})
    used["喝酒"] = int(used.get("喝酒") or 0) + count


def _run_fatigue_drink_until_cost(
    context: Context,
    *,
    state: dict[str, Any],
    task_entry: str,
    max_attempts: int,
) -> int:
    global _FATIGUE_DRINK_LOG_TASK_ENTRY
    previous_task_entry = _FATIGUE_DRINK_LOG_TASK_ENTRY
    _FATIGUE_DRINK_LOG_TASK_ENTRY = task_entry
    drank_count = 0
    stop_reason = "max_attempts"
    probe_step = 0
    max_probe_steps = max(max_attempts * 6, max_attempts + 8)
    try:
        _append_user_log(
            task_entry,
            "喝酒：只选择明确标有「本次免费」的银枝气泡水。",
            event="fatigue_drink_loop_started",
            data={"max_attempts": max_attempts, "max_probe_steps": max_probe_steps},
        )
        attempt = 1
        while attempt <= max_attempts and probe_step < max_probe_steps:
            probe_step += 1
            _, entries, texts = _fatigue_drink_ocr(context, f"FatigueDrinkLoopProbe{attempt:03d}")
            kind = _fatigue_drink_page_kind(texts)
            if kind in {"cost_confirm", "confirm_popup", "repeat_confirm", "skip_confirm"}:
                _fatigue_cancel_drink(context, entries)
                stop_reason = kind
                break
            if kind == "unavailable":
                stop_reason = "unavailable"
                break
            if kind == "result_popup":
                # The previous receipt was already dismissed. Wait for it to
                # disappear rather than sending another click into a new page.
                time.sleep(0.45)
                continue
            if kind in {"strength_page", "rest_area"}:
                if kind == "strength_page":
                    clicked = _fatigue_drink_button(context, entries, ["前往休息区"], (1010, 150, 1250, 645))
                else:
                    clicked, _ = _manual_two_city_click_ocr_text(
                        context, f"FatigueDrinkTapRestArea{attempt:03d}", ["喝一杯"],
                        roi=[720, 260, 490, 115], verified=True, delay=1.0,
                    )
                if not clicked:
                    stop_reason = "entry_click_failed"
                    break
                continue
            if kind != "drink_select" or not _fatigue_click_drink_select(
                context, f"FatigueDrinkTapSilverSoda{attempt:03d}",
            ):
                stop_reason = "free_drink_unverified"
                break
            result = _fatigue_finish_one_drink(context, attempt=attempt)
            if result == "done":
                drank_count += 1
                _fatigue_record_drink_used(state, 1)
                _append_user_log(
                    task_entry,
                    f"喝酒：已完成第 {drank_count} 杯。",
                    event="fatigue_drink_one_done",
                    data={"attempt": attempt, "drank_count": drank_count},
                )
                attempt += 1
                continue
            if result == "cost_confirm":
                stop_reason = "cost_confirm"
                break
            if result == "unavailable":
                state.setdefault("unavailable", {})["喝酒"] = "次数或城市条件不可用"
                stop_reason = "unavailable"
                break
            stop_reason = result
            _append_user_log(
                task_entry,
                f"喝酒：第 {attempt} 杯等待结果异常（{result}），停止喝酒循环。",
                level="warning",
                event="fatigue_drink_loop_interrupted",
                data={"attempt": attempt, "result": result},
            )
            break
        if attempt > max_attempts and stop_reason == "max_attempts":
            stop_reason = "target_reached"
        if probe_step >= max_probe_steps and attempt <= max_attempts:
            stop_reason = "probe_step_limit"
            _append_user_log(
                task_entry,
                f"喝酒：页面状态连续检查 {probe_step} 次仍未完成目标，停止喝酒循环。",
                level="warning",
                event="fatigue_drink_probe_step_limit",
                data={"attempt": attempt, "drank_count": drank_count, "max_attempts": max_attempts},
            )
        _append_user_log(
            task_entry,
            f"喝酒：循环结束，本次完成 {drank_count}/{max_attempts} 杯，停止原因 {stop_reason}。",
            event="fatigue_drink_loop_finished",
            data={"drank_count": drank_count, "max_attempts": max_attempts, "stop_reason": stop_reason, "used": dict(state.get("used") or {})},
        )
        if stop_reason != "target_reached":
            state.setdefault("unavailable", {})["喝酒"] = stop_reason
            _append_user_log(
                task_entry, "喝酒：暂无可核实的免费饮品或未取得饮用结果，本轮停止喝酒，返回交易页。",
                event="fatigue_drink_stopped", data={"reason": stop_reason},
            )
        state["stop_reason"] = stop_reason
        return drank_count
    finally:
        _FATIGUE_DRINK_LOG_TASK_ENTRY = previous_task_entry


@AgentServer.custom_action("manual_two_city_business_current_city_ready")
class ManualTwoCityBusinessCurrentCityReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        source = str(params.get("source") or "unknown").strip()
        texts = _ocr_texts(argv)
        legs = _manual_two_city_legs()
        if source == "city_page":
            current_city = _verified_city_title(argv.reco_detail)
            if not current_city:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY, "无法确认唯一城市标题，暂停本次进入交易所。",
                    level="warning", event="manual_two_city_current_city_unverified",
                )
                return False
        else:
            current_city = _manual_two_city_detect_current_city(texts, legs)
        state = _manual_two_city_state()
        state.pop("buy_selection_verified_cargo_load", None)
        leg = _manual_two_city_active_leg()
        phase = str(state.get("trade_phase") or "").strip().lower()
        pre_buy_cleanup = bool(state.get("pre_buy_cleanup"))
        # Returning to the destination must not advance an unfinished sale.
        # AfterSell owns leg/round advancement; cleanup sales belong to the buy leg.
        preserved_sell_leg = bool(
            current_city
            and phase == "sell"
            and not pre_buy_cleanup
            and current_city == normalize_city_name(str(leg.get("sell_city") or "").strip())
        )
        if current_city:
            state["current_city"] = current_city
            if not preserved_sell_leg:
                leg = _manual_two_city_set_active_leg_by_city(current_city)
        if current_city:
            message = (
                f"当前位置识别（{source}）：{current_city}，"
                f"执行 {leg.get('buy_city') or '-'} -> {leg.get('sell_city') or '-'}"
            )
        else:
            message = (
                f"当前位置识别（{source}）：未识别，"
                f"沿用 {leg.get('buy_city') or '-'} -> {leg.get('sell_city') or '-'}"
            )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            message,
            event="manual_two_city_current_city_ready",
            data={
                "source": source,
                "current_city": current_city,
                "active_leg_index": _manual_two_city_state().get("active_leg_index"),
                "trade_phase": phase,
                "pre_buy_cleanup": pre_buy_cleanup,
                "preserved_sell_leg": preserved_sell_leg,
                "completed_rounds": state.get("completed_rounds", 0),
                "leg": leg,
                "texts": texts[:40],
            },
        )
        _json_payload(
            "manual_two_city_business_current_city_ready",
            {"ok": True, "source": source, "current_city": current_city, "leg": leg},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_should_read_city_page")
class ManualTwoCityBusinessShouldReadCityPageAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        current_city = normalize_city_name(str(state.get("current_city") or "").strip())
        should_read = not bool(current_city)
        if not should_read:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"当前位置已在主界面识别为 {current_city}，跳过城市页重复识别。",
                event="manual_two_city_skip_city_page_current_city_read",
                data={"current_city": current_city},
            )
        _json_payload(
            "manual_two_city_business_should_read_city_page",
            {"ok": should_read, "current_city": current_city},
        )
        return should_read


@AgentServer.custom_action("manual_two_city_business_use_buy_books")
class ManualTwoCityBusinessUseBuyBooksAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        if (_is_stopping(context) or state.get("transaction_verification_required")
                or state.get("market_replan_failed") or state.get("buy_cargo_verification_pending")):
            return False
        city = leg.get("buy_city") or ""
        marker = _manual_two_city_leg_run_marker(state, leg)
        batches = _manual_two_city_book_batches(leg.get("restock"))
        try:
            journal = _manual_two_city_restock_journal(state, city)
            outstanding = journal.check()
        except RestockError as exc:
            return _manual_two_city_stop_unconfirmed_book(state, str(exc))
        if outstanding and not _manual_two_city_buy_book_usage(state, leg).get("attempted"):
            # Stock, prices and destination can all change between runs. Do
            # not treat earlier consumption as new stock or authorize a bulk buy.
            resumed = dict(marker=marker, attempted=True, requested=sum(batches), used=0,
                           previously_stocked=True, checkpoint=outstanding)
            state.setdefault("buy_book_usage_by_leg", {})[marker] = resumed
            state["buy_books_current_usage"] = resumed
            state.pop("buy_selection_skip_restock_quick_buy", None)
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"{city} 上次已核实使用 {outstanding['used']} 本进货书，尚未完成买入。"
                "本次不再用书，按当前货架重新逐项选货并核价。",
                level="warning", event="manual_two_city_restock_resumed",
            )
            return True
        if _manual_two_city_existing_cargo_limited_buy(state):
            cargo_load = state.get("buy_selection_existing_cargo_load")
            restock_loss = state.get("buy_selection_existing_cargo_loss")
            state["buy_selection_skip_restock_quick_buy"] = True
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    "进货书：货仓已有大量本地货，使用进货书后的可买载量预计低于计划 50%，"
                    "本段跳过进货书，按剩余仓位补货。"
                ),
                level="warning",
                event="manual_two_city_buy_books_skipped_existing_cargo_limit",
                data={"leg": leg, "cargo_load": cargo_load, "restock_loss": restock_loss},
            )
            _json_payload(
                "manual_two_city_business_use_buy_books",
                {
                    "ok": True,
                    "restock": 0,
                    "reason": "existing_cargo_limited",
                    "leg": leg,
                    "cargo_load": cargo_load,
                    "restock_loss": restock_loss,
                },
            )
            return True
        state.pop("buy_selection_skip_restock_quick_buy", None)
        if not batches:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"进货书：{leg.get('buy_city') or '当前城市'} 本段无需使用进货书。",
                event="manual_two_city_buy_books_skipped",
                data={"leg": leg},
            )
            _json_payload("manual_two_city_business_use_buy_books", {"ok": True, "restock": 0})
            return True

        usage_by_leg = state.setdefault("buy_book_usage_by_leg", {})
        if not isinstance(usage_by_leg, dict):
            usage_by_leg = {}
            state["buy_book_usage_by_leg"] = usage_by_leg
        previous_usage = usage_by_leg.get(marker)
        if isinstance(previous_usage, dict) and previous_usage.get("attempted"):
            state["buy_books_current_usage"] = previous_usage
            closed, close_texts = _manual_two_city_close_buy_book_menu(
                context,
                "ManualTwoCityBuyBooksRetryCloseOverlay",
            )
            if not closed:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "进货书：本路段已尝试使用，恢复时检测到道具弹窗仍未关闭，停止以避免重复消耗。",
                    level="error",
                    event="manual_two_city_buy_books_retry_overlay_close_failed",
                    data={"marker": marker, "usage": previous_usage, "texts": close_texts[:30]},
                )
                _json_payload(
                    "manual_two_city_business_use_buy_books_failed",
                    {"ok": False, "reason": "retry_overlay_close_failed", "usage": previous_usage},
                )
                return _manual_two_city_stop_unconfirmed_book(state)
            if previous_usage.get("error") or previous_usage.get("pending_confirmation"):
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "进货书：上次用书数量未能完整确认，停止本路段重试，避免重复消耗或误记库存。",
                    level="error", event="manual_two_city_buy_books_retry_unconfirmed",
                    data={"marker": marker, "usage": previous_usage},
                )
                return _manual_two_city_stop_unconfirmed_book(state)
            if _manual_two_city_buy_book_shortfall(state, leg):
                state["buy_selection_skip_restock_quick_buy"] = True
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    "进货书：本路段已经执行过进货书步骤，恢复重试时不再重复使用。"
                    f"实际使用 {previous_usage.get('used', 0)}/{previous_usage.get('requested', sum(batches))} 本。"
                ),
                level="warning",
                event="manual_two_city_buy_books_retry_skipped",
                data={"marker": marker, "usage": previous_usage, "texts": close_texts[:20]},
            )
            _json_payload(
                "manual_two_city_business_use_buy_books",
                {"ok": True, "reason": "already_attempted", "usage": previous_usage},
            )
            return True

        usage: dict[str, Any] = {
            "marker": marker,
            "attempted": True,
            "requested": sum(batches),
            "used": 0,
            "requested_batches": list(batches),
            "used_batches": [],
            "inventory_samples": [],
            "inventory_shortfall": False,
            "popup_samples": [],
        }
        usage_by_leg[marker] = usage
        state["buy_books_current_usage"] = usage
        try:
            pending_batches = list(enumerate(batches, start=1))
            while pending_batches:
                batch_index, batch = pending_batches.pop(0)
                retry = usage.get("pending_confirmation")
                buy_page_hit, _, buy_page_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBuyPageBeforeBook{batch_index:03d}",
                    BUY_PAGE_READY_TEXTS,
                )
                if not buy_page_hit:
                    raise RuntimeError(f"not on buy page before using book: {buy_page_texts[:12]}")

                opened, tool_texts = _manual_two_city_click_ocr_text(
                    context,
                    f"ManualTwoCityOpenBookTool{batch_index:03d}",
                    ["使用道具"],
                    roi=BUY_BOOK_TOOL_ROI,
                    fallback=BUY_BOOK_TOOL_TARGET,
                    delay=1.05,
                )
                if not opened:
                    raise RuntimeError(f"cannot open item tool: {tool_texts[:12]}")

                menu_hit, menu_entries, menu_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBookMenu{batch_index:03d}",
                    BUY_BOOK_MENU_TEXTS,
                    roi=BUY_BOOK_MENU_PANEL_ROI, include_score=True,
                )
                if not menu_hit:
                    raise RuntimeError(f"cannot find buy book menu item: {menu_texts[:12]}")

                inventory = _manual_two_city_book_inventory_from_entries(menu_entries)
                usage["inventory_samples"].append(inventory)
                if retry:
                    trusted_menu = [e for e in menu_entries
                                    if e.get("score") is not None and trusted_entry(e, min_score=.7)]
                    if (inventory != retry["owned_before"]
                            or _manual_two_city_book_inventory_from_entries(trusted_menu) != inventory):
                        raise RuntimeError(f"cannot verify unchanged book inventory after cancellation: {inventory}")
                if inventory == 0:
                    usage["inventory_shortfall"] = True
                    closed, close_texts = _manual_two_city_close_buy_book_menu(
                        context,
                        f"ManualTwoCityBookUnavailableClose{batch_index:03d}",
                    )
                    if not closed:
                        raise RuntimeError(f"buy book unavailable and item menu did not close: {close_texts[:12]}")
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            f"进货书：第 {batch_index} 批计划使用 {batch} 本，但当前库存为 0，"
                            "本路段将改用右上角全部买入，按实际库存补货。"
                        ),
                        level="warning",
                        event="manual_two_city_buy_book_unavailable",
                        data={"batch_index": batch_index, "batch": batch, "inventory": inventory, "leg": leg},
                    )
                    break

                book_entry = next(
                    (entry for entry in menu_entries if _manual_two_city_book_menu_row(entry)),
                    None,
                )
                if not isinstance(book_entry, dict):
                    raise RuntimeError(f"cannot locate buy book row: {menu_texts[:12]}")
                y = int(float(book_entry.get("center_y") or 0))
                _manual_two_city_click(context, (BUY_BOOK_MENU_USE_BUTTON_X, y), 1.0)

                popup_hit, popup_entries, popup_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBookPopup{batch_index:03d}",
                    BUY_BOOK_POPUP_TEXTS,
                    roi=BUY_BOOK_POPUP_ROI, include_score=True,
                )
                if not popup_hit:
                    raise RuntimeError(f"buy book popup did not open: {popup_texts[:12]}")

                # The menu can miss the small inventory digit. The confirmation
                # dialog is authoritative: a 1/1 selector cannot consume 3 books.
                # Legacy readers may provide only texts. Live menu records always
                # carry a score key, even when the score itself is unreadable.
                scored = "score" in book_entry
                counts = _manual_two_city_book_popup_counts_from_texts(
                    popup_texts, popup_entries if scored or popup_entries else None,
                )
                usage["popup_samples"].append(dict(counts))
                if counts["selected"] is None or counts["limit"] is None:
                    raise RuntimeError(f"cannot read buy book popup quantity: {popup_texts[:12]}")
                if retry and (counts["owned"] != retry["owned_before"] or counts["limit"] != retry["limit"]):
                    raise RuntimeError("book inventory or limit changed on reopening picker")
                available = [value for value in (inventory, counts["owned"], counts["limit"]) if value is not None]
                actual_batch = min(batch, *available)
                remaining_requested = int(usage["requested"]) - int(usage["used"])
                if any(value is not None and value < remaining_requested for value in (inventory, counts["owned"])):
                    usage["inventory_shortfall"] = True
                if counts["limit"] < batch:
                    usage["inventory_shortfall"] = True
                if actual_batch < counts["selected"]:
                    raise RuntimeError(f"buy book popup quantity exceeds available batch: {counts}")
                for _ in range(actual_batch - counts["selected"]):
                    _manual_two_city_click(context, BUY_BOOK_INCREMENT_TARGET, 0.35)

                _, quantity_entries, quantity_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBookQuantityBeforeConfirm{batch_index:03d}",
                    BUY_BOOK_POPUP_TEXTS,
                    roi=BUY_BOOK_POPUP_ROI, include_score=True,
                )
                confirmed_counts = _manual_two_city_book_popup_counts_from_texts(
                    quantity_texts, quantity_entries if scored or quantity_entries else None,
                )
                usage["popup_samples"].append(dict(confirmed_counts))
                if confirmed_counts["selected"] != actual_batch or confirmed_counts["limit"] != counts["limit"]:
                    raise RuntimeError(f"buy book quantity not confirmed: expected={actual_batch}, counts={confirmed_counts}")
                before = confirmed_counts["owned"] if confirmed_counts["owned"] is not None else inventory
                if before is None or any(v is not None and before != v for v in (inventory, counts["owned"])):
                    raise RuntimeError(f"cannot establish buy book inventory before confirmation: {inventory}, {confirmed_counts}")
                if retry:
                    if (actual_batch != retry["quantity"] or before != retry["owned_before"]
                            or not _manual_two_city_same_book_picker(
                                quantity_entries, quantity_texts, before, actual_batch, retry["limit"],
                            )):
                        raise RuntimeError("cannot independently verify unchanged book picker before retry")
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"进货书：原确认框仍在，重新打开后库存仍为 {before}，按原数量 {actual_batch} 本补点一次。",
                        level="warning", event="manual_two_city_book_confirmation_retry",
                    )
                usage["pending_confirmation"] = {
                    "quantity": actual_batch, "owned_before": before, "limit": counts["limit"], "retried": bool(retry),
                }
                _manual_two_city_require_input(context)
                journal = _manual_two_city_restock_journal(state, city)
                if not retry:
                    usage["checkpoint"] = journal.reserve(usage.get("checkpoint"), before, actual_batch)
                else:
                    journal.verify_reservation(usage["checkpoint"])
                _manual_two_city_require_input(context)
                confirmed, confirm_texts = _manual_two_city_click_ocr_text(
                    context,
                    f"ManualTwoCityConfirmBook{batch_index:03d}",
                    ["确认"],
                    roi=BUY_BOOK_CONFIRM_ROI,
                    delay=1.6,
                    verified=True,
                )
                if not confirmed:
                    raise RuntimeError(f"cannot confirm buy book use: {confirm_texts[:12]}")

                after_hit, after_entries, after_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBuyPageAfterBook{batch_index:03d}",
                    BUY_PAGE_READY_TEXTS, include_score=True,
                )
                _, overlay_entries, overlay_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBookOverlayAfterBook{batch_index:03d}",
                    r".+",
                    verified=True, include_score=True,
                )
                # Wait through a delayed close. Two matching frames alone do
                # not prove that the server has not consumed the books.
                if not retry and not after_hit and all(
                    _manual_two_city_same_book_picker(rows, raw, before, actual_batch, counts["limit"])
                    for rows, raw in ((after_entries, after_texts), (overlay_entries, overlay_texts))
                ):
                    closed, _ = _manual_two_city_close_buy_book_menu(context, f"ManualTwoCityBookRetryReset{batch_index:03d}")
                    if not closed:
                        raise RuntimeError("cannot close unchanged book picker")
                    pending_batches.insert(0, (batch_index, batch))
                    continue
                if _manual_two_city_book_overlay(overlay_entries):
                    raise RuntimeError(f"item overlay still open after using book: {overlay_texts[:12]}")
                if not after_hit:
                    after_hit, _, after_texts = _manual_two_city_ocr_entries(
                        context, f"ManualTwoCityBookDelayedClose{batch_index:03d}", BUY_PAGE_READY_TEXTS,
                    )
                    if not after_hit:
                        raise RuntimeError(f"buy page not ready after using book: {after_texts[:12]}")
                _manual_two_city_verify_book_inventory(context, f"ManualTwoCityVerifyBook{batch_index:03d}", before - actual_batch)
                usage["checkpoint"] = _manual_two_city_restock_journal(state, city).confirm(
                    usage["checkpoint"], before - actual_batch,
                )
                usage["used"] += actual_batch
                usage["used_batches"].append(actual_batch)
                usage.pop("pending_confirmation")

                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    (
                        f"进货书：第 {batch_index} 批实际使用 {actual_batch}/{batch} 本。"
                        + (f" 使用前库存 {inventory} 本。" if inventory is not None else "")
                    ),
                    level="warning" if actual_batch < batch else "info",
                    event="manual_two_city_buy_book_batch",
                    data={
                        "batch_index": batch_index,
                        "batch": batch,
                        "actual_batch": actual_batch,
                        "inventory": inventory,
                        "leg": leg,
                    },
                )
                if actual_batch < batch:
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            usage["error"] = error
            if _is_stopping(context) or state.get("transaction_verification_required"):
                return _manual_two_city_stop_unconfirmed_book(state)
            try:
                closed, close_texts = _manual_two_city_close_buy_book_menu(
                    context,
                    "ManualTwoCityBuyBooksFailureCloseOverlay",
                )
            except (RuntimeError, OSError) as close_error:
                closed, close_texts = False, [str(close_error)]
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"进货书使用异常：{error}。"
                    + ("已关闭道具弹窗，停止本次操作以避免误记用书数量。" if closed else "道具弹窗未能关闭，停止本次操作。")
                ),
                level="warning" if closed else "error",
                event="manual_two_city_buy_books_failed",
                data={
                    "leg": leg,
                    "batches": batches,
                    "usage": usage,
                    "overlay_closed": closed,
                    "close_texts": close_texts[:30],
                    "traceback": traceback.format_exc(limit=6),
                },
            )
            _json_payload("manual_two_city_business_use_buy_books_failed", {"ok": False, "error": error})
            return _manual_two_city_stop_unconfirmed_book(state)

        used_total = int(usage.get("used") or 0)
        requested_total = int(usage.get("requested") or 0)
        book_shortfall = bool(_manual_two_city_buy_book_shortfall(state, leg))
        if book_shortfall:
            state["buy_selection_skip_restock_quick_buy"] = True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"进货书：实际使用 {used_total}/{requested_total} 本。"
                + (" 进货书不足，本段按实际库存补货。" if book_shortfall else "继续选择计划商品。")
            ),
            level="warning" if used_total < requested_total else "info",
            event="manual_two_city_buy_books_done",
            data={"restock": used_total, "requested_restock": requested_total, "batches": batches, "leg": leg, "usage": usage},
        )
        _json_payload(
            "manual_two_city_business_use_buy_books",
            {"ok": True, "restock": used_total, "requested_restock": requested_total, "batches": batches, "usage": usage},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_apply_buy_haggle")
class ManualTwoCityBusinessApplyBuyHaggleAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        target_percent = _manual_two_city_buy_bargain_percent(leg)
        state["buy_page_final_bargain"] = 0
        use_haggle_book = _manual_two_city_bool(state.get("use_haggle_book"), False)
        if target_percent <= 0:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"砍价：{leg.get('buy_city') or '当前城市'} 本段无需砍价。",
                event="manual_two_city_buy_haggle_skipped",
                data={"leg": leg},
            )
            _json_payload("manual_two_city_business_apply_buy_haggle", {"ok": True, "target_percent": 0})
            return True

        book_budget = _manual_two_city_haggle_book_budget(state, "buy")
        try:
            click_count = 0
            haggle_books_used = book_budget["used"]
            current_percent: float | None = None
            final_percent: float | None = None
            stop_reason = ""
            start_time = time.perf_counter()
            while time.perf_counter() - start_time < HAGGLE_ACTION_TIMEOUT_SECONDS:
                # Only the immediate response to this iteration's request can
                # use its reservation. Never reconfirm after page recovery.
                can_request = (use_haggle_book and not book_budget.get("requested")
                               and haggle_books_used < HAGGLE_BOOK_MAX_USES_PER_TRADE)
                popup, current_percent = _manual_two_city_read_haggle_state(
                    context,
                    leg=leg,
                    target_percent=target_percent,
                    current_percent=current_percent,
                    click_count=click_count,
                    probe_name=f"ManualTwoCityBuyHaggleBookBeforeRead{click_count + 1:03d}",
                    allow_confirm=can_request,
                    book_budget=book_budget,
                    deadline=start_time + HAGGLE_ACTION_TIMEOUT_SECONDS,
                )
                if popup.get("status") == "confirmed":
                    haggle_books_used = max(haggle_books_used + 1, book_budget["used"])
                    book_budget["used"] = haggle_books_used
                    continue
                haggle_books_used = book_budget["used"]
                if popup.get("status") in {"skipped", "unavailable", "confirm_failed"}:
                    if popup.get("status") == "skipped":
                        stop_reason = "book_disabled" if not use_haggle_book else "book_limit_reached"
                    else:
                        stop_reason = str(popup.get("status") or "haggle_book_unavailable")
                    closed, close_texts = _manual_two_city_cancel_haggle_book_popup(
                        context,
                        f"ManualTwoCityBuyHaggleBookStop{click_count + 1:03d}",
                    )
                    if not closed:
                        raise RuntimeError(f"cannot close haggle book popup: {close_texts[:12]}")
                    break

                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"砍价：当前 {_manual_two_city_format_percent(current_percent)}%，目标 {target_percent}%。",
                    event="manual_two_city_buy_haggle_progress",
                    data={"current_percent": current_percent, "target_percent": target_percent, "click_count": click_count, "leg": leg},
                )
                if current_percent is not None and current_percent >= target_percent:
                    break

                stop_reason = _manual_two_city_click_haggle_button(
                    context, f"ManualTwoCityBuyHaggleButton{click_count + 1:03d}",
                    current_percent, use_haggle_book, book_budget,
                )
                if stop_reason:
                    break
                click_count += 1

                popup = _manual_two_city_confirm_buy_haggle_book_popup(
                    context,
                    leg=leg,
                    target_percent=target_percent,
                    current_percent=current_percent,
                    click_count=click_count,
                    probe_name=f"ManualTwoCityBuyHaggleBookAfterClick{click_count:03d}",
                    allow_confirm=can_request,
                    book_budget=book_budget,
                )
                if popup.get("status") == "confirmed":
                    haggle_books_used = max(haggle_books_used + 1, book_budget["used"])
                    book_budget["used"] = haggle_books_used
                    continue
                haggle_books_used = book_budget["used"]
                if popup.get("status") in {"skipped", "unavailable", "confirm_failed"}:
                    if popup.get("status") == "skipped":
                        stop_reason = "book_disabled" if not use_haggle_book else "book_limit_reached"
                    else:
                        stop_reason = str(popup.get("status") or "haggle_book_unavailable")
                    closed, close_texts = _manual_two_city_cancel_haggle_book_popup(
                        context,
                        f"ManualTwoCityBuyHaggleBookStop{click_count:03d}",
                    )
                    if not closed:
                        raise RuntimeError(f"cannot close haggle book popup: {close_texts[:12]}")
                    break

                unavailable_hit, _, unavailable_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCityBuyHaggleUnavailable{click_count:03d}",
                    BUY_HAGGLE_UNAVAILABLE_TEXTS,
                )
                if unavailable_hit:
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"砍价：识别到次数不足提示，但没有发现请求书确认弹窗，当前 {_manual_two_city_format_percent(current_percent)}%。",
                        level="warning",
                        event="manual_two_city_buy_haggle_unavailable_without_book_popup",
                        data={
                            "target_percent": target_percent,
                            "current_percent": current_percent,
                            "click_count": click_count,
                            "texts": unavailable_texts[:20],
                            "leg": leg,
                        },
                    )
                    stop_reason = "attempts_unavailable"
                    break

                time.sleep(0.35)
            else:
                stop_reason = "timeout"

            final_percent = _manual_two_city_read_buy_haggle_percent(context)
            if final_percent is None:
                final_percent = current_percent
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"砍价操作失败：{error}",
                level="error",
                event="manual_two_city_buy_haggle_failed",
                data={"leg": leg, "target_percent": target_percent, "traceback": traceback.format_exc(limit=6)},
            )
            _json_payload("manual_two_city_business_apply_buy_haggle_failed", {
                "ok": False, "error": error, "haggle_books_used": book_budget["used"],
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
            })
            if click_count or current_percent is not None or book_budget.get("requested"):
                return _manual_two_city_stop_checkout(state, "砍价结果未核实，停止交易并保留当前页面。")
            return False

        state["buy_page_final_bargain"] = final_percent or 0
        target_reached = final_percent is not None and final_percent >= target_percent
        if not target_reached:
            reason_label = {
                "book_disabled": "未开启再交涉请求书",
                "book_limit_reached": ("已预留请求书额度，等待结算" if book_budget.get("requested")
                                       else "本次请求书额度已用完"),
                "unavailable": "议价书不足",
                "confirm_failed": "议价书确认未生效",
                "attempts_unavailable": "议价次数不足",
                "timeout": "议价耗时较长",
            }.get(stop_reason, "未达到目标")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"砍价：{reason_label}，当前 {_manual_two_city_format_percent(final_percent)}%（目标 {target_percent}%），"
                    "将按当前结果继续买入，避免退出交易所后议价效果清零。"
                ),
                level="warning",
                event="manual_two_city_buy_haggle_partial",
                data={
                    "target_percent": target_percent,
                    "final_percent": final_percent,
                    "click_count": click_count,
                    "haggle_books_used": haggle_books_used,
                    "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                    "use_haggle_book": use_haggle_book,
                    "stop_reason": stop_reason,
                    "leg": leg,
                },
            )
            _json_payload(
                "manual_two_city_business_apply_buy_haggle",
                {
                    "ok": True,
                    "target_reached": False,
                    "target_percent": target_percent,
                    "final_percent": final_percent,
                    "click_count": click_count,
                    "haggle_books_used": haggle_books_used,
                    "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                    "use_haggle_book": use_haggle_book,
                    "stop_reason": stop_reason,
                    "leg": leg,
                },
            )
            return True

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"砍价：已达到 {_manual_two_city_format_percent(final_percent if final_percent is not None else target_percent)}%（目标 {target_percent}%），继续全部买入。",
            event="manual_two_city_buy_haggle_done",
            data={
                "target_percent": target_percent,
                "final_percent": final_percent,
                "click_count": click_count,
                "haggle_books_used": haggle_books_used,
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                "use_haggle_book": use_haggle_book,
                "leg": leg,
            },
        )
        _json_payload(
            "manual_two_city_business_apply_buy_haggle",
            {
                "ok": True,
                "target_reached": True,
                "target_percent": target_percent,
                "final_percent": final_percent,
                "click_count": click_count,
                "haggle_books_used": haggle_books_used,
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                "use_haggle_book": use_haggle_book,
                "leg": leg,
            },
        )
        return True


def _manual_two_city_market_current(market: dict[str, Any]) -> bool:
    stamp = int(market.get("refresh_time") or 0)
    return bool(
        market.get("source") in {"live", "cache"} and stamp > 0
        and stamp <= time.time() < stamp + int(market.get("interval") or 0)
    )


def _manual_two_city_destination_profile(state: dict[str, Any]) -> dict[str, Any]:
    result = state.get("result") or {}
    if result.get("account_config") and not result.get("used_default_account_config"):
        _, account = _manual_two_city_load_account_config_for_result(result)
        if account:
            return _profile_result_from_account_config(account)
    return result


def _manual_two_city_destination_status(state: dict[str, Any], profile: dict[str, Any], destination: str) -> str:
    probe = (profile.get("city_unlock_probe") or {}).get(destination) or {}
    status = probe.get("status")
    if status == "unavailable" or destination in (profile.get("unavailable_cities") or []):
        return "unavailable"
    unknown = status == "unknown" or destination in (profile.get("unknown_cities") or [])
    if not unknown and (status == "available" or destination in (profile.get("available_cities") or [])):
        return "available"
    if state.get("account_profile_warmup_started_at") and (unknown or destination in CITY_UNLOCK_TARGETS):
        return "unconfirmed"
    return "unknown" if unknown else "not_scanned"


def _manual_two_city_check_destination(state: dict[str, Any]) -> bool:
    if state.get("initial_transfer_pending"):
        destination = normalize_city_name(str(state.get("initial_transfer_destination_city") or "").strip())
        if not destination or destination not in _manual_two_city_endpoint_cities():
            return _manual_two_city_stop_checkout(state, "异地开局的中转站不属于当前路线，停止买入。")
    else:
        destination = _manual_two_city_active_leg().get("sell_city")
    if not destination:
        return _manual_two_city_stop_checkout(state, "本段没有明确目的地，停止买入。")
    status = _manual_two_city_destination_status(state, _manual_two_city_destination_profile(state), destination)
    if status == "unavailable":
        return _manual_two_city_stop_checkout(state, f"目的地 {destination} 尚未开放，停止买入。")
    if status == "unconfirmed":
        return _manual_two_city_stop_checkout(state, f"本轮地图扫描未确认 {destination} 已开放，停止买入。")
    if status == "unknown":
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY, f"旧记录中 {destination} 开放状态未知，本次未扫描，发车前仍需确认目的地。",
            level="warning", event="manual_two_city_destination_status_unknown",
        )
    return True


def _manual_two_city_refresh_market_before_buy(state: dict[str, Any], city: str) -> bool:
    if state.get("market_replan_failed"):
        return False
    if city and city not in _manual_two_city_endpoint_cities():
        # A transfer starts outside both quoted legs. Check its reachable
        # endpoints before the buy page can select all goods.
        if state.get("initial_transfer_pending"):
            return _manual_two_city_check_destination(state)
        if not _manual_two_city_opening_transfer_allowed(state):
            return _manual_two_city_stop_checkout(state, f"当前城市 {city} 不在已选路线中，停止买入。")
        if not _manual_two_city_choose_initial_transfer_destination(city):
            return _manual_two_city_stop_checkout(state, f"异地开局，{city} 没有可确认开放的路线端点，停止买入。")
        return True
    if not _manual_two_city_market_current((state.get("result") or {}).get("market") or {}):
        if time.time() >= state.get("market_retry_after", 0):
            if not _manual_two_city_recalculate_at_station(city, reason="买入前行情刷新", refresh_only=True):
                return False
    return _manual_two_city_check_destination(state)


@AgentServer.custom_recognition("manual_two_city_business_market_replan_failed")
class ManualTwoCityBusinessMarketReplanFailedRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        failed = bool(_manual_two_city_state().get("market_replan_failed"))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if failed else None, detail={"ok": failed})


def _manual_two_city_trade_side(state: dict[str, Any]) -> str:
    phase = str(state.get("trade_phase") or "buy").strip().lower()
    # Cleanup can switch directly from the buy tab before a recovery has
    # changed trade_phase. It must not advance the normal sell leg.
    if state.get("pre_buy_cleanup") and phase in {"buy", "sell"}:
        return "sell"
    return phase


def _manual_two_city_cleanup_switch(context: Context, *, selling: bool) -> tuple[bool, list[str]]:
    """A controller acknowledgement is not a tab transition."""
    label = "我要卖" if selling else "我要买"
    roi = TRADE_SWITCH_TO_SELL_ROI if selling else TRADE_SWITCH_TO_BUY_ROI
    desired, previous = (SELL_PAGE_READY_TEXTS, BUY_PAGE_READY_TEXTS) if selling else (
        BUY_PAGE_READY_TEXTS, SELL_PAGE_READY_TEXTS,
    )
    for attempt in range(2):
        clicked, texts = _manual_two_city_click_ocr_text(
            context, f"ManualTwoCityCleanupTab{attempt}", [label], roi=roi, verified=True, delay=0.6,
        )
        if not clicked:
            return False, texts
        # Retry the non-transactional tab only if the old page is still
        # positively identified. Never repeat it on a modal or unknown page.
        for probe in range(3):
            if probe:
                time.sleep(0.3)
            hit, entries, texts = _manual_two_city_ocr_entries(
                context, f"ManualTwoCityCleanupPage{attempt}_{probe}", r".+", verified=True,
            )
            if _manual_two_city_texts_contain(texts, ["是否", "结算报告", "确认", "重新交易", "重置"]):
                return False, texts
            verified = _verified_texts(entries)
            if hit and _manual_two_city_texts_contain(verified, desired) and not _manual_two_city_texts_contain(texts, previous):
                return True, texts
        if not hit or not _manual_two_city_texts_contain(verified, previous) or _manual_two_city_texts_contain(texts, desired):
            break
    return False, texts


def _manual_two_city_stop_sold_out(state: dict[str, Any], city: str) -> bool:
    return _manual_two_city_stop_checkout(
        state, f"{city or '当前城市'} 进店时已有商品售罄，初始库存为 0，停止本次跑商。",
    )


def _manual_two_city_check_stock_before_cleanup(
    context: Context, state: dict[str, Any], city: str,
) -> bool:
    try:
        return _manual_two_city_scan_loaded_stock(context, state, city)
    except (RuntimeError, OSError) as exc:
        return _manual_two_city_stop_checkout(state, f"{city} 清仓前库存核查中止，{exc}。")


def _manual_two_city_scan_loaded_stock(context: Context, state: dict[str, Any], city: str) -> bool:
    # Heavy cargo can switch straight to a sale or departure, without ever
    # going through the normal product scan. Check the remaining cards first.
    targets = _known_buy_goods_for_city(city)
    marker = (city, _manual_two_city_leg_run_marker(state))
    if not targets or state.get("product_scan_stock_checked_leg") == marker:
        return True
    locked: set[str] = set()
    for attempt in range(2):
        seen: set[str] = set()
        pages: list[dict[str, Any]] = []
        if attempt:
            _manual_two_city_product_scan_reset_top_if_needed(context, city, excluded_first=locked)
            locked.clear()
        for page in range(PRODUCT_SCAN_MAX_PAGES):
            _manual_two_city_require_input(context)
            hit, entries, texts = _manual_two_city_raw_exchange_frame(context, f"ManualTwoCityLoadedStock{attempt}_{page}")
            _manual_two_city_require_input(context)
            if not hit or not _manual_two_city_shelf_ready(entries, texts):
                raise RuntimeError("未确认买入页货架")
            if initial_stock_depleted(entries):
                return _manual_two_city_stop_sold_out(state, city)
            visible = visible_product_unlock_status(entries, targets)
            current = _manual_two_city_visible_stock_cards(visible)
            locked.update(good for good, item in visible.items() if item.get("locked"))
            pages.append({"page_index": page + 1, "records": [
                {"good": good, "center_y": row["center_y"]} for good, row in visible.items()
            ]})
            advanced = current - seen
            seen.update(current)
            if seen.issuperset(targets) or _manual_two_city_full_shelf_seen(pages, seen):
                _manual_two_city_product_scan_reset_top_if_needed(
                    context, city, excluded_first=locked | (set(targets) - seen),
                )
                state["product_scan_stock_checked_leg"] = marker
                return True
            if not current or (not advanced and page and _manual_two_city_shelf_stationary(
                    pages[-2]["records"], pages[-1]["records"])):
                break
            if page + 1 < PRODUCT_SCAN_MAX_PAGES:
                _manual_two_city_swipe(context, PRODUCT_SCAN_PAGE_SCROLL_BEGIN, PRODUCT_SCAN_PAGE_SCROLL_END,
                                       duration=600, delay=0.65)
    return _manual_two_city_stop_checkout(state, f"{city} 清仓前未能看全初始库存，停止本次跑商。")


def _manual_two_city_visible_stock_cards(visible: dict[str, dict[str, Any]]) -> set[str]:
    return {
        good for good, item in visible.items()
        if item.get("locked") or 125 <= float(item.get("center_y") or 0) <= 600
    }


def _manual_two_city_shelf_stationary(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> bool:
    previous_y = {row["good"]: float(row["center_y"]) for row in previous}
    return len(previous) == len(current) and all(
        row["good"] in previous_y and abs(float(row["center_y"]) - previous_y[row["good"]]) <= 5
        for row in current
    )


def _manual_two_city_full_shelf_seen(pages: list[dict[str, Any]], seen: set[str]) -> bool:
    """Prove a complete physical list even if this account lacks catalogue rows.

    At 720p the first name is at y=167, cards are 119px apart and the last
    settles at y=591. Require overlapping, gap-free rows through a repeated
    bottom page. A clipped title alone never certifies its stock overlay.
    """
    if len(pages) < 3:
        return False
    start = max((i for i, p in enumerate(pages) if p.get("page_index") == 1), default=-1)
    if start < 0 or len(pages) - start < 3:
        return False
    names: list[str] = []
    for index, page in enumerate(pages[start:], 1):
        rows = sorted((float(r.get("center_y") or 0), str(r["good"])) for r in page.get("records") or [])
        if len(rows) < 3 or page.get("page_index") != index:
            return False
        if any(not 108 <= b[0] - a[0] <= 130 for a, b in zip(rows, rows[1:])):
            return False
        current = [good for _, good in rows]
        if index == 1:
            if not 154 <= rows[0][0] <= 179:
                return False
            names = current
        elif index == len(pages) - start:
            return (585 <= rows[-1][0] <= 597
                    and _manual_two_city_shelf_stationary(pages[-2]["records"], page["records"])
                    and set(names) == seen)
        else:
            if current[0] not in names:
                return False
            overlap = names[names.index(current[0]):]
            if len(overlap) < 2 or current[:len(overlap)] != overlap:
                return False
            names.extend(current[len(overlap):])
        if len(names) != len(set(names)):
            return False
    return False


def _manual_two_city_exchange_city(entries: list[dict[str, Any]], fallback: str) -> str:
    # Only use the station sign. It may disappear briefly during dialogue.
    location = [item["text"] for item in entries
                if 150 <= item.get("center_x", 0) <= 335 and 585 <= item.get("center_y", 0) <= 635]
    return _manual_two_city_detect_current_city(location, _manual_two_city_legs(), when_absent=fallback)


@AgentServer.custom_action("manual_two_city_business_buy_page_ready")
class ManualTwoCityBusinessBuyPageReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        texts = _ocr_texts(argv)
        raw_entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True)
        verified_entries = verified_exchange_entries(raw_entries)
        state = _manual_two_city_state()
        if _manual_two_city_trade_side(state) != "buy":
            return _manual_two_city_stop_checkout(state, "当前任务不在买入阶段，停止操作已打开的买入页。")
        if verified_entries and _manual_two_city_book_overlay(verified_entries):
            closed, close_texts = _manual_two_city_close_buy_book_menu(
                context,
                "ManualTwoCityBuyPageReadyCloseBookMenu",
            )
            if not closed:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "买入页恢复：检测到使用道具弹窗，但未能安全关闭，停止本次恢复以避免在弹窗上误操作。",
                    level="error",
                    event="manual_two_city_buy_page_book_menu_close_failed",
                    data={"texts": close_texts[:30]},
                )
                _json_payload(
                    "manual_two_city_business_buy_page_ready",
                    {"ok": False, "reason": "book_menu_close_failed", "texts": close_texts[:30]},
                )
                return False
            page_hit, raw_entries, texts = _manual_two_city_ocr_entries(
                context,
                "ManualTwoCityBuyPageReadyAfterBookMenuClose",
                BUY_PAGE_READY_TEXTS,
                include_score=True,
            )
            verified_entries = verified_exchange_entries(raw_entries)
            if not page_hit:
                _json_payload(
                    "manual_two_city_business_buy_page_ready",
                    {"ok": False, "reason": "buy_page_missing_after_book_menu_close", "texts": texts[:30]},
                )
                return False
        state["buy_page_wallet"] = _manual_two_city_sell_wallet(raw_entries)
        legs = _manual_two_city_legs()
        current_city = _manual_two_city_exchange_city(verified_entries, state.get("current_city") or "")
        if not current_city:
            return _manual_two_city_stop_checkout(state, "无法核对买入城市，停止选货。")
        if state.get("initial_transfer_pending") and current_city != state.get("initial_transfer_source_city"):
            return _manual_two_city_stop_checkout(state, "异地开局的买入城市与本次中转起点不符，停止选货。")
        purchase = state.get("last_verified_purchase") or {}
        if purchase.get("transfer") and current_city != state.get("initial_transfer_destination_city"):
            return _manual_two_city_stop_checkout(state, "中转到站交易所与预定目的地不符，停止清仓和选货。")
        state["current_city"] = current_city
        _manual_two_city_set_active_leg_by_city(current_city)
        buy_city = current_city
        if state.get("account_identity_confirmed"):
            try:
                _manual_two_city_restock_journal(state, buy_city).check()
            except RestockError as exc:
                return _manual_two_city_stop_unconfirmed_book(state, str(exc))
        ui_selection_visible = _manual_two_city_texts_contain(texts, ["全部取消"])
        if not ui_selection_visible and verified_entries and initial_stock_depleted(verified_entries):
            # A cart shows the same stock overlay. If the top button was
            # clipped or the cargo contains a pending amount, verify the
            # button separately and use only the frame after clearing.
            if _manual_two_city_texts_contain(texts, ["全部买入"]) and not any(
                in_exchange_cargo_row(e) and "+" in normalize_ratio(e["text"]) for e in raw_entries
            ):
                return _manual_two_city_stop_sold_out(state, buy_city)
            ui_selection_visible = True
        stale_selected = [str(item) for item in (state.get("selected_buy_goods") or []) if str(item).strip()]
        if ui_selection_visible:
            cleared, clear_texts = _manual_two_city_clear_top_all_buy_selection(
                context,
                "ManualTwoCityBuyPageReadyClearStaleSelection",
            )
            if not cleared:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "买入页恢复：检测到上次遗留的已选商品，但未能全部取消，停止恢复以避免反选商品。",
                    level="error",
                    event="manual_two_city_buy_page_stale_selection_clear_failed",
                    data={"selected": stale_selected, "texts": clear_texts[:20]},
                )
                _json_payload(
                    "manual_two_city_business_buy_page_ready",
                    {"ok": False, "reason": "stale_selection_clear_failed", "selected": stale_selected},
                )
                return False
            # Selected items also show 可补充. Discard the entire old frame.
            _, fresh_entries, _ = _manual_two_city_ocr_entries(
                context, "ManualTwoCityInitialStockAfterCancel", ".+", roi=[490, 125, 150, 560],
                include_score=True,
            )
            if initial_stock_depleted(fresh_entries):
                return _manual_two_city_stop_sold_out(state, buy_city)
        if not _manual_two_city_refresh_market_before_buy(state, buy_city):
            return False
        leg = _manual_two_city_active_leg()
        planned_goods = [str(item) for item in (leg.get("goods") or []) if str(item).strip()]
        if stale_selected or ui_selection_visible:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入页恢复：已清理上一轮选货状态，重新按当前页面选择商品。",
                level="warning",
                event="manual_two_city_buy_page_stale_selection_cleared",
                data={"selected": stale_selected, "ui_selection_visible": ui_selection_visible},
            )
        _manual_two_city_clear_buy_selection_state(state)
        # Exchange prices are local to this visit and can change independently
        # of the market feed. Never persist them to an account or a later leg.
        state["buy_page_prices"] = {}
        state["buy_page_price_city"] = buy_city
        state.pop("buy_page_logged_exclusions", None)
        state.pop("buy_page_final_bargain", None)
        state["buy_page_tax_rate"] = exchange_tax_rate(raw_entries)
        cargo_load, cargo_probe_texts, cargo_probe_used = _manual_two_city_read_buy_page_cargo_load(
            context, [] if ui_selection_visible else verified_entries,
        )
        if cargo_load is None:
            return _manual_two_city_stop_checkout(state, "买入前未能唯一确认现有载量和仓容，停止清仓与选货。")
        departure = purchase.get("cargo_load") if purchase.get("transfer") else None
        if departure and (cargo_load["capacity"] != departure["capacity"]
                          or cargo_load["used"] < departure["used"]):
            return _manual_two_city_stop_checkout(state, "中转到站货仓与发车记录不符，无法核实清仓需求，停止选货。")
        state["buy_selection_last_cargo_load"] = cargo_load
        state["buy_selection_initial_cargo_load"] = dict(cargo_load)
        state["buy_selection_had_cargo"] = cargo_load["used"] > 0
        existing_cargo_limit = False
        cleanup_signature = f"{state.get('active_leg_index')}|{current_city}|{cargo_load['used']}|{cargo_load['capacity']}"
        skip_signature = state.pop("pre_buy_cleanup_skip_signature", None)
        if skip_signature and cleanup_signature != skip_signature:
            return _manual_two_city_stop_checkout(state, "清仓切回买入页后未能核对原城市及货仓，停止选货。")
        if (current_city not in _manual_two_city_endpoint_cities()
                and not _manual_two_city_transfer_purchase_allowed(state, current_city)):
            # A transit stop does not authorize clearing existing goods to make room.
            if state.get("pre_buy_cleanup") or state.get("buy_cargo_verification_pending"):
                return _manual_two_city_stop_checkout(state, "清仓或上一笔买入尚未核实，停止中转。")
            state.pop("skip_buy_due_full_cargo", None)
            return True
        if cargo_load["ratio"] > PRE_BUY_CLEANUP_WARN_RATIO:
            if not skip_signature and not _manual_two_city_check_stock_before_cleanup(context, state, current_city):
                return False
            if skip_signature == cleanup_signature:
                remaining_blocks_all_planned = _manual_two_city_cargo_blocks_missing_goods(
                    leg,
                    cargo_load,
                    planned_goods,
                )
                if cargo_load["ratio"] >= PRE_BUY_SKIP_BUY_FULL_RATIO:
                    state.pop("pre_buy_cleanup", None)
                    state.pop("pre_buy_cleanup_raise_percent", None)
                    state.pop("pre_buy_cleanup_cargo", None)
                    state.pop("pre_buy_cleanup_strength_required", None)
                    state.pop("pre_buy_cleanup_signature", None)
                    state.pop("pre_buy_cleanup_skip_signature", None)
                    state["selected_buy_goods"] = []
                    state["skip_buy_due_full_cargo"] = True
                    state["skip_buy_due_full_cargo_load"] = cargo_load
                    state["skip_buy_due_full_cargo_leg"] = leg
                    _manual_two_city_clear_existing_cargo_limit(state)
                    state["trade_phase"] = "travel"
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            f"买入前清仓：货仓 {cargo_load['used']}/{cargo_load['capacity']} "
                            f"({cargo_load['ratio']:.1%})，卖出页已确认无法继续卖出。"
                            "本段视为已带货，跳过买入并直接前往卖出城市。"
                        ),
                        level="warning",
                        event="manual_two_city_pre_buy_cleanup_full_cargo_skip_buy",
                        data={
                            "current_city": current_city,
                            "active_leg_index": state.get("active_leg_index"),
                            "leg": leg,
                            "cargo_load": cargo_load,
                            "cleanup_signature": cleanup_signature,
                            "remaining_blocks_all_planned": remaining_blocks_all_planned,
                        },
                    )
                    _json_payload(
                        "manual_two_city_business_buy_page_ready",
                        {
                            "ok": True,
                            "reason": "skip_buy_due_full_cargo",
                            "current_city": current_city,
                            "leg": leg,
                            "cargo_load": cargo_load,
                        },
                    )
                    return True
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    (
                        f"买入前清仓：货仓 {cargo_load['used']}/{cargo_load['capacity']} "
                        "已确认主要为本地货，本轮跳过清仓并继续评估是否使用进货书。"
                    ),
                    level="warning",
                    event="manual_two_city_pre_buy_cleanup_skipped_after_local_goods",
                    data={
                        "current_city": current_city,
                        "active_leg_index": state.get("active_leg_index"),
                        "leg": leg,
                        "cargo_load": cargo_load,
                        "cleanup_signature": cleanup_signature,
                    },
                )
                restock_loss = _manual_two_city_existing_cargo_restock_loss(leg, cargo_load)
                if restock_loss.get("skip_restock"):
                    existing_cargo_limit = True
                    state["buy_selection_limited_by_existing_cargo"] = True
                    state["buy_selection_existing_cargo_load"] = cargo_load
                    state["buy_selection_existing_cargo_loss"] = restock_loss
                    state["buy_selection_skip_restock_quick_buy"] = True
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            "买入前清仓：本地货占用过多，"
                            f"剩余可买载量 {restock_loss.get('effective_buy_capacity')}/"
                            f"{restock_loss.get('planned_total')}，"
                            f"预计收益折损 {float(restock_loss.get('loss_ratio') or 0):.1%}，"
                            "本段将跳过进货书，按剩余仓位补货。"
                        ),
                        level="warning",
                        event="manual_two_city_pre_buy_cleanup_skip_restock_due_existing_cargo",
                        data={
                            "current_city": current_city,
                            "active_leg_index": state.get("active_leg_index"),
                            "leg": leg,
                            "cargo_load": cargo_load,
                            "cleanup_signature": cleanup_signature,
                            "restock_loss": restock_loss,
                        },
                    )
                else:
                    _manual_two_city_clear_existing_cargo_limit(state)
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            "买入前清仓：本地货占用未达到跳过进货书阈值，"
                            f"剩余可买载量 {restock_loss.get('effective_buy_capacity')}/"
                            f"{restock_loss.get('planned_total')}，"
                            f"预计收益折损 {float(restock_loss.get('loss_ratio') or 0):.1%}，继续按计划使用进货书。"
                        ),
                        event="manual_two_city_pre_buy_cleanup_keep_restock_with_existing_cargo",
                        data={
                            "current_city": current_city,
                            "active_leg_index": state.get("active_leg_index"),
                            "leg": leg,
                            "cargo_load": cargo_load,
                            "cleanup_signature": cleanup_signature,
                            "restock_loss": restock_loss,
                        },
                    )
                state.pop("pre_buy_cleanup", None)
                state.pop("pre_buy_cleanup_raise_percent", None)
                state.pop("pre_buy_cleanup_cargo", None)
                state.pop("pre_buy_cleanup_strength_required", None)
                state.pop("pre_buy_cleanup_signature", None)
            else:
                raise_percent = PRE_BUY_CLEANUP_RAISE_PERCENT if cargo_load["ratio"] > PRE_BUY_CLEANUP_RAISE_RATIO else 0
                cleanup_required = _manual_two_city_pre_buy_cleanup_required_fatigue(state, leg, raise_percent)
                state["pre_buy_cleanup"] = True
                state["pre_buy_cleanup_city"] = buy_city
                state.pop("pre_buy_cleanup_preview", None)
                state["pre_buy_cleanup_raise_percent"] = raise_percent
                state["pre_buy_cleanup_cargo"] = cargo_load
                state["pre_buy_cleanup_strength_required"] = cleanup_required
                _manual_two_city_clear_existing_cargo_limit(state)
                state["pre_buy_cleanup_signature"] = cleanup_signature
                state["selected_buy_goods"] = []
                try:
                    switched, switch_texts = _manual_two_city_cleanup_switch(context, selling=True)
                except Exception as exc:
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"买入前清仓：切换卖出页失败：{type(exc).__name__}: {exc}",
                        level="error",
                        event="manual_two_city_pre_buy_cleanup_switch_failed",
                        data={
                            "current_city": current_city,
                            "active_leg_index": state.get("active_leg_index"),
                            "leg": leg,
                            "cargo_load": cargo_load,
                            "traceback": traceback.format_exc(limit=6),
                        },
                    )
                    _json_payload(
                        "manual_two_city_business_buy_page_ready",
                        {"ok": False, "reason": "pre_buy_cleanup_switch_failed", "cargo_load": cargo_load, "error": str(exc)},
                    )
                    return _manual_two_city_stop_checkout(state, "买入前清仓切页失败，停止选货。")
                if not switched:
                    _json_payload(
                        "manual_two_city_business_buy_page_ready",
                        {"ok": False, "reason": "pre_buy_cleanup_sell_page_unverified", "cargo_load": cargo_load},
                    )
                    return _manual_two_city_stop_checkout(state, "买入前清仓未能确认已切换到卖出页，停止选货。")
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    (
                        f"买入前清仓：货仓 {cargo_load['used']}/{cargo_load['capacity']} "
                        f"({cargo_load['ratio']:.1%})，已切换卖出页，"
                        f"{'将抬价 20% 后卖出' if raise_percent else '将不抬价直接卖出'}。"
                    ),
                    level="warning",
                    event="manual_two_city_pre_buy_cleanup_needed",
                    data={
                        "current_city": current_city,
                        "active_leg_index": state.get("active_leg_index"),
                        "leg": leg,
                        "cargo_load": cargo_load,
                        "raise_percent": raise_percent,
                        "strength_required": cleanup_required,
                        "switch_texts": switch_texts[:20],
                    },
                )
                _json_payload(
                    "manual_two_city_business_buy_page_ready",
                    {
                        "ok": True,
                        "current_city": current_city,
                        "leg": leg,
                        "pre_buy_cleanup": True,
                        "cargo_load": cargo_load,
                        "raise_percent": raise_percent,
                        "strength_required": cleanup_required,
                    },
                )
                return True

        state.pop("pre_buy_cleanup", None)
        state.pop("pre_buy_cleanup_raise_percent", None)
        state.pop("pre_buy_cleanup_cargo", None)
        state.pop("pre_buy_cleanup_strength_required", None)
        state.pop("pre_buy_cleanup_signature", None)
        if not existing_cargo_limit:
            _manual_two_city_clear_existing_cargo_limit(state)
        cargo_note = f"，货仓 {cargo_load['used']}/{cargo_load['capacity']} ({cargo_load['ratio']:.1%})"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"买入页：当前城市 {current_city or '未识别'}，"
                f"执行 {leg.get('buy_city') or '-'} -> {leg.get('sell_city') or '-'}，"
                f"计划商品 {len(planned_goods)} 个{cargo_note}"
            ),
            event="manual_two_city_buy_page_ready",
            data={
                "current_city": current_city,
                "active_leg_index": state.get("active_leg_index"),
                "leg": leg,
                "cargo_load": cargo_load,
                "cargo_probe_used": cargo_probe_used,
                "cargo_probe_texts": cargo_probe_texts[:12],
                "texts": texts[:40],
            },
        )
        _json_payload(
            "manual_two_city_business_buy_page_ready",
            {"ok": True, "current_city": current_city, "leg": leg, "cargo_load": cargo_load},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_skip_buy_due_full_cargo")
class ManualTwoCityBusinessSkipBuyDueFullCargoAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if state.get("pre_buy_cleanup"):
            return _manual_two_city_stop_checkout(state, "待清仓但卖出页未就绪，停止选货与发车。")
        if not state.pop("skip_buy_due_full_cargo", False):
            _json_payload("manual_two_city_business_skip_buy_due_full_cargo", {"ok": False, "reason": "not_pending"})
            return False
        cargo_load = state.pop("skip_buy_due_full_cargo_load", None)
        leg = state.pop("skip_buy_due_full_cargo_leg", None) or _manual_two_city_active_leg()
        state["selected_buy_goods"] = []
        state["trade_phase"] = "travel"
        current_city = state.get("current_city")
        if current_city and current_city not in _manual_two_city_endpoint_cities():
            if not _manual_two_city_opening_transfer_allowed(state) and not state.get("initial_transfer_pending"):
                return _manual_two_city_stop_checkout(state, "满仓跳过买入时所在城市与当前路段不符，未执行异地开局。")
            transfer = _manual_two_city_choose_initial_transfer_destination(current_city)
            if not transfer:
                return _manual_two_city_stop_checkout(state, "满仓异地开局没有可确认开放的路线端点，停止发车。")
            _manual_two_city_set_transfer(state, current_city, transfer, pending_buy=False)
            state["trade_phase"] = "transfer"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"满仓跳过买入：当前货仓 "
                f"{cargo_load.get('used') if isinstance(cargo_load, dict) else '-'}/"
                f"{cargo_load.get('capacity') if isinstance(cargo_load, dict) else '-'}，"
                f"直接前往 {_manual_two_city_travel_target_city() or '目标城市'}。"
            ),
            level="warning",
            event="manual_two_city_skip_buy_due_full_cargo",
            data={"cargo_load": cargo_load, "leg": leg, "active_leg_index": state.get("active_leg_index")},
        )
        _json_payload(
            "manual_two_city_business_skip_buy_due_full_cargo",
            {"ok": True, "cargo_load": cargo_load, "leg": leg, "active_leg_index": state.get("active_leg_index")},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_startup_travel_check")
class ManualTwoCityBusinessStartupTravelCheckAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        image = _manual_two_city_screencap(context)
        hit, _entries, texts = _manual_two_city_ocr_entries_from_image(
            context,
            "ManualTwoCityStartupTravelCheck",
            ["目的地", "剩余行程", "巡航"],
            image,
            roi=[460, 16, 380, 145],
        )
        status = travel_status_from_texts(texts)
        destination = _manual_two_city_startup_travel_destination(status) if hit else ""
        reason = "travel_hud_unconfirmed"
        if destination:
            loading = _navigation_loading_probe(context, image, "ManualTwoCityStartupTravelLoading")
            if loading is None or loading.hit:
                reason = "loading" if loading is not None else "loading_probe_failed"
                destination = ""
        if not destination:
            state["startup_travel_pending"] = False
            state.pop("startup_travel_detected_destination_city", None)
            state.pop("startup_travel_detected_status", None)
            _json_payload(
                "manual_two_city_business_startup_travel_check",
                {"ok": False, "reason": reason, "status": status, "texts": texts[:30]},
            )
            return False

        state["startup_travel_pending"] = True
        state["startup_travel_detected_destination_city"] = destination
        state["startup_travel_detected_status"] = status
        state["trade_phase"] = "travel"
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            f"开局检测：当前已在行车途中，目的地 {destination}，准备判断继续前往或立刻返航。",
            level="warning",
            event="manual_two_city_startup_travel_detected",
            data={"destination": destination, "status": status, "texts": texts[:30]},
        )
        _json_payload(
            "manual_two_city_business_startup_travel_check",
            {"ok": True, "destination": destination, "status": status, "texts": texts[:30]},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_startup_travel_fallback_recovery")
class ManualTwoCityBusinessStartupTravelFallbackRecoveryAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        restart_count = int(state.get("travel_stall_restart_count") or 0)
        if restart_count >= MANUAL_TWO_CITY_TRAVEL_STALL_MAX_RESTARTS or state.get("travel_recovering_from_stall"):
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["terminal_reason"] = "行车异常重启后仍未能识别当前界面"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "行车异常：已重启过一次，但仍未识别当前行车/遇怪/到站状态，停止任务以避免反复重启。",
                level="error",
                event="manual_two_city_startup_travel_recovery_limit_reached",
                data={"restart_count": restart_count, "texts": _ocr_texts(argv)[:30]},
            )
            _json_payload(
                "manual_two_city_business_startup_travel_fallback_recovery",
                {"ok": False, "reason": "restart_limit_reached", "restart_count": restart_count},
            )
            return False

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "开局检测：未识别到行车 HUD 或行车事件，转入状态恢复兜底。",
            level="warning",
            event="manual_two_city_startup_travel_fallback_recovery",
            data={"texts": _ocr_texts(argv)[:30]},
        )
        _json_payload(
            "manual_two_city_business_startup_travel_fallback_recovery",
            {"ok": True, "restart_count": restart_count},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_startup_travel_resolve_direction")
class ManualTwoCityBusinessStartupTravelResolveDirectionAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        destination = normalize_city_name(str(state.get("startup_travel_detected_destination_city") or "").strip())
        if not state.get("startup_travel_pending") or not destination:
            _json_payload(
                "manual_two_city_business_startup_travel_resolve_direction",
                {"ok": False, "reason": "no_pending_startup_travel", "destination": destination},
            )
            return False

        start_city, target_city = _manual_two_city_endpoint_cities()
        if not state.get("account_identity_confirmed") or destination in {start_city, target_city}:
            identity_pending = not state.get("account_identity_confirmed")
            decision = _manual_two_city_prepare_startup_travel_monitor(
                destination,
                choice={
                    "direction": "continue",
                    "city": destination,
                    "nearest_endpoint": destination,
                    "fatigue": 0,
                    "estimated": False,
                    "reason": "awaiting_account_identity" if identity_pending else "destination_is_route_endpoint",
                },
            )
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"开局行车决策：先继续前往 {destination}，到站后确认当前账号 UID 再规划跑商。"
                    if identity_pending
                    else f"开局行车决策：目的地 {destination} 已是配置路线城市，继续前往并监听行车状态。"
                ),
                level="warning",
                event="manual_two_city_startup_travel_continue_endpoint",
                data={"destination": destination, "start_city": start_city, "target_city": target_city, "decision": decision},
            )
            _json_payload(
                "manual_two_city_business_startup_travel_resolve_direction",
                {"ok": True, **decision},
            )
            return True

        popup_texts: list[str] = []
        return_city = ""
        immediate_return_hit = False
        for target in ((1010, 455), (1000, 570)):
            _manual_two_city_click(context, target, 0.45)
            immediate_return_hit, menu_texts = _manual_two_city_click_ocr_text(
                context,
                "ManualTwoCityStartupTravelImmediateReturn",
                ["立刻返航"],
                roi=[360, 230, 560, 270],
                fallback=None,
                delay=0.75,
            )
            if immediate_return_hit:
                popup_texts = menu_texts
                break
        if not immediate_return_hit:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "开局行车：未直接识别到“立刻返航”，尝试点击屏幕中心打开返航确认。",
                level="warning",
                event="manual_two_city_startup_travel_return_menu_fallback",
                data={"destination": destination},
            )
            _manual_two_city_click(context, (640, 360), 0.75)

        for _ in range(4):
            _hit, _entries, popup_texts = _manual_two_city_ocr_entries(
                context,
                "ManualTwoCityStartupTravelReturnPopup",
                ["是否立刻返航", "立刻返航", "回到"],
                roi=[180, 120, 940, 520],
            )
            return_city = _manual_two_city_return_city_from_popup_texts(popup_texts)
            if return_city:
                break
            time.sleep(0.35)

        if not return_city:
            _manual_two_city_click_ocr_text(
                context,
                "ManualTwoCityStartupTravelCancelUnknownPopup",
                ["取消"],
                roi=[120, 430, 560, 170],
                fallback=(360, 540),
                delay=0.45,
            )
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"开局行车：未能识别返航城市，但目的地 {destination} 已知，取消返航弹窗后继续监听行车状态。",
                level="warning",
                event="manual_two_city_startup_travel_return_city_unknown",
                data={"destination": destination, "popup_texts": popup_texts[:30]},
            )
            decision = _manual_two_city_prepare_startup_travel_monitor(
                destination,
                choice={
                    "direction": "continue",
                    "city": destination,
                    "nearest_endpoint": "",
                    "fatigue": 999,
                    "estimated": True,
                    "reason": "return_city_unknown_continue_known_destination",
                },
            )
            _json_payload(
                "manual_two_city_business_startup_travel_resolve_direction",
                {"ok": True, **decision, "popup_texts": popup_texts[:30]},
            )
            return True

        choice = _manual_two_city_choose_startup_travel_direction(destination, return_city)
        chosen_direction = str(choice.get("direction") or "continue")
        chosen_city = normalize_city_name(str(choice.get("city") or destination).strip())
        decision = _manual_two_city_prepare_startup_travel_monitor(destination, return_city=return_city, choice=choice)

        if chosen_direction == "return":
            clicked, _texts = _manual_two_city_click_ocr_text(
                context,
                "ManualTwoCityStartupTravelConfirmReturn",
                ["确认", "确定"],
                roi=[640, 430, 560, 170],
                fallback=(915, 540),
                delay=1.0,
            )
            action_label = "确认立刻返航"
            if not clicked:
                _json_payload(
                    "manual_two_city_business_startup_travel_resolve_direction",
                    {"ok": False, "reason": "confirm_return_failed", "destination": destination, "return_city": return_city, "choice": choice},
                )
                return False
        else:
            _manual_two_city_click_ocr_text(
                context,
                "ManualTwoCityStartupTravelCancelReturn",
                ["取消"],
                roi=[120, 430, 560, 170],
                fallback=(360, 540),
                delay=0.55,
            )
            _manual_two_city_click(context, (1115, 330), 0.8)
            action_label = "取消返航并切回前进"

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"开局行车决策：当前目的地 {destination}，返航回到 {return_city}。"
                f"按到起点/目标最近距离选择 {chosen_city}，已{action_label}。"
            ),
            level="warning",
            event="manual_two_city_startup_travel_direction_resolved",
            data={"destination": destination, "return_city": return_city, "choice": choice, "popup_texts": popup_texts[:30]},
        )
        _json_payload(
            "manual_two_city_business_startup_travel_resolve_direction",
            {"ok": True, **decision},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_startup_travel_started")
class ManualTwoCityBusinessStartupTravelStartedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        target_city = str(state.get("startup_travel_target_city") or "").strip()
        direction = str(state.get("startup_travel_direction") or "continue")
        state["travel_started_at"] = time.monotonic()
        state["travel_last_status"] = state.get("startup_travel_detected_status") or {}
        state["travel_progress_last_log_at"] = 0.0
        _manual_two_city_reset_auto_pickup_state(state)
        recovering_from_stall = bool(state.pop("travel_recovering_from_stall", False))
        _manual_two_city_reset_travel_stall_state(state, reset_restart_count=not recovering_from_stall)
        state["trade_phase"] = "travel"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"开局行车：已接管当前路线（{'返航' if direction == 'return' else '前往'} {target_city or '目标城市'}），开始监听行车状态。",
            level="warning",
            event="manual_two_city_startup_travel_started",
            data={"target_city": target_city, "direction": direction, "leg": leg, "decision": state.get("startup_travel_decision")},
        )
        _json_payload(
            "manual_two_city_business_startup_travel_started",
            {"ok": True, "target_city": target_city, "direction": direction, "leg": leg},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_initial_transfer_needed")
class ManualTwoCityBusinessInitialTransferNeededAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if state.get("pre_buy_cleanup"):
            return _manual_two_city_stop_checkout(state, "清仓未完成，停止异地开局。")
        if not _manual_two_city_opening_transfer_allowed(state):
            _json_payload("manual_two_city_business_initial_transfer_needed", {"ok": False, "reason": "already_handled"})
            return False
        state.setdefault("round_legs_completed", 0)

        texts = _ocr_texts(argv)
        # DirectHit follows BuyPageReady. It has no new location evidence.
        current_city = normalize_city_name(str(state.get("current_city") or "").strip())
        start_city, target_city = _manual_two_city_endpoint_cities()
        if current_city:
            state["current_city"] = current_city
        if not current_city:
            _json_payload("manual_two_city_business_initial_transfer_needed", {"ok": False, "reason": "current_city_unknown"})
            return False
        if current_city in {start_city, target_city}:
            state["initial_transfer_pending"] = False
            state["initial_transfer_done"] = True
            _manual_two_city_set_active_leg_by_city(current_city)
            _json_payload(
                "manual_two_city_business_initial_transfer_needed",
                {"ok": False, "reason": "already_endpoint", "current_city": current_city, "start_city": start_city, "target_city": target_city},
            )
            return False

        transfer = _manual_two_city_choose_initial_transfer_destination(current_city)
        destination = str(transfer.get("city") or "").strip()
        base_required = _fatigue_int(transfer.get("fatigue"), 0)
        required = _manual_two_city_required_fatigue_with_buffer(base_required)
        if not destination or base_required <= 0:
            _json_payload("manual_two_city_business_initial_transfer_needed", {"ok": False, "reason": "no_destination", "current_city": current_city})
            return _manual_two_city_stop_checkout(state, f"异地开局，{current_city} 无法确认可用路线端点，停止买入。")

        _manual_two_city_set_transfer(state, current_city, transfer, pending_buy=True)
        purchase = _manual_two_city_transfer_purchase_allowed(state, current_city)
        plan = "将先全买本城商品，再" if purchase else "未开启异地采购或本城已排除，跳过采购，直接"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"异地开局：当前在 {current_city}，不是起点 {start_city} 或目标 {target_city}。"
                f"{plan}前往最近端点 {destination}"
                f"（预计疲劳 {base_required}，安全需求 {required}）。"
            ),
            level="warning",
            event="manual_two_city_initial_transfer_needed",
            data={
                "current_city": current_city,
                "destination": destination,
                "base_required": base_required,
                "required": required,
                "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
                "transfer": transfer,
                "texts": texts[:40],
            },
        )
        _json_payload(
            "manual_two_city_business_initial_transfer_needed",
            {
                "ok": True,
                "current_city": current_city,
                "destination_city": destination,
                "base_required_fatigue": base_required,
                "required_fatigue": required,
                "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_initial_transfer_strength_check")
class ManualTwoCityBusinessInitialTransferStrengthCheckAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        source = str(state.get("initial_transfer_source_city") or state.get("current_city") or "").strip()
        destination = str(state.get("initial_transfer_destination_city") or "").strip()
        required = _fatigue_int(state.get("initial_transfer_required_fatigue"), 0)
        status, texts = _manual_two_city_strength_from_detail(getattr(argv, "reco_detail", None))
        state["initial_transfer_needs_recovery"] = False
        if not state.get("initial_transfer_pending") or not source or not destination or required <= 0:
            _json_payload("manual_two_city_business_initial_transfer_strength_check", {"ok": False, "reason": "no_pending_transfer"})
            return False
        if not status:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "异地开局：未能读取交易所疲劳值，停止中转买入，避免买完后无法发车。",
                level="error",
                event="manual_two_city_initial_transfer_strength_unknown",
                data={"source": source, "destination": destination, "required": required, "texts": texts[:30]},
            )
            _json_payload("manual_two_city_business_initial_transfer_strength_check", {"ok": False, "reason": "strength_unknown"})
            return False
        if _manual_two_city_strength_enough(status, required):
            if (source != state.get("current_city") or state.get("market_replan_failed")
                    or state.get("transaction_verification_required") or _is_stopping(context)):
                return _manual_two_city_stop_checkout(state, "中转起点或交易状态未核实，停止中转。")
            if not _manual_two_city_transfer_purchase_allowed(state, source):
                state.update(initial_transfer_pending=False, initial_transfer_in_progress=True,
                             selected_buy_goods=[], trade_phase="transfer")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"异地开局疲劳检查：剩余 {status['remaining']}，足够前往 {destination}（安全需求 {required}）。",
                event="manual_two_city_initial_transfer_strength_enough",
                data={
                    "source": source,
                    "destination": destination,
                    "required": required,
                    "base_required": state.get("initial_transfer_base_required_fatigue"),
                    "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
                    "status": status,
                },
            )
            _json_payload(
                "manual_two_city_business_initial_transfer_strength_check",
                {"ok": True, "needs_recovery": False, "status": status, "required": required},
            )
            return True

        methods = _manual_two_city_strength_recovery_methods(state)
        if not methods:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"异地开局疲劳不足：剩余 {status['remaining']}，前往 {destination} 安全需求 {required}，"
                    "且未开启便当/疲劳药/桦石，已停止。"
                ),
                level="error",
                event="manual_two_city_initial_transfer_strength_blocked",
                data={
                    "source": source,
                    "destination": destination,
                    "required": required,
                    "base_required": state.get("initial_transfer_base_required_fatigue"),
                    "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
                    "status": status,
                },
            )
            _json_payload(
                "manual_two_city_business_initial_transfer_strength_check",
                {"ok": False, "reason": "strength_not_enough_and_recovery_disabled", "status": status, "required": required},
            )
            return False

        state["initial_transfer_needs_recovery"] = True
        state["strength_recovery_phase"] = "buy"
        state["trade_phase"] = "buy"
        state["strength_recovery_required"] = required
        state["strength_recovery_last_status"] = status
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"异地开局疲劳不足：剩余 {status['remaining']}，前往 {destination} 安全需求 {required}，"
                f"准备先使用{'、'.join(methods)}。"
            ),
            event="manual_two_city_initial_transfer_strength_recovery_needed",
            data={
                "source": source,
                "destination": destination,
                "required": required,
                "base_required": state.get("initial_transfer_base_required_fatigue"),
                "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
                "status": status,
                "methods": methods,
            },
        )
        _json_payload(
            "manual_two_city_business_initial_transfer_strength_check",
            {"ok": True, "needs_recovery": True, "status": status, "required": required},
        )
        return True


@AgentServer.custom_recognition("manual_two_city_business_transfer_without_purchase")
class ManualTwoCityBusinessTransferWithoutPurchaseRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        depart = (state.get("trade_phase") == "transfer" and state.get("initial_transfer_in_progress")
                  and not state.get("initial_transfer_pending") and not state.get("transaction_verification_required")
                  and not _is_stopping(context))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if depart else None, detail={"ok": bool(depart)})


@AgentServer.custom_action("manual_two_city_business_transfer_select_all")
class ManualTwoCityBusinessTransferSelectAllAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        city = state.get("current_city")
        entries = _ocr_entries(argv, include_score=True)
        texts = _ocr_texts(argv)
        buttons = [e for e in entries if 1100 <= e["center_x"] < 1260 and 80 <= e["center_y"] < 145
                   and clean_text(e["text"]) == "全部买入" and trusted_entry(e, min_score=.7)]
        if (not state.get("initial_transfer_pending") or state.get("initial_transfer_needs_recovery")
                or city != state.get("initial_transfer_source_city") or state.get("market_replan_failed")
                or not _manual_two_city_transfer_purchase_allowed(state, city)
                or _manual_two_city_trade_side(state) != "buy" or len(buttons) != 1
                or _manual_two_city_texts_contain(texts, ["全部取消"]) or initial_stock_depleted(entries)
                or not _manual_two_city_shelf_ready(entries, texts, require_title=True)
                or _manual_two_city_exchange_city(verified_exchange_entries(entries), city) != city):
            return _manual_two_city_stop_checkout(state, "异地采购未获授权或未确认可全选的买入页，停止选货。")
        try:
            _manual_two_city_require_input(context)
            button = buttons[0]
            if not run_guarded_click(context, "ManualTwoCityTransferSelectAllGuardedTap",
                                     int(button["center_x"]), int(button["center_y"])):
                raise RuntimeError("控制器未能核实全选输入")
        except (RuntimeError, OSError) as exc:
            return _manual_two_city_stop_checkout(state, f"中转选货输入未核实，{exc}。")
        return True


@AgentServer.custom_action("manual_two_city_business_initial_transfer_strength_recovery_needed")
class ManualTwoCityBusinessInitialTransferStrengthRecoveryNeededAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        needed = bool(state.get("initial_transfer_needs_recovery"))
        _json_payload("manual_two_city_business_initial_transfer_strength_recovery_needed", {"ok": needed})
        return needed


@AgentServer.custom_action("manual_two_city_business_initial_transfer_skip_sold_out_buy")
class ManualTwoCityBusinessInitialTransferSkipSoldOutBuyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if not state.get("initial_transfer_pending"):
            _json_payload(
                "manual_two_city_business_initial_transfer_skip_sold_out_buy",
                {"ok": False, "reason": "no_pending_transfer"},
            )
            return False

        source = str(state.get("initial_transfer_source_city") or state.get("current_city") or "")
        # This fallback runs AFTER pressing Buy All. At that point the
        # overlay alone cannot distinguish a selection from depleted stock.
        return _manual_two_city_stop_checkout(
            state, f"异地开局：{source} 全部买入后未确认选货结果，停止跑商。",
        )


@AgentServer.custom_recognition("manual_two_city_business_transfer_stock_checked")
class ManualTwoCityBusinessTransferStockCheckedRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        pending = bool(_manual_two_city_state().get("initial_transfer_pending"))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if pending else None, detail={"ok": pending})


def _manual_two_city_product_scan_required_goods(city_name: Any) -> list[str]:
    city = normalize_city_name(str(city_name or "").strip())
    if not city:
        return []
    status = _manual_two_city_product_status_for_city(city)
    goods = _known_buy_goods_for_city(city)
    return [
        good
        for good in goods
        if status.get(good, PRODUCT_STATUS_NEVER_SCANNED) in PRODUCT_SCAN_REQUIRED_STATUSES
    ]


def _manual_two_city_product_scan_context_targets(
    city_name: Any,
    focus_targets: list[str],
    *,
    radius: int = 1,
) -> list[str]:
    city = normalize_city_name(str(city_name or "").strip())
    ordered = _known_buy_goods_for_city(city)
    if not ordered or not focus_targets:
        return list(dict.fromkeys(str(item) for item in focus_targets if str(item).strip()))
    order_index = {good: index for index, good in enumerate(ordered)}
    selected: list[str] = []
    for target in focus_targets:
        if target not in order_index:
            selected.append(target)
            continue
        index = order_index[target]
        for neighbor_index in range(max(0, index - radius), min(len(ordered), index + radius + 1)):
            selected.append(ordered[neighbor_index])
    return [item for item in dict.fromkeys(selected) if item]


def _manual_two_city_product_scan_order_indices(city_name: Any, goods: list[str]) -> dict[str, int]:
    city = normalize_city_name(str(city_name or "").strip())
    ordered = _known_buy_goods_for_city(city)
    order_index = {good: index for index, good in enumerate(ordered)}
    return {
        good: order_index[good]
        for good in goods
        if good in order_index
    }


def _manual_two_city_shelf_ready(
    entries: list[dict[str, Any]], texts: list[str], *, require_title: bool = False,
) -> bool:
    if (checkout_overlay(texts) or _manual_two_city_book_overlay(entries)
            or _manual_two_city_texts_contain(texts, ["网络不佳", "是否", "重置", *SELL_PAGE_READY_TEXTS])):
        return False
    return any(
        trusted_entry(e, min_score=.7) and 80 <= e["center_y"] <= 145
        and ((855 <= e["center_x"] <= 1000 and clean_text(e["text"]) == "预计买入")
             or (not require_title and 1100 <= e["center_x"] < 1260
                 and clean_text(e["text"]) in ("全部买入", "全部取消")))
        for e in entries
    )


def _manual_two_city_first_shelf_good(city_name: Any, excluded_first: set[str] | None = None) -> str | None:
    state = _manual_two_city_state()
    city = normalize_city_name(str(city_name or "").strip())
    catalogue = _known_buy_goods_for_city(city)
    # Investment-locked goods move to the end. Use only this visit's scan
    # or the caller's independent stock check, never saved account settings.
    if excluded_first is None:
        excluded_first = set()
        if state.get("product_scan_city") == city:
            statuses = state.get("product_scan_statuses") or {}
            excluded_first.update(name for name, status in statuses.items() if status == PRODUCT_STATUS_LOCKED)
            if statuses and state.get("product_scan_stock_coverage_complete"):
                excluded_first.update(set(catalogue) - statuses.keys())
    return next((name for name in catalogue if name not in excluded_first), None)


@AgentServer.custom_action("manual_two_city_business_swipe_shelf")
class ManualTwoCityBusinessSwipeShelfAction(CustomAction):
    """Verify the shelf in the full-frame OCR which selected this node."""
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        params = _argv_param(argv)
        city = state.get("product_scan_city") if params.get("scan") else state.get("current_city")
        operation = params.get("operation")
        try:
            _manual_two_city_require_input(context)
            entries = _ocr_entries(argv, include_score=True)
            labels = trade_good_labels(entries, _known_buy_goods_for_city(city))
            if (not getattr(argv.reco_detail, "hit", False) or not labels or state.get("market_replan_failed")
                    or not _manual_two_city_shelf_ready(entries, _ocr_texts_from_detail(argv.reco_detail))):
                raise RuntimeError("未确认买入页和当前城市货架")
            if operation == "top":
                title = trade_shelf_top_title(labels)
                if title and title == _manual_two_city_first_shelf_good(city):
                    return True
                begin, end = PRODUCT_SCAN_RESET_TOP_BEGIN, PRODUCT_SCAN_RESET_TOP_END
            elif operation == "scan":
                begin, end = PRODUCT_SCAN_PAGE_SCROLL_BEGIN, PRODUCT_SCAN_PAGE_SCROLL_END
            elif operation == "selection":
                begin, end = PRODUCT_SCAN_RESET_TOP_END, PRODUCT_SCAN_RESET_TOP_BEGIN
                # Keep a deferred edge row in view while higher-priority goods
                # enter the frame. Never carry a tap position across a swipe.
                pending = set(state.get("buy_selection_deferred_goods") or [])
                for key in ("selected_buy_goods", "buy_selection_locked_goods", "buy_selection_no_delta_goods"):
                    pending.difference_update(state.get(key) or [])
                bottom = PRODUCT_SCAN_LIST_ROI[1] + PRODUCT_SCAN_LIST_ROI[3]
                if any(trade_good_clipped_below(labels[name]["center_y"], bottom) for name in pending & labels.keys()):
                    begin, end = PRODUCT_SCAN_PAGE_SCROLL_BEGIN, PRODUCT_SCAN_PAGE_SCROLL_END
            else:
                raise RuntimeError("未知的货架操作")
            # The node owns its original post_delay.
            _manual_two_city_swipe(context, begin, end, duration=600, delay=0)
            return True
        except (RuntimeError, OSError) as exc:
            return _manual_two_city_stop_checkout(state, f"{city} 货架滑动中止，{exc}。")


def _manual_two_city_product_scan_visible_snapshot(
    context: Context, name: str, city_name: Any,
) -> dict[str, Any]:
    _manual_two_city_require_input(context)
    hit, entries, texts = _manual_two_city_raw_exchange_frame(context, name)
    _manual_two_city_require_input(context)
    labels = trade_good_labels(entries, _known_buy_goods_for_city(city_name))
    if not hit or not labels or not _manual_two_city_shelf_ready(entries, texts):
        raise RuntimeError("未确认买入页和当前城市货架，停止滑动")
    return {
        "signature": trade_list_page_signature(list(labels.values())),
        "visible_goods": sorted(labels, key=lambda good: labels[good]["center_y"]),
        "top_title": trade_shelf_top_title(labels),
    }


def _manual_two_city_product_scan_reset_top_if_needed(
    context: Context,
    city_name: Any,
    *,
    max_swipes: int = PRODUCT_SCAN_RESET_TOP_MAX_SWIPES,
    excluded_first: set[str] | None = None,
) -> dict[str, Any]:
    snapshots: list[dict[str, Any]] = []
    first = _manual_two_city_first_shelf_good(city_name, excluded_first)
    for index in range(max_swipes + 1):
        current = _manual_two_city_product_scan_visible_snapshot(
            context, f"ManualTwoCityProductScanPrepareTop{index:03d}", city_name,
        )
        snapshots.append(current)
        if first and current["top_title"] == first:
            return {"swipes": index, "stopped": "top_visible", "snapshots": snapshots}
        if not current["visible_goods"] or (index and current["signature"] == snapshots[-2]["signature"]):
            break
        if index < max_swipes:
            _manual_two_city_swipe(
                context, PRODUCT_SCAN_RESET_TOP_BEGIN, PRODUCT_SCAN_RESET_TOP_END, duration=520, delay=.42,
            )
    raise RuntimeError("未确认首件商品，停止重试定位")


@AgentServer.custom_action("manual_two_city_business_product_scan_prepare")
class ManualTwoCityBusinessProductScanPrepareAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        city = normalize_city_name(str(state.get("product_scan_city") or "").strip())
        try:
            retry_count = int(state.get("product_scan_missing_trade_field_retry_count") or 0)
        except (TypeError, ValueError):
            retry_count = 0
        focus_targets = [
            str(item)
            for item in (state.get("product_scan_focus_targets") or state.get("product_scan_active_targets") or [])
            if str(item).strip()
        ]
        target_indices = _manual_two_city_product_scan_order_indices(city, focus_targets)
        reset_result: dict[str, Any] | None = None
        nudge = False
        try:
            _manual_two_city_require_input(context)
            if retry_count > 0:
                reset_result = _manual_two_city_product_scan_reset_top_if_needed(context, city)
                if target_indices:
                    first_index = min(target_indices.values())
                    nudge = PRODUCT_SCAN_VISIBLE_FULL_ROWS <= first_index <= PRODUCT_SCAN_VISIBLE_FULL_ROWS + 1
                    if nudge:
                        _manual_two_city_swipe(
                            context,
                            PRODUCT_SCAN_PAGE_SCROLL_BEGIN,
                            PRODUCT_SCAN_TARGET_NUDGE_END,
                            duration=360,
                            delay=0.4,
                        )
                        _manual_two_city_product_scan_visible_snapshot(context, "ManualTwoCityVerifyNudge", city)
        except (RuntimeError, OSError) as exc:
            return _manual_two_city_stop_checkout(state, f"{city} 商品扫描准备中止，{exc}。")

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"{city or '当前城市'} 商品扫描准备："
                + ("重试定位完成" if retry_count > 0 else "刚进入买入页，跳过回到列表顶部")
                + (f"，目标序号 {target_indices}" if target_indices else "")
                + ("，已轻微下滑避免边缘半截行。" if nudge else "。")
            ),
            run_id=str(state.get("run_id") or ""),
            event="manual_two_city_product_scan_prepare",
            data={
                "city": city,
                "retry_count": retry_count,
                "focus_targets": focus_targets,
                "active_targets": state.get("product_scan_active_targets") or [],
                "target_indices": target_indices,
                "reset_result": reset_result,
                "nudged": nudge,
            },
        )
        _json_payload(
            "manual_two_city_business_product_scan_prepare",
            {
                "ok": True,
                "city": city,
                "retry_count": retry_count,
                "focus_targets": focus_targets,
                "target_indices": target_indices,
                "reset_result": reset_result,
                "nudged": nudge,
            },
        )
        return True


def _manual_two_city_recalculate_at_station(
    city_name: Any, *, reason: str, new_round: bool = False, refresh_only: bool = False,
) -> bool:
    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    task_label = _manual_two_city_log_label(state)
    params = _manual_two_city_calculate_params_from_state()
    result = state.get("result") or {}
    city = normalize_city_name(str(city_name or "").strip())
    try:
        if not city:
            raise ValueError("无法确认本段买入城市")
        transient_status = state.get("transient_product_status_by_city")
        can_choose_route = new_round or (
            not state.get("round_legs_completed")
            and not state.get("active_leg_index")
            and not _manual_two_city_buy_book_usage(state).get("attempted")
        )
        choose_route = state.get("auto_route_enabled") and can_choose_route
        if choose_route:
            params = dict(state.get("auto_route_params") or {})
            params["wulinyuan_enabled"] = _trade_wulinyuan_enabled(state)
            params["departure_city"] = city
        if isinstance(transient_status, dict) and transient_status:
            params["transient_product_status_by_city"] = transient_status
        params["require_uid"] = True
        params["allow_default_account"] = True
        try:
            if choose_route:
                new_result = calculate_auto_two_city_trade(**params)
            else:
                # Keep the destination and book allocation after departure.
                new_result = calculate_manual_two_city_trade(**params)
                if state.get("auto_route_enabled"):
                    new_result = {**result, **new_result, "mode": "auto"}
        except (TradeMarketUnavailable, TimeoutError, ConnectionError):
            new_result = None
        if new_result is None or (refresh_only and not _manual_two_city_market_current(new_result.get("market") or {})):
            previous_legs = (result.get("summary") or {}).get("legs") or []
            index = next((i for i, leg in enumerate(previous_legs)
                          if leg.get("buy_city") == city and leg.get("sell_city") and leg.get("goods")), None)
            if index is None:
                raise ValueError("行情暂不可用，且当前城市没有可沿用的跑商计划")
            state["active_leg_index"] = index
            state["market_retry_after"] = time.time() + 60
            _append_user_log(
                task_entry, f"{city} 暂无有效新行情，沿用已有路线及选货计划继续跑商。",
                level="warning", event="manual_two_city_keep_plan_without_quote",
            )
            return True
        legs = (new_result.get("summary") or {}).get("legs") or []
        active_index = next((i for i, leg in enumerate(legs) if leg.get("buy_city") == city), -1)
        if active_index < 0 or (choose_route and active_index != 0):
            raise ValueError(f"规划结果缺少从 {city} 出发的有效路段")
        output_path = save_manual_two_city_result(new_result, task_entry=task_entry)
        if choose_route:
            state["manual_params"] = {
                "start_city": new_result.get("start_city"),
                "target_city": new_result.get("target_city"),
                "uid": new_result.get("uid") or params.get("uid"),
                "start_book": new_result.get("start_book", 0),
                "target_book": new_result.get("target_book", 0),
                "start_bargain_percent": new_result.get("start_bargain_percent", 0),
                "start_raise_percent": new_result.get("start_raise_percent", 0),
                "target_bargain_percent": new_result.get("target_bargain_percent", 0),
                "target_raise_percent": new_result.get("target_raise_percent", 0),
                "wulinyuan_enabled": params.get("wulinyuan_enabled"),
            }
        state["result"] = new_result
        state["manual_start_city"] = new_result.get("start_city")
        state["manual_target_city"] = new_result.get("target_city")
        state["selected_buy_goods"] = []
        state["active_leg_index"] = active_index
        market = new_result.get("market") or {}
        now = time.time()
        # The API can still return the previous period shortly after the clock
        # ticks over. A repeated UI recovery must not poll it on every frame.
        if now >= int(market.get("refresh_time") or 0) + int(market.get("interval") or 0):
            state["market_retry_after"] = now + 60
        else:
            state.pop("market_retry_after", None)
        summary = new_result.get("summary") or {}
        _append_user_log(
            task_entry,
            (
                f"{city} {reason}后已重新计算{task_label}收益："
                f"利润 {summary.get('profit')}，参考利润 {summary.get('reference_profit')}。"
                f"{_trade_market_log_suffix(new_result)}"
            ),
            run_id=str(state.get("run_id") or ""),
            event="manual_two_city_business_recalculated_after_product_scan",
            data={
                "city": city,
                "active_leg_index": active_index,
                "summary": summary,
                "output_path": str(output_path),
            },
        )
        for index, leg in enumerate(legs, start=1):
            goods = "、".join(str(item) for item in (leg.get("goods") or [])) if isinstance(leg, dict) else ""
            if isinstance(leg, dict):
                _append_user_log(
                    task_entry,
                    (
                        f"重算第 {index} 段 {leg.get('buy_city')} -> {leg.get('sell_city')}："
                        f"利润 {leg.get('profit')}，货物 {goods or '-'}"
                    ),
                    run_id=str(state.get("run_id") or ""),
                    event="manual_two_city_business_recalculated_leg",
                    data={"leg": leg},
                )
        return True
    except Exception as exc:
        state["market_replan_failed"] = True
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = f"{city or '当前城市'} {reason}后无法规划：{exc}"
        _append_user_log(
            task_entry,
            f"{city or '当前城市'} {reason}后重算{task_label}失败：{type(exc).__name__}: {exc}",
            run_id=str(state.get("run_id") or ""),
            level="error",
            event="manual_two_city_business_recalculate_after_product_scan_failed",
            data={"params": params, "city": city, "traceback": traceback.format_exc(limit=8)},
        )
        return False


def _manual_two_city_mark_buy_selection_replan_needed(
    state: dict[str, Any],
    *,
    city: str,
    missing: list[str],
    locked: list[str],
) -> None:
    retry_counts = state.setdefault("buy_selection_replan_retry_counts", {})
    retry_key = normalize_city_name(str(city or "").strip()) or str(city or "").strip()
    retry_count = int(retry_counts.get(retry_key, 0)) if isinstance(retry_counts, dict) else 0
    state["buy_selection_replan_pending"] = True
    state["buy_selection_replan_city"] = retry_key
    state["buy_selection_replan_missing"] = list(dict.fromkeys(str(item) for item in missing if str(item).strip()))
    state["buy_selection_replan_locked"] = list(dict.fromkeys(str(item) for item in locked if str(item).strip()))
    state["buy_selection_replan_retry_count"] = retry_count


@AgentServer.custom_action("manual_two_city_business_product_scan_needed")
class ManualTwoCityBusinessProductScanNeededAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        texts = _ocr_texts(argv)
        state = _manual_two_city_state()
        if state.get("pre_buy_cleanup"):
            return _manual_two_city_stop_checkout(state, "清仓未完成，停止扫描商品。")
        current_city = str(state.get("current_city") or "").strip()
        leg = _manual_two_city_active_leg()
        city = normalize_city_name(str((leg or {}).get("buy_city") or current_city or "").strip())
        state_city = normalize_city_name(str(state.get("current_city") or "").strip())
        transfer = bool(state.get("initial_transfer_pending"))
        if transfer:
            city = normalize_city_name(str(state.get("initial_transfer_source_city") or state_city))
        if state_city and city and state_city != city:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"商品状态扫描：当前交易所是 {state_city}，不是计划买入城市 {city}，跳过扫描以避免写错配置。",
                run_id=str(state.get("run_id") or ""),
                level="warning",
                event="manual_two_city_product_scan_wrong_city_skipped",
                data={"current_city": state_city, "planned_city": city, "leg": leg, "texts": texts[:40]},
            )
            _json_payload(
                "manual_two_city_business_product_scan_needed",
                {"ok": False, "reason": "wrong_city", "current_city": state_city, "planned_city": city},
            )
            return False
        completed = {
            normalize_city_name(str(item or "").strip())
            for item in (state.get("product_scan_completed_cities") or [])
            if str(item or "").strip()
        }
        required_goods = _manual_two_city_product_scan_required_goods(city)
        city_trade_status = _manual_two_city_city_trade_read_status(city)
        city_trade_due = bool(city_trade_status.get("due"))
        stock_only = transfer or city in completed or (not required_goods and not city_trade_due)
        marker = (city, _manual_two_city_leg_run_marker(state, leg))
        if not city or (stock_only and marker == state.get("product_scan_stock_checked_leg")):
            _json_payload(
                "manual_two_city_business_product_scan_needed",
                {
                    "ok": False,
                    "city": city,
                    "completed": sorted(completed),
                    "required_goods": required_goods,
                    "city_trade_status": city_trade_status,
                },
            )
            return False

        state["product_scan_stock_only"] = stock_only
        state["product_scan_stock_coverage_complete"] = False
        if stock_only:
            city_trade_due = False
            required_goods = []
        targets = _known_buy_goods_for_city(city)
        status_by_good = _manual_two_city_product_status_for_city(city)
        required_counts = {
            PRODUCT_STATUS_LOCKED: 0,
            PRODUCT_STATUS_MISSING: 0,
            PRODUCT_STATUS_NEVER_SCANNED: 0,
        }
        required_statuses = {}
        for good in required_goods:
            status = status_by_good.get(good, PRODUCT_STATUS_NEVER_SCANNED)
            required_statuses[good] = status
            if status in required_counts:
                required_counts[status] += 1
        state["product_scan_city"] = city
        state["product_scan_targets"] = targets
        state["product_scan_active_targets"] = targets
        state["product_scan_focus_targets"] = targets
        state["product_scan_expected_buy_lots"] = {} if stock_only else _manual_two_city_calculated_buy_lots_for_city(
            city,
            state.get("result") if isinstance(state.get("result"), dict) else {},
        )
        state["product_scan_statuses"] = {}
        state["product_scan_buy_lots"] = {}
        state["product_scan_tax_rate"] = None
        state["product_scan_tax_rate_texts"] = []
        state["product_scan_city_trade_due"] = city_trade_due
        state["product_scan_city_trade_status"] = city_trade_status
        state["product_scan_pages"] = []
        state["product_scan_page_signatures"] = []
        state["product_scan_good_signatures"] = []
        state["product_scan_active_seen_goods"] = []
        state["product_scan_stop_reason"] = ""
        state["product_scan_missing_trade_field_retry_count"] = 0
        state["product_scan_retry_missing_trade_fields"] = {}
        state["selected_buy_goods"] = []
        scan_reasons = []
        if required_goods:
            scan_reasons.append(f"{len(required_goods)} 个待复核交易品")
        if city_trade_due:
            scan_reasons.append("城市税率/商品可购入量需要读取")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"{city} 检查进店时是否已有商品售罄。" if stock_only else
                f"{city} 需要扫描交易所：{'，'.join(scan_reasons)}。"
                f"商品状态待复核（未解锁 {required_counts[PRODUCT_STATUS_LOCKED]}，"
                f"未出现 {required_counts[PRODUCT_STATUS_MISSING]}，"
                f"未扫描过 {required_counts[PRODUCT_STATUS_NEVER_SCANNED]}），"
                "扫描完成后重新计算。"
            ),
            run_id=str(state.get("run_id") or ""),
            level="warning" if required_goods else "info",
            event="manual_two_city_product_scan_needed",
            data={
                "city": city,
                "required_goods": required_goods,
                "required_statuses": required_statuses,
                "required_counts": required_counts,
                "city_trade_status": city_trade_status,
                "targets": targets,
                "expected_buy_lots": state.get("product_scan_expected_buy_lots") or {},
                "leg": leg,
            },
        )
        _json_payload(
            "manual_two_city_business_product_scan_needed",
            {
                "ok": True,
                "city": city,
                "required_goods": required_goods,
                "city_trade_status": city_trade_status,
                "targets": targets,
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_product_scan_page")
class ManualTwoCityBusinessProductScanPageAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if _is_stopping(context):
            return False
        params = _argv_param(argv)
        page_index = _int_param(params, "page_index", 1, minimum=1)
        state = _manual_two_city_state()
        city = normalize_city_name(str(state.get("product_scan_city") or "").strip())
        targets = [str(item) for item in (state.get("product_scan_targets") or []) if str(item).strip()]
        active_targets = [
            str(item)
            for item in (state.get("product_scan_active_targets") or targets)
            if str(item).strip()
        ] or targets
        focus_targets = [
            str(item)
            for item in (state.get("product_scan_focus_targets") or active_targets)
            if str(item).strip()
        ] or active_targets
        scan_trade_data = bool(state.get("product_scan_city_trade_due"))
        expected_buy_lots = (
            _product_buy_lot_by_city(
                {city: state.get("product_scan_expected_buy_lots") or {}}
            ).get(city, {})
            if scan_trade_data
            else {}
        )
        entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True)
        texts = _ocr_texts(argv)
        if initial_stock_depleted(entries):
            state["product_scan_stop_reason"] = "sold_out"
            _json_payload("manual_two_city_business_product_scan_page", {
                "ok": True, "city": city, "page_index": page_index, "stop_reason": "sold_out",
            })
            return True
        if not state.get("product_scan_stock_only"):
            _manual_two_city_capture_offer_prices(state, _manual_two_city_active_leg(), argv)
        icon_lot_entries: list[dict[str, Any]] = []
        icon_lot_texts: list[str] = []
        stock_frames: list[Any] = []
        if scan_trade_data:
            _icon_lot_hit, icon_lot_entries, icon_lot_texts = _manual_two_city_ocr_entries(
                context,
                f"ManualTwoCityProductScanIconLots{page_index:03d}",
                r"\d{1,5}",
                roi=BUY_PAGE_ICON_LOT_ROI, include_score=True, snapshots=stock_frames,
            )
        tax_rate = state.get("product_scan_tax_rate")
        tax_texts: list[str] = []
        if scan_trade_data and tax_rate is None:
            tax_rate, tax_texts = _manual_two_city_read_buy_page_tax_rate(
                context,
                f"ManualTwoCityProductScanTaxRate{page_index:03d}",
            )
            if tax_texts:
                state["product_scan_tax_rate_texts"] = tax_texts[:20]
            if tax_rate is not None:
                state["product_scan_tax_rate"] = tax_rate
        catalogue = _known_buy_goods_for_city(city)
        all_visible = visible_product_unlock_status(
            entries,
            catalogue,
            expected_buy_lots=expected_buy_lots if scan_trade_data else None,
        )
        # Resolve names before narrowing a repeat scan to its focus goods.
        # Flat text has neither row boundaries nor stock/lock coordinates.
        visible = {good: row for good, row in all_visible.items() if good in active_targets}
        stock_cards = _manual_two_city_visible_stock_cards(visible)
        if not scan_trade_data:
            for item in visible.values():
                if isinstance(item, dict):
                    item["buy_lot"] = None
        row_lot_debug: list[dict[str, Any]] = []
        if scan_trade_data:
            if _is_stopping(context) or state.get("transaction_verification_required"):
                return False
            disputed_lots = unresolved_stock_conflicts(state.get("product_scan_pages") or [])
            row_lot_image = stock_frames[0] if stock_frames else _manual_two_city_screencap(context)
            prior_entries = entries + icon_lot_entries
            titles = None

            def current_entries() -> list[dict[str, Any]]:
                nonlocal titles
                if titles is None:
                    # The framework can omit raw_image. Neither the current
                    # controller cache nor a previous page proves equality.
                    raw = getattr(getattr(argv, "reco_detail", None), "raw_image", None)
                    if (isinstance(raw, np.ndarray) and raw.dtype == np.uint8
                            and np.array_equal(raw, row_lot_image)):
                        titles = entries
                    else:
                        titles = _stock_frame_entries(context, f"ManualTwoCityStock{page_index:03d}", row_lot_image)
                return titles

            for row_index, (good, item) in enumerate(list(visible.items()), start=1):
                if good not in stock_cards or item.get("locked") or item.get("out_of_stock"):
                    continue
                try:
                    existing_buy_lot = int(item.get("buy_lot") or 0)
                except (TypeError, ValueError):
                    existing_buy_lot = 0
                expected_buy_lot = expected_buy_lots.get(good)
                try:
                    expected_buy_lot_int = int(expected_buy_lot or 0)
                except (TypeError, ValueError):
                    expected_buy_lot_int = 0
                if (good not in disputed_lots
                        and _manual_two_city_product_scan_buy_lot_plausible(existing_buy_lot, expected_buy_lot_int)
                        and not existing_buy_lot > PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO * expected_buy_lot_int > 0):
                    roi = _manual_two_city_product_icon_lot_digit_roi(item.get("center_y"))
                    line = verified_stock_line(row_lot_image, roi[1]) if roi else None
                    if line and (line.digits != str(existing_buy_lot)
                                 or line.conflicts(prior_entries, float(item["center_y"]))
                                 or _is_stopping(context)
                                 or not line.matches_card(current_entries(), good, float(item["center_y"]))):
                        item["buy_lot"] = None
                        row_lot_debug.append({
                            "good": good, "center_y": item["center_y"], "buy_lot": None, "trusted": False,
                            "candidate_selection": {"digit_conflict": True, "reason": "stock_digit_conflict"},
                        })
                    continue
                debug = _manual_two_city_read_product_icon_lot_by_row(
                    context,
                    page_index,
                    row_index,
                    good,
                    item.get("center_y"),
                    image=row_lot_image,
                    expected_lot=expected_buy_lot_int,
                    prior_entries=prior_entries,
                    recheck=good in disputed_lots,
                    frame_entries=current_entries if row_lot_image is not None else None,
                    page_has_digits=bool(existing_buy_lot) or (
                        0 < expected_buy_lot_int < 10 and has_stock_digits(
                            prior_entries, float(item["center_y"]),
                        )
                    ),
                )
                row_lot_debug.append(debug)
                try:
                    row_buy_lot = int(debug.get("buy_lot") or 0)
                except (TypeError, ValueError):
                    row_buy_lot = 0
                if row_buy_lot > 0:
                    item["buy_lot"] = row_buy_lot
                elif any((debug.get("candidate_selection") or {}).get(key)
                         for key in ("low_candidates", "digit_conflict")):
                    item["buy_lot"] = None
        if _is_stopping(context) or state.get("transaction_verification_required"):
            return False
        statuses = state.setdefault("product_scan_statuses", {})
        buy_lots = state.setdefault("product_scan_buy_lots", {})
        row_lot_debug_by_good = {
            str(item.get("good") or ""): item
            for item in row_lot_debug
            if str(item.get("good") or "").strip()
        }
        records: list[dict[str, Any]] = []
        for good, item in visible.items():
            status = PRODUCT_STATUS_LOCKED if item.get("locked") else PRODUCT_STATUS_NORMAL
            # 锁定状态优先，避免后续 OCR 把同一商品误覆盖成正常。
            if good in stock_cards and statuses.get(good) != PRODUCT_STATUS_LOCKED:
                statuses[good] = status
            try:
                buy_lot = int(item.get("buy_lot") or 0)
            except (TypeError, ValueError):
                buy_lot = 0
            expected_buy_lot = expected_buy_lots.get(good)
            buy_lot_trusted = (
                _manual_two_city_product_scan_buy_lot_plausible(buy_lot, expected_buy_lot)
                if scan_trade_data
                else False
            )
            buy_lot_expected_trusted = (
                _manual_two_city_product_scan_buy_lot_trusted(buy_lot, expected_buy_lot)
                if scan_trade_data
                else False
            )
            buy_lot_source = "ocr" if scan_trade_data else None
            if statuses.get(good) == PRODUCT_STATUS_LOCKED:
                buy_lots.pop(good, None)
            elif good in stock_cards and scan_trade_data and buy_lot > 0 and buy_lot_trusted:
                buy_lots[good] = buy_lot
            records.append(
                {
                    "good": good,
                    "status": statuses.get(good) if good in stock_cards else None,
                    "texts": item.get("texts") or [],
                    "center_y": item.get("center_y"),
                    "locked": bool(item.get("locked")),
                    "out_of_stock": bool(item.get("out_of_stock")),
                    "expected_buy_lot": expected_buy_lot if scan_trade_data else None,
                    "buy_lot": (buy_lot or None) if scan_trade_data else None,
                    "buy_lot_trusted": buy_lot_trusted if scan_trade_data else False,
                    "buy_lot_expected_trusted": buy_lot_expected_trusted if scan_trade_data else False,
                    "buy_lot_source": buy_lot_source,
                    "row_lot_ocr": row_lot_debug_by_good.get(good),
                }
            )

        positional_lot_assignments: list[dict[str, Any]] = []
        if state.get("product_scan_city_trade_due"):
            positional_lot_assignments = _manual_two_city_named_icon_lots(
                icon_lot_entries,
                expected_buy_lots,
                records,
                focus_targets,
                buy_lots,
            )
            for assignment in positional_lot_assignments:
                good = str(assignment.get("good") or "").strip()
                lot = _manual_two_city_positive_int(assignment.get("buy_lot"))
                if good in stock_cards and lot > 0 and statuses.get(good) == PRODUCT_STATUS_NORMAL:
                    buy_lots[good] = lot
            _manual_two_city_reject_conflicting_lots(
                [*(state.get("product_scan_pages") or []), {"records": records}], buy_lots, expected_buy_lots,
            )

        active_seen_goods = {
            str(item)
            for item in (state.get("product_scan_active_seen_goods") or [])
            if str(item).strip()
        }
        # The last name can be visible while its stock overlay is below the list.
        active_seen_goods.update(stock_cards)
        state["product_scan_active_seen_goods"] = sorted(active_seen_goods)
        records.sort(key=lambda item: (float(item.get("center_y") or 0), str(item.get("good") or "")))
        page_updates = {
            str(item.get("good") or ""): _normalize_product_status(item.get("status"))
            for item in records
            if str(item.get("good") or "").strip() and item.get("status")
        }
        page_write_result: dict[str, Any] = {"changed": False, "reason": "no_visible_goods"}
        if city and page_updates and not state.get("product_scan_stock_only"):
            page_write_result = _manual_two_city_update_city_product_statuses(
                city,
                page_updates,
                reason=f"交易所买入页第 {page_index} 屏即时扫描",
            )
        good_signature = [
            f"{item.get('good')}:{item.get('status')}"
            for item in records
            if item.get("good") and item.get("status")
        ]
        good_signatures = state.setdefault("product_scan_good_signatures", [])
        previous_pages = state.get("product_scan_pages") or []
        good_signature_repeated = bool(
            good_signature and good_signatures and good_signatures[-1] == good_signature
            and previous_pages and _manual_two_city_shelf_stationary(previous_pages[-1]["records"], records)
        )
        if good_signature:
            good_signatures.append(good_signature)
            if len(good_signatures) > 24:
                del good_signatures[:-24]

        signature = trade_list_page_signature(entries) or trade_list_text_signature(texts)
        signatures = state.setdefault("product_scan_page_signatures", [])
        repeated = bool(signature and signatures and signatures[-1] == signature)
        if signature:
            signatures.append(signature)
            if len(signatures) > 24:
                del signatures[:-24]
        seen = set(statuses)
        focus_all_seen = bool(focus_targets and set(focus_targets).issubset(active_seen_goods))
        focus_missing_buy_lot: list[str] = []
        if state.get("product_scan_city_trade_due"):
            for good in focus_targets:
                expected_buy_lot = expected_buy_lots.get(good)
                try:
                    expected_buy_lot_int = int(expected_buy_lot or 0)
                except (TypeError, ValueError):
                    expected_buy_lot_int = 0
                if expected_buy_lot_int <= 0:
                    continue
                item = visible.get(good)
                if item and (item.get("locked") or item.get("out_of_stock")):
                    continue
                if not item and good not in active_seen_goods:
                    continue
                if statuses.get(good) in {PRODUCT_STATUS_LOCKED, PRODUCT_STATUS_MISSING}:
                    continue
                item_buy_lot = item.get("buy_lot") if item else None
                try:
                    observed_buy_lot = int(item_buy_lot or buy_lots.get(good) or 0)
                except (TypeError, ValueError):
                    observed_buy_lot = 0
                if not _manual_two_city_product_scan_observed_buy_lot_acceptable(observed_buy_lot):
                    focus_missing_buy_lot.append(good)
        all_seen = focus_all_seen and not focus_missing_buy_lot
        stop_reason = ""
        if all_seen:
            stop_reason = "all_targets_observed"
        elif good_signature_repeated:
            stop_reason = "same_goods_after_scroll"
        elif repeated and not good_signature:
            stop_reason = "same_page_after_scroll"
        elif page_index >= PRODUCT_SCAN_MAX_PAGES:
            stop_reason = "max_pages"
        state["product_scan_stop_reason"] = stop_reason
        state.setdefault("product_scan_pages", []).append(
            {
                "page_index": page_index,
                "records": records,
                "entry_count": len(entries),
                "tax_rate": tax_rate,
                "tax_texts": tax_texts[:20],
                "icon_lot_texts": icon_lot_texts[:20],
                "row_lot_ocr": row_lot_debug,
                "positional_lot_assignments": positional_lot_assignments,
                "active_targets": active_targets,
                "focus_targets": focus_targets,
                "active_seen": sorted(active_seen_goods),
                "focus_missing_buy_lot": focus_missing_buy_lot,
                "signature_repeated": repeated,
                "good_signature": good_signature,
                "good_signature_repeated": good_signature_repeated,
                "stop_reason": stop_reason,
            }
        )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"{city} 商品状态扫描第 {page_index} 屏："
                f"看到 {len(records)} 个，累计 {len(seen)}/{len(targets)}。"
            ),
            run_id=str(state.get("run_id") or ""),
            event="manual_two_city_product_scan_page",
            data={
                "city": city,
                "page_index": page_index,
                "records": records,
                "seen": sorted(seen),
                "targets": targets,
                "active_targets": active_targets,
                "focus_targets": focus_targets,
                "active_seen": sorted(active_seen_goods),
                "focus_missing_buy_lot": focus_missing_buy_lot,
                "expected_buy_lots": expected_buy_lots,
                "buy_lots": dict(buy_lots),
                "tax_rate": state.get("product_scan_tax_rate"),
                "tax_texts": tax_texts[:20],
                "icon_lot_texts": icon_lot_texts[:20],
                "row_lot_ocr": row_lot_debug,
                "positional_lot_assignments": positional_lot_assignments,
                "good_signature": good_signature,
                "good_signature_repeated": good_signature_repeated,
                "stop_reason": stop_reason,
                "page_write_result": page_write_result,
            },
        )
        _json_payload(
            "manual_two_city_business_product_scan_page",
            {
                "ok": True,
                "city": city,
                "page_index": page_index,
                "records": records,
                "stop_reason": stop_reason,
                "active_targets": active_targets,
                "focus_targets": focus_targets,
                "active_seen": sorted(active_seen_goods),
                "focus_missing_buy_lot": focus_missing_buy_lot,
                "expected_buy_lots": expected_buy_lots,
                "buy_lots": dict(buy_lots),
                "tax_rate": state.get("product_scan_tax_rate"),
                "tax_texts": tax_texts[:20],
                "icon_lot_texts": icon_lot_texts[:20],
                "row_lot_ocr": row_lot_debug,
                "positional_lot_assignments": positional_lot_assignments,
                "page_write_result": page_write_result,
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_product_scan_should_continue")
class ManualTwoCityBusinessProductScanShouldContinueAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        page_index = _int_param(params, "page_index", 1, minimum=1)
        state = _manual_two_city_state()
        stop_reason = str(state.get("product_scan_stop_reason") or "").strip()
        ok = not stop_reason and page_index < PRODUCT_SCAN_MAX_PAGES
        _json_payload(
            "manual_two_city_business_product_scan_should_continue",
            {"ok": ok, "page_index": page_index, "stop_reason": stop_reason},
        )
        return ok


@AgentServer.custom_action("manual_two_city_business_product_scan_complete")
class ManualTwoCityBusinessProductScanCompleteAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        city = normalize_city_name(str(state.get("product_scan_city") or "").strip())
        if state.get("product_scan_stop_reason") == "sold_out":
            return _manual_two_city_stop_sold_out(state, city)
        if "product_scan_active_seen_goods" in state and not state.get("product_scan_stock_coverage_complete"):
            seen = set(state.get("product_scan_active_seen_goods") or [])
            unchecked = [good for good in state.get("product_scan_targets") or [] if good not in seen]
            full_list = bool(unchecked and _manual_two_city_full_shelf_seen(state.get("product_scan_pages") or [], seen))
            if not seen or (unchecked and not full_list):
                attempts = int(state.get("product_scan_missing_trade_field_retry_count") or 0)
                retry = attempts < PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT
                state["product_scan_retry_missing_trade_fields"] = {
                    "needed": retry, "city": city, "unchecked_goods": unchecked,
                }
                if not retry:
                    return _manual_two_city_stop_checkout(
                        state, f"{city} 未能看全初始库存，停止本次跑商。未核对：{'、'.join(unchecked) or '商品列表'}。",
                    )
                return False
            if full_list:
                # A retry starts at the top again. Ignore tentative rows from
                # an incomplete pass if absent from the completed shelf.
                for good in unchecked:
                    (state.get("product_scan_statuses") or {}).pop(good, None)
                    (state.get("product_scan_buy_lots") or {}).pop(good, None)
            state["product_scan_stock_coverage_complete"] = True
        if state.get("product_scan_stock_only"):
            state["product_scan_stock_checked_leg"] = (city, _manual_two_city_leg_run_marker(state))
            _json_payload("manual_two_city_business_product_scan_complete", {
                "ok": True, "city": city, "stock_only": True,
            })
            return True
        targets = [str(item) for item in (state.get("product_scan_targets") or []) if str(item).strip()]
        statuses = {
            str(good): _normalize_product_status(status)
            for good, status in (state.get("product_scan_statuses") or {}).items()
            if str(good).strip()
        }
        updates = {
            good: statuses.get(good, PRODUCT_STATUS_MISSING)
            for good in targets
        }
        result = _manual_two_city_update_city_product_statuses(
            city,
            updates,
            reason="交易所买入页预扫描",
        )
        city_trade_due = bool(state.get("product_scan_city_trade_due"))
        raw_product_buy_lots = {
            str(good): int(value)
            for good, value in (state.get("product_scan_buy_lots") or {}).items()
            if str(good).strip()
            and isinstance(value, int)
            and int(value) > 0
        }
        expected_buy_lots = state.get("product_scan_expected_buy_lots") or {}
        disputed_lots = unresolved_stock_conflicts(state.get("product_scan_pages") or [])
        partial_stock = {}
        if city_trade_due and state.get("product_scan_stock_coverage_complete"):
            partial_stock = _manual_two_city_confirmed_partial_stock(
                state.get("product_scan_pages") or [], expected_buy_lots,
            )
            partial_stock = {g: v for g, v in partial_stock.items()
                             if updates.get(g) == PRODUCT_STATUS_NORMAL and g not in disputed_lots}
        product_buy_lots, rejected_product_buy_lots = _manual_two_city_filter_product_scan_buy_lots(
            city,
            raw_product_buy_lots,
        )
        _manual_two_city_reject_conflicting_lots(
            state.get("product_scan_pages") or [], product_buy_lots, expected_buy_lots,
        )
        product_buy_lots = {
            good: qty for good, qty in product_buy_lots.items()
            if updates.get(good) == PRODUCT_STATUS_NORMAL
        }
        for good in partial_stock:
            # A positional fallback can otherwise restore a rejected single reading.
            product_buy_lots.pop(good, None)
        rejected_count = len([good for good in rejected_product_buy_lots if not str(good).startswith("_")])
        normal = [good for good, status in updates.items() if status == PRODUCT_STATUS_NORMAL]
        city_tax_rate = state.get("product_scan_tax_rate")
        trade_completion = _manual_two_city_city_trade_completion(
            city,
            status_by_good=updates,
            product_buy_lots=product_buy_lots,
            city_tax_rate=city_tax_rate,
            require_observed_buy_lots=city_trade_due,
        )
        missing_observed_buy_lot_goods = list(trade_completion.get("missing_observed_buy_lot_goods") or [])
        observed_city_trade_complete = bool(trade_completion.get("complete"))
        missing_buy_lot_goods = list(trade_completion.get("missing_buy_lot_goods") or [])
        saved_fallback_buy_lot_goods = list(trade_completion.get("saved_fallback_buy_lot_goods") or [])
        missing_tax_rate = bool(trade_completion.get("missing_tax_rate"))
        retry_count = int(state.get("product_scan_missing_trade_field_retry_count") or 0)
        degraded_fallback_buy_lots: dict[str, int] = {}
        if (
            city_trade_due
            and not observed_city_trade_complete
            and not disputed_lots.intersection(missing_observed_buy_lot_goods)
            and retry_count >= PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT
        ):
            degraded_fallback_buy_lots = _manual_two_city_safe_saved_buy_lot_fallbacks(
                trade_completion,
                expected_buy_lots,
            )
        invalidated: list[str] = []
        effective_buy_lots = dict(trade_completion.get("effective_product_buy_lots") or {})
        if partial_stock:
            # Use precisely the verified cache that the planner will see. Never
            # promote a partial observation or an estimate into per-account lots.
            _path, account, _uid, known = _manual_two_city_known_account_context(state.get("result") or {})
            verified = _complete_product_buy_lot_by_city(account).get(city, {}) if known else {}
            saved = trade_completion.get("saved_product_buy_lots") or {}
            for good, remaining in partial_stock.items():
                expected = _manual_two_city_positive_int(expected_buy_lots.get(good))
                old = _manual_two_city_positive_int(saved.get(good))
                if old > expected * PRODUCT_SCAN_LARGE_LOT_RECHECK_RATIO and str(old).startswith(str(remaining)):
                    invalidated.append(good)
            # Losing one verified row invalidates the complete city's batch.
            # Mirror the planner here, keeping fresh observations separate.
            effective_buy_lots = {}
            for good in trade_completion.get("required_buy_lot_goods") or []:
                expected = _manual_two_city_positive_int(expected_buy_lots.get(good))
                cached = verified.get(good)
                if not invalidated and _manual_two_city_product_scan_buy_lot_trusted(cached, expected):
                    effective_buy_lots[good] = cached
                elif expected:
                    effective_buy_lots[good] = expected
            for good in partial_stock:
                degraded_fallback_buy_lots[good] = effective_buy_lots[good]
        unresolved_missing_buy_lot_goods = [
            good
            for good in missing_buy_lot_goods
            if good not in degraded_fallback_buy_lots
        ]
        degraded_city_trade_complete = bool(
            degraded_fallback_buy_lots
            and not unresolved_missing_buy_lot_goods
            and not missing_tax_rate
        )
        city_trade_complete = observed_city_trade_complete or degraded_city_trade_complete
        trade_completion = dict(trade_completion)
        trade_completion.update(
            {
                "complete": city_trade_complete,
                "observed_complete": observed_city_trade_complete,
                "degraded_complete": degraded_city_trade_complete,
                "confirmed_partial_stock": partial_stock,
                "disputed_digits": sorted(disputed_lots),
                "invalidated_lots": invalidated,
                "effective_product_buy_lots": effective_buy_lots,
                "degraded_fallback_product_buy_lots": degraded_fallback_buy_lots,
                "unresolved_missing_buy_lot_goods": unresolved_missing_buy_lot_goods,
            }
        )
        if degraded_city_trade_complete:
            degraded_by_city = state.setdefault("product_scan_degraded_trade_fallbacks", {})
            if isinstance(degraded_by_city, dict):
                degraded_by_city[city] = {
                    "product_buy_lots": dict(degraded_fallback_buy_lots),
                    "retry_count": retry_count,
                    "reason": "confirmed_partial_stock" if partial_stock else "saved_value_matches_planner_after_ocr_retries",
                }
        retry_needed = bool(
            city_trade_due
            and not city_trade_complete
            and (unresolved_missing_buy_lot_goods or missing_tax_rate)
            and retry_count < PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT
        )
        state["product_scan_retry_missing_trade_fields"] = {
            "needed": retry_needed,
            "city": city,
            "retry_count": retry_count,
            "retry_limit": PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT,
            "missing_buy_lot_goods": unresolved_missing_buy_lot_goods,
            "missing_observed_buy_lot_goods": missing_observed_buy_lot_goods,
            "degraded_fallback_product_buy_lots": degraded_fallback_buy_lots,
            "missing_tax_rate": missing_tax_rate,
            "stop_reason": state.get("product_scan_stop_reason") or "",
        }
        product_buy_lots_to_save = product_buy_lots if (city_trade_due and city_trade_complete and not partial_stock) else {}
        city_tax_rate_to_save = city_tax_rate
        if city_trade_due and city_trade_complete and city_tax_rate_to_save is None:
            city_tax_rate_to_save = trade_completion.get("effective_city_tax_rate")
        trade_observation_result = _manual_two_city_update_city_trade_observation(
            city,
            product_buy_lots=product_buy_lots_to_save,
            city_tax_rate=city_tax_rate_to_save,
            mark_read=city_trade_due and observed_city_trade_complete,
            invalidate_lots=tuple(invalidated),
            reason="交易所买入页预扫描",
        )
        completed = list(state.get("product_scan_completed_cities") or [])
        if city and city not in completed and (not city_trade_due or city_trade_complete):
            completed.append(city)
        state["product_scan_completed_cities"] = completed
        missing = [good for good, status in updates.items() if status == PRODUCT_STATUS_MISSING]
        locked = [good for good, status in updates.items() if status == PRODUCT_STATUS_LOCKED]
        message = (
            f"{city} 商品状态扫描完成：正常 {len(normal)}，"
            f"未解锁 {len(locked)}，未出现 {len(missing)}，"
        )
        if city_trade_due:
            message += (
                f"读取可购入量 {len(product_buy_lots)}"
                + f"/{len(trade_completion.get('required_buy_lot_goods') or [])} 个"
            )
        else:
            message += "未触发交易数据读取，沿用已保存可购入量"
        if rejected_count:
            message += f"，丢弃异常可购入量 {rejected_count} 个"
        if city_trade_due and saved_fallback_buy_lot_goods and not degraded_city_trade_complete:
            message += f"，旧配置可补 {len(saved_fallback_buy_lot_goods)} 个（{'、'.join(saved_fallback_buy_lot_goods)}）"
        if partial_stock:
            details = "、".join(f"{good} 剩余 {count}，单批参考 {degraded_fallback_buy_lots[good]}"
                               for good, count in partial_stock.items())
            message += f"，多帧确认余量不足一批（{details}），按实选数量核对，不更新常规批量"
        elif degraded_city_trade_complete:
            fallback_goods = list(degraded_fallback_buy_lots)
            message += (
                f"，低置信度沿用旧数据 {len(fallback_goods)} 个（{'、'.join(fallback_goods)}）"
                "，本次不会标记为完整读取"
            )
        if isinstance(city_tax_rate, (int, float)):
            message += f"，税率 {city_tax_rate * 100:.1f}%"
        else:
            saved_tax_rate = trade_completion.get("saved_city_tax_rate")
            if isinstance(saved_tax_rate, (int, float)):
                message += f"，税率沿用已保存 {saved_tax_rate * 100:.1f}%"
            else:
                message += "，税率未识别"
        if city_trade_due and not city_trade_complete:
            message += (
                f"，交易数据未完整（缺单批量 {len(unresolved_missing_buy_lot_goods)} 个"
                + (
                    f"：{'、'.join(unresolved_missing_buy_lot_goods)}"
                    if unresolved_missing_buy_lot_goods
                    else ""
                )
                + ("，缺税率" if missing_tax_rate else "")
                + "）"
            )
            if retry_needed:
                message += f"，将第 {retry_count + 1}/{PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT} 次重新扫描"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            message
            + (
                "，重新扫描。"
                if retry_needed
                else ("，停止本轮避免误买。" if city_trade_due and not city_trade_complete else "，准备重算。")
            ),
            run_id=str(state.get("run_id") or ""),
            level=(
                "warning"
                if locked
                or missing
                or rejected_count
                or degraded_city_trade_complete
                or (city_trade_due and not city_trade_complete)
                else "info"
            ),
            event="manual_two_city_product_scan_complete",
            data={
                "city": city,
                "normal": normal,
                "locked": locked,
                "missing": missing,
                "updates": updates,
                "raw_product_buy_lots": raw_product_buy_lots,
                "product_buy_lots": product_buy_lots,
                "saved_product_buy_lots": product_buy_lots_to_save,
                "saved_fallback_buy_lot_goods": saved_fallback_buy_lot_goods,
                "degraded_fallback_product_buy_lots": degraded_fallback_buy_lots,
                "observed_city_trade_complete": observed_city_trade_complete,
                "missing_observed_buy_lot_goods": missing_observed_buy_lot_goods,
                "rejected_product_buy_lots": rejected_product_buy_lots,
                "retry_missing_trade_fields": state.get("product_scan_retry_missing_trade_fields") or {},
                "city_tax_rate": city_tax_rate,
                "saved_city_tax_rate": city_tax_rate_to_save,
                "city_trade_due": city_trade_due,
                "city_trade_complete": city_trade_complete,
                "city_trade_completion": trade_completion,
                "write_result": result,
                "trade_observation_result": trade_observation_result,
                "pages": state.get("product_scan_pages") or [],
                "stop_reason": state.get("product_scan_stop_reason") or "",
                "tax_texts": state.get("product_scan_tax_rate_texts") or [],
            },
        )
        if city_trade_due and not city_trade_complete:
            _json_payload(
                "manual_two_city_business_product_scan_complete",
                {
                    "ok": False,
                    "reason": "city_trade_incomplete",
                    "city": city,
                    "normal": normal,
                    "locked": locked,
                    "missing": missing,
                    "raw_product_buy_lots": raw_product_buy_lots,
                    "product_buy_lots": product_buy_lots,
                    "saved_product_buy_lots": product_buy_lots_to_save,
                    "saved_fallback_buy_lot_goods": saved_fallback_buy_lot_goods,
                    "degraded_fallback_product_buy_lots": degraded_fallback_buy_lots,
                    "observed_city_trade_complete": observed_city_trade_complete,
                    "missing_observed_buy_lot_goods": missing_observed_buy_lot_goods,
                    "rejected_product_buy_lots": rejected_product_buy_lots,
                    "retry_missing_trade_fields": state.get("product_scan_retry_missing_trade_fields") or {},
                    "city_tax_rate": city_tax_rate,
                    "saved_city_tax_rate": city_tax_rate_to_save,
                    "city_trade_due": city_trade_due,
                    "city_trade_complete": city_trade_complete,
                    "city_trade_completion": trade_completion,
                },
            )
            if not retry_needed and unresolved_missing_buy_lot_goods:
                return _manual_two_city_stop_checkout(
                    state, f"{city} 未能核实单批数量（{'、'.join(unresolved_missing_buy_lot_goods)}），停止买入。",
                )
            return False
        ok = _manual_two_city_recalculate_at_station(city, reason="商品状态扫描")
        if ok:
            state["product_scan_stock_checked_leg"] = (city, _manual_two_city_leg_run_marker(state))
            leg = _manual_two_city_apply_offer_prices(state, _manual_two_city_active_leg())
            if not leg.get("goods") and leg.get("excluded_prices"):
                return _manual_two_city_stop_checkout(state, f"{city} 按进货页实价重算后没有盈利商品，停止买入。")
        _json_payload(
            "manual_two_city_business_product_scan_complete",
            {
                "ok": ok,
                "city": city,
                "normal": normal,
                "locked": locked,
                "missing": missing,
                "raw_product_buy_lots": raw_product_buy_lots,
                "product_buy_lots": product_buy_lots,
                "saved_product_buy_lots": product_buy_lots_to_save,
                "saved_fallback_buy_lot_goods": saved_fallback_buy_lot_goods,
                "degraded_fallback_product_buy_lots": degraded_fallback_buy_lots,
                "observed_city_trade_complete": observed_city_trade_complete,
                "missing_observed_buy_lot_goods": missing_observed_buy_lot_goods,
                "rejected_product_buy_lots": rejected_product_buy_lots,
                "retry_missing_trade_fields": state.get("product_scan_retry_missing_trade_fields") or {},
                "city_tax_rate": city_tax_rate,
                "saved_city_tax_rate": city_tax_rate_to_save,
                "city_trade_due": city_trade_due,
                "city_trade_complete": city_trade_complete,
                "city_trade_completion": trade_completion,
            },
        )
        return ok


@AgentServer.custom_action("manual_two_city_business_product_scan_retry_missing_trade_fields")
class ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        retry = state.get("product_scan_retry_missing_trade_fields")
        if not isinstance(retry, dict) or not retry.get("needed"):
            _json_payload(
                "manual_two_city_business_product_scan_retry_missing_trade_fields",
                {"ok": False, "reason": "retry_not_needed", "retry": retry or {}},
            )
            return False

        try:
            retry_count = int(state.get("product_scan_missing_trade_field_retry_count") or 0)
        except (TypeError, ValueError):
            retry_count = 0
        retry_count += 1
        state["product_scan_missing_trade_field_retry_count"] = retry_count
        state["product_scan_stop_reason"] = ""
        state["product_scan_page_signatures"] = []
        state["product_scan_good_signatures"] = []
        state["product_scan_active_seen_goods"] = []
        missing_goods = [str(item) for item in (retry.get("missing_buy_lot_goods") or []) if str(item).strip()]
        retry_city = normalize_city_name(str(retry.get("city") or state.get("product_scan_city") or "").strip())
        if missing_goods or retry.get("missing_tax_rate"):
            state["product_scan_city_trade_due"] = True
        focus_targets = missing_goods or [
            str(item)
            for item in (state.get("product_scan_targets") or [])
            if str(item).strip()
        ]
        state["product_scan_focus_targets"] = focus_targets
        state["product_scan_active_targets"] = _manual_two_city_product_scan_context_targets(
            retry_city,
            focus_targets,
            radius=1,
        )
        history = state.setdefault("product_scan_missing_trade_field_retry_history", [])
        if isinstance(history, list):
            history.append(copy.deepcopy(retry))
            if len(history) > 12:
                del history[:-12]

        missing_tax_rate = bool(retry.get("missing_tax_rate"))
        reason_parts = []
        if retry.get("unchecked_goods"):
            reason_parts.append("未看全库存：" + "、".join(retry["unchecked_goods"]))
        if missing_goods:
            reason_parts.append("缺单批量：" + "、".join(missing_goods))
        if missing_tax_rate:
            reason_parts.append("缺税率")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"{retry.get('city') or '当前城市'} 交易数据未读全，"
                f"第 {retry_count}/{PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT} 次按商品顺序定位重扫"
                + (f"（{'；'.join(reason_parts)}）。" if reason_parts else "。")
            ),
            run_id=str(state.get("run_id") or ""),
            level="warning",
            event="manual_two_city_product_scan_retry_missing_trade_fields",
            data={
                "retry_count": retry_count,
                "retry_limit": PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT,
                "retry": retry,
                "focus_targets": focus_targets,
                "active_targets": state.get("product_scan_active_targets") or [],
                "target_indices": _manual_two_city_product_scan_order_indices(retry_city, focus_targets),
            },
        )
        _json_payload(
            "manual_two_city_business_product_scan_retry_missing_trade_fields",
            {
                "ok": True,
                "retry_count": retry_count,
                "retry_limit": PRODUCT_SCAN_MISSING_TRADE_FIELD_RETRY_LIMIT,
                "retry": retry,
                "focus_targets": focus_targets,
                "active_targets": state.get("product_scan_active_targets") or [],
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_should_open_sell")
class ManualTwoCityBusinessShouldOpenSellAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        phase = _manual_two_city_trade_side(state)
        if phase not in {"buy", "sell"}:
            return False
        leg = _manual_two_city_active_leg()
        open_sell = phase == "sell"
        result = _manual_two_city_open_navigation(
            context,
            probe_name="ManualTwoCityBusinessTradeMenuProbe",
            confirm_retry=True,
            source_texts=["我要卖" if open_sell else "我要买"],
            source_roi=[700, 260, 530, 220],
            ready_nodes=["ManualTwoCityBusinessSellPageReady" if open_sell else "ManualTwoCityBusinessBuyPageReady"],
        )
        if not result["ok"]:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"交易所：进入{'卖出' if open_sell else '买入'}页未完成：{result['reason']}（已点击 {result['clicks']} 次），准备恢复。",
                level="warning",
                event="manual_two_city_trade_outlet_dispatch_failed",
                data={"phase": phase, "open_sell": open_sell, "leg": leg, **result},
            )
            _json_payload(
                "manual_two_city_business_should_open_sell",
                {"phase": phase, "open_sell": open_sell, "leg": leg, **result},
            )
            return False
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"交易所：已确认进入交易页（{'卖出' if open_sell else '买入'}流程，点击 {result['clicks']} 次）。",
            event="manual_two_city_trade_outlet_ready",
            data={"phase": phase, "open_sell": open_sell, "leg": leg, **result},
        )
        _json_payload(
            "manual_two_city_business_should_open_sell",
            {"phase": phase, "open_sell": open_sell, "leg": leg, **result},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_should_drink")
class ManualTwoCityBusinessShouldDrinkAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        phase = str(params.get("phase") or state.get("trade_phase") or "buy").strip().lower()
        threshold = _int_param(state, "drink_fatigue_threshold", 300, minimum=0)
        leg = _manual_two_city_active_leg()
        status = strength_status_from_texts(_ocr_texts(argv))
        if not _manual_two_city_bool(state.get("auto_drink"), False):
            _json_payload("manual_two_city_business_should_drink", {"ok": False, "reason": "disabled", "phase": phase})
            return False
        if state.get("drink_exhausted_day") == _manual_two_city_drink_day():
            _json_payload("manual_two_city_business_should_drink", {"ok": False, "reason": "free_count_used", "phase": phase})
            return False
        if state.get("drink_unavailable"):
            _json_payload("manual_two_city_business_should_drink", {"ok": False, "reason": "drink_unavailable", "phase": phase})
            return False
        if state.pop("skip_next_drink_check", False):
            _json_payload("manual_two_city_business_should_drink", {"ok": False, "reason": "skip_once", "phase": phase})
            return False
        drink_city = _manual_two_city_drink_city(state, phase, leg)
        allowed_cities = _manual_two_city_drink_allowed_cities()
        if drink_city not in allowed_cities:
            skip_key = f"{phase}:{drink_city or '-'}"
            logged = state.setdefault("drink_city_skip_logged", {})
            if isinstance(logged, dict) and not logged.get(skip_key):
                logged[skip_key] = True
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"跑商喝酒预检：当前城市 {drink_city or '未识别'} 不是可喝酒的主声望城市，跳过喝酒。",
                    event="manual_two_city_drink_city_not_allowed",
                    data={
                        "phase": phase,
                        "city": drink_city,
                        "leg": leg,
                        "allowed_cities": sorted(allowed_cities),
                    },
                )
            _json_payload(
                "manual_two_city_business_should_drink",
                {
                    "ok": False,
                    "reason": "city_not_allowed",
                    "phase": phase,
                    "city": drink_city,
                    "allowed_cities": sorted(allowed_cities),
                },
            )
            return False
        if not status:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "跑商喝酒预检：未识别到交易页疲劳值，本次不喝酒并继续流程。",
                level="warning",
                event="manual_two_city_drink_precheck_no_status",
                data={"phase": phase, "leg": leg, "texts": _ocr_texts(argv)[:20]},
            )
            _json_payload("manual_two_city_business_should_drink", {"ok": False, "reason": "no_status", "phase": phase})
            return False
        current = int(status.get("current") or 0)
        if current <= threshold:
            _json_payload(
                "manual_two_city_business_should_drink",
                {"ok": False, "reason": "below_threshold", "phase": phase, "status": status, "threshold": threshold},
            )
            return False
        state["drink_resume_phase"] = phase
        state["trade_phase"] = phase
        state["drink_last_status"] = status
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"跑商喝酒预检：当前疲劳 {current}/{status.get('total')} > {threshold}，准备进入疲劳页并按本轮成功喝酒次数控制循环。",
            event="manual_two_city_drink_precheck_needed",
            data={"phase": phase, "status": status, "threshold": threshold, "leg": leg},
        )
        _json_payload(
            "manual_two_city_business_should_drink",
            {"ok": True, "phase": phase, "status": status, "threshold": threshold, "leg": leg},
        )
        return True


@AgentServer.custom_recognition("manual_two_city_strength_picker")
class ManualTwoCityStrengthPickerRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        detail = _manual_two_city_ocr_detail_from_image(
            context, "ManualTwoCityStrengthPickerOCR", ".+", getattr(argv, "image", None),
        )
        ready = picker_ready(_ocr_entries_from_detail(detail, verified=True), _ocr_texts_from_detail(detail))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1280, 720) if ready else None, detail={"ready": ready})


def _strength_entry_frame(context: Context, phase: str, attempt: int) -> EntryFrame:
    _, entries, texts = _manual_two_city_ocr_entries(
        context, f"ManualTwoCityStrengthEntryRecheck{attempt}", ".+", verified=True,
    )
    return classify_entry(
        entries, texts, phase, _manual_two_city_state().get("current_city", ""),
        lambda labels: _manual_two_city_detect_current_city(labels, []),
    )


@AgentServer.custom_action("manual_two_city_business_open_strength")
class ManualTwoCityBusinessOpenStrengthAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        mode, step = params.get("mode"), params.get("step")
        if mode not in ("drink", "recover") or step not in ("open", "retry", "skip"):
            return False
        state = _manual_two_city_state()
        sent = state.pop("strength_entry_sent", None)
        phase = state.get("drink_resume_phase" if mode == "drink" else "strength_recovery_phase")
        if (_manual_two_city_bento_stopping(context) or state.get("transaction_verification_required")
                or phase not in ("buy", "sell") or (step == "skip" and mode != "drink")):
            return False
        if step != "open":
            prior = "open" if step == "retry" else "retry"
            if sent != (mode, prior, phase):
                return False
            first = _strength_entry_frame(context, phase, 1)
            current = first
            if first.page == "trade":
                if not sleep_with_stop(context, 0.2):
                    return False
                current = _strength_entry_frame(context, phase, 2)
            if _manual_two_city_bento_stopping(context):
                return False
            if current.page == "picker":
                # The next node verifies the destination again on its own frame.
                print("[Trade] 已确认疲劳恢复页，继续检查，不重复点击入口。", flush=True)
                return True
            if current.page != "trade" or current != first:
                print("[Trade] 未确认疲劳恢复页或原交易页状态，停止重试。", flush=True)
                return False
            if step == "skip":
                state["skip_next_drink_check"] = True
                state["trade_phase"] = phase
                _append_user_log(MANUAL_TWO_CITY_TASK_ENTRY, "疲劳页未打开，已核实仍在原交易页，跳过本次喝酒。",
                                 level="warning", event="manual_two_city_drink_entry_skipped")
                return True
            _append_user_log(MANUAL_TWO_CITY_TASK_ENTRY, "疲劳页未打开，已核实仍在原交易页，重试一次。",
                             level="warning", event="manual_two_city_strength_entry_retry")
        try:
            _manual_two_city_click(context, (974, 32), 0)
        except (OSError, RuntimeError):
            return False
        state["strength_entry_sent"] = (mode, step, phase)
        return True


@AgentServer.custom_action("manual_two_city_business_tap_drink_info")
class ManualTwoCityBusinessTapDrinkInfoAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        hit, entries, texts = _manual_two_city_ocr_entries(
            context,
            "ManualTwoCityDrinkInfoAnchor",
            FATIGUE_DRINK_INFO_ANCHOR_TEXTS,
            roi=[980, 120, 290, 520],
        )
        target = _manual_two_city_drink_info_target_from_entries(entries)
        if target is None:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "跑商喝酒：未识别到休息区次数提示入口，本次跳过喝酒。",
                level="warning",
                event="manual_two_city_drink_info_anchor_missing",
                data={"hit": hit, "texts": texts[:30], "entries": entries[:10]},
            )
            _json_payload(
                "manual_two_city_business_tap_drink_info",
                {"ok": False, "reason": "anchor_missing", "hit": hit, "texts": texts[:30]},
            )
            return False
        _manual_two_city_click(context, target, 0.6)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商喝酒：已识别休息区次数提示入口并点击。",
            event="manual_two_city_drink_info_tapped",
            data={"target": target, "texts": texts[:30], "entries": entries[:10]},
        )
        _json_payload(
            "manual_two_city_business_tap_drink_info",
            {"ok": True, "target": target, "hit": hit, "texts": texts[:30]},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_drink_info_ready")
class ManualTwoCityBusinessDrinkInfoReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        texts = _ocr_texts(argv)
        entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), verified=True)
        remaining = _manual_two_city_drink_remaining_from_texts(texts, entries)
        if remaining and remaining.get("total") == FATIGUE_DRINK_MAX_ATTEMPTS:
            detail = getattr(argv, "reco_detail", None)
            frame = getattr(detail, "raw_image", None)
            if not isinstance(frame, np.ndarray) or frame.shape != (720, 1280, 3):
                tasker = getattr(context, "tasker", None)
                frame = getattr(getattr(tasker, "controller", None), "cached_image", None)
            if isinstance(frame, np.ndarray):
                count = verify_drink_counter(frame, remaining["remaining"])
                # Never upgrade zero from a material balance or the general
                # rest-area screen. Require a scored count heading on this panel.
                if remaining["remaining"] == 0 and count == FATIGUE_DRINK_MAX_ATTEMPTS:
                    heading = "".join(clean_text(e["text"]) for e in entries
                                      if 925 <= e["center_x"] <= 1035 and 167 <= e["center_y"] <= 211)
                    if "材料次数" not in heading:
                        count = None
                if count is None:
                    remaining = None
                else:
                    remaining.update(ocr_remaining=remaining["remaining"], remaining=count, glyph_checked=True)
        if remaining:
            state["drink_info_observed"] = remaining
            state["drink_info_day"] = _manual_two_city_drink_day()
            remain_count = _fatigue_int(remaining.get("remaining"), 0)
            if remain_count <= 0:
                state["drink_exhausted_day"] = state["drink_info_day"]
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "跑商喝酒：次数提示显示剩余 0 次，本轮跳过喝酒。",
                    level="warning",
                    event="manual_two_city_drink_remaining_empty",
                    data={"remaining": remaining},
                )
                _json_payload("manual_two_city_business_drink_info_ready", {"ok": False, "remaining": remaining, "texts": texts[:30]})
                return False
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"跑商喝酒：观察到次数提示 {remaining.get('remaining')}/{remaining.get('total')}，"
                    "继续进入休息区喝酒流程。"
                ),
                event="manual_two_city_drink_remaining_ready",
                data={"remaining": remaining},
            )
        else:
            state.pop("drink_info_observed", None)
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "跑商喝酒：未读到次数提示，本次不进入喝酒界面。",
                level="warning",
                event="manual_two_city_drink_remaining_unknown",
                data={"texts": texts[:30]},
            )
            _json_payload("manual_two_city_business_drink_info_ready", {"ok": False, "remaining": remaining, "texts": texts[:30]})
            return False
        _json_payload("manual_two_city_business_drink_info_ready", {"ok": True, "remaining": remaining, "texts": texts[:30]})
        return True


def _manual_two_city_drink_day() -> str:
    return (datetime.now() - timedelta(hours=5)).date().isoformat()


@AgentServer.custom_action("manual_two_city_business_drink_until_cost")
class ManualTwoCityBusinessDrinkUntilCostAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        configured_max = max(1, min(FATIGUE_DRINK_MAX_ATTEMPTS, _fatigue_int(params.get("max_attempts"), FATIGUE_DRINK_MAX_ATTEMPTS)))
        already_used = max(0, _fatigue_int(state.get("drink_used_count"), 0))
        remaining_round_attempts = max(0, FATIGUE_DRINK_MAX_ATTEMPTS - already_used)
        if remaining_round_attempts <= 0:
            state["drink_unavailable"] = True
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"跑商喝酒：本轮已成功喝酒 {already_used} 杯，达到本轮上限 {FATIGUE_DRINK_MAX_ATTEMPTS} 杯，后续不再尝试喝酒。",
                level="warning",
                event="manual_two_city_drink_round_limit_reached",
                data={"used_total": already_used, "round_limit": FATIGUE_DRINK_MAX_ATTEMPTS},
            )
            _json_payload(
                "manual_two_city_business_drink_until_cost",
                {"ok": False, "drank_count": 0, "reason": "round_limit_reached", "used_total": already_used},
            )
            return False
        max_attempts = min(configured_max, remaining_round_attempts)
        free_count = (state.get("drink_info_observed") or {}).get("remaining")
        if free_count is not None:
            max_attempts = min(max_attempts, max(0, int(free_count)))
            if not max_attempts:
                state["drink_unavailable"] = True
                return False
        drink_state = {"used": {}, "unavailable": {}}
        drank_count = _run_fatigue_drink_until_cost(
            context,
            state=drink_state,
            task_entry=MANUAL_TWO_CITY_TASK_ENTRY,
            max_attempts=max_attempts,
        )
        if drink_state.get("unavailable", {}).get("喝酒"):
            state["drink_unavailable"] = True
        stop_reason = str(drink_state.get("stop_reason") or "").strip()
        if drank_count > 0:
            state["drink_used_count"] = int(state.get("drink_used_count") or 0) + drank_count
            if free_count is not None and drank_count == int(free_count) and state.get("drink_info_day"):
                # The return leg can revisit the same bar. Do not reopen it
                # for a known zero count, or carry that zero past daily reset.
                state["drink_exhausted_day"] = state["drink_info_day"]
                state.pop("skip_next_drink_check", None)
            else:
                state["skip_next_drink_check"] = True
            if drank_count < max_attempts and stop_reason not in {"cost_confirm", "unavailable"}:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"跑商喝酒：本轮本次最多尝试 {max_attempts} 杯，实际完成 {drank_count} 杯，停止原因 {stop_reason or '-'}。",
                    level="warning",
                    event="manual_two_city_drink_partial",
                    data={
                        "drank_count": drank_count,
                        "max_attempts": max_attempts,
                        "configured_max": configured_max,
                        "already_used": already_used,
                        "round_limit": FATIGUE_DRINK_MAX_ATTEMPTS,
                        "stop_reason": stop_reason,
                    },
                )
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"跑商喝酒：本次完成 {drank_count} 杯，准备返回城市界面重新进入交易所续跑。",
                event="manual_two_city_drink_done",
                data={
                    "drank_count": drank_count,
                    "phase": state.get("drink_resume_phase"),
                    "used_total": state.get("drink_used_count"),
                    "max_attempts": max_attempts,
                    "already_used_before": already_used,
                    "round_limit": FATIGUE_DRINK_MAX_ATTEMPTS,
                    "stop_reason": stop_reason,
                },
            )
            _json_payload("manual_two_city_business_drink_until_cost", {"ok": True, "drank_count": drank_count})
            return True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商喝酒：未成功喝酒，本轮将不再尝试喝酒并返回交易页继续流程。",
            level="warning",
            event="manual_two_city_drink_not_used",
            data={"phase": state.get("drink_resume_phase"), "unavailable": drink_state.get("unavailable")},
        )
        state["drink_unavailable"] = True
        _json_payload("manual_two_city_business_drink_until_cost", {"ok": False, "drank_count": 0, "unavailable": drink_state.get("unavailable")})
        return False


@AgentServer.custom_action("manual_two_city_business_after_drink_return_city")
class ManualTwoCityBusinessAfterDrinkReturnCityAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        phase = str(state.get("drink_resume_phase") or state.get("trade_phase") or "buy").strip().lower()
        state["trade_phase"] = "sell" if phase == "sell" else "buy"
        state["skip_next_drink_check"] = True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商喝酒：已离开喝酒界面，准备确认当前在主界面还是城市界面，并继续原买卖步骤。",
            event="manual_two_city_after_drink_return_city",
            data={"phase": state.get("trade_phase"), "leg": _manual_two_city_active_leg()},
        )
        _json_payload("manual_two_city_business_after_drink_return_city", {"ok": True, "phase": state.get("trade_phase")})
        return True


@AgentServer.custom_action("manual_two_city_business_drink_skipped")
class ManualTwoCityBusinessDrinkSkippedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        phase = str(state.get("drink_resume_phase") or state.get("trade_phase") or "buy").strip().lower()
        state["trade_phase"] = "sell" if phase == "sell" else "buy"
        state["drink_unavailable"] = True
        state["skip_next_drink_check"] = True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商喝酒：本轮不可喝酒，已通过左上角返回交易所，继续原流程。",
            level="warning",
            event="manual_two_city_drink_skipped",
            data={"phase": state.get("trade_phase"), "leg": _manual_two_city_active_leg()},
        )
        _json_payload("manual_two_city_business_drink_skipped", {"ok": True, "phase": state.get("trade_phase")})
        return True


def _manual_two_city_mark_strength_stop(
    state: dict[str, Any],
    *,
    phase: str,
    status: dict[str, int] | None,
    required: int,
    reason: str,
    leg: dict[str, Any] | None = None,
) -> None:
    remaining = int(status.get("remaining") or 0) if isinstance(status, dict) else 0
    until_fatigue = _manual_two_city_until_fatigue_exhausted(state)
    state["strength_recovery_stop_pending"] = True
    state["strength_recovery_stop_reason"] = reason
    state["strength_recovery_stop_status"] = status
    state["strength_recovery_stop_required"] = required
    state["strength_recovery_stop_phase"] = phase
    if until_fatigue:
        state["strength_recovery_stop_terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
        state["strength_recovery_stop_terminal_reason"] = "恢复手段已不可用且剩余疲劳不足下一段安全需求"
        level = "warning"
        message = (
            f"跑到疲劳耗尽：剩余疲劳 {remaining} 低于安全需求 {required}，"
            "且恢复手段已不可用，停止继续买入。"
        )
        event = "manual_two_city_strength_recovery_exhausted_stop_ready"
    else:
        state["strength_recovery_stop_terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["strength_recovery_stop_terminal_reason"] = "跑 1 轮模式下剩余疲劳不足下一段安全需求且恢复手段不可用"
        level = "error"
        message = (
            f"跑 1 轮失败：剩余疲劳 {remaining} 低于安全需求 {required}，"
            "且恢复手段不可用，已阻止本次买入/抬砍。"
        )
        event = "manual_two_city_strength_recovery_unavailable_fail_ready"
    _append_user_log(
        _manual_two_city_current_task_entry(state),
        message,
        level=level,
        event=event,
        data={
            "phase": phase,
            "status": status,
            "required": required,
            "reason": reason,
            "leg": leg,
            "recovery": _manual_two_city_strength_recovery_state(state),
        },
    )


@AgentServer.custom_action("manual_two_city_business_should_recover_strength")
class ManualTwoCityBusinessShouldRecoverStrengthAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        if state.get("strength_recovery_stop_pending") and state.get("strength_recovery_stop_reason") in (
            "huashi_unverified", "recovery_unverified",
        ):
            # A re-entered precheck cannot turn an uncertain action into exhaustion.
            return True
        phase = str(params.get("phase") or state.get("trade_phase") or "buy").strip().lower()
        pre_buy_cleanup = bool(state.get("pre_buy_cleanup"))
        state["strength_recovery_stop_pending"] = False
        required_phase = "buy" if phase == "sell" and pre_buy_cleanup else phase
        required = _manual_two_city_required_fatigue_for_strength_check(state, phase=phase)
        if required <= 0:
            _json_payload("manual_two_city_business_should_recover_strength",
                          {"ok": False, "reason": "no_required_fatigue", "phase": phase, "status": None})
            return False
        status, texts = _manual_two_city_strength_from_detail(getattr(argv, "reco_detail", None))
        if not status:
            status, texts = _manual_two_city_read_strength_status_with_retry(
                context,
                f"ManualTwoCity{phase.capitalize()}StrengthRecoveryCheck",
            )
        leg = _manual_two_city_active_leg()
        if not status:
            state["strength_recovery_stop_pending"] = True
            state["strength_recovery_stop_reason"] = "strength_status_unknown"
            state["strength_recovery_stop_status"] = None
            state["strength_recovery_stop_required"] = required
            state["strength_recovery_stop_phase"] = phase
            state["strength_recovery_stop_terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["strength_recovery_stop_terminal_reason"] = "交易所页未能识别疲劳值，已停止继续买入/卖出/抬砍"
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                "跑商补疲劳预检：交易所页连续未识别到疲劳值，已阻止继续买入/卖出/抬砍。",
                level="error",
                event="manual_two_city_strength_precheck_status_unknown_stop",
                data={"phase": phase, "required": required, "leg": leg, "texts": texts[:20]},
            )
            _json_payload(
                "manual_two_city_business_should_recover_strength",
                {"ok": True, "reason": "strength_status_unknown_stop", "phase": phase, "required": required},
            )
            return True
        remaining = int(status.get("remaining") or 0)
        if remaining >= required:
            state["strength_recovery_unavailable"] = False
            state["strength_recovery_unavailable_logged"] = False
            state.pop("strength_recovery_required", None)
            _json_payload(
                "manual_two_city_business_should_recover_strength",
                {"ok": False, "reason": "enough", "phase": phase, "status": status, "required": required},
            )
            return False
        if phase == "sell" and not pre_buy_cleanup:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"卖出页疲劳预检：剩余疲劳 {remaining} 低于下一段安全需求 {required}，"
                    "先卖出当前货物，卖完后再决定恢复或结束。"
                ),
                level="warning",
                event="manual_two_city_strength_sell_first",
                data={"phase": phase, "status": status, "required": required, "leg": leg},
            )
            _json_payload(
                "manual_two_city_business_should_recover_strength",
                {"ok": False, "reason": "sell_goods_first", "phase": phase, "status": status, "required": required},
            )
            return False
        if phase == "sell" and pre_buy_cleanup:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"买入前清仓疲劳预检：剩余疲劳 {remaining} 低于当前单程安全需求 {required}，"
                    "先恢复疲劳，避免清仓抬价时弹出疲劳不足。"
                ),
                level="warning",
                event="manual_two_city_pre_buy_cleanup_strength_needed",
                data={"phase": phase, "required_phase": required_phase, "status": status, "required": required, "leg": leg},
            )
        if state.get("strength_recovery_unavailable"):
            _manual_two_city_mark_strength_stop(
                state,
                phase=phase,
                status=status,
                required=required,
                reason="recovery_unavailable",
                leg=leg,
            )
            _json_payload(
                "manual_two_city_business_should_recover_strength",
                {"ok": True, "reason": "stop_recovery_unavailable", "phase": phase, "status": status, "required": required},
            )
            return True

        methods = _manual_two_city_strength_recovery_methods(state)
        if not methods:
            state["strength_recovery_unavailable"] = True
            state["strength_recovery_unavailable_logged"] = True
            _manual_two_city_mark_strength_stop(
                state,
                phase=phase,
                status=status,
                required=required,
                reason="recovery_disabled",
                leg=leg,
            )
            _json_payload(
                "manual_two_city_business_should_recover_strength",
                {"ok": True, "reason": "stop_recovery_disabled", "phase": phase, "status": status, "required": required},
            )
            return True

        state["strength_recovery_phase"] = "sell" if phase == "sell" else "buy"
        state["trade_phase"] = state["strength_recovery_phase"]
        state["strength_recovery_required"] = required
        state["strength_recovery_last_status"] = status
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"跑商补疲劳预检：剩余疲劳 {remaining} < 安全需求 {required}，"
                f"准备按顺序使用{'、'.join(methods)}。"
            ),
            event="manual_two_city_strength_precheck_needed",
            data={"phase": phase, "status": status, "required": required, "leg": leg, "methods": methods},
        )
        _json_payload(
            "manual_two_city_business_should_recover_strength",
            {"ok": True, "phase": phase, "status": status, "required": required, "leg": leg},
        )
        return True


@AgentServer.custom_action("manual_two_city_business_stop_if_fatigue_exhausted")
class ManualTwoCityBusinessStopIfFatigueExhaustedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if not state.get("strength_recovery_stop_pending"):
            _json_payload("manual_two_city_business_stop_if_fatigue_exhausted", {"ok": False, "reason": "not_pending"})
            return False
        state["strength_recovery_stop_pending"] = False
        state["trade_phase"] = "done"
        terminal_status = str(
            state.get("strength_recovery_stop_terminal_status") or MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
        ).strip()
        if terminal_status not in {MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED, MANUAL_TWO_CITY_TERMINAL_FAILED}:
            terminal_status = MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
        state["terminal_status"] = terminal_status
        state["terminal_reason"] = str(
            state.get("strength_recovery_stop_terminal_reason")
            or "恢复手段已不可用且剩余疲劳不足下一段安全需求"
        ).strip()
        status = state.get("strength_recovery_stop_status")
        required = _fatigue_int(state.get("strength_recovery_stop_required"), 0)
        phase = str(state.get("strength_recovery_stop_phase") or state.get("trade_phase") or "").strip()
        reason = str(state.get("strength_recovery_stop_reason") or "").strip()
        recovery = _manual_two_city_strength_recovery_state(state)
        if isinstance(status, dict):
            status_text = f"当前疲劳 {status.get('current')}/{status.get('total')}，剩余 {status.get('remaining')}"
        else:
            status_text = "当前疲劳未识别"
        is_fatigue_exhausted = terminal_status == MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
        if reason in ("huashi_unverified", "recovery_unverified"):
            message = state["terminal_reason"]
        elif reason == "strength_status_unknown":
            message = f"跑商失败：交易所页未能识别疲劳值，安全需求 {required}，已停止继续买入/卖出/抬砍。"
        elif is_fatigue_exhausted:
            message = f"跑到疲劳耗尽：{status_text}，安全需求 {required}，恢复手段已不可用，结束跑商。"
        else:
            message = f"跑商失败：{status_text}，安全需求 {required}，恢复手段不可用，已停止继续买入。"
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            message,
            level="warning" if is_fatigue_exhausted else "error",
            event="manual_two_city_fatigue_exhausted_stop" if is_fatigue_exhausted else "manual_two_city_strength_stop_failed",
            data={
                "phase": phase,
                "reason": reason,
                "status": status,
                "required": required,
                "recovery": recovery,
                "completed_rounds": state.get("completed_rounds"),
                "active_leg_index": state.get("active_leg_index"),
                "leg": _manual_two_city_active_leg(),
                "terminal_status": terminal_status,
                "terminal_reason": state.get("terminal_reason"),
            },
        )
        _json_payload(
            "manual_two_city_business_stop_if_fatigue_exhausted",
            {
                "ok": True,
                "phase": phase,
                "reason": reason,
                "status": status,
                "required": required,
                "terminal_status": terminal_status,
                "terminal_reason": state.get("terminal_reason"),
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_recover_strength_once")
class ManualTwoCityBusinessRecoverStrengthOnceAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        if state.get("strength_recovery_stop_pending"):
            return True
        phase = str(params.get("phase") or state.get("strength_recovery_phase") or state.get("trade_phase") or "buy").strip().lower()
        phase = "sell" if phase == "sell" else "buy"
        state["trade_phase"] = phase
        required = _manual_two_city_required_fatigue_for_strength_check(state, phase=phase)
        recovery = _manual_two_city_strength_recovery_state(state)
        status = state.get("strength_recovery_last_status")
        status = dict(status) if isinstance(status, dict) else None
        status_texts: list[str] = []
        if required <= 0:
            _json_payload(
                "manual_two_city_business_recover_strength_once",
                {"ok": False, "reason": "no_required_fatigue", "phase": phase, "status": status},
            )
            return False
        if _manual_two_city_strength_enough(status, required):
            state.pop("strength_recovery_required", None)
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"跑商补疲劳：交易页预检剩余 {status['remaining']}，已满足需求 {required}，返回交易页。",
                event="manual_two_city_strength_recovery_precheck_already_enough",
                data={"phase": phase, "status": status, "required": required},
            )
            state["skip_next_drink_check"] = True
            return True

        bento_result = _manual_two_city_try_bento_recovery(context, state, required=required, phase=phase)
        if bento_result.get("stop_pending"):
            _json_payload("manual_two_city_business_recover_strength_once",
                          {"ok": False, "phase": phase, "required": required, "result": bento_result})
            return True
        if bento_result.get("return_trade"):
            state["strength_recovery_last_resource"] = "便当"
            _json_payload(
                "manual_two_city_business_recover_strength_once",
                {"ok": True, "phase": phase, "required": required, "result": bento_result},
            )
            return True
        if isinstance(bento_result.get("status"), dict):
            status = bento_result.get("status")
            status_texts = []

        budget = _MedicineBudget()
        if not _manual_two_city_probe_medicine_actual_budget(
            context,
            state,
            status=status,
            required=required,
            phase=phase,
            budget=budget,
        ):
            state["skip_next_drink_check"] = True
            _json_payload(
                "manual_two_city_business_recover_strength_once",
                {
                    "ok": True,
                    "phase": phase,
                    "required": required,
                    "status": status,
                    "reason": "recovery_budget_insufficient",
                    "stop_pending": bool(state.get("strength_recovery_stop_pending")),
                    "used": dict(recovery.get("used") or {}),
                    "unavailable": dict(recovery.get("unavailable") or {}),
                },
            )
            return True

        for resource in FATIGUE_MEDICINE_RESOURCES:
            result = _manual_two_city_try_medicine_recovery(
                context,
                state,
                resource,
                required=required,
                status=status,
                phase=phase,
                available=budget.available,
            )
            if result.get("stop_pending"):
                _json_payload("manual_two_city_business_recover_strength_once",
                              {"ok": False, "phase": phase, "required": required, "result": result})
                return True
            if result.get("used"):
                state["strength_recovery_last_resource"] = resource
                _json_payload(
                    "manual_two_city_business_recover_strength_once",
                    {"ok": True, "phase": phase, "required": required, "result": result},
                )
                return True

        huashi_result = _manual_two_city_try_huashi_recovery(context, state, phase=phase, budget=budget)
        if huashi_result.get("stop_pending"):
            # Continue directly into StopIfFatigueExhausted. on_error would tap
            # Back before checking the pending failure.
            _json_payload("manual_two_city_business_recover_strength_once",
                          {"ok": False, "phase": phase, "required": required, "result": huashi_result})
            return True
        if huashi_result.get("used"):
            state["strength_recovery_last_resource"] = "桦石"
            _json_payload(
                "manual_two_city_business_recover_strength_once",
                {"ok": True, "phase": phase, "required": required, "result": huashi_result},
            )
            return True

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"跑商补疲劳：当前剩余疲劳不足安全需求 {required}，"
                "但便当、体力药和桦石都未能使用，将返回交易页重新预检；若仍不足则停止买入。"
            ),
            level="warning",
            event="manual_two_city_strength_recovery_unavailable",
            data={
                "phase": phase,
                "required": required,
                "status": status,
                "texts": status_texts[:20],
                "used": dict(recovery.get("used") or {}),
                "unavailable": dict(recovery.get("unavailable") or {}),
            },
        )
        state["strength_recovery_unavailable"] = True
        _json_payload(
            "manual_two_city_business_recover_strength_once",
            {
                "ok": False,
                "phase": phase,
                "required": required,
                "status": status,
                "used": dict(recovery.get("used") or {}),
                "unavailable": dict(recovery.get("unavailable") or {}),
            },
        )
        return False


@AgentServer.custom_action("manual_two_city_business_after_strength_recovery")
class ManualTwoCityBusinessAfterStrengthRecoveryAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        phase = str(state.get("strength_recovery_phase") or state.get("trade_phase") or "buy").strip().lower()
        state["trade_phase"] = "sell" if phase == "sell" else "buy"
        state["skip_next_drink_check"] = True
        if state.get("strength_recovery_stop_pending"):
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                "跑商补疲劳：已收到停止标记，不再继续原买卖流程。",
                level="warning",
                event="manual_two_city_after_strength_recovery_stop_pending",
                data={"phase": state.get("trade_phase"), "leg": _manual_two_city_active_leg()},
            )
            _json_payload(
                "manual_two_city_business_after_strength_recovery",
                {"ok": True, "phase": state.get("trade_phase"), "stop_pending": True},
            )
            return True
        resource = str(state.get("strength_recovery_last_resource") or "恢复资源")
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"跑商补疲劳：{resource} 使用流程结束，返回交易页后重新读取疲劳。",
            event="manual_two_city_after_strength_recovery",
            data={"phase": state.get("trade_phase"), "resource": resource, "leg": _manual_two_city_active_leg()},
        )
        _json_payload("manual_two_city_business_after_strength_recovery", {"ok": True, "phase": state.get("trade_phase"), "resource": resource})
        return True


@AgentServer.custom_action("manual_two_city_business_strength_recovery_resume")
class ManualTwoCityBusinessStrengthRecoveryResumeAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        phase = str(state.get("strength_recovery_phase") or state.get("trade_phase") or "buy").strip().lower()
        state["trade_phase"] = "sell" if phase == "sell" else "buy"
        state["skip_next_drink_check"] = True
        if state.get("strength_recovery_stop_pending"):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "跑商补疲劳：检测到终止标记，转入停止流程，不再继续原买卖流程。",
                level="warning",
                event="manual_two_city_strength_recovery_resume_stop_pending",
                data={"phase": state.get("trade_phase"), "leg": _manual_two_city_active_leg()},
            )
            _json_payload(
                "manual_two_city_business_strength_recovery_resume",
                {"ok": True, "phase": state.get("trade_phase"), "stop_pending": True},
            )
            return True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "跑商补疲劳：准备确认交易页并继续原买卖流程。",
            level="warning",
            event="manual_two_city_strength_recovery_resume",
            data={"phase": state.get("trade_phase"), "leg": _manual_two_city_active_leg()},
        )
        _json_payload("manual_two_city_business_strength_recovery_resume", {"ok": True, "phase": state.get("trade_phase")})
        return True


@AgentServer.custom_action("manual_two_city_business_quick_buy_selection")
class ManualTwoCityBusinessQuickBuySelectionAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        # The planned stock no longer applies. A full cart alone cannot verify
        # which goods the shop picked. Read the individual load increments.
        if ((state.get("buy_books_current_usage") or {}).get("previously_stocked")
                or _manual_two_city_quoted_restock(state)
                or ((state.get("result") or {}).get("market") or {}).get("source") in {"live", "cache"}):
            return False
        entries = _ocr_entries(argv)
        leg = _manual_two_city_set_active_leg_by_visible_goods(entries)
        known_capacity = _manual_two_city_cargo_capacity(state.get("buy_selection_last_cargo_load"))
        cargo_load, cargo_texts, samples = _manual_two_city_probe_buy_page_cargo_load_with_retry(
            context, "ManualTwoCityQuickBuySelectionCargoBefore", expected_capacity=known_capacity,
        )
        if cargo_load is None and samples:
            if state.get("buy_selection_skip_restock_quick_buy"):
                state["buy_selection_quick_cancel_failed"] = {"reason": "skip_restock_capacity_mismatch"}
            return False
        if state.get("buy_selection_skip_restock_quick_buy"):
            initial_capacity = _manual_two_city_cargo_capacity(cargo_load) or known_capacity
            # Recovery/restart can leave only part of the cart selected. The top
            # button then cancels, so normalize it before selecting all stock.
            cleared, clear_texts = _manual_two_city_clear_top_all_buy_selection(
                context, "ManualTwoCitySkipRestockQuickBuyClearSelection",
            )
            _manual_two_city_clear_buy_selection_state(state)
            if not cleared:
                state["buy_selection_quick_cancel_failed"] = {"reason": "skip_restock_clear_unconfirmed"}
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "买入页全部买入：未能确认清空已有选择，转入恢复后重试。",
                    level="error", event="manual_two_city_skip_restock_quick_buy_clear_failed",
                    data={"leg": leg, "texts": clear_texts[:20]},
                )
                return False
            state.pop("buy_selection_quick_cancel_failed", None)
            cargo_load, cargo_texts, samples = _manual_two_city_probe_buy_page_cargo_load_with_retry(
                context, "ManualTwoCitySkipRestockQuickBuyCargoCleared", expected_capacity=initial_capacity,
            )
            if cargo_load is None and samples:
                state["buy_selection_quick_cancel_failed"] = {"reason": "skip_restock_capacity_mismatch"}
                return False
            before_used = 0
            before_capacity = initial_capacity
            if isinstance(cargo_load, dict):
                try:
                    before_used = int(cargo_load.get("used") or 0)
                    before_capacity = int(cargo_load.get("capacity") or 0)
                except (TypeError, ValueError):
                    before_used = 0
                    before_capacity = 0
            try:
                target = _manual_two_city_click_top_all_buy_target(context)
            except (RuntimeError, OSError) as exc:
                state["buy_selection_quick_cancel_failed"] = {"reason": str(exc)}
                return False
            time.sleep(0.55)
            after_cargo, after_texts, cargo_samples = _manual_two_city_probe_buy_page_cargo_load_with_retry(
                context,
                "ManualTwoCitySkipRestockQuickBuyCargoAfter",
                expected_capacity=before_capacity,
            )
            selected_used = 0
            selected_capacity = before_capacity
            if isinstance(after_cargo, dict):
                try:
                    selected_used = int(after_cargo.get("used") or 0)
                    selected_capacity = int(after_cargo.get("capacity") or before_capacity or 0)
                except (TypeError, ValueError):
                    selected_used = 0
            selected_delta = max(0, selected_used - before_used)
            cancel_hit, _, cancel_texts = _manual_two_city_ocr_entries(
                context,
                "ManualTwoCitySkipRestockQuickBuySelected",
                ["全部取消"],
                roi=BUY_CART_SELECTED_ROI,
            )
            conflicting_capacity = bool(cargo_samples and after_cargo is None)
            selected = not conflicting_capacity and (selected_delta > 0 or cancel_hit or _manual_two_city_cargo_load_full(after_cargo))
            if not selected:
                state["selected_buy_goods"] = []
                state["selected_buy_goods_actual_load"] = {}
                state["buy_selection_quick_cancel_failed"] = {"reason": "skip_restock_selection_unconfirmed"}
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    (
                        "买入页跳过进货书后全部买入失败：点击右上角全部买入后未检测到选中状态，停止买入以避免空买。"
                    ),
                    level="error",
                    event="manual_two_city_skip_restock_quick_buy_failed",
                    data={
                        "leg": leg,
                        "before_cargo": cargo_load,
                        "after_cargo": after_cargo,
                        "selected_delta": selected_delta,
                        "target": target,
                        "before_texts": cargo_texts[:20],
                        "after_texts": after_texts[:20],
                        "cancel_texts": cancel_texts[:20],
                    },
                )
                _json_payload(
                    "manual_two_city_business_quick_buy_selection",
                    {
                        "ok": False,
                        "reason": "skip_restock_quick_buy_failed",
                        "leg": leg,
                        "before_cargo": cargo_load,
                        "after_cargo": after_cargo,
                        "selected_delta": selected_delta,
                    },
                )
                return False

            state["selected_buy_goods"] = []
            state["selected_buy_goods_actual_load"] = {}
            state["buy_selection_locked_goods"] = []
            state["buy_selection_no_delta_goods"] = []
            state["buy_selection_capacity_limited_goods"] = []
            state["buy_selection_capacity_limited"] = True
            state["buy_selection_full_cargo"] = _manual_two_city_cargo_load_full(after_cargo)
            if after_cargo is not None:
                state["buy_selection_last_cargo_load"] = after_cargo
            state["buy_selection_quick_all_buy"] = {
                "ok": True,
                "reason": "skip_restock",
                "before_cargo": cargo_load,
                "after_cargo": after_cargo,
                "selected_delta": selected_delta,
                "target": target,
            }
            if cargo_load is not None:
                state["buy_selection_initial_cargo_load"] = dict(cargo_load)
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    "买入页跳过进货书：已按右上角全部买入补货，"
                    f"新增载量 {selected_delta}，当前载量 {selected_used}/{selected_capacity or '-'}。"
                ),
                level="warning",
                event="manual_two_city_skip_restock_quick_buy_ok",
                data={
                    "leg": leg,
                    "before_cargo": cargo_load,
                    "after_cargo": after_cargo,
                    "selected_delta": selected_delta,
                    "target": target,
                    "before_texts": cargo_texts[:20],
                    "after_texts": after_texts[:20],
                    "cancel_texts": cancel_texts[:20],
                },
            )
            _json_payload(
                "manual_two_city_business_quick_buy_selection",
                {
                    "ok": True,
                    "reason": "skip_restock",
                    "leg": leg,
                    "before_cargo": cargo_load,
                    "after_cargo": after_cargo,
                    "selected_delta": selected_delta,
                    "target": target,
                },
            )
            return True

        plan = _manual_two_city_quick_buy_selection_plan(leg, cargo_load)
        if not plan.get("ok"):
            skip_reason = str(plan.get("reason") or "条件不满足")
            detail_note = ""
            if skip_reason == "planned_load_exceeds_available":
                overflow_parts: list[str] = []
                for item in plan.get("overflow_detail") or []:
                    if not isinstance(item, dict):
                        continue
                    good = str(item.get("good") or "").strip()
                    if not good:
                        continue
                    overflow_parts.append(f"{good} 计划{item.get('planned')} > 可买{item.get('available')}")
                if overflow_parts:
                    detail_note = f"（{'; '.join(overflow_parts)}）"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"买入页快速全买未启用：{skip_reason}{detail_note}，改为逐项选择。",
                event="manual_two_city_quick_buy_selection_skipped",
                data={"plan": plan, "cargo_load": cargo_load, "cargo_texts": cargo_texts[:20]},
            )
            _json_payload(
                "manual_two_city_business_quick_buy_selection",
                {"ok": False, "reason": plan.get("reason"), "plan": plan, "cargo_texts": cargo_texts[:20]},
            )
            return False

        try:
            target = _manual_two_city_click_top_all_buy_target(context)
        except (RuntimeError, OSError) as exc:
            state["buy_selection_quick_cancel_failed"] = {"reason": str(exc)}
            return False
        time.sleep(0.55)
        planned_total = int(plan.get("planned_total") or 0)
        expected_capacity = int(plan.get("capacity") or 0)
        minimum_used = int(math.floor(planned_total * POST_BUY_CARGO_VERIFY_PLANNED_LOAD_PASS_RATIO))
        after_cargo, after_texts, cargo_samples = _manual_two_city_probe_buy_page_cargo_load_with_retry(
            context,
            "ManualTwoCityQuickBuySelectionCargoAfter",
            expected_capacity=expected_capacity,
            minimum_used=minimum_used,
        )
        selected_used = 0
        selected_capacity = 0
        if isinstance(after_cargo, dict):
            try:
                selected_used = int(after_cargo.get("used") or 0)
                selected_capacity = int(after_cargo.get("capacity") or 0)
            except (TypeError, ValueError):
                selected_used = 0
                selected_capacity = 0
        planned_load_ok = planned_total > 0 and selected_used >= int(math.floor(planned_total * POST_BUY_CARGO_VERIFY_PLANNED_LOAD_PASS_RATIO))
        capacity_ok = selected_capacity > 0 and selected_used / selected_capacity >= POST_BUY_CARGO_VERIFY_PASS_RATIO
        book_shortfall = _manual_two_city_buy_book_shortfall(state, leg)
        book_shortfall_ok = bool(book_shortfall) and selected_used > 0
        if not (planned_load_ok or capacity_ok or book_shortfall_ok):
            cleared, clear_texts = _manual_two_city_clear_top_all_buy_selection(
                context,
                "ManualTwoCityQuickBuySelectionCancel",
            )
            state["selected_buy_goods"] = []
            state["selected_buy_goods_actual_load"] = {}
            failure_reason = "cargo_verify_failed" if cleared else "cargo_verify_failed_cancel_unconfirmed"
            state["buy_selection_quick_all_buy"] = {"ok": False, "reason": failure_reason, "plan": plan}
            if cleared:
                state.pop("buy_selection_quick_cancel_failed", None)
            else:
                state["buy_selection_quick_cancel_failed"] = {
                    "plan": plan,
                    "after_cargo": after_cargo,
                    "cargo_samples": cargo_samples,
                    "clear_texts": clear_texts[:30],
                }
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"买入页快速全买{'已取消' if cleared else '未能确认取消'}：计划载量 {planned_total}，"
                    f"点击后载量 {selected_used}/{selected_capacity or '-'}，"
                    + ("回退逐项选择。" if cleared else "停止逐项选择并转入状态恢复，避免反选已选商品。")
                ),
                level="warning" if cleared else "error",
                event=(
                    "manual_two_city_quick_buy_selection_cargo_verify_failed"
                    if cleared
                    else "manual_two_city_quick_buy_selection_cancel_unconfirmed"
                ),
                data={
                    "plan": plan,
                    "before_cargo": cargo_load,
                    "after_cargo": after_cargo,
                    "cargo_samples": cargo_samples,
                    "target": target,
                    "selection_cleared": cleared,
                    "before_texts": cargo_texts[:20],
                    "after_texts": after_texts[:20],
                    "clear_texts": clear_texts[:20],
                },
            )
            _json_payload(
                "manual_two_city_business_quick_buy_selection",
                {
                    "ok": False,
                    "reason": failure_reason,
                    "plan": plan,
                    "before_cargo": cargo_load,
                    "after_cargo": after_cargo,
                    "cargo_samples": cargo_samples,
                    "selection_cleared": cleared,
                    "target": target,
                },
            )
            return False

        state.pop("buy_selection_quick_cancel_failed", None)
        state["selected_buy_goods"] = []
        state["selected_buy_goods_actual_load"] = {}
        state["buy_selection_locked_goods"] = []
        state["buy_selection_no_delta_goods"] = []
        state["buy_selection_capacity_limited_goods"] = []
        state["buy_selection_capacity_limited"] = book_shortfall_ok
        state["buy_selection_full_cargo"] = _manual_two_city_cargo_load_full(after_cargo)
        if after_cargo is not None:
            state["buy_selection_last_cargo_load"] = after_cargo
        state["buy_selection_quick_all_buy"] = {
            "ok": True,
            "plan": plan,
            "before_cargo": cargo_load,
            "after_cargo": after_cargo,
            "target": target,
        }
        if cargo_load is not None:
            state["buy_selection_initial_cargo_load"] = dict(cargo_load)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"买入页快速全买：{plan.get('buy_city')} 计划商品在交易所顺序连续，"
                f"已点右上角全部买入，载量 {selected_used}/{selected_capacity or '-'}，"
                f"填仓商品 {plan.get('fill_good')}。"
                + (" 进货书不足，已按实际可购库存复核。" if book_shortfall_ok else "")
            ),
            event="manual_two_city_quick_buy_selection_ok",
            data={
                "plan": plan,
                "before_cargo": cargo_load,
                "after_cargo": after_cargo,
                "target": target,
                "before_texts": cargo_texts[:20],
                "after_texts": after_texts[:20],
                "cargo_samples": cargo_samples,
                "book_shortfall": book_shortfall,
            },
        )
        _json_payload(
            "manual_two_city_business_quick_buy_selection",
            {
                "ok": True,
                "plan": plan,
                "before_cargo": cargo_load,
                "after_cargo": after_cargo,
                "cargo_samples": cargo_samples,
                "target": target,
            },
        )
        return True


def _manual_two_city_empty_stock_row(image: Any, entries: list[dict[str, Any]], good: str) -> bool:
    """Verify the dim, single zero on the named replenishable card, not a price or a trailing zero."""
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
        return False
    names = [e for e in entries if 690 <= e["center_x"] <= 845 and match_trade_good(e["text"], [good]) == good]
    if len(names) != 1:
        return False
    y = names[0]["center_y"]
    labels = [e for e in stock_overlays(entries) if 545 <= e["center_x"] <= 585 and 44 <= e["center_y"] - y <= 64
              and clean_text(e["text"]) == "可补充"]
    if len(labels) != 1 or not 140 <= y <= 600:
        return False
    if any(565 <= e["center_x"] <= 625 and 56 <= e["center_y"] - y <= 84
           and re.search(r"\d", e["text"]) and clean_text(e["text"]) != "0" for e in entries):
        return False
    # The disabled stock glyph spans 9 or 10 scanlines depending on the
    # fractional scroll position. Align both ends to the strokes, not to an
    # assumed centre row. The adjacent tens position must stay empty.
    baseline = int(labels[0]["center_y"])
    for top in range(baseline + 6, baseline + 15):
        for height in (9, 10):
            bottom = top + height
            digit = image[top:bottom, 602:610, 1]
            if digit.max() > 115 or image[top + 1:bottom, 592:601, 1].max() >= 88:
                continue
            ends = digit[[0, -1], 2:6]
            sides = digit[1:-1, [1, 6]]
            hole = digit[1:-1, 3:5]
            # A fixed ceiling on the counter rejects valid antialiased top
            # and bottom corners. Test contrast against the sides on that
            # scanline, and against both strokes over the entire glyph.
            if (ends.min() >= 66 and ends.mean(axis=1).min() >= 78
                    and sides.min() >= 72 and sides[1:-1].min() >= 80 and sides.mean(axis=0).min() >= 86
                    and (sides.mean(axis=1) - hole.max(axis=1)).min() >= 6
                    and sides.mean(axis=0).min() - hole.max() >= 14
                    and ends.mean(axis=1).min() - hole.mean() >= 16
                    and sides.mean(axis=0).min() - hole.mean() >= 24):
                return True
    return False


def _manual_two_city_no_pending_books(state: dict[str, Any], leg: dict[str, Any]) -> bool:
    usage = _manual_two_city_buy_book_usage(state, leg)
    planned = leg.get("restock")
    if type(planned) is not int or planned < 0 or usage.get("error") or usage.get("inventory_shortfall"):
        return False
    if not usage:
        return planned == 0
    return bool(usage.get("attempted") and usage.get("used") == usage.get("requested") == planned)


def _manual_two_city_verify_zero_stock(context: Context, missing: set[str]) -> bool:
    # Only after all four selection pages. A clipped card (e.g. 香水 at
    # y=645) must come back fully into view. Never tap it to verify stock.
    pending = set(missing)
    catalogue = _known_buy_goods_for_city(_manual_two_city_active_leg().get("buy_city"))
    for index in range(5):
        if index:
            try:
                _manual_two_city_swipe(context, (690, 250), (690, 480), duration=600, delay=0.65)
            except (RuntimeError, OSError):
                return False
        snapshots = []
        hit, raw, texts = _manual_two_city_ocr_entries(
            context, f"ManualTwoCityVerifyZeroStock{index}", ".+", include_score=True, snapshots=snapshots,
        )
        entries = [e for e in raw if trusted_entry(e, min_score=.7)]
        if (not hit or not snapshots or _is_stopping(context) or not _manual_two_city_shelf_ready(entries, texts)
                or not trade_good_labels(raw, catalogue)
                or not any(1100 <= e["center_x"] < 1260 and 80 <= e["center_y"] < 145
                           and clean_text(e["text"]) == "全部取消" for e in entries)):
            return False
        for good in pending.intersection(trade_good_labels(raw, catalogue)):
            if _manual_two_city_empty_stock_row(snapshots[0], entries, good):
                pending.remove(good)
        if not pending:
            return True
    return False


def _manual_two_city_log_goods_click(
    state: dict[str, Any], leg: dict[str, Any], argv: Any, page_index: int,
    entry: dict[str, Any], good: str, before_used: int, capacity: int,
    result: str, after_used: int | None = None,
) -> None:
    """Link each attempted tap, including unsuccessful ones, to the original OCR frame."""
    detail = getattr(argv, "reco_detail", None)
    target = [int(entry["center_x"]), int(entry["center_y"])]
    task = _manual_two_city_current_task_entry(state)
    _append_user_log(
        task, f"买入页点击 {good}，载量 {before_used} → {after_used if after_used is not None else '未确认'}。",
        run_id=str(state.get("run_id") or ""),
        event="manual_two_city_buy_good_click",
        data={
            "mode": "auto" if task == AUTO_TWO_CITY_TASK_ENTRY or state.get("auto_route_enabled") else "manual",
            "leg": int(state.get("active_leg_index") or 0),
            "marker": _manual_two_city_leg_run_marker(state, leg),
            "buy_city": leg.get("buy_city"), "sell_city": leg.get("sell_city"),
            "page_index": page_index,
            "node": getattr(argv, "node_name", "") or f"ManualTwoCityBusinessSelectBuyGoodsPage{page_index:03d}",
            "reco_id": getattr(detail, "reco_id", None),
            "good": good, "raw_text": entry["text"], "score": entry.get("score"),
            "box": [entry.get(k) for k in ("x", "y", "w", "h")], "target": target,
            "before_used": before_used, "capacity": capacity, "after_used": after_used,
            "cargo_delta": after_used - before_used if after_used is not None else None,
            "result": result,
        },
    )


def _manual_two_city_unstable_titles(entries: list[dict[str, Any]], pending: set[str]) -> bool:
    """Noisy title hints can request a fresh frame, never supply a tap target."""
    for row in entries:
        if not (610 <= row["center_x"] <= 860 and 132 <= row["center_y"] <= 671):
            continue
        text = clean_text(row["text"])
        name = text.strip(".．。·")
        if name in pending and (text != name or not trusted_entry(row, min_score=.7)):
            return True
    return False


def _manual_two_city_settled_buy_row(
    context: Context, page_index: int, catalogue: list[str], good: str, previous: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Resolve a scrolled title before the only tap. Keep the native OCR frame for independent audit."""
    deadline = time.monotonic() + 4.0
    # Fast captures can consume four reads while the list is still decelerating.
    # Allow up to eight observations within the same deadline, without retrying a tap.
    for attempt in range(1, 9):
        _manual_two_city_require_input(context)
        node = f"ManualTwoCityBusinessSelectBuyGoodsPageStable{page_index:03d}_{attempt:03d}"
        detail = _manual_two_city_ocr_detail(context, node, r".+", roi=PRODUCT_SCAN_LIST_ROI)
        _manual_two_city_require_input(context)
        if time.monotonic() >= deadline or not getattr(detail, "hit", False):
            break
        rows = _ocr_entries_from_detail(detail, include_score=True)
        if _manual_two_city_book_overlay(rows) or checkout_overlay([item["text"] for item in rows]):
            raise ValueError("货架被弹窗遮挡")
        current = trade_good_labels(rows, catalogue).get(good)
        if not current:
            raise ValueError("商品名称缺失或冲突")
        y = current["center_y"]
        if trade_good_row_locked(rows, y, trade_good_row_texts(rows, y)):
            raise ValueError("商品行出现解锁条件")
        # Other rows can already be in the cart and show 可补充.
        if any(27 <= label["center_y"] - y <= 76 for label in stock_overlays(rows)):
            raise ValueError("目标行出现售罄或补货标记")
        if trade_good_position_stable(previous, current):
            return SimpleNamespace(node_name=node, reco_detail=detail), current
        previous = current
    raise ValueError("未能在限定时间和次数内确认货架位置稳定")


@AgentServer.custom_action("manual_two_city_business_select_buy_goods")
class ManualTwoCityBusinessSelectBuyGoodsAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        page_index = _int_param(params, "page_index", 1, minimum=1)
        state = _manual_two_city_state()
        entries = _ocr_entries(argv, include_score=True)
        leg = _manual_two_city_set_active_leg_by_visible_goods(entries)
        if page_index <= 1 and state.get("buy_selection_quick_cancel_failed"):
            failure = state.get("buy_selection_quick_cancel_failed")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入页快速全买未能确认取消，跳过逐项选择并转入恢复，避免反选已经选中的商品。",
                level="error",
                event="manual_two_city_select_buy_goods_blocked_by_uncleared_quick_buy",
                data={"leg": leg, "failure": failure},
            )
            _json_payload(
                "manual_two_city_business_select_buy_goods",
                {"ok": True, "reason": "quick_buy_cancel_unconfirmed", "leg": leg, "failure": failure},
            )
            return True
        new_selection = page_index <= 1 and not state.pop("buy_selection_resume_priority_scan", False)
        if new_selection:
            # The first cart may use prices from the preceding product scan.
            # A second cart on this same screen must read its own prices.
            if state.get("buy_selection_price_exclusions"):
                state["buy_page_prices"] = {}
                state.pop("buy_page_logged_exclusions", None)
                state.pop("buy_page_final_bargain", None)
            state["selected_buy_goods"] = []
            state["buy_selection_price_exclusions"] = {
                "marker": _manual_two_city_leg_run_marker(state, leg), "items": {},
            }
        _manual_two_city_capture_offer_prices(state, leg, argv)
        leg = _manual_two_city_apply_offer_prices(state, leg)
        if leg.get("excluded_prices") and not leg.get("goods"):
            return _manual_two_city_stop_checkout(state, "按进货页实价重算后没有盈利商品，停止买入。")
        buy_city = str(leg.get("buy_city") or "").strip()
        planned_goods = [str(item) for item in (leg.get("goods") or []) if str(item).strip()]
        locked_config_goods = _manual_two_city_configured_locked_goods(buy_city)
        locked_config_set = set(locked_config_goods)
        selected = {
            str(item)
            for item in (state.get("selected_buy_goods") or [])
            if str(item).strip()
        }
        if page_index <= 1:
            state["buy_selection_deferred_goods"] = []
            state.pop("buy_selection_unread_goods", None)
        last_known_capacity = _manual_two_city_cargo_capacity(state.get("buy_selection_last_cargo_load"))
        if new_selection:
            state.pop("buy_selection_retried_title", None)
            state["buy_selection_locked_goods"] = []
            state.pop("buy_selection_zero_stock", None)
            state["buy_selection_no_delta_goods"] = []
            state["buy_selection_capacity_limited_goods"] = []
            state["buy_selection_capacity_limited"] = False
            state["selected_buy_goods_actual_load"] = {}
            state["buy_selection_full_cargo"] = False
            state.pop("buy_selection_last_cargo_load", None)
            state.pop("buy_selection_quick_all_buy", None)
            state.pop("buy_selection_market_stock", None)
            state.pop("buy_selection_market_stock_error", None)
            state.pop("buy_selection_cargo_error", None)
            if _manual_two_city_quoted_restock(state):
                cleared, _ = _manual_two_city_clear_top_all_buy_selection(context, "ManualTwoCityMarketStockClear")
                if not cleared:
                    state["buy_selection_market_stock_error"] = "未能确认已清空原有选择"
                    return True
        cumulative_locked = {
            str(item)
            for item in (state.get("buy_selection_locked_goods") or [])
            if str(item).strip()
        }
        cumulative_no_delta = {
            str(item)
            for item in (state.get("buy_selection_no_delta_goods") or [])
            if str(item).strip()
        }
        cumulative_capacity_limited = {
            str(item)
            for item in (state.get("buy_selection_capacity_limited_goods") or [])
            if str(item).strip()
        }
        deferred_goods = set(state.get("buy_selection_deferred_goods") or [])
        actual_loads = _manual_two_city_selected_buy_actual_loads(state)
        planned_loads = _manual_two_city_planned_goods_loads(leg)
        cargo_load, cargo_texts, _ = _manual_two_city_probe_buy_page_cargo_load_with_retry(
            context,
            f"ManualTwoCityBuySelectionCargoBeforePage{page_index:03d}",
            expected_capacity=last_known_capacity,
        )
        if cargo_load is None:
            state["buy_selection_cargo_error"] = "无法确认选货前的仓位"
            return True
        if new_selection:
            state["buy_selection_initial_cargo_load"] = dict(cargo_load)
        market_stock = state.get("buy_selection_market_stock")
        if _manual_two_city_quoted_restock(state):
            if new_selection:
                market_stock = _manual_two_city_market_stock_plan(state, leg, cargo_load)
                state["buy_selection_market_stock"] = market_stock
                if market_stock:
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"按行情补货：实际使用 {market_stock['restock']} 本进货书，剩余仓位 "
                        f"{market_stock['capacity'] - market_stock['initial_used']}，"
                        f"购买顺序为{'、'.join(market_stock['lots'])}。",
                        event="manual_two_city_market_stock_plan", data=market_stock,
                    )
            if not market_stock or not cargo_load or (
                cargo_load["capacity"] != market_stock["capacity"]
                or cargo_load["used"] != market_stock["initial_used"] + sum(actual_loads.values())
            ):
                state["buy_selection_market_stock_error"] = "可买商品或当前仓位无法确认"
                return True
            excluded = set(leg.get("excluded_prices") or [])
            if excluded:
                market_stock["lots"] = {
                    name: qty for name, qty in market_stock["lots"].items() if name not in excluded
                }
                market_stock["expected_load"] = min(
                    market_stock["capacity"] - market_stock["initial_used"], sum(market_stock["lots"].values()),
                )
            planned_loads = market_stock["lots"]
            planned_goods = list(planned_loads)
        attempted = selected | cumulative_locked | cumulative_no_delta
        if page_index <= 1:
            state["buy_selection_scan_start_count"] = len(attempted)
        planned_index = {good: index for index, good in enumerate(planned_goods)}
        restore_index = {good: len(planned_goods) + index for index, good in enumerate(locked_config_goods)}
        catalogue = _known_buy_goods_for_city(buy_city)
        state["buy_selection_last_cargo_load"] = cargo_load
        cargo_full = _manual_two_city_cargo_load_full(cargo_load)
        if cargo_full:
            state["buy_selection_full_cargo"] = True
        clicked: list[str] = []
        locked: list[str] = []
        restored: list[str] = []
        no_delta: list[str] = []
        visible_entries: list[tuple[int, float, float, dict[str, Any], str, list[str]]] = []
        labels = trade_good_labels(entries, catalogue)
        if not cargo_full and _manual_two_city_unstable_titles(entries, set(planned_goods) - attempted - labels.keys()):
            # After a swipe the whole shelf can still move by half a row.
            # Replace all coordinates together. Do not reread or apply prices.
            node = f"ManualTwoCityBusinessSelectBuyGoodsPageRefresh{page_index:03d}"
            detail = _manual_two_city_ocr_detail(context, node, r".+", roi=PRODUCT_SCAN_LIST_ROI)
            entries = _ocr_entries_from_detail(detail, include_score=True) if getattr(detail, "hit", False) else []
            labels = trade_good_labels(entries, catalogue)
            argv = SimpleNamespace(node_name=node, reco_detail=detail)
        for good, entry in labels.items():
            is_planned = good in planned_goods
            is_restore_target = good in locked_config_set
            if is_planned and (good in selected or good in cumulative_locked):
                continue
            if market_stock and good in cumulative_no_delta:
                continue
            if not is_planned and not is_restore_target:
                continue
            x = int(float(entry.get("center_x") or 0))
            y = int(float(entry.get("center_y") or 0))
            row_texts = trade_good_row_texts(entries, float(entry.get("center_y") or 0))
            visible_entries.append((planned_index.get(good, restore_index.get(good, 9999)), float(y), float(x), entry, good, row_texts))

        for _planned_order, _y, _x, entry, good, row_texts in sorted(visible_entries):
            if cargo_full:
                break
            is_planned = good in planned_goods
            is_restore_target = good in locked_config_set
            x = int(float(entry.get("center_x") or 0))
            y = int(float(entry.get("center_y") or 0))
            row_locked = trade_good_row_locked(entries, float(entry["center_y"]), row_texts)
            evidence = None
            try:
                if row_locked:
                    if is_planned:
                        locked.append(good)
                        cumulative_locked.add(good)
                        transient_status = state.setdefault("transient_product_status_by_city", {})
                        if isinstance(transient_status, dict):
                            city_status = transient_status.setdefault(buy_city, {})
                            if isinstance(city_status, dict):
                                city_status[good] = PRODUCT_STATUS_LOCKED
                        _append_user_log(
                            MANUAL_TWO_CITY_TASK_ENTRY,
                            (
                                f"买入页计划商品本行显示未解锁：{buy_city}/{good}，"
                                "本轮先跳过，不写入账号配置，等待交易所扫描复核。"
                            ),
                            level="warning",
                            event="manual_two_city_buy_good_row_locked_transient",
                            data={"city": buy_city, "good": good, "texts": row_texts[:20]},
                        )
                    continue

                if not is_planned and is_restore_target:
                    if trade_good_clipped_below(y, PRODUCT_SCAN_LIST_ROI[1] + PRODUCT_SCAN_LIST_ROI[3]):
                        # A clipped last row can show the title but hide its lock.
                        continue
                    restore_result = _manual_two_city_update_product_status(
                        buy_city,
                        good,
                        PRODUCT_STATUS_NORMAL,
                        reason="买入页看到配置阻塞商品已可买",
                    )
                    restored.append(good)
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"买入页发现配置标记不可买但实际已出现：{buy_city}/{good}，已恢复配置并准备重算。",
                        level="warning",
                        event="manual_two_city_buy_good_restored_from_config_block",
                        data={"city": buy_city, "good": good, "result": restore_result, "texts": row_texts[:20]},
                    )
                    continue
                # Earlier pages may contain the last, partially purchased product.
                # Keep the space for higher-margin goods until they have been tried.
                if any(
                    name not in selected and name not in cumulative_locked and name not in cumulative_no_delta
                    for name in planned_goods[:planned_index[good]]
                ):
                    deferred_goods.add(good)
                    continue
                # Both forward paging and a priority rescan at the top follow
                # a swipe. Never reuse its initial title box for an input.
                click_frame = argv
                if not new_selection:
                    try:
                        click_frame, entry = _manual_two_city_settled_buy_row(
                            context, page_index, catalogue, good, entry,
                        )
                    except (ValueError, RuntimeError, OSError) as exc:
                        return _manual_two_city_stop_checkout(
                            state, f"买入页第 {page_index} 页 {good} 定位失败：{exc}，停止选货，未提交买入。",
                        )
                    x, y = int(entry["center_x"]), int(entry["center_y"])
                remaining_capacity = _manual_two_city_cargo_remaining_capacity(cargo_load)
                expected_load = planned_loads.get(good)
                pre_click_capacity_limited = (
                    is_planned
                    and remaining_capacity is not None
                    and expected_load is not None
                    and expected_load > 0
                    and remaining_capacity < expected_load
                )
                before_used = cargo_load["used"]
                before_capacity = cargo_load["capacity"]
                evidence = (state, leg, click_frame, page_index, entry, good, before_used, before_capacity)
                try:
                    _manual_two_city_click(context, (x, y), 0.35)
                except (RuntimeError, OSError) as exc:
                    _manual_two_city_log_goods_click(*evidence, "click_failed")
                    state["buy_selection_quick_cancel_failed"] = {"reason": str(exc)}
                    return False
                is_locked, lock_texts = _manual_two_city_product_locked_after_click(
                    context,
                    f"ManualTwoCityProductLockCheck{page_index:03d}_{len(clicked) + len(locked) + len(restored) + 1:03d}",
                    center_y=y,
                    good=good,
                    catalogue=catalogue,
                )
                if is_locked is None:
                    _manual_two_city_log_goods_click(*evidence, "title_conflict")
                    return _manual_two_city_stop_checkout(
                        state, f"点击 {good} 后同一行出现不同商品名，停止本次跑商，未提交买入。",
                    )
                if is_locked:
                    _manual_two_city_log_goods_click(*evidence, "locked")
                    evidence = None
                    locked.append(good)
                    cumulative_locked.add(good)
                    transient_status = state.setdefault("transient_product_status_by_city", {})
                    if isinstance(transient_status, dict):
                        city_status = transient_status.setdefault(buy_city, {})
                        if isinstance(city_status, dict):
                            city_status[good] = PRODUCT_STATUS_LOCKED
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            f"买入页点击计划商品后当前行仍显示未解锁：{buy_city}/{good}，"
                            "本轮先跳过，不写入账号配置，等待交易所扫描复核。"
                        ),
                        level="warning",
                        event="manual_two_city_buy_good_click_locked_transient",
                        data={"city": buy_city, "good": good, "texts": lock_texts[:20]},
                    )
                    _manual_two_city_close_product_detail_if_needed(context)
                    continue

                probe_name = f"ManualTwoCityBuySelectionCargoAfter{page_index:03d}_{len(clicked) + len(no_delta) + 1:03d}"
                after_cargo, after_cargo_texts, _ = _manual_two_city_probe_buy_page_cargo_load_with_retry(
                    context, probe_name, expected_capacity=before_capacity, minimum_used=before_used + 1,
                )
                if after_cargo is None or after_cargo["used"] < before_used:
                    _manual_two_city_log_goods_click(*evidence, "cargo_unconfirmed")
                    state["buy_selection_cargo_error"] = f"{good} 点击后的载量变化无法确认（点击前 {before_used}/{before_capacity}）"
                    return True
                cargo_delta = after_cargo["used"] - before_used
                _manual_two_city_log_goods_click(
                    *evidence, "selected" if cargo_delta else "no_delta", after_cargo["used"],
                )
                evidence = None
                state["buy_selection_last_cargo_load"] = after_cargo
                if cargo_delta == 0:
                    no_delta.append(good)
                    cumulative_no_delta.add(good)
                    cargo_load = after_cargo or cargo_load
                    remaining_capacity = _manual_two_city_cargo_remaining_capacity(cargo_load)
                    expected_load = planned_loads.get(good)
                    capacity_limited = (
                        remaining_capacity is not None
                        and expected_load is not None
                        and expected_load > 0
                        and remaining_capacity < expected_load
                    )
                    if capacity_limited:
                        cumulative_capacity_limited.add(good)
                    cargo_full = _manual_two_city_cargo_load_full(cargo_load)
                    if cargo_full:
                        state["buy_selection_full_cargo"] = True
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        (
                            f"买入页点击计划商品后载量未增加：{buy_city}/{good}，"
                            + (
                                f"剩余载量 {remaining_capacity} 小于计划载量 {expected_load}，按容量不足处理。"
                                if capacity_limited
                                else "按未选中处理，避免把载货量不足的点击计入计划。"
                            )
                        ),
                        level="warning",
                        event=(
                            "manual_two_city_buy_good_click_capacity_limited"
                            if capacity_limited
                            else "manual_two_city_buy_good_click_no_cargo_delta"
                        ),
                        data={
                            "city": buy_city,
                            "good": good,
                            "before_cargo": cargo_load if after_cargo is None else {"used": before_used, "capacity": after_cargo.get("capacity")},
                            "after_cargo": after_cargo,
                            "remaining_capacity": remaining_capacity,
                            "expected_load": expected_load,
                            "capacity_limited": capacity_limited,
                            "texts": after_cargo_texts[:20],
                        },
                    )
                    continue

                _manual_two_city_update_product_status(
                    buy_city,
                    good,
                    PRODUCT_STATUS_NORMAL,
                    reason="交易所买入页扫描发现商品可点击",
                )
                if is_planned:
                    selected.add(good)
                    clicked.append(good)
                    if cargo_delta is not None and cargo_delta > 0:
                        actual_loads[good] = actual_loads.get(good, 0) + cargo_delta
                    if pre_click_capacity_limited:
                        cumulative_capacity_limited.add(good)
                        state["buy_selection_capacity_limited"] = True
                        _append_user_log(
                            MANUAL_TWO_CITY_TASK_ENTRY,
                            (
                                f"买入页容量不足但已尝试选择：{buy_city}/{good}，"
                                f"剩余载量 {remaining_capacity} 小于计划载量 {expected_load}，"
                                f"实际增加 {cargo_delta if cargo_delta is not None else '-'}。"
                            ),
                            level="warning",
                            event="manual_two_city_buy_good_partial_capacity_limited",
                            data={
                                "city": buy_city,
                                "good": good,
                                "before_cargo": {"used": before_used, "capacity": after_cargo.get("capacity")} if after_cargo is not None else cargo_load,
                                "after_cargo": after_cargo,
                                "remaining_capacity": remaining_capacity,
                                "expected_load": expected_load,
                                "cargo_delta": cargo_delta,
                            },
                        )
                cargo_load = after_cargo or cargo_load
                cargo_full = _manual_two_city_cargo_load_full(cargo_load)
                if cargo_full:
                    state["buy_selection_full_cargo"] = True
                    break
            except Exception as exc:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"点击计划商品失败：{good} ({type(exc).__name__}: {exc})",
                    level="warning",
                    event="manual_two_city_buy_good_click_failed",
                    data={"good": good, "entry": entry},
                )
                if evidence is not None:
                    _manual_two_city_log_goods_click(*evidence, "cargo_unconfirmed")
                    state["buy_selection_cargo_error"] = f"{good} 点击后无法确认本次载量变化"
                    return True

        state["selected_buy_goods"] = [good for good in planned_goods if good in selected]
        state["buy_selection_deferred_goods"] = [good for good in planned_goods if good in deferred_goods]
        state["buy_selection_locked_goods"] = sorted(cumulative_locked)
        state["buy_selection_no_delta_goods"] = sorted(cumulative_no_delta)
        state["buy_selection_capacity_limited_goods"] = sorted(cumulative_capacity_limited)
        state["selected_buy_goods_actual_load"] = actual_loads
        if cargo_load is not None:
            state["buy_selection_last_cargo_load"] = cargo_load
        attempted = selected | cumulative_locked | cumulative_no_delta
        # An OCR miss is not an unavailable product. Keep priority across
        # sweeps and never let a missed row count as an attempted purchase.
        if page_index >= 4:
            unread = [g for g in planned_goods if g not in attempted and g not in deferred_goods]
            state["buy_selection_unread_goods"] = unread
            if market_stock:
                market_stock["unseen_goods"] = list(unread)
        missing = [good for good in planned_goods if good not in selected and good not in cumulative_locked]
        remaining_blocks_missing = _manual_two_city_cargo_blocks_missing_goods(
            leg,
            cargo_load,
            [good for good in missing if good not in cumulative_locked],
        )
        capacity_limited_selection = bool(cumulative_capacity_limited) and remaining_blocks_missing
        if capacity_limited_selection:
            state["buy_selection_capacity_limited"] = True
        cargo_full = (
            bool(state.get("buy_selection_full_cargo"))
            or _manual_two_city_cargo_load_full(cargo_load)
            or capacity_limited_selection
        )
        config_missing = [good for good in missing if good not in cumulative_no_delta]
        restore_replan = bool(restored) and not cargo_full
        planned_locked = [good for good in cumulative_locked if good in planned_goods]
        needs_replan = restore_replan or bool(planned_locked and page_index >= 4 and not cargo_full and not market_stock)
        if needs_replan:
            _manual_two_city_mark_buy_selection_replan_needed(
                state,
                city=buy_city,
                missing=restored if restore_replan else [],
                locked=sorted(planned_locked),
            )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
            f"买入页第 {page_index} 屏：命中 {len(clicked)} 个，"
                f"已选 {len(selected)}/{len(planned_goods)}，"
                f"本页未解锁 {len(locked)} 个，累计未解锁 {len(cumulative_locked)} 个，"
                f"恢复 {len(restored)} 个"
                f"{'，剩余载量不足，剩余计划商品跳过' if capacity_limited_selection and missing else ('，' + _manual_two_city_cargo_full_message(cargo_load) if cargo_full and missing else '')}"
            ),
            event="manual_two_city_buy_goods_page",
            data={
                "page_index": page_index,
                "buy_city": buy_city,
                "sell_city": leg.get("sell_city"),
                "planned_goods": planned_goods,
                "locked_config_goods": locked_config_goods,
                "clicked": clicked,
                "locked": locked,
                "cumulative_locked": sorted(cumulative_locked),
                "planned_locked": sorted(planned_locked),
                "restored": restored,
                "no_delta": no_delta,
                "cumulative_no_delta": sorted(cumulative_no_delta),
                "capacity_limited_goods": sorted(cumulative_capacity_limited),
                "capacity_limited_selection": capacity_limited_selection,
                "remaining_blocks_missing": remaining_blocks_missing,
                "selected": list(selected),
                "actual_loads": actual_loads,
                "cargo_load": cargo_load,
                "cargo_probe_texts": cargo_texts[:20],
                "cargo_full": cargo_full,
                "missing": missing,
                "config_missing": config_missing,
                "restore_replan": restore_replan,
                "needs_replan": needs_replan,
            },
        )
        existing_cargo_load = state.get("buy_selection_existing_cargo_load")
        existing_cargo_used = 0
        if isinstance(existing_cargo_load, dict):
            try:
                existing_cargo_used = int(existing_cargo_load.get("used") or 0)
            except (TypeError, ValueError):
                existing_cargo_used = 0
        selection_ok = (
            set(planned_goods).issubset(selected)
            or (cargo_full and bool(selected))
            or (capacity_limited_selection and (bool(selected) or existing_cargo_used > 0))
        )
        if market_stock:
            selection_ok = bool(selected) and (
                _manual_two_city_cargo_load_full(cargo_load)
                or set(planned_goods).issubset(attempted)
            )
        elif (not selection_ok and page_index == 4 and not needs_replan and not cumulative_locked
              and selected and missing and set(missing) <= cumulative_no_delta
              and not state.get("initial_transfer_pending") and _manual_two_city_no_pending_books(state, leg)
              and (state.get("buy_selection_initial_cargo_load") or {}).get("used") == 0
              and set(actual_loads) == selected and sum(actual_loads.values()) == cargo_load["used"]
              and _manual_two_city_verify_zero_stock(context, set(missing))):
            # This evidence belongs only to this cart. Do not mark the goods
            # locked, change normal lots, replan the route or consume books.
            state["buy_selection_zero_stock"] = {
                "marker": _manual_two_city_leg_run_marker(state, leg),
                "goods": sorted(missing), "selected": dict(actual_loads),
            }
            selection_ok = True
        _json_payload(
            "manual_two_city_business_select_buy_goods",
            {
                "ok": selection_ok,
                "clicked": clicked,
                "locked": locked,
                "cumulative_locked": sorted(cumulative_locked),
                "planned_locked": sorted(planned_locked),
                "restored": restored,
                "no_delta": no_delta,
                "cumulative_no_delta": sorted(cumulative_no_delta),
                "capacity_limited_goods": sorted(cumulative_capacity_limited),
                "capacity_limited_selection": capacity_limited_selection,
                "remaining_blocks_missing": remaining_blocks_missing,
                "selected": list(selected),
                "actual_loads": actual_loads,
                "cargo_load": cargo_load,
                "cargo_full": cargo_full,
                "missing": missing,
                "config_missing": config_missing,
                "restore_replan": restore_replan,
                "needs_replan": needs_replan,
            },
        )
        return selection_ok


@AgentServer.custom_action("manual_two_city_business_resume_buy_priority_scan")
class ManualTwoCityBusinessResumeBuyPriorityScanAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if state.get("buy_selection_replan_pending"):
            return False
        leg = _manual_two_city_active_leg()
        attempted = set(state.get("selected_buy_goods") or [])
        attempted.update(state.get("buy_selection_locked_goods") or [])
        attempted.update(state.get("buy_selection_no_delta_goods") or [])
        market_stock = state.get("buy_selection_market_stock") or {}
        ranked = market_stock.get("lots") or _manual_two_city_apply_offer_prices(state, leg).get("goods") or []
        next_good = next((good for good in ranked if good not in attempted), None)
        if next_good in (state.get("buy_selection_unread_goods") or []):
            # One additional sweep for the first unread item, even if the
            # whole first sweep made no progress. Keep the cart and books.
            if state.get("buy_selection_retried_title") == next_good:
                return False
            state["buy_selection_retried_title"] = next_good
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"未识别到计划商品「{next_good}」，保留购物车，回到列表顶部重新查找。",
                event="manual_two_city_retry_unread_good", data={"good": next_good},
            )
        elif (next_good not in (state.get("buy_selection_deferred_goods") or [])
              or len(attempted) <= state.get("buy_selection_scan_start_count", 0)):
            return False
        try:
            _manual_two_city_product_scan_reset_top_if_needed(context, leg.get("buy_city"), max_swipes=3)
        except (RuntimeError, OSError) as exc:
            return _manual_two_city_stop_checkout(state, f"重新查找商品中止，{exc}。")
        state["buy_selection_resume_priority_scan"] = True
        return True


def _manual_two_city_stop_checkout(state: dict[str, Any], reason: str) -> bool:
    # Do not re-enter the exchange and repeat the same transaction on recovery.
    state.update(
        market_replan_failed=True,
        terminal_status=MANUAL_TWO_CITY_TERMINAL_FAILED,
        terminal_reason=reason,
        buy_selection_verification_error=reason,
    )
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY, reason, level="error", event="manual_two_city_checkout_stopped",
    )
    return False


def _manual_two_city_capture_offer_prices(state: dict[str, Any], leg: dict[str, Any], argv: Any) -> None:
    """Read the percentage and price below the same product name, before haggling."""
    if not leg.get("buy_city") or state.get("buy_page_price_city") != leg["buy_city"]:
        return
    offers = {item["name"]: item for item in leg.get("purchase_candidates") or []}
    raw = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True)
    entries = [e for e in raw if trusted_entry(e, min_score=.7)]
    for name, entry in trade_good_labels(raw, _known_buy_goods_for_city(leg["buy_city"])).items():
        if name not in offers or not 700 <= entry["center_x"] < 855:
            continue
        base = int(offers[name].get("base_price") or 0)
        if not base:
            continue
        y = entry["center_y"]
        percentages = {
            int(m[1]) for e in entries
            if 720 <= e["center_x"] < 815 and 14 <= e["center_y"] - y <= 45
            and (m := re.fullmatch(r"(\d{2,3})[%％]", clean_text(e["text"])))
        }
        if len(percentages) != 1:
            continue
        percent = percentages.pop()
        if not 50 <= percent <= 200:
            continue
        expected = js_round(base * percent / 100)
        price = _manual_two_city_trade_amount(entries, 770, int(y) + 46, 85, 33)
        if price is None:
            # The price of the bottom row can be clipped, but the percentage
            # and town-specific base still determine its unit price.
            if y + 60 < 630:
                continue
            price = expected
        if abs(price - expected) > 1:
            continue
        state.setdefault("buy_page_prices", {})[name] = price


def _manual_two_city_apply_offer_prices(
    state: dict[str, Any], leg: dict[str, Any], *, checkout: bool = False,
) -> dict[str, Any]:
    """Reprice this cart only. Keep API data intact for later legs and settlement comparisons."""
    prices = state.get("buy_page_prices") or {}
    if leg.get("buy_city") != state.get("buy_page_price_city"):
        return leg
    # Reintroducing an already skipped row after scrolling past it can block
    # every remaining row. Retain only this cart's exclusions across pages,
    # including the return to page one. Checkout always prices the actual cart.
    scan = state.get("buy_selection_price_exclusions") if not checkout else None
    if scan and scan["marker"] != _manual_two_city_leg_run_marker(state, leg):
        scan = None
    excluded = dict(scan["items"]) if scan else {}
    market = (state.get("result") or {}).get("market")
    if market and not _manual_two_city_market_current(market):
        # An expired destination quote cannot prove that today's cart is unprofitable.
        prices = {}
    if not prices and not excluded:
        return leg
    discount = (state.get("buy_page_final_bargain") if checkout else None)
    if discount is None:
        discount = _manual_two_city_buy_bargain_percent(leg)
    candidates = []
    for item in leg.get("purchase_candidates") or []:
        name = item["name"]
        if name in excluded:
            continue
        if name not in prices or not item.get("sell_price"):
            candidates.append(item)
            continue
        price = js_round(prices[name] * (1 - discount / 100))
        sale = int(item["sell_price"])
        buy_tax = state.get("buy_page_tax_rate")
        if buy_tax is None:
            buy_tax = float(item.get("buy_tax_rate") or 0)
        sell_tax = float(item.get("sell_tax_rate") or 0)
        taxable = sale if item.get("special_currency_pair") else max(0, sale - price)
        receipt = sale - taxable * sell_tax
        margin = js_round(receipt - price * (1 + buy_tax))
        # A price tick can make one selected line less profitable. Keep the
        # selection and evaluate the whole cart against its actual total.
        if margin <= 0 and not checkout and name not in (state.get("selected_buy_goods") or []):
            excluded[name] = {"page": prices[name], "after_bargain": price, "sale": sale, "margin": margin}
            continue
        candidates.append({**item, "buy_price": price, "single_profit": margin, "buy_tax_rate": buy_tax})
    if scan:
        scan["items"] = excluded
    candidates.sort(key=lambda item: -int(item.get("single_profit") or 0))
    # A page supplies only a subset of the store's prices. Reranking the scan
    # after each scroll can defer the best row on BOTH pages to the other one.
    # Keep the route's order for traversal, and filter ineligible items. The
    # updated margins still drive stock planning and the final profit check.
    eligible = [name for name in (leg.get("goods") or []) if name not in excluded]
    if excluded and state.get("buy_page_logged_exclusions") != excluded:
        state["buy_page_logged_exclusions"] = excluded
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"按进货页单价及砍价 {discount:g}% 重算，跳过预计无利润的{'、'.join(excluded)}。"
            f"剩余计划商品为{'、'.join(eligible) or '无'}。",
            event="manual_two_city_page_price_exclusions", data={"prices": prices, "excluded": excluded},
        )
    return {
        **leg, "goods": eligible, "purchase_candidates": candidates, "excluded_prices": excluded,
        "goods_detail": [item for item in leg.get("goods_detail") or [] if item["name"] in eligible],
    }


def _manual_two_city_page_cost(state: dict[str, Any], cart: dict[str, Any]) -> int | None:
    """Keep this visit's observed buy prices independent of the destination quote."""
    prices = state.get("buy_page_prices") or {}
    loads = cart["goods"]
    discount = state.get("buy_page_final_bargain")
    tax = state.get("buy_page_tax_rate")
    if tax is None and cart.get("tax_rate_bp") is not None:
        tax = cart["tax_rate_bp"] / 10000
    if (not state.get("buy_page_price_city") or state["buy_page_price_city"] != state.get("current_city")
            or discount is None or tax is None or not loads or any(not prices.get(name) for name in loads)):
        return None
    # The game rounds each negotiated unit price before applying tax to the cart.
    subtotal = sum(js_round(prices[name] * (1 - discount / 100)) * count for name, count in loads.items())
    return js_round(subtotal * (1 + tax))


def _manual_two_city_price_selected_loads(
    leg: dict[str, Any], loads: dict[str, int], *, include_losses: bool = False,
) -> dict[str, Any] | None:
    """Price only the lots confirmed by cart deltas, without changing the account's normal stock."""
    offers = {item["name"]: item for item in leg.get("purchase_candidates") or [] if item.get("name")}
    cost = profit = 0
    for name, count in loads.items():
        offer = offers.get(name) or {}
        price = int(offer.get("buy_price") or 0)
        margin = int(offer.get("single_profit") or 0)
        if count <= 0 or price <= 0 or offer.get("single_profit") is None or (margin <= 0 and not include_losses):
            return None
        # The preview is tax-inclusive. Compare it against projected receipts,
        # adding purchase tax back to the planner's already net unit margin.
        cost += price * count * (1 + float(offer.get("buy_tax_rate") or 0))
        profit += margin * count
    if not loads:
        return None
    return {"goods": dict(loads), "total": sum(loads.values()), "cost": js_round(cost), "profit": profit}


@AgentServer.custom_action("manual_two_city_business_confirm_buy_selection")
class ManualTwoCityBusinessConfirmBuySelectionAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_apply_offer_prices(state, _manual_two_city_active_leg())
        if state.get("buy_selection_cargo_error"):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY, f"选货停止：{state['buy_selection_cargo_error']}。",
                level="error", event="manual_two_city_confirm_buy_selection_cargo_unconfirmed",
            )
            return False
        if state.get("buy_selection_market_stock_error"):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY, f"按行情补货失败：{state['buy_selection_market_stock_error']}。",
                level="error", event="manual_two_city_market_stock_unconfirmed",
            )
            return False
        quick_cancel_failure = state.pop("buy_selection_quick_cancel_failed", None)
        if quick_cancel_failure:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入前选货复核：快速全买后未能确认取消，停止当前买入并转入状态恢复。",
                level="error",
                event="manual_two_city_confirm_buy_selection_quick_cancel_unconfirmed",
                data={"leg": leg, "failure": quick_cancel_failure},
            )
            _json_payload(
                "manual_two_city_business_confirm_buy_selection",
                {"ok": False, "reason": "quick_buy_cancel_unconfirmed", "leg": leg},
            )
            return False
        planned_goods = [str(item) for item in (leg.get("goods") or []) if str(item).strip()]
        selected = [str(item) for item in (state.get("selected_buy_goods") or []) if str(item).strip()]
        actual_loads = _manual_two_city_selected_buy_actual_loads(state)
        planned_total = _manual_two_city_planned_goods_total(leg)
        market_stock = state.get("buy_selection_market_stock")
        if market_stock:
            planned_goods = list(market_stock["lots"])
            planned_total = market_stock["expected_load"]
        if state.get("buy_selection_replan_pending"):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入前选货复核：商品选择阶段已标记需要重算，先停止本次买入并清空已选商品。",
                level="warning",
                event="manual_two_city_confirm_buy_selection_replan_pending",
                data={
                    "leg": leg,
                    "selected": selected,
                    "missing": state.get("buy_selection_replan_missing") or [],
                    "locked": state.get("buy_selection_replan_locked") or [],
                    "retry_count": state.get("buy_selection_replan_retry_count"),
                },
            )
            _json_payload(
                "manual_two_city_business_confirm_buy_selection",
                {
                    "ok": False,
                    "reason": "replan_pending",
                    "leg": leg,
                    "selected": selected,
                    "missing": state.get("buy_selection_replan_missing") or [],
                    "locked": state.get("buy_selection_replan_locked") or [],
                },
            )
            return False
        last_cargo = state.get("buy_selection_last_cargo_load")
        cargo_load, texts, samples = _manual_two_city_probe_buy_page_cargo_load_with_retry(
            context, "ManualTwoCityConfirmBuySelectionCargo",
            expected_capacity=_manual_two_city_cargo_capacity(last_cargo),
        )
        if cargo_load is None and samples:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY, "买入前读到的货仓容量与选货时不一致，停止买入。",
                level="error", event="manual_two_city_pre_buy_capacity_mismatch",
                data={"last_cargo": last_cargo, "samples": samples},
            )
            return _manual_two_city_stop_checkout(state, "货仓容量前后不一致，停止买入。")
        bulk_selected = bool((state.get("buy_selection_quick_all_buy") or {}).get("ok"))
        if not selected and not bulk_selected:
            capacity_limited_with_existing_cargo = False
            if state.get("buy_selection_capacity_limited") and isinstance(cargo_load, dict):
                try:
                    capacity_limited_with_existing_cargo = int(cargo_load.get("used") or 0) > 0
                except (TypeError, ValueError):
                    capacity_limited_with_existing_cargo = False
            if capacity_limited_with_existing_cargo:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "买入前选货复核：未新增选择，停止买入以避免空买；若本段跳过进货书，应由右上角全部买入先产生选中状态。",
                    level="warning",
                    event="manual_two_city_confirm_buy_selection_existing_cargo_limited",
                    data={"leg": leg, "selected": selected, "cargo_load": cargo_load, "actual_loads": actual_loads},
                )
                _json_payload(
                    "manual_two_city_business_confirm_buy_selection",
                    {
                        "ok": False,
                        "reason": "existing_cargo_limited_empty_selection",
                        "leg": leg,
                        "selected": selected,
                        "cargo_load": cargo_load,
                        "actual_loads": actual_loads,
                    },
                )
                return False
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入前选货复核：没有记录到任何已选商品，停止买入以避免空买或误买。",
                level="error",
                event="manual_two_city_confirm_buy_selection_empty",
                data={"leg": leg, "texts": texts[:20]},
            )
            _json_payload(
                "manual_two_city_business_confirm_buy_selection",
                {"ok": False, "reason": "empty_selection", "leg": leg, "texts": texts[:20]},
            )
            return False

        if cargo_load is None:
            return _manual_two_city_stop_checkout(state, "无法重新读取选货后的货仓，停止买入。")

        capacity = int(cargo_load.get("capacity") or 0)
        used = int(cargo_load.get("used") or 0)
        initial = state.get("buy_selection_initial_cargo_load") or (state.get("buy_selection_quick_all_buy") or {}).get("before_cargo")
        initial_used = int(initial["used"] if initial else (market_stock or {}).get("initial_used", 0))
        added = used - initial_used
        if (capacity <= 0 or used > capacity or added <= 0
                or (initial and int(initial["capacity"]) != capacity)
                or (last_cargo and int(last_cargo["used"]) != used)
                or (initial and not bulk_selected and (
                    set(actual_loads) != set(selected) or any(q <= 0 for q in actual_loads.values())
                    or sum(actual_loads.values()) != added
                ))):
            return _manual_two_city_stop_checkout(
                state, f"货仓复核不符，原有 {initial_used}，本次新增 {added}，逐项记录 {sum(actual_loads.values())}，停止买入。",
            )
        planned_ratio = planned_total / (capacity - initial_used)
        actual_ratio = used / capacity if capacity > 0 else 0
        strict = capacity > 0 and planned_ratio >= POST_BUY_CARGO_VERIFY_PLANNED_RATIO
        planned_load_ratio = added / planned_total if planned_total > 0 else 1
        capacity_ok = (not strict) or actual_ratio >= POST_BUY_CARGO_VERIFY_PASS_RATIO
        planned_load_ok = planned_total <= 0 or planned_load_ratio >= POST_BUY_CARGO_VERIFY_PLANNED_LOAD_PASS_RATIO
        capacity_limited_ok = (
            bool(state.get("buy_selection_capacity_limited"))
            and used > 0
            and (bool(selected) or _manual_two_city_existing_cargo_limited_buy(state))
        )
        skip_restock_quick_buy = bool(state.get("buy_selection_skip_restock_quick_buy")) and bulk_selected
        missing = [good for good in planned_goods if good not in selected]
        empty = state.pop("buy_selection_zero_stock", None)
        if empty:
            if (market_stock or bulk_selected or initial_used or not missing or not selected
                    or not _manual_two_city_no_pending_books(state, leg)
                    or empty["marker"] != _manual_two_city_leg_run_marker(state, leg)
                    or empty["goods"] != sorted(missing) or empty["selected"] != actual_loads
                    or not set(missing) <= set(state.get("buy_selection_no_delta_goods") or [])):
                return _manual_two_city_stop_checkout(state, "临时缺货商品与本次购物车不一致，停止买入。")
        book_shortfall = _manual_two_city_buy_book_shortfall(state, leg)
        book_shortfall_ok = bool(book_shortfall) and used > 0 and not missing
        passed = skip_restock_quick_buy or capacity_limited_ok or book_shortfall_ok or (
            capacity_ok and planned_load_ok and (not missing or bulk_selected or _manual_two_city_cargo_load_full(cargo_load))
        )
        if market_stock:
            passed = _manual_two_city_market_load_verified(state, cargo_load)
        projection = _manual_two_city_price_selected_loads(leg, actual_loads, include_losses=True)
        planned_lots = market_stock["lots"] if market_stock else _manual_two_city_planned_goods_loads(leg)
        # A complete itemized order can legitimately fill 95–98% of the train.
        # The load ratio must not demand goods that were never in this plan.
        # Only bypass the ratio if the last click and fresh cart agree and
        # every product reached its own target, not just the aggregate total.
        itemized = bool(
            not market_stock and not bulk_selected and initial
            and len(selected) == len(set(selected)) == len(planned_goods) == len(planned_lots)
            and set(actual_loads) == set(planned_goods) == set(planned_lots)
            and sum(planned_lots.values()) == planned_total
        )
        complete_order = bool(
            not passed and not capacity_ok and itemized
            and last_cargo and last_cargo.get("capacity") == capacity
            and 0 <= initial_used < capacity and 0 < planned_total <= added
            and selected == planned_goods
            and all(actual_loads[name] >= count for name, count in planned_lots.items())
        )
        if complete_order and added == planned_total:
            passed = True
        if empty or (complete_order and added > planned_total) or (itemized and added < planned_total):
            # A changed stock reading is valid only if a separate fresh read agrees
            # with every individual selection delta. Never persist this as a normal lot.
            again, _, _ = _manual_two_city_probe_buy_page_cargo_load_with_retry(
                context, "ManualTwoCityRecheckReducedStock", expected_capacity=capacity,
            )
            if not again or int(again["used"]) != used or again.get("capacity") != capacity:
                return _manual_two_city_stop_checkout(state, "实际库存与计划不同，二次复核时仓量不一致，停止买入。")
            passed = True
            estimate = f"本次预计利润 {projection['profit']:,}" if projection else "当前行情不完整，付款前按实选数量复核"
            reason = f"{'、'.join(missing)} 已核实可补充且库存为 0，本单跳过" if empty else (
                "计划商品已选齐，库存高于预估" if added > planned_total else "计划商品已选齐，库存低于预估"
            )
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"{reason}，按实选 {added}/{planned_total} 件重算，{estimate}。",
                event="manual_two_city_rechecked_available_stock",
                data=projection or {"goods": actual_loads, "total": added},
            )
        if not passed:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"买入前选货复核：原有 {initial_used}，新增 {added}，计划新增 {planned_total}，合计 {used}/{capacity}，"
                    "实际载量低于计划或未达到满仓要求，停止买入。"
                ),
                level="error",
                event="manual_two_city_confirm_buy_selection_insufficient",
                data={
                    "leg": leg,
                    "selected": selected,
                    "missing": missing,
                    "actual_loads": actual_loads,
                    "cargo_load": cargo_load,
                    "planned_total": planned_total,
                    "planned_ratio": planned_ratio,
                    "actual_ratio": actual_ratio,
                    "planned_load_ratio": planned_load_ratio,
                    "capacity_ok": capacity_ok,
                    "planned_load_ok": planned_load_ok,
                    "capacity_limited_ok": capacity_limited_ok,
                    "skip_restock_quick_buy": skip_restock_quick_buy,
                    "texts": texts[:20],
                },
            )
            _json_payload(
                "manual_two_city_business_confirm_buy_selection",
                {
                    "ok": False,
                    "reason": "cargo_insufficient",
                    "leg": leg,
                    "selected": selected,
                    "missing": missing,
                    "cargo_load": cargo_load,
                    "planned_total": planned_total,
                },
            )
            return _manual_two_city_stop_checkout(state, f"选货复核失败，计划新增 {planned_total}，实际新增 {added}，停止买入。")

        stock_changes = {
            good: {"planned": planned_lots[good], "selected": quantity}
            for good, quantity in actual_loads.items()
            if good in planned_lots and planned_lots[good] != quantity
        }
        # A visit can have more or less stock than the permanent account
        # estimate. Keep this cart's quantities separate from normal inventory.
        stock_note = ""
        if stock_changes:
            # Replace the transient restock estimate only after the sum of
            # the per-item increases agrees with the independent cart read.
            if market_stock and sum(actual_loads.values()) == added:
                market_stock["lots"] = dict(actual_loads)
                market_stock["expected_load"] = added
            stock_note = " 本单按实选数量重算，" + "、".join(
                f"{good} {row['planned']}→{row['selected']} 件" for good, row in stock_changes.items()
            ) + "。"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"买入前选货复核：原有 {initial_used}，新增 {added}，计划新增 {planned_total}，合计 {used}/{capacity}，"
                + ("已确认全部买入。" if bulk_selected else f"已选 {len(selected)}/{len(planned_goods)}。")
                + stock_note
                + (f" {message}。" if missing and (message := _manual_two_city_cargo_full_message(cargo_load)) else "")
                + f"{' 进货书不足，已按实际可购库存通过复核。' if book_shortfall_ok else ''}"
            ),
            level="warning" if book_shortfall_ok else "info",
            event="manual_two_city_confirm_buy_selection_ok",
            data={
                "leg": leg,
                "stock_changes": stock_changes,
                "selected": selected,
                "missing": missing,
                "actual_loads": actual_loads,
                "cargo_load": cargo_load,
                "planned_total": planned_total,
                "planned_ratio": planned_ratio,
                "actual_ratio": actual_ratio,
                "planned_load_ratio": planned_load_ratio,
                "capacity_ok": capacity_ok,
                "planned_load_ok": planned_load_ok,
                "capacity_limited_ok": capacity_limited_ok,
                "skip_restock_quick_buy": skip_restock_quick_buy,
                "book_shortfall": book_shortfall,
                "book_shortfall_ok": book_shortfall_ok,
                "strict": strict,
                "complete_itemized_order": complete_order,
                "initial_used": initial_used,
                "added": added,
                "projection": projection,
                "texts": texts[:20],
            },
        )
        state["buy_selection_verified_cargo_load"] = dict(cargo_load)
        state["buy_selection_rechecked_plan"] = projection
        _json_payload(
            "manual_two_city_business_confirm_buy_selection",
            {
                "ok": True,
                "leg": leg,
                "selected": selected,
                "missing": missing,
                "actual_loads": actual_loads,
                "cargo_load": cargo_load,
                "planned_total": planned_total,
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_buy_goods_missing")
class ManualTwoCityBusinessBuyGoodsMissingAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if state.get("buy_selection_verification_error"):
            return False
        reason = state.get("buy_selection_cargo_error") or state.get("buy_selection_market_stock_error")
        if reason:
            return _manual_two_city_stop_checkout(state, f"选货复核失败，{reason}，停止买入。")
        city = normalize_city_name(str(state.get("buy_selection_replan_city") or "").strip())
        missing = [str(item) for item in (state.get("buy_selection_replan_missing") or []) if str(item).strip()]
        locked = [str(item) for item in (state.get("buy_selection_replan_locked") or []) if str(item).strip()]
        retry_count = int(state.get("buy_selection_replan_retry_count") or 0)
        if not state.get("buy_selection_replan_pending") or not city or retry_count >= 2:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "计划商品未找齐：买入页 4 屏内没有找齐计划商品，已停止，避免误买。",
                event="manual_two_city_business_buy_goods_missing_stop",
                data={
                    "city": city,
                    "missing": missing,
                    "locked": locked,
                    "retry_count": retry_count,
                    "selected": state.get("selected_buy_goods") or [],
                },
            )
            _json_payload(
                "manual_two_city_business_buy_goods_missing",
                {"ok": False, "reason": "stop", "city": city, "missing": missing, "locked": locked, "retry_count": retry_count},
            )
            return False

        selected = [str(item) for item in (state.get("selected_buy_goods") or []) if str(item).strip()]
        if selected:
            clicked, texts = _manual_two_city_click_ocr_text(
                context,
                "ManualTwoCityBuyGoodsMissingClearSelection",
                ["全部取消"],
                roi=BUY_CART_SELECTED_ROI,
                delay=0.8,
            )
            if not clicked:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    "计划商品未找齐：需要重算，但未能点击全部取消清空已选商品，已停止以避免误买。",
                    level="error",
                    event="manual_two_city_buy_goods_missing_clear_selection_failed",
                    data={"city": city, "missing": missing, "locked": locked, "selected": selected, "texts": texts[:20]},
                )
                _json_payload(
                    "manual_two_city_business_buy_goods_missing",
                    {"ok": False, "reason": "clear_selection_failed", "city": city, "selected": selected},
                )
                return False

        retry_counts = state.setdefault("buy_selection_replan_retry_counts", {})
        if isinstance(retry_counts, dict):
            retry_counts[city] = retry_count + 1
        state["selected_buy_goods"] = []
        state["buy_selection_replan_pending"] = False
        ok = _manual_two_city_recalculate_at_station(city, reason="买入商品复核")
        if not ok:
            _json_payload(
                "manual_two_city_business_buy_goods_missing",
                {"ok": False, "reason": "recalculate_failed", "city": city, "missing": missing, "locked": locked},
            )
            return False
        new_leg = _manual_two_city_active_leg()
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"{city} 计划商品发生变化：已清空选择并重算，"
                f"准备按新计划重新选择商品。"
            ),
            level="warning",
            event="manual_two_city_buy_goods_missing_replanned",
            data={
                "city": city,
                "missing": missing,
                "locked": locked,
                "retry_count": retry_count + 1,
                "new_leg": new_leg,
            },
        )
        _json_payload(
            "manual_two_city_business_buy_goods_missing",
            {"ok": True, "city": city, "retry_count": retry_count + 1, "new_leg": new_leg},
        )
        return True


def _manual_two_city_trade_amount(
    entries: list[dict[str, Any]], x: int, y: int, width: int, height: int, *, tax_row: bool = False,
) -> int | None:
    return trade_amount(
        [item for item in entries if x <= item["center_x"] < x + width and y <= item["center_y"] < y + height],
        tax_row=tax_row,
    )


def _settlement_tax_rates(entries: list[dict[str, Any]], left: int) -> set[int]:
    rates = set()
    for entry in entries:
        if not (left <= entry["center_x"] < left + 235 and 495 <= entry["center_y"] < 528):
            continue
        text = normalize_number(entry["text"])
        # OCR sometimes detaches the percentage label from the tax amount.
        label = re.fullmatch(r"[(（]?([0-9.]+%)税率[)）]?", text)
        rate = tax_rate_units(label[1] if label else text)
        if rate is not None:
            rates.add(rate)
    return rates


def _sell_profit_rows(entries: list[dict[str, Any]]) -> list[int | None]:
    return [_manual_two_city_trade_amount(entries, 895, y, 82, 21) for y in (366, 387, 408, 429)]


def _sell_ranking_fields(entries: list[dict[str, Any]]) -> list[int | None] | None:
    """Only the ranking column may include a short label and a colon before a signed amount."""
    rows = []
    for y in (366, 387, 408, 429):
        values = set()
        minus = False
        for item in entries:
            if not (880 <= item["center_x"] < 977 and y <= item["center_y"] < y + 21):
                continue
            text = normalize_number(item["text"])
            if text in {"-", "–", "—", "﹣"}:
                minus = True
                continue
            if item["center_x"] < 895:
                continue
            # PC can split the third name into two OCR boxes, leaving
            # "阿：161,112" inside the amount column. Never trim arbitrary text.
            match = re.fullmatch(r"[\u4e00-\u9fff]{0,2}[:：]([+-]?\d{1,3}(?:,\d{3})+)", text)
            value = parse_amount(match[1] if match else text)
            if value is not None:
                values.add(value)
        if len(values) > 1 or (minus and not values):
            return None
        amount = next(iter(values), None)
        rows.append(-abs(amount) if minus else amount)
    return rows


def _sell_confirmed_ranking(
    frames: list[list[dict[str, Any]]], preview: dict[str, Any], first: dict[str, Any], tax: int,
) -> list[int] | None:
    """Corroborate a complete ranking from one frame. Other frames can only veto it."""
    expected, rate = preview.get("profit"), preview.get("tax_rate_bp")
    if (not expected or expected <= 0 or rate is None or first.get("tax_rate_bp") != rate
            or first.get("trade_exp") != expected or tax != (expected * rate + 5000) // 10000):
        return None
    complete = None
    observed = [first["rows"]]
    for entries in frames:
        if not _settlement_side_matches(entries, "sell"):
            continue
        rows = _sell_ranking_fields(entries)
        if rows is None:
            return None
        observed.append(rows)
        if (None not in rows and sum(rows) == expected
                and _manual_two_city_trade_amount(entries, 555, 528, 235, 37) == preview["total"]
                and _manual_two_city_trade_amount(entries, 555, 495, 235, 33, tax_row=True) == tax
                and _settlement_tax_rates(entries, 555) == {rate}
                and _manual_two_city_trade_amount(entries, 835, 171, 123, 36) == expected):
            complete = rows
    if complete and all(value is None or value == amount
                        for row in observed for value, amount in zip(row, complete)):
        return complete
    return None


def _buy_tax_matches_cart(
    entries: list[dict[str, Any]], preview: dict[str, Any], subtotal: int,
) -> bool:
    """Reconcile the entire submitted basket and each of the three named receipt rows."""
    goods = preview.get("goods") or {}
    prices = preview.get("cart_unit_prices") or {}
    load = preview.get("load") or {}
    if not all(isinstance(field, dict) for field in (goods, prices, load)):
        return False
    if (len(goods) < 4 or not all(type(n) is int and n > 0 and type(prices.get(k)) is int
                                  and prices[k] > 0 for k, n in goods.items())
            or sum(goods.values()) != load.get("delta")
            or sum(prices[k] * n for k, n in goods.items()) != subtotal):
        return False
    seen = set()
    for y in (360, 387, 414):
        row = [e for e in entries if y <= e["center_y"] < y + 27]
        names = [clean_text(e["text"]).strip("■") for e in row if 770 <= e["center_x"] < 895]
        units = [parse_integer(e["text"]) for e in row if 895 <= e["center_x"] < 971]
        amounts = [parse_integer(e["text"]) for e in row if 971 <= e["center_x"] < 1091]
        if len(names) != 1 or names[0] in seen or names[0] not in goods:
            return False
        name = names[0]
        if units != [prices[name]] or amounts != [prices[name] * goods[name]]:
            return False
        seen.add(name)
    return True


def _buy_tax_matches_split_label(
    entries: list[dict[str, Any]], preview: dict[str, Any], total: int, tax: int,
) -> bool:
    """Corroborate a directly read tax, never rewrite a rate or infer a missing amount."""
    rate = preview.get("tax_rate_bp")
    if not (preview.get("side") == "buy" and preview.get("dispatched") and preview.get("selected")
            and not preview.get("transfer") and preview.get("buy_leg")
            and preview["buy_leg"] == _manual_two_city_leg_run_marker()
            and isinstance(rate, int) and 0 < rate <= 10000 and tax > 0
            and _settlement_side_matches(entries, "buy")):
        return False
    column = [e for e in entries if 875 <= e["center_x"] < 1110]
    row = sorted((e for e in column if 495 <= e["center_y"] < 528), key=lambda e: e["center_x"])
    if (len(row) not in (2, 3) or not all(e.get("w", 0) > 0 and "x" in e for e in row)
            or parse_integer(row[0]["text"]) != tax
            or row[0]["x"] + row[0]["w"] > row[1]["x"]
            or abs(row[0]["center_y"] - row[1]["center_y"]) > 8):
        return False
    other = None
    if len(row) == 2:
        if normalize_number(row[1]["text"]) != "0%税率":
            return False
    else:
        # The percentage and a digit attached to 税率 can claim the same
        # pixels. A clean rate (including 15%) is never eligible for this.
        label, suffix = row[1:]
        overlap = label["x"] + label["w"] - suffix["x"]
        other = tax_rate_units(label["text"])
        if (not re.fullmatch(r"[0-9]{1,2}\.[0-9]%", normalize_number(label["text"]))
                or not re.fullmatch(r"[0-9]税率[)）]?", normalize_number(suffix["text"]))
                or not 1 <= overlap <= min(12, label["w"] // 3, suffix["w"] // 3)
                or abs(label["center_y"] - suffix["center_y"]) > 5
                or not other or other == rate or preview.get("retried")):
            return False
    headline = [e for e in column if 528 <= e["center_y"] < 565]
    if len(headline) != 1 or parse_amount(headline[0]["text"]) != total:
        return False
    # One independent box per ranking slot including the aggregate. No
    # borrowing subtotals from a previous animation frame or another order.
    if not any(e["text"].strip() == "其他" and 770 <= e["center_x"] < 895
               and 441 <= e["center_y"] < 468 for e in entries):
        return False
    subtotal = 0
    previous_bottom = 0
    for y in (360, 387, 414, 441):
        cells = [e for e in entries if 971 <= e["center_x"] < 1091 and y <= e["center_y"] < y + 27]
        if len(cells) != 1 or cells[0].get("h", 0) <= 0 or cells[0].get("y", -1) < previous_bottom:
            return False
        amount = parse_integer(cells[0]["text"])
        if not amount:
            return False
        previous_bottom = cells[0]["y"] + cells[0]["h"]
        subtotal += amount
    if total - subtotal != tax or tax != (subtotal * rate + 5000) // 10000:
        return False
    return other is None or (
        tax != (subtotal * other + 5000) // 10000 and _buy_tax_matches_cart(entries, preview, subtotal)
    )


def _settlement_tax(
    entries: list[dict[str, Any]], preview: dict[str, Any], buying: bool, total: int | None,
    profit: int | None, raw_tax: int | None,
) -> tuple[int | None, str]:
    """Reconcile the tax row without feeding estimates back into checkout."""
    rates = _settlement_tax_rates(entries, 875 if buying else 555)
    same_total = total is not None and total > 0 and total == preview.get("total")
    # A missing headline cannot turn two conflicting rates into a clean
    # direct reading. It never qualifies the receipt for reconciliation.
    if same_total or (buying and total is None and rates):
        rates.add(preview.get("tax_rate_bp"))
    rates.discard(None)
    if len(rates) > 1 or (raw_tax is not None and raw_tax < 0):
        if (buying and same_total and raw_tax is not None and len(rates) == 2
                and _buy_tax_matches_split_label(entries, preview, total, raw_tax)):
            return raw_tax, "subtotals"
        return None, "unverified"
    direct = (raw_tax, "read") if raw_tax is not None else (None, "unverified")
    rate = next(iter(rates), None)
    if buying and total is not None:
        # Three item lines plus the aggregate labelled 其他. Each must be
        # independently present. Do not assume a missing line is worth zero.
        amounts = [_manual_two_city_trade_amount(entries, 971, y, 120, 27)
                   for y in (360, 387, 414, 441)]
        if all(v is not None and v >= 0 for v in amounts):
            subtotal = sum(amounts)
            difference = total - subtotal
            if same_total and rate is not None and difference == (subtotal * rate + 5000) // 10000:
                return (difference, "subtotals") if raw_tax != difference else direct
            if rate is None and raw_tax != difference:
                return None, "unverified"
        if rate is not None and raw_tax is not None:
            # At an exact half coin the game rounds up. A symmetric tolerance
            # also accepts a truncated digit at exactly that boundary.
            if ((total - raw_tax) * rate + 5000) // 10000 != raw_tax:
                return None, "unverified"
    elif not buying and rate is not None and profit is not None and raw_tax is not None:
        if (max(profit, 0) * rate + 5000) // 10000 != raw_tax:
            return None, "unverified"
    return direct


def _manual_two_city_record_settlement(
    side: str, entries: list[dict[str, Any]], *, sale_frames: list[list[dict[str, Any]]] | None = None,
) -> None:
    # Read the stable report just before dismissal. On its first animation
    # frame the total and taxes may still be counting up.
    state = _manual_two_city_state()
    preview = state.pop("trade_preview", {})
    if preview.get("side") != side:
        preview = {}
    buying = side == "buy"
    x = 875 if buying else 555
    total = _manual_two_city_trade_amount(entries, x, 528, 235, 37)
    tax = _manual_two_city_trade_amount(entries, x, 495, 235, 33, tax_row=True)
    profit = None if buying else _manual_two_city_trade_amount(entries, 975, 484, 170, 55)
    # Use raw boxes to veto partial amounts. Product names, tax labels and
    # secondary arithmetic must still come from independently trusted boxes.
    observed = entries
    entries = [e for e in observed if trusted_entry(e, min_score=.7)]
    # The closing crop may lose the final digit. Accept the earlier full
    # report only when both settled amounts and the preview corroborate it.
    earlier = state.pop("sell_report_first_read", {})
    # Every submission (including a retry) owns a fresh preview object. Equal
    # amounts alone cannot distinguish two orders on the same route.
    rate = preview.get("tax_rate_bp")
    closing_rates = _settlement_tax_rates(entries, 555) if not buying else set()
    report_rates = closing_rates | ({rate, earlier.get("tax_rate_bp")} - {None})
    same_report = (
        not buying and earlier.get("preview") is preview
        and earlier.get("leg") == _manual_two_city_leg_run_marker(state)
        and not earlier.get("tax_rate_conflict") and len(report_rates) <= 1
        and total is not None and tax is not None
        and earlier.get("total") == total == preview.get("total") and earlier.get("tax") == tax
    )
    first_profit = earlier.get("profit")
    if (same_report and profit is None and first_profit is not None and first_profit == preview.get("profit")
            and (not report_rates or tax == (max(0, first_profit) * next(iter(report_rates)) + 5000) // 10000)):
        profit = first_profit
    first_rows_used = False
    confirmed_rows = None
    if not buying and total is not None and total == preview.get("total") and profit != preview.get("profit"):
        # A cropped 总利润 may be a plausible integer. Require all four
        # signed ranking lines, the same order and the actual tax to agree.
        profits = _sell_profit_rows(entries)
        if (rate is not None and closing_rates <= {rate} and None not in profits and sum(profits) == preview.get("profit")
                and tax == (max(0, sum(profits)) * rate + 5000) // 10000):
            profit = sum(profits)
        elif same_report and profit is None and preview.get("dispatched") and preview.get("selected"):
            # Ranking rows may settle before the animated headline. Use one
            # complete frame only. Never fill holes by joining two partial lists.
            first = earlier["rows"]
            if (rate is not None and earlier["tax_rate_bp"] == rate
                    and closing_rates == {rate}
                    and None not in first
                    and all(v is None or v == old for v, old in zip(profits, first))
                    and 0 < sum(first) == preview.get("profit") == earlier["trade_exp"]
                    == _manual_two_city_trade_amount(entries, 835, 171, 123, 36)
                    and tax == (sum(first) * rate + 5000) // 10000):
                profit = sum(first)
                first_rows_used = True
            elif (closing_rates == {rate}
                  and _manual_two_city_trade_amount(entries, 835, 171, 123, 36) == preview.get("profit")):
                confirmed_rows = _sell_confirmed_ranking([*(sale_frames or []), entries], preview, earlier, tax)
                if confirmed_rows:
                    profit = sum(confirmed_rows)
    raw_tax = tax
    tax, tax_source = _settlement_tax(entries, preview, buying, total, profit, raw_tax)
    mismatches = []
    for field, label, actual in (("total", "总价", total), ("profit", "利润", profit)):
        if actual is not None and preview.get(field) is not None and preview[field] != actual:
            mismatches.append(f"{label}预览 {preview[field]:,}，成交 {actual:,}")
    rows = []
    price_notes = []
    if buying:
        leg = _manual_two_city_active_leg()
        offers = {item["name"]: item for item in leg.get("purchase_candidates") or [] if item.get("name")}
        current_prices = preview.get("cart_unit_prices") or {}
        for entry in entries:
            if not (770 <= entry["center_x"] < 895 and 357 <= entry["center_y"] < 460):
                continue
            name = clean_text(entry["text"]).strip("■")
            if name not in offers:
                continue
            y = int(entry["center_y"]) - 12
            price = _manual_two_city_trade_amount(observed, 895, y, 76, 25)
            subtotal = _manual_two_city_trade_amount(observed, 971, y, 120, 25)
            quantity = subtotal // price if price and subtotal and subtotal % price == 0 else None
            reference = None if preview.get("transfer") else offers[name].get("buy_price")
            quoted = current_prices.get(name)
            rows.append({
                "name": name, "price": price, "subtotal": subtotal, "quantity": quantity,
                "reference_price": reference, "cart_price": quoted,
            })
            if price and quoted and quoted != price:
                mismatches.append(f"{name}本单核价 {quoted:,}，成交单价 {price:,}")
            if price and reference and reference != price:
                note = f"{name}接口参考价 {reference:,}，成交单价 {price:,}"
                price_notes.append(note)
            planned = (preview.get("goods") or {}).get(name)
            if quantity and planned and quantity != planned:
                mismatches.append(f"{name}已选 {planned}，成交 {quantity}")
    report = {
        "side": side, "total": total, "tax": tax, "profit": profit, "rows": rows,
        "tax_source": tax_source, "tax_ocr": raw_tax,
        "preview": preview, "mismatches": mismatches, "reference_differences": price_notes,
    }
    if first_rows_used:
        report.update(profit_source="first_report_rows", profit_rows=earlier["rows"])
    elif confirmed_rows:
        report.update(profit_source="verified_report_rows", profit_rows=confirmed_rows)
    state[f"last_{side}_settlement"] = report
    note = "买入" if buying else "卖出"
    note += f"结算，总价 {total:,}" if total is not None else "结算，未读到总价"
    if tax is not None:
        note += f"，税额 {tax:,}"
        if tax_source == "subtotals":
            note += "（按四行小计、总价和税率核实）"
    else:
        note += "，税额未核实"
    if profit is not None:
        note += f"，本次全部售出商品总利润 {profit:,}"
        if first_rows_used:
            note += "（按首帧四项利润、两帧总价与税额核实）"
        elif confirmed_rows:
            note += "（按同帧四项利润、贸易经验与税额核实）"
    if not buying and preview.get("retried"):
        note += "。行情复核后重提，以上为游戏报告金额，实收以钱包变化为准"
    _append_user_log(
        MANUAL_TWO_CITY_TASK_ENTRY, note + "。" + "。".join(mismatches + price_notes),
        level="warning" if mismatches or total is None else "info",
        event="manual_two_city_settlement", data=report,
    )


def _manual_two_city_transfer_overlap(
    context: Context, image: Any, fragments: list[str], before: dict[str, Any],
) -> tuple[int, int, int] | None:
    # All-buy on the opening transfer has no post-selection counter yet.
    # The old counter can constrain the original load and capacity only.
    capacity = _manual_two_city_cargo_capacity(before)
    left, right = fragments
    if not capacity or right != f"{left[-1]}1{capacity}":
        return None
    candidate = parse_cart(f"{left}/{capacity}", buying=True)
    if not candidate or candidate[0] != before.get("used"):
        return None
    if matches_numeric_strip(image[382:410, 1095:1206], left + "/"):
        return candidate
    # Keep text detection enabled. Reject a different count or a weak box,
    # even when the original preview and the total looked plausible.
    detail = _manual_two_city_ocr_detail_from_image(
        context, "ManualTwoCityTransferCartRow", r".+", image, roi=[1100, 370, 170, 60],
    )
    row = _ocr_entries_from_detail(detail, verified=True)
    if len(row) != 1 or row != _ocr_entries_from_detail(detail):
        return None
    return candidate if parse_cart(row[0]["text"], buying=True) == candidate else None


def _manual_two_city_sell_button_label(
    context: Context, image: Any, entries: list[dict[str, Any]], texts: list[str],
) -> tuple[int, int] | None:
    """The upload icon and 卖出 sometimes form a single OCR box. Recheck only its label."""
    if getattr(image, "shape", ())[:2] != (720, 1280):
        return None
    buttons = [e for e in entries if 880 <= e["center_x"] < 1240 and 594 <= e["center_y"] < 700]
    if len(buttons) != 1 or clean_text(buttons[0]["text"]) != "企卖出":
        return None
    merged = buttons[0]
    if (not trusted_entry(merged, min_score=.7) or merged.get("score") is None
            or not 990 <= merged.get("x", 0) <= 1020 or not 82 <= merged.get("w", 0) <= 116
            or not 1090 <= merged["x"] + merged["w"] <= 1115
            or not 635 <= merged["center_y"] <= 660):
        return None
    # A cropped label must not turn a prompt, a purchase or an unrelated
    # suffix into a sale, even if the other candidate has a low score.
    if _manual_two_city_texts_contain(texts, ["预计买入", "买入总价", "取消卖出", "是否确认", "重新交易", "结算报告"]):
        return None
    trusted = verified_exchange_entries(entries)
    if not (any(clean_text(e["text"]) == "预计卖出" and 865 <= e["center_x"] < 1000
                and 78 <= e["center_y"] <= 140 for e in trusted)
            and any(clean_text(e["text"]).startswith("卖出总价") and 860 <= e["center_x"] < 1030
                    and 565 <= e["center_y"] < 601 for e in trusted)):
        return None
    hit, labels, _ = _manual_two_city_ocr_entries_from_image(
        context, "ManualTwoCityCheckoutSellButtonLabel", r".+", image,
        roi=[1046, 627, 61, 42], include_score=True,
    )
    if not hit or len(labels) != 1:
        return None
    label = labels[0]
    if (clean_text(label["text"]) == "卖出" and label.get("score") is not None
            and trusted_entry(label, min_score=.90) and 1062 <= label["center_x"] <= 1090
            and 635 <= label["center_y"] <= 660):
        return int(label["center_x"]), int(label["center_y"])
    return None


def _manual_two_city_check_sell_screen(entries: list[dict[str, Any]], texts: list[str]) -> None:
    if checkout_overlay(texts) or _manual_two_city_book_overlay(entries):
        raise ValueError("卖出页存在弹窗，不能确认交易按钮")
    location = [e["text"] for e in entries if 150 <= e["center_x"] <= 335 and 585 <= e["center_y"] <= 635]
    expected = normalize_city_name(_manual_two_city_state().get("current_city") or "")
    if location and expected and _manual_two_city_detect_current_city(
        location, _manual_two_city_legs(), when_absent=expected,
    ) != expected:
        raise ValueError(f"卖出页地点与当前城市 {expected} 不符，保留货物")


def _manual_two_city_trade_preview(
    context: Context, side: str, *, full_frame: bool = False,
    frame: tuple[bool, list[dict[str, Any]], list[str]] | None = None,
    snapshot: Any = None,
) -> dict[str, Any]:
    buying = side == "buy"
    snapshots = []
    _, observed, texts = frame or _manual_two_city_ocr_entries(
        context, f"ManualTwoCityCheckout{side.title()}" + ("Full" if full_frame else ""), r".+",
        roi=None if full_frame else [850, 78, 420, 625], include_score=True, snapshots=snapshots,
    )
    entries = verified_exchange_entries(observed)
    image = snapshots[0] if snapshots else None
    source = snapshot if snapshot is not None else image
    controls = {"买入", "全部买入"} if buying else {"卖出", "出售", "确认卖出", "确认出售"}
    targets = [
        (int(item["center_x"]), int(item["center_y"])) for item in entries
        if 880 <= item["center_x"] < 1240 and 594 <= item["center_y"] < 700
        and clean_text(item["text"]).strip("!！") in controls
    ]
    # On the 720p buy page OCR sometimes merges the trolley icon with 买入.
    # Require both headings and a single icon+label box within the actual
    # button. Do not accept a substring such as 取消买入 or an arbitrary icon.
    if not targets and buying:
        verified_texts = _verified_texts(entries)
        if (any("买入总价" in t for t in verified_texts) and "预计买入" in verified_texts
                and not _manual_two_city_texts_contain(verified_texts, SELL_PAGE_READY_TEXTS)):
            targets = [
                (int(item["center_x"]), int(item["center_y"])) for item in entries
                if 1020 <= item["center_x"] <= 1095 and 631 <= item["center_y"] <= 668
                and clean_text(item["text"]) == "兴买入"
            ]
    if not targets and not buying:
        label = _manual_two_city_sell_button_label(context, source, observed, texts)
        if label:
            targets = [label]
    if len(targets) != 1 or (buying and checkout_overlay(texts)):
        raise ValueError("当前页面无法唯一确认交易按钮")
    if not buying:
        _manual_two_city_check_sell_screen(entries, texts)
        # The price crop omits the station and the left button of a modal.
        # Read that part of this exact screenshot, never a different cart.
        if not full_frame and frame is None and image is not None:
            _, left, labels = _manual_two_city_ocr_entries_from_image(
                context, "ManualTwoCityCheckoutSellLocation", r".+", image,
                roi=[140, 300, 710, 350], include_score=True,
            )
            _manual_two_city_check_sell_screen(verified_exchange_entries(left), labels)
    # The right hand cart remains in place during haggling. Read all values
    # from one fresh frame so a retry cannot mix quantities from old quotes.
    row = sorted((e for e in entries if in_exchange_cargo_row(e)),
                 key=lambda e: e["center_x"])
    fragments = cart_parts(row)
    if cart_row_conflict(fragments, buying=buying):
        raise ValueError("交易载货量读数冲突，停止提交")
    # OCR can split "2+446 / 1170" into two boxes, or misread the slash as a separate "1".
    if (len(fragments) in {2, 3} and re.fullmatch(r"\d{1,4}[+-]\d{1,4}", fragments[0])
            and re.fullmatch(r"\d{3,4}", fragments[-1]) and (len(fragments) == 2 or fragments[1] in {"1", "/"})):
        raw = fragments[0] + "/" + fragments[-1]
    else:
        raw = "".join(fragments)
    raw = normalize_ratio(raw).replace("/.", "/")
    overlap = (len(fragments) == 2 and re.fullmatch(r"\d{1,4}[+-]\d{1,4}", fragments[0])
               and re.fullmatch(r"\d1\d{3,4}", fragments[1]))
    if "/" not in raw:
        state = _manual_two_city_state()
        reference = ((state.get("buy_selection_verified_cargo_load") or state.get("buy_selection_initial_cargo_load"))
                     if buying else (
            state.get("sell_page_cargo") or state.get("pre_buy_cleanup_cargo")
            or (state.get("last_verified_purchase") or {}).get("cargo_load")
        ))
        capacity = _manual_two_city_cargo_capacity(reference)
        if (capacity and raw.endswith("1" + str(capacity))
                and (not overlap or fragments[1] == "1" + str(capacity))):
            # Use the verified capacity to disambiguate OCR 0+547 11170
            # and 471-471 1 1170 without guessing a new quantity.
            raw = raw[:-len(str(capacity)) - 1] + "/" + str(capacity)
    split_suffix = has_split_suffix(fragments)
    if split_suffix:
        # On both buy and sell screens two boxes can claim the same digit.
        # Never fall through to a combined number or an inferred separator.
        cart = None
        state = _manual_two_city_state()
        reference = (state.get("buy_selection_verified_cargo_load") if buying else
                     state.get("sell_page_cargo") or state.get("pre_buy_cleanup_cargo")) or {}
        before = (state.get("buy_selection_initial_cargo_load") or {}) if buying else reference
        raw_row = sorted((e for e in observed if in_exchange_cargo_row(e)), key=lambda e: e["center_x"])
        candidate = overlapping_cart(
            raw_row, source, buying=buying, initial=before.get("used"),
            capacity=reference.get("capacity"), selected=reference.get("used"),
        )
        if (candidate and before.get("capacity") == candidate[2] and not _is_stopping(context)
                and not state.get("initial_transfer_pending")):
            hit, probe, _ = _manual_two_city_ocr_entries_from_image(
                context, f"ManualTwoCityCheckout{side.title()}CargoProbe", r".+", source,
                roi=BUY_PAGE_CARGO_LOAD_PROBE_ROI, include_score=True,
            )
            if hit and not _is_stopping(context) and confirm_cart_probe(
                sorted(probe, key=lambda e: e["center_x"]), candidate, buying=buying,
            ):
                cart = candidate
    else:
        cart = parse_cart(raw, buying=buying)
    if not cart and not split_suffix and (overlap or (buying and "+" in raw)) and frame is None:
        # Compare the entire left side and separator with pixels from this
        # frame. Do not infer a purchase from planned stock or a trimmed digit.
        state = _manual_two_city_state()
        reference = (state.get("buy_selection_verified_cargo_load") if buying else
                     state.get("sell_page_cargo") or state.get("pre_buy_cleanup_cargo"))
        capacity = _manual_two_city_cargo_capacity(reference)
        if (buying and overlap and state.get("initial_transfer_pending") and not reference
                and getattr(image, "shape", ())[:2] == (720, 1280)):
            cart = _manual_two_city_transfer_overlap(
                context, image, fragments, state.get("buy_selection_initial_cargo_load") or {},
            )
        elif capacity and getattr(image, "shape", ())[:2] == (720, 1280):
            left = ""
            if overlap and fragments[1][1:] == f"1{capacity}":
                left = fragments[0]
            elif buying and raw.endswith(f"1/{capacity}"):
                initial = (state.get("buy_selection_initial_cargo_load") or {}).get("used")
                if initial is not None:
                    proposed = f"{initial}+{reference['used'] - initial}"
                    if raw == f"{proposed}1/{capacity}":
                        left = proposed
            if left and matches_numeric_strip(image[382:410, 1095:1206], left + "/"):
                cart = parse_cart(f"{left}/{capacity}", buying=buying)
    if not cart and not split_suffix and frame is None and row and ("+" if buying else "-") in raw:
        # Re-read the value as one line on the same snapshot. A new
        # screenshot here would mix the buttons and price of different carts.
        state = _manual_two_city_state()
        reference = (state.get("buy_selection_verified_cargo_load") if buying else
                     state.get("sell_page_cargo") or state.get("pre_buy_cleanup_cargo"))
        if reference and getattr(image, "shape", ())[:2] == (720, 1280):
            detail = _manual_two_city_ocr_detail_from_image(
                context, f"ManualTwoCityCheckout{side.title()}Load", r".+", image,
                roi=[1095, 381, 158, 30], only_rec=True,
            )
            reread = _ocr_entries_from_detail(detail, include_score=True)
            independent = (parse_cart(reread[0]["text"], buying=buying)
                           if len(reread) == 1 and trusted_entry(reread[0], min_score=.7) else None)
            if independent:
                base, change, cap = independent
                initial = (state.get("buy_selection_initial_cargo_load") or {}).get("used")
                if (cap == reference.get("capacity") and
                        ((buying and initial == base and base + change == reference.get("used"))
                         or (not buying and base == reference.get("used") and raw.startswith(f"{base}-{change}")))):
                    cart = independent
    load = None
    if cart:
        initial, delta, capacity = cart
        load = {"initial": initial, "delta": delta, "capacity": capacity}
    elif buying and "+" not in raw and "-" not in raw:
        if _manual_two_city_state().get("initial_transfer_pending"):
            pair = unique_value(_manual_two_city_initial_load_candidates(row))
            if pair and 0 < pair[0] <= pair[1]:
                load = {"initial": 0, "delta": pair[0], "capacity": pair[1]}
        else:
            cargo = _manual_two_city_parse_buy_page_cargo_load(row, roi=[1100, 370, 170, 60])
            if cargo and 0 < cargo["used"] <= cargo["capacity"]:
                load = {"initial": 0, "delta": cargo["used"], "capacity": cargo["capacity"]}
    cart_controls = {clean_text(e["text"]) for e in entries
                     if 1100 <= e["center_x"] < 1260 and 80 <= e["center_y"] < 145}
    top = 532 if buying else 565
    total, needs_check = checkout_amount(observed, top, image=source)
    if needs_check:
        if source is None:
            raise ValueError("缺少同帧图像，无法复核交易总价")
        hit, local, _ = _manual_two_city_ocr_entries_from_image(
            context, "ManualTwoCityCheckoutTotalRow", r".+", source,
            roi=[1135, top - 2, 136, 35], include_score=True,
        )
        if not hit or checkout_amount(local, top, image=source, row_recheck=True) != (total, False):
            raise ValueError("同帧复核交易总价不一致")
    tax_rate = exchange_tax_rate(observed)
    preview = {
        "side": side, "target": targets[0], "load": load,
        "total": total,
        "profit": None if buying else checkout_amount(observed, 532, profit=True)[0],
        "tax_rate_bp": None if tax_rate is None else round(tax_rate * 10000),
        "selected": "全部取消" in cart_controls and not cart_controls.intersection({"全部买入", *SELL_ALL_TEXTS}),
    }
    if not buying and full_frame and preview["selected"] and load and (preview["profit"] or 0) > 0:
        previous = _manual_two_city_state().get("trade_preview") or {}
        # A full-screen pass can read a leading digit next to the coin
        # (896218 -> 1896218). Check the original checkout region on this
        # exact frame. Never strip digits or carry profit across repricing.
        if (source is not None and previous.get("side") == "sell" and previous.get("dispatched")
                and previous.get("selected") and previous.get("load") == load
                and preview["total"] and previous.get("total") == preview["total"]
                and previous.get("tax_rate_bp") == preview["tax_rate_bp"]
                and (previous.get("profit") or 0) > 0 and previous["profit"] != preview["profit"]):
            local = _manual_two_city_ocr_entries_from_image(
                context, "ManualTwoCityRecheckSaleProfit", r".+", source,
                roi=[850, 78, 420, 625], include_score=True,
            )
            if not local[0]:
                raise ValueError("未能复核同一卖单的利润")
            check = _manual_two_city_trade_preview(context, "sell", frame=local, snapshot=source)
            if (check["profit"] != previous["profit"]
                    or any(check[k] != preview[k] for k in ("selected", "load", "total", "tax_rate_bp"))):
                raise ValueError("同一卖单的利润或选中货物复核不一致")
            preview["profit"] = check["profit"]
    # A cropped OCR pass can duplicate the last digit across overlapping
    # boxes ("1021-1019", "911170") or invent one ("800-798", "311170").
    # Require a complete, independently recognized cart at the same price.
    # Only the initial live crop may acquire another frame. An injected
    # same-frame verification must never re-enter full-screen recovery.
    if (frame is None and not buying and not full_frame and load is None and preview["selected"]
            and len(fragments) == 2 and re.fullmatch(r"\d{1,4}-\d{1,4}", fragments[0])
            and re.fullmatch(r"\d1\d{3,4}", fragments[1])):
        fresh = _manual_two_city_trade_preview(context, side, full_frame=True)
        reread = fresh["load"]
        if (reread and f'{reread["initial"]}-{reread["delta"]}' == fragments[0]
                and fragments[1][1:] == "1" + str(reread["capacity"])
                and all(fresh[k] == preview[k] for k in ("total", "profit", "selected"))):
            return fresh
    return preview


def _manual_two_city_reprice_cart(state: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any] | None:
    """Refresh the locked route without consuming books or resetting the existing selection."""
    leg = _manual_two_city_active_leg()
    loads = _manual_two_city_selected_buy_actual_loads(state)
    if not loads or loads != previous.get("goods") or set(loads) != set(state.get("selected_buy_goods") or []):
        raise ValueError("无法确认原购物车商品及逐项数量")
    try:
        market, offers = quote_trade_cart(
            uid=str((state.get("result") or {}).get("uid") or state.get("uid") or ""),
            buy_city=leg["buy_city"], sell_city=leg["sell_city"],
            bargain_percent=state.get("buy_page_final_bargain", _manual_two_city_buy_bargain_percent(leg)),
            raise_percent=_manual_two_city_sell_raise_percent(leg),
        )
    except (TradeMarketUnavailable, TimeoutError, ConnectionError):
        return None
    if not _manual_two_city_market_current(market):
        return None
    projection = _manual_two_city_price_selected_loads({"purchase_candidates": offers}, loads, include_losses=True)
    if projection is None:
        return None
    return {**projection, "market_time": market["refresh_time"], "market": market}


def _manual_two_city_refresh_sell_cart(
    context: Context, previous: dict[str, Any], *,
    selected_frame: tuple[bool, list[dict[str, Any]], list[str]] | None = None,
    selected_snapshot: Any = None,
) -> None:
    """Rebuild a rejected sell cart without leaving the page or losing the negotiated raise.

    The game only refreshes prices for goods still on the left. Fully
    selected goods keep their old prices until the whole cart is cleared.
    The top-right control toggles the cart. Never tap the lower submit button here.
    """
    load = previous.get("load")
    if not load or not previous.get("selected") or previous.get("retried") or not previous.get("dispatched"):
        raise ValueError("无法核实此前提交的卖单")
    for clear, label in ((True, "Cancel"), (False, "Select")):
        for attempt in range(3):
            if clear and attempt == 0 and selected_frame is not None:
                frame = selected_frame
                snapshot = selected_snapshot
            else:
                snapshots = []
                frame = _manual_two_city_raw_exchange_frame(
                    context, f"ManualTwoCityRefreshSell{label}{attempt}", snapshots=snapshots,
                )
                snapshot = snapshots[0] if snapshots else None
            hit, observed, texts = frame
            entries = verified_exchange_entries(observed)
            _manual_two_city_check_sell_screen(entries, texts)
            wallet = _manual_two_city_sell_wallet(observed)
            if previous.get("wallet_before") is not None:
                if wallet is None:
                    continue
                if wallet != previous["wallet_before"]:
                    raise ValueError("重选时余额已有变化")
            buttons = [e for e in entries if 1100 <= e["center_x"] < 1260 and 80 <= e["center_y"] < 145]
            if not clear and any("取消" in clean_text(e["text"]) for e in buttons):
                continue
            controls = [(int(e["center_x"]), int(e["center_y"])) for e in buttons
                        if clean_text(e["text"]) in (["全部取消"] if clear else SELL_ALL_TEXTS)]
            if not hit or len(controls) != 1 or not _manual_two_city_texts_contain(
                _verified_texts(entries), ["预计卖出", "卖出总价", "抬价幅度"],
            ):
                continue
            if clear:
                try:
                    cart = _manual_two_city_trade_preview(context, "sell", full_frame=True, frame=frame, snapshot=snapshot)
                except ValueError:
                    continue
                if not cart.get("selected") or cart.get("load") != load:
                    continue
            else:
                cargo = _manual_two_city_sell_inventory(entries, load["capacity"])
                if cargo != {"used": load["initial"], "capacity": load["capacity"]}:
                    continue
            _manual_two_city_click(context, controls[0], 0.55)
            break
        else:
            raise ValueError("不能确认原卖单货物及重选按钮，未再次提交")
    _append_user_log(
        _manual_two_city_current_task_entry(_manual_two_city_state()),
        "卖出页已取消并重新全选，保留抬价，按更新后的商品价格复核。", event="manual_two_city_sell_cart_refreshed",
    )


def _manual_two_city_estimate_sale_margin(previous: dict[str, Any], total: int) -> int:
    # The profit row is before tax, while the total is after tax. Recover
    # the cost of these same goods before comparing a refreshed net quote.
    profit, rate = previous.get("profit"), previous.get("tax_rate_bp")
    if not profit or profit <= 0 or rate is None or not 0 <= rate <= 10000:
        raise ValueError("无法核对原卖单利润及税率")
    tax = (profit * rate + 5000) // 10000
    cost = previous["total"] + tax - profit
    if cost < 0:
        raise ValueError("原卖单利润与税后总价不符")
    return total - cost


def _manual_two_city_validate_retry(
    previous: dict[str, Any], current: dict[str, Any], projection: dict[str, Any] | None,
) -> None:
    if (previous.get("side") != current["side"] or previous.get("retried")
            or not current.get("selected") or not previous.get("selected")
            or not current.get("load") or current["load"] != previous.get("load")
            or (current.get("total") or 0) <= 0 or (previous.get("total") or 0) <= 0):
        raise ValueError("无法确认同一笔交易的原价、新价及选中数量")
    if checkout_total_is_suffix(current["total"], previous["total"]):
        raise ValueError("新报价仅为原购物车总价的尾数，无法确认首位金额")
    if current["side"] == "buy" and projection is not None:
        if projection["total"] != current["load"]["delta"]:
            raise ValueError("逐项重算数量与购物车不一致")
        if current["total"] >= projection["cost"] + projection["profit"]:
            raise ValueError("新报价下预计净收益不足")
    elif current["side"] == "sell":
        profit = current.get("profit")
        if profit is None:
            profit = _manual_two_city_estimate_sale_margin(previous, current["total"])
        if profit <= 0:
            raise ValueError("新卖价下没有正收益")


def _manual_two_city_validate_checkout_side(state: dict[str, Any], side: str) -> None:
    if side not in {"buy", "sell"} or side != _manual_two_city_trade_side(state):
        raise ValueError("交易方向与当前任务阶段不一致")
    leg = _manual_two_city_active_leg()
    if side == "sell" and state.get("pre_buy_cleanup"):
        expected = state.get("pre_buy_cleanup_city") or leg.get("buy_city")
    elif side == "buy" and state.get("initial_transfer_pending"):
        expected = state.get("initial_transfer_source_city")
        if not _manual_two_city_transfer_purchase_allowed(state, expected):
            raise ValueError("异地开局采购未开启或本城已排除，禁止付款")
    else:
        expected = leg.get(f"{side}_city")
    city = normalize_city_name(str(state.get("current_city") or "").strip())
    if not city or city != normalize_city_name(str(expected or "").strip()):
        raise ValueError(f"当前城市 {city or '未知'} 与本次交易城市 {expected or '未知'} 无法核对")


def _manual_two_city_validate_sale_load(state: dict[str, Any], load: dict[str, Any] | None) -> None:
    if not load or not 0 < load["delta"] <= load["initial"] or load["capacity"] <= 0:
        raise ValueError("无法确认卖出件数、原有货物和仓容，保留货物")
    cleanup = bool(state.get("pre_buy_cleanup"))
    purchase = state.get("last_verified_purchase") or {}
    # Journey loot can put a train over capacity. Verify the actual arrival
    # inventory separately instead of applying the buying limit to sales.
    if load["initial"] > load["capacity"] and not (
        state.get("sell_page_cargo") or (cleanup and state.get("pre_buy_cleanup_cargo"))
    ):
        raise ValueError("到站载量超过仓容，尚未独立核实到站货物")
    # The inventory can grow on the road. A freshly read sell page or an
    # immediate cleanup, however, must match exactly before submission.
    for reference in (state.get("sell_page_cargo"), state.get("pre_buy_cleanup_cargo") if cleanup else None):
        if reference and (load["initial"] != reference["used"] or load["capacity"] != reference["capacity"]):
            raise ValueError("卖出前货仓或仓容发生变化，保留货物")
    if not cleanup and purchase and not purchase.get("transfer"):
        loaded = purchase["cargo_load"]
        if load["capacity"] != loaded["capacity"] or load["initial"] < loaded["used"]:
            raise ValueError("到站货物少于发车时已核实的货物，或仓容不符，保留货物")
        # Do not require an empty hold. Old or picked-up local merchandise
        # cannot be sold here, but the current trade's purchased lots can.
        if load["delta"] < purchase["added"]:
            raise ValueError(f"仅选中 {load['delta']} 件，少于本段新购的 {purchase['added']} 件，保留货物")


def _confirmed_market_rejection(argv: Any) -> bool:
    """A toast outside the exchange or a conflicting dialog cannot release a pending order."""
    detail = getattr(argv, "reco_detail", None)
    if not getattr(detail, "hit", False):
        return False
    entries = _ocr_entries_from_detail(detail, include_score=True)
    notices = [e for e in entries if re.search(r"行情|价格.*(?:变动|变化)|重新交易", e["text"])]
    if len(notices) != 1 or any(
        clean_text(e["text"]) in {"确认", "确定", "取消", "支付"}
        or re.search(r"结算报告|网络不佳|是否", e["text"]) for e in entries
    ):
        return False
    item = notices[0]
    return bool(
        trusted_entry(item, min_score=.9)
        and 500 <= item["center_x"] <= 780 and 310 <= item["center_y"] <= 410
        and re.fullmatch(r"交易所行情已经发生变动[，,]?请重新交易[。！!]?", "".join(item["text"].split()))
    )


def _manual_two_city_can_reprice(order: dict[str, Any], side: str) -> bool:
    wallet = order.get("wallet_before")
    return bool(
        side in ("buy", "sell") and order.get("side") == side and order.get("dispatched") is True
        and not order.get("retried") and not order.get("transfer")
        and order.get("selected") and order.get("load") and (order.get("total") or 0) > 0
        and type(wallet) is int and wallet >= (order["total"] if side == "buy" else 0)
    )


def _manual_two_city_dispatch_checkout(
    context: Context, state: dict[str, Any], preview: dict[str, Any],
) -> None:
    # A positive pre-tax profit may exceed the net proceeds only if the
    # recorded tax makes up the difference. Never submit an implied negative cost.
    if preview["side"] == "sell" and (preview.get("profit") or 0) > preview["total"]:
        _manual_two_city_estimate_sale_margin(preview, preview["total"])
    _manual_two_city_require_input(context)
    if preview["side"] == "buy":
        usage = _manual_two_city_buy_book_usage(state)
        checkpoint = usage.get("checkpoint")
        if checkpoint or state.get("account_identity_confirmed"):
            journal = _manual_two_city_restock_journal(state, state.get("current_city") or "")
            if checkpoint:
                if preview.get("buy_leg") != usage["marker"] or preview.get("transfer"):
                    raise RestockError("进货书使用路段与本次买入不一致")
                checkpoint = journal.paying(checkpoint, retry=bool(preview.get("retried")))
                usage["checkpoint"] = checkpoint
                state["buy_book_usage_by_leg"][usage["marker"]] = usage
                state["buy_books_current_usage"] = usage
                preview["restock_id"] = checkpoint["id"]
            elif journal.check():
                raise RestockError("当前城市已有其他进货记录，请核对后再买入")
            _manual_two_city_require_input(context)
    state["trade_preview"] = preview
    _manual_two_city_click(context, preview["target"], 0)
    preview["dispatched"] = True


@AgentServer.custom_action("manual_two_city_business_submit_trade")
class ManualTwoCityBusinessSubmitTradeAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        params = _argv_param(argv)
        side, retry = params["side"], bool(params.get("retry"))
        previous = state.get("trade_preview") or {}
        try:
            if state.get("market_replan_failed") or state.get("transaction_verification_required") or _is_stopping(context):
                return False
            _manual_two_city_validate_checkout_side(state, side)
            after_timeout = bool(params.get("market_after_timeout"))
            if after_timeout:
                # A lost PC click and a subsequent explicit server rejection
                # are different events. Only the latter starts a new quote.
                if not (side == "sell" and retry and previous.get("side") == "sell"
                        and previous.get("retry_reason") == "not_applied" and previous.get("dispatched")
                        and previous.get("wallet_before") is not None and _confirmed_market_rejection(argv)):
                    raise ValueError("未能确认补点后的行情拒绝，未再次卖出")
                previous = dict(previous, retried=False)
                time.sleep(0.65)
            if retry and (not _manual_two_city_can_reprice(previous, side)
                          or not (after_timeout or previous.get("market_rejected") is True)):
                raise ValueError("无法核实拒单、原交易或原钱包余额，禁止补单")
            if retry and side == "buy" and (state.get("initial_transfer_pending")
                                              or previous["wallet_before"] != state.get("buy_page_wallet")
                                              or previous.get("buy_leg") != _manual_two_city_leg_run_marker(state)):
                raise ValueError("无法核对原买单的行程、钱包或逐项报价，停止补单")
            projection = None
            market = (state.get("result") or {}).get("market") or {}
            planned_buy = side == "buy" and not state.get("initial_transfer_pending")
            if side == "buy" and not _manual_two_city_check_destination(state):
                return False
            refreshed = planned_buy and (retry or not _manual_two_city_market_current(market))
            if refreshed:
                baseline = previous if retry else {
                    "goods": _manual_two_city_selected_buy_actual_loads(state),
                }
                projection = _manual_two_city_reprice_cart(state, baseline)
            if side == "sell" and retry:
                _manual_two_city_refresh_sell_cart(context, previous)
            # Keep the offer and button recognition immediately before the tap.
            wallet_before = _manual_two_city_read_sell_wallet(context) if side == "sell" else None
            if side == "buy" and retry:
                # A later stale or missing wallet cannot disprove an observed debit.
                if _manual_two_city_read_sell_wallet(context) != previous["wallet_before"]:
                    raise ValueError("无法确认原买单提交后钱包余额未变，不重复付款")
                if not projection or not _manual_two_city_market_current(projection.get("market") or {}):
                    raise ValueError("缺少完整有效的新行情，停止补单")
            if side == "sell" and retry:
                if wallet_before is None:
                    wallet_before = _manual_two_city_read_sell_wallet(context)
                if wallet_before != previous["wallet_before"]:
                    raise ValueError("重选后无法确认余额未变，保留货物")
            current = _manual_two_city_trade_preview(context, side)
            if not current["selected"]:
                raise ValueError("未能确认购物车仍有选中商品")
            if planned_buy and not refreshed and not _manual_two_city_market_current(market):
                # OCR can straddle a refresh boundary. Reprice once, then
                # read the button, quantities and total again after the fetch.
                expired = current
                projection = _manual_two_city_reprice_cart(state, {
                    "goods": _manual_two_city_selected_buy_actual_loads(state),
                })
                refreshed = True
                current = _manual_two_city_trade_preview(context, side)
                _manual_two_city_validate_retry(expired, current, projection)
            if side == "sell":
                if retry and current.get("profit") is None:
                    # Read a new, complete preview. Never splice a profit
                    # from one price into an order with another price.
                    fresh = _manual_two_city_trade_preview(context, side, full_frame=True)
                    if not fresh.get("selected") or fresh.get("load") != current.get("load"):
                        raise ValueError("复读卖出利润时选中货物发生变化")
                    if fresh.get("profit") is None and fresh.get("total") != current.get("total"):
                        raise ValueError("复读卖出利润时无法确认当前总价")
                    current = fresh
                profit = current.get("profit")
                if (profit is None and not retry) or (current.get("total") or 0) <= 0:
                    raise ValueError("无法确认税后卖出总价及利润，保留货物")
                if profit is not None and profit <= 0:
                    raise ValueError(f"卖出页显示利润 {profit:,}，无正收益，保留货物")
                _manual_two_city_validate_sale_load(state, current.get("load"))
            if side == "buy":
                current["wallet_before"] = state.get("buy_page_wallet")
                current["goods"] = _manual_two_city_selected_buy_actual_loads(state)
                current["buy_leg"] = _manual_two_city_leg_run_marker(state)
                if refreshed:
                    market = (projection or {}).get("market") or {}
                current["market_time"] = int(market.get("refresh_time") or 0)
                verified = state.get("buy_selection_verified_cargo_load")
                load = current.get("load")
                if state.get("initial_transfer_pending"):
                    current["transfer"] = True
                    if not load or (current.get("total") or 0) <= 0:
                        raise ValueError("未能核对异地开局选货数量或付款总价")
                    before = state.get("buy_selection_initial_cargo_load")
                    if not before or before.get("used") != load["initial"] or before.get("capacity") != load["capacity"]:
                        raise ValueError("异地开局全选前后原有载货量或货仓容量不一致")
                    state["buy_selection_verified_cargo_load"] = {
                        "used": load["initial"] + load["delta"], "capacity": load["capacity"],
                    }
                else:
                    if not verified:
                        raise ValueError("缺少选货复核记录")
                    initial = state.get("buy_selection_initial_cargo_load") or {}
                    if load and (load["initial"] + load["delta"] != verified["used"] or load["capacity"] != verified["capacity"]
                                 or (initial and load["initial"] != initial["used"])):
                        raise ValueError("当前购物车载货量与选货复核结果不符")
                    if not refreshed:
                        local_leg = _manual_two_city_apply_offer_prices(state, _manual_two_city_active_leg(), checkout=True)
                        projection = _manual_two_city_price_selected_loads(local_leg, current["goods"], include_losses=True)
                        if local_leg.get("buy_city") == state.get("buy_page_price_city"):
                            current["cart_unit_prices"] = {
                                item["name"]: item.get("buy_price")
                                for item in local_leg.get("purchase_candidates") or []
                                if item["name"] in (state.get("buy_page_prices") or {}) and item.get("sell_price")
                            }
                    if (not current["goods"] or any(n <= 0 for n in current["goods"].values())
                            or set(current["goods"]) != set(state.get("selected_buy_goods") or [])):
                        raise ValueError("无法逐项确认已选货物")
                    if not load:
                        raise ValueError("无法核实购物车载货量，未点击买入")
                    if load["delta"] != sum(current["goods"].values()):
                        raise ValueError("购物车新增载货量与逐项选货合计不符，未点击买入")
                    if (current.get("total") or 0) <= 0:
                        raise ValueError("无法确认含税实付金额，未点击买入")
                    if (_manual_two_city_buy_book_usage(state).get("previously_stocked")
                            and (not projection or not _manual_two_city_market_current(market))):
                        raise ValueError("上次进货后未完成买入，当前行情不能逐项核价，保留进货记录")
                    if checkout_total_is_suffix(current["total"], _manual_two_city_page_cost(state, current)):
                        raise ValueError("含税实付仅为本次进货页逐项成本的尾数，无法核实完整买价")
                    if projection is not None:
                        if checkout_total_is_suffix(current["total"], projection["cost"]):
                            raise ValueError("含税实付仅为逐项重算成本的尾数，无法核实完整买价")
                        receipts = projection["cost"] + projection["profit"]
                        net = receipts - current["total"]
                        if net <= 0:
                            raise ValueError(
                                f"含税实付 {current['total']:,}，预计税后卖出 {receipts:,}，预计净收益 {net:,}，停止买入"
                            )
                        _append_user_log(
                            MANUAL_TWO_CITY_TASK_ENTRY,
                            f"付款前复核，新增 {projection['total']} 件，含税实付 {current['total']:,}，预计税后卖出 {receipts:,}，"
                            f"预计净收益 {net:,}。",
                            event="manual_two_city_checkout_profit",
                            data={"projection": projection, "preview": current, "receipts": receipts, "net": net},
                        )
                    else:
                        _append_user_log(
                            MANUAL_TWO_CITY_TASK_ENTRY,
                            f"暂无完整有效行情，已核对原购物车 {load['delta']} 件，按交易所现价 {current['total']:,} 继续买入。",
                            level="warning", event="manual_two_city_checkout_without_quote",
                        )
                    state["buy_selection_rechecked_plan"] = projection
            if retry:
                _manual_two_city_validate_retry(previous, current, projection)
                if side == "sell" and current.get("profit") is None:
                    estimate = _manual_two_city_estimate_sale_margin(previous, current["total"])
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"卖出利润未读清，按原报价、毛利及税率反推同批货成本，估算税后收益 {estimate:,}。",
                        event="manual_two_city_retry_profit_estimate",
                    )
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"行情更新后已复核，数量 {current['load']['delta']}，原价 {previous['total']:,}，页面现价 {current['total']:,}，仅重试一次。",
                    event="manual_two_city_trade_repriced", data={"preview": current, "projection": projection},
                )
            current["retried"] = retry
            if retry:
                current["retry_reason"] = "market_rejected"
            if side == "sell":
                state.pop("sale_recovered_without_report", None)
                current["wallet_before"] = wallet_before
            if side == "buy" and retry:
                if (current["total"] > previous["wallet_before"]
                        or not _manual_two_city_market_current(projection["market"])):
                    raise ValueError("补单金额超过原余额或新行情已失效")
            _manual_two_city_dispatch_checkout(context, state, current)
            if side == "sell" and state.get("pre_buy_cleanup"):
                state["pre_buy_cleanup_preview"] = current
            return True
        except Exception as exc:
            return _manual_two_city_stop_checkout(state, f"交易复核失败，停止提交。{exc}")


@AgentServer.custom_action("manual_two_city_business_recheck_buy")
class ManualTwoCityBusinessRecheckBuyAction(CustomAction):
    """Only the first, ordinary buy can recover an unanswered button press."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        old = state.get("trade_preview") or {}
        if (state.get("market_replan_failed") or state.get("buy_cargo_verification_pending")
                or state.get("transaction_verification_required") or state.get("initial_transfer_pending")
                or old.get("side") != "buy" or old.get("transfer") or old.get("retried") is not False
                or old.get("retry_reason") or old.get("dispatched") is not True
                or not old.get("selected") or not old.get("load")
                or old.get("buy_leg") != _manual_two_city_leg_run_marker(state)
                or (state.get("last_buy_settlement") or {}).get("preview") is old):
            return False
        try:
            _manual_two_city_validate_checkout_side(state, "buy")
            before, load = old.get("wallet_before"), old["load"]
            initial = state.get("buy_selection_initial_cargo_load") or {}
            verified = state.get("buy_selection_verified_cargo_load") or {}
            projection = None
            for attempt in range(2):
                if attempt:
                    time.sleep(0.6)
                snapshots = []
                frame = _manual_two_city_raw_exchange_frame(
                    context, f"ManualTwoCityRecheckBuy{attempt}", snapshots=snapshots,
                )
                hit, observed, texts = frame
                entries = verified_exchange_entries(observed)
                if not hit:
                    raise ValueError("无法重新读取交易页")
                labels = _verified_texts(entries)
                if _manual_two_city_texts_contain(labels, ["买入结算报告"]):
                    return True  # The pipeline must still recognize and process the actual report.
                if (_manual_two_city_book_overlay(entries)
                        or _manual_two_city_texts_contain(texts, [
                            "确认", "确定", "支付", "是否", "结算报告", "重新交易", "全部买入", *SELL_PAGE_READY_TEXTS,
                        ]) or any(clean_text(t) == "取消" or re.search(r"(行情|价格).*(变动|变化)", clean_text(t))
                                  for t in texts)):
                    raise ValueError("交易页存在弹窗或购物车状态不明")
                location = [e["text"] for e in entries if 150 <= e["center_x"] <= 335 and 585 <= e["center_y"] <= 635]
                if (_manual_two_city_detect_current_city(location, _manual_two_city_legs()) != state.get("current_city")
                        or not _manual_two_city_texts_contain(labels, ["预计买入", "买入总价"])):
                    raise ValueError("不能确认仍在原城市买入页")
                if (before is None or before != state.get("buy_page_wallet") or before < (old.get("total") or 0)
                        or _manual_two_city_sell_wallet(observed) != before):
                    raise ValueError("无法确认付款前后钱包余额未变")
                # A bare used/capacity pair could describe an already paid load.
                # Require the explicit +delta in both fresh cart readings.
                if (initial.get("used") != load["initial"] or verified.get("used") != load["initial"] + load["delta"]
                        or initial.get("capacity") != load["capacity"] or verified.get("capacity") != load["capacity"]
                        or not any("+" in normalize_number(e["text"]) for e in entries
                                   if 376 <= e["center_y"] < 420 and 1100 < e["center_x"] < 1260)):
                    raise ValueError("无法核实原购物车载量")
                current = _manual_two_city_trade_preview(
                    context, "buy", full_frame=True, frame=frame, snapshot=snapshots[0] if snapshots else None,
                )
                _manual_two_city_validate_retry(old, current, projection)
                if (current["total"] != old["total"] or current["tax_rate_bp"] is None
                        or current["tax_rate_bp"] != old.get("tax_rate_bp")):
                    raise ValueError("购物车总价或税率已变化")
                if not attempt:
                    # Refresh the same goods without changing the selection.
                    # Do this between reads so the final frame follows the fetch.
                    if not _manual_two_city_check_destination(state):
                        return False
                    projection = _manual_two_city_reprice_cart(state, old)
            if (not projection or not _manual_two_city_market_current(projection.get("market") or {})
                    or old["buy_leg"] != _manual_two_city_leg_run_marker(state)
                    or _manual_two_city_selected_buy_actual_loads(state) != old.get("goods")
                    or projection.get("goods") != old.get("goods") or state.get("trade_preview") is not old):
                raise ValueError("无法确认原单商品或最新收益")
            retry = {**old, **current, "retried": True, "retry_reason": "not_applied", "dispatched": False,
                     "market_time": projection["market_time"]}
            _manual_two_city_dispatch_checkout(context, state, retry)
            state["buy_selection_rechecked_plan"] = projection
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"买入未生效，两次核对原城市、钱包、选中 {load['delta']} 件及总价 {retry['total']:,} 未变，"
                "按最新行情核对收益后补点一次，等待结算报告。",
                event="manual_two_city_buy_not_applied", data={"preview": retry, "projection": projection},
            )
            return True
        except Exception as exc:
            return _manual_two_city_stop_checkout(state, f"买入结果复核未通过，停止提交。{exc}")


@AgentServer.custom_action("manual_two_city_business_buy_report_ready")
class ManualTwoCityBusinessBuyReportReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        _manual_two_city_haggle_book_budget(state, "buy", settled=True)
        leg = _manual_two_city_active_leg()
        state["buy_cargo_verification_pending"] = True
        state.pop("last_buy_settlement", None)
        if state.get("initial_transfer_pending"):
            source = str(state.get("initial_transfer_source_city") or state.get("current_city") or "").strip()
            destination = str(state.get("initial_transfer_destination_city") or "").strip()
            required = _fatigue_int(state.get("initial_transfer_required_fatigue"), 0)
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"异地开局：{source or '当前城市'} 商品全买完成，准备前往最近端点 {destination or '-'}（安全需求 {required}）。",
                event="manual_two_city_initial_transfer_buy_report_ready",
                data={
                    "source": source,
                    "destination": destination,
                    "required": required,
                    "base_required": state.get("initial_transfer_base_required_fatigue"),
                    "safety_buffer": MANUAL_TWO_CITY_FATIGUE_SAFETY_BUFFER,
                    "texts": _ocr_texts(argv)[:40],
                },
            )
            _json_payload(
                "manual_two_city_business_buy_report_ready",
                {"ok": True, "initial_transfer": True, "source": source, "destination": destination, "required": required},
            )
            return True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"{leg.get('buy_city') or ''} 已看到买入报告，准备关闭报告并在路线图复核货仓。",
            event="manual_two_city_buy_report_ready",
            data={"leg": leg},
        )
        _json_payload("manual_two_city_business_buy_report_ready", {"ok": True, "leg": leg})
        return True


@AgentServer.custom_action("manual_two_city_business_close_buy_report")
class ManualTwoCityBusinessCloseBuyReportAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        try:
            closed, close_texts = _manual_two_city_close_settlement_report(
                context,
                probe_prefix="ManualTwoCityCloseBuyReport",
            )
        except Exception as exc:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"关闭买入结算报告失败：{type(exc).__name__}: {exc}",
                level="warning",
                event="manual_two_city_close_buy_report_failed",
                data={"leg": leg, "traceback": traceback.format_exc(limit=6)},
            )
            _json_payload("manual_two_city_business_close_buy_report", {"ok": False, "leg": leg, "error": str(exc)})
            return False
        if not closed:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "关闭买入结算报告：多次点击后仍检测到结算报告，继续后续流程并交给入口兜底处理。",
                level="warning",
                event="manual_two_city_close_buy_report_still_visible",
                data={"leg": leg, "texts": close_texts[:20]},
            )
        if state.get("initial_transfer_pending"):
            state["initial_transfer_pending"] = False
            state["initial_transfer_in_progress"] = True
            state["trade_phase"] = "transfer"
            destination = str(state.get("initial_transfer_destination_city") or "").strip()
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"异地开局：已关闭买入报告，准备返回主界面打开路线图前往 {destination or '-'}。",
                event="manual_two_city_initial_transfer_close_buy_report",
                data={
                    "source": state.get("initial_transfer_source_city"),
                    "destination": destination,
                    "required": state.get("initial_transfer_required_fatigue"),
                },
            )
            _json_payload(
                "manual_two_city_business_close_buy_report",
                {"ok": True, "initial_transfer": True, "destination": destination},
            )
            return True
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "已关闭买入结算报告，准备返回主界面打开路线图。",
            event="manual_two_city_close_buy_report",
            data={"leg": leg, "closed": closed},
        )
        _json_payload("manual_two_city_business_close_buy_report", {"ok": True, "leg": leg, "closed": closed})
        return True


def _manual_two_city_map_cargo(context: Context) -> tuple[dict[str, int] | None, list[str]]:
    # The top bar is visible on the route map. Restrict to its cargo number,
    # excluding fatigue, currency and station labels that also contain digits.
    seen: list[str] = []
    for i, roi in enumerate(([935, 8, 120, 48], [895, 0, 160, 64], [950, 11, 100, 40])):
        if i:
            time.sleep(0.45)
        snapshots = []
        _, entries, texts = _manual_two_city_ocr_entries(
            context, f"ManualTwoCityMapCargo{i+1:03d}", r".+", roi=roi, include_score=True,
            snapshots=snapshots,
        )
        seen.extend(texts)
        # The icon can appear as a non-numeric OCR box. Preserve weak and
        # conflicting numeric fragments until this whole frame is checked.
        field = [e for e in entries if re.search(r"[\d/／|｜丨∣Il⁄∕]", e["text"])]
        pair = read_fraction(field, min_score=.7, max_digits=4, allow_split=True, require_score=False).value
        if pair is None and len(snapshots) == 1:
            pair = _manual_two_city_reread_cargo_fraction(context, snapshots[0], field, route_map=True)
            if pair:
                seen.append(f"{pair[0]}/{pair[1]}")
        if pair and 100 <= pair[1] and pair[0] <= pair[1]:
            return {"used": pair[0], "capacity": pair[1]}, seen
    return None, seen


def _manual_two_city_departure_wallet(context: Context) -> int | None:
    # Reuse the lobby frame immediately before the map opened. The map
    # itself shows fatigue and cargo in the top bar, not the wallet.
    try:
        node = context.tasker.get_latest_node("ManualTwoCityBusinessOpenRouteMap")
        if not node or not node.completed:
            return None
        entries = _ocr_entries_from_detail(node.recognition, include_score=True)
    except Exception:
        return None
    return _manual_two_city_trade_amount(entries, 242, 675, 162, 34)


def _manual_two_city_buy_wallet_audit(report: dict[str, Any], after: int | None) -> dict[str, int]:
    """Compare observed balances to the receipt, never alter a charge or a quote."""
    preview = report.get("preview") or {}
    before, total = preview.get("wallet_before"), report.get("total")
    if before is None or after is None or not total or total != preview.get("total"):
        return {}
    audit = {"before": before, "after": after, "decrease": before - after, "receipt": total,
             "difference": before - after - total}
    prices, goods = preview.get("cart_unit_prices") or {}, preview.get("goods") or {}
    rate, tax = preview.get("tax_rate_bp"), report.get("tax")
    if (not goods or rate is None or tax is None
            or not all(isinstance(prices.get(k), int) and prices[k] > 0 and v > 0 for k, v in goods.items())):
        return audit
    lines = [prices[k] * v for k, v in goods.items()]
    if sum(lines) + tax == total and (sum(lines) * rate + 5000) // 10000 == tax:
        audit["itemized_estimate"] = sum(lines) + sum((n * rate + 5000) // 10000 for n in lines)
    return audit


@AgentServer.custom_action("manual_two_city_business_verify_cargo_after_buy")
class ManualTwoCityBusinessVerifyCargoAfterBuyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        on_map = _argv_param(argv).get("on_map")
        if on_map and not state.get("buy_cargo_verification_pending"):
            # The same map entry is also used when travelling without buying.
            return True
        verified = state.get("buy_selection_verified_cargo_load")
        if not verified:
            return _manual_two_city_stop_checkout(state, "缺少买入前的已选货仓记录，停止发车。")
        if on_map:
            cargo, texts = _manual_two_city_map_cargo(context)
        else:
            cargo, texts, _ = _manual_two_city_probe_buy_page_cargo_load_with_retry(
                context, "ManualTwoCityVerifyCargoAfterBuy", expected_capacity=verified["capacity"],
            )
        initial = state.get("buy_selection_initial_cargo_load") or {}
        initial_used = int(initial.get("used") or 0)
        added = int(verified["used"]) - initial_used
        passed = bool(cargo and cargo["capacity"] == verified["capacity"] and cargo["used"] == verified["used"] and added > 0)
        actual = f"{cargo['used']}/{cargo['capacity']}" if cargo else "未读到"
        message = (
            f"买入后货仓复核，原有 {initial_used}，新增 {added}，预计 {verified['used']}/{verified['capacity']}，"
            f"实读 {actual}。" + ("复核通过。" if passed else "未能确认一致，停止发车。")
        )
        data = {
            "initial_used": initial_used, "added": added, "verified_cargo": verified,
            "cargo_load": cargo, "cargo_load_source": "route_map" if on_map else "live_ocr", "texts": texts[:20],
        }
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY, message, level="info" if passed else "error",
            event="manual_two_city_post_buy_cargo_verified" if passed else "manual_two_city_post_buy_cargo_insufficient",
            data=data,
        )
        _json_payload("manual_two_city_business_verify_cargo_after_buy", {"ok": passed, **data})
        if not passed:
            return _manual_two_city_stop_checkout(state, message)
        usage = _manual_two_city_buy_book_usage(state)
        checkpoint = usage.get("checkpoint")
        if checkpoint:
            report = state.get("last_buy_settlement") or {}
            order = report.get("preview") or {}
            if (not state.get("buy_cargo_verification_pending") or order.get("side") != "buy"
                    or not order.get("dispatched") or order.get("restock_id") != checkpoint["id"]
                    or order.get("buy_leg") != usage["marker"]
                    or order.get("load") != dict(initial=initial_used, delta=added, capacity=verified["capacity"])
                    or bool(order.get("retried")) != (checkpoint["phase"] == "retrying")
                    or report.get("mismatches") or not report.get("total") or report["total"] != order.get("total")):
                return _manual_two_city_stop_checkout(state, "进货后的买入回执、金额或载货量未能核对，保留记录。")
            try:
                _manual_two_city_restock_journal(state, checkpoint["city"]).finish(checkpoint)
            except RestockError as exc:
                return _manual_two_city_stop_checkout(state, str(exc))
            usage.pop("checkpoint")
            state["buy_book_usage_by_leg"][usage["marker"]] = usage
            state.pop("buy_books_current_usage", None)
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"{checkpoint['city']} 进货后的买入回执与货仓已核对，已清除本次进货书记录。",
                event="manual_two_city_restock_settled",
            )
        state.pop("buy_cargo_verification_pending", None)
        departure = _manual_two_city_departure_wallet(context) if on_map else None
        audit = _manual_two_city_buy_wallet_audit(state.get("last_buy_settlement") or {}, departure)
        if audit:
            note = f"买入报告 {audit['receipt']:,}，买入页至发车前钱包减少 {audit['decrease']:,}，差额 {audit['difference']:+,}。"
            if audit["difference"] and audit.get("itemized_estimate") == audit["decrease"]:
                note += "差额与分商品分别取整计税相符。"
            _append_user_log(MANUAL_TWO_CITY_TASK_ENTRY, note, event="manual_two_city_buy_wallet", data=audit)
        state["last_verified_purchase"] = {
            **data, "projection": state.get("buy_selection_rechecked_plan"),
            "transfer": bool(state.get("initial_transfer_in_progress")),
            "departure_wallet": departure,
        }
        return True


def _manual_two_city_sell_inventory(
    entries: list[dict[str, Any]], capacity: int = 0,
) -> dict[str, int] | None:
    values = set()
    row = sorted((item for item in verified_exchange_entries(entries) if in_exchange_cargo_row(item)),
                 key=lambda item: item.get("center_x", item.get("x", 0)))
    fragments = [normalize_ratio(clean_text(item["text"])) for item in row]
    # Only join complete operands around a visible separator. Never append
    # a detached digit to a complete counter or infer stock from a cart.
    if len(fragments) in (2, 3) and capacity:
        joined = "".join(fragments)
        if (fragments[0].rstrip("/").isdigit() and fragments[-1].lstrip("/") == str(capacity)
                and re.fullmatch(r"\d{1,4}/" + str(capacity), joined)
                and (len(fragments) == 2 or fragments[1] == "/")):
            fragments = [joined]
    for raw in fragments:
        match = re.fullmatch(r"(\d{1,4})/\.?(\d{3,4})", raw)
        if match:
            values.add((int(match[1]), int(match[2])))
            continue
        if capacity:
            # A known map capacity distinguishes 1187/1170 from 118711170.
            compact = re.fullmatch(r"(\d{1,4})1\.?" + str(capacity), raw)
            if compact:
                values.add((int(compact[1]), capacity))
                continue
        if re.search(r"[0-9+-]", raw):
            return None
    if len(values) != 1:
        return None
    used, observed = values.pop()
    return {"used": used, "capacity": observed} if observed > 0 else None


def _manual_two_city_empty_sell_inventory(context: Context, capacity: int) -> dict[str, int] | None:
    """Read the hold independently of the cart, after clearing a partial sale."""
    for attempt in range(2):
        hit, entries, texts = _manual_two_city_exchange_frame(context, f"ManualTwoCitySellEmptyHold{attempt}")
        if not hit or _manual_two_city_texts_contain(texts, ["结算报告", "是否确认", *BUY_PAGE_READY_TEXTS]):
            continue
        controls = [clean_text(e["text"]) for e in entries
                    if 1100 <= e["center_x"] < 1260 and 80 <= e["center_y"] < 145]
        if (not any(text in SELL_ALL_TEXTS for text in controls)
                or _manual_two_city_texts_contain(texts, ["全部取消"])
                or not _manual_two_city_texts_contain(_verified_texts(entries), ["预计卖出", "卖出总价", "抬价幅度"])):
            continue
        inventory = _manual_two_city_sell_inventory(entries, capacity)
        if inventory and inventory["used"]:
            return inventory
    return None


def _manual_two_city_cleanup_city_matches(state: dict[str, Any], entries: list[dict[str, Any]]) -> bool:
    expected = state.get("pre_buy_cleanup_city")
    location = [e["text"] for e in entries if 150 <= e["center_x"] <= 335 and 585 <= e["center_y"] <= 635]
    return bool(expected) and _manual_two_city_detect_current_city(
        location, _manual_two_city_legs(), when_absent=expected,
    ) == expected


@AgentServer.custom_action("manual_two_city_business_sell_page_ready")
class ManualTwoCityBusinessSellPageReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        texts = _ocr_texts(argv)
        if _manual_two_city_texts_contain(texts, BUY_PAGE_READY_TEXTS):
            return False
        state = _manual_two_city_state()
        if _manual_two_city_trade_side(state) != "sell":
            return _manual_two_city_stop_checkout(state, "当前任务不在卖出阶段，保留已打开的卖出页及已有选择。")
        if state.get("pre_buy_cleanup"):
            entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), verified=True)
            if not _manual_two_city_texts_contain(_verified_texts(entries), SELL_PAGE_READY_TEXTS):
                return _manual_two_city_stop_checkout(state, "尚未确认清仓卖出页，停止交易。")
            if not _manual_two_city_cleanup_city_matches(state, entries):
                return _manual_two_city_stop_checkout(state, "清仓卖出页城市与原买入城市不一致，停止交易。")
        if _manual_two_city_texts_contain(texts, ["当前货舱中没有交易品", "当前货仓中没有交易品"]):
            if not state.get("pre_buy_cleanup"):
                return _manual_two_city_stop_checkout(state, "当前货舱没有交易品，停止卖出，不重试全选。")
        state.pop("sell_page_cargo", None)
        purchase = state.get("last_verified_purchase") or {}
        departure = purchase.get("departure_wallet")
        if departure is not None and not state.get("pre_buy_cleanup") and "arrival_wallet" not in purchase:
            arrival = _manual_two_city_sell_wallet(
                _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True),
            )
            purchase["arrival_wallet"] = arrival
            if arrival is not None:
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"发车前至到站首次进入卖出页钱包变化 {arrival - departure:+,}，单独记录，不计入交易结算。",
                    event="manual_two_city_travel_wallet",
                    data={"before": departure, "after": arrival, "change": arrival - departure},
                )
        reference = state.get("pre_buy_cleanup_cargo") if state.get("pre_buy_cleanup") else purchase.get("cargo_load")
        if not _manual_two_city_texts_contain(texts, ["全部取消"]):
            inventory = _manual_two_city_sell_inventory(
                _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True),
                _manual_two_city_cargo_capacity(reference),
            )
            if inventory and inventory["used"]:
                state["sell_page_cargo"] = inventory
        leg = _manual_two_city_active_leg()
        cleared, clear_texts = _manual_two_city_clear_top_all_sell_selection(
            context,
            "ManualTwoCitySellPageReadyClearStaleSelection",
        )
        if not cleared:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "卖出页恢复：未能确认已有选货已清空，准备重新进入卖出页后再全选。",
                level="error",
                event="manual_two_city_sell_page_stale_selection_clear_failed",
                data={"leg": leg, "texts": clear_texts[:20]},
            )
            _json_payload(
                "manual_two_city_business_sell_page_ready",
                {"ok": False, "reason": "stale_selection_clear_failed", "texts": clear_texts[:20]},
            )
            return False
        # On entry an outstanding menu click can select a row. The initial
        # "1238-1/1170" is not evidence of an unselected hold. Recover that
        # evidence before select-all, never from the final sale preview.
        if reference and "sell_page_cargo" not in state:
            inventory = _manual_two_city_empty_sell_inventory(context, _manual_two_city_cargo_capacity(reference))
            if inventory:
                state["sell_page_cargo"] = inventory
                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"全选卖出前复核到站载货量 {inventory['used']}/{inventory['capacity']}。",
                    event="manual_two_city_sell_inventory_recovered", data=inventory,
                )
        if _manual_two_city_texts_contain(clear_texts, ["全部取消"]):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "卖出页恢复：已清空已有选货，准备重新全选货仓商品。",
                level="warning",
                event="manual_two_city_sell_page_stale_selection_cleared",
                data={"leg": leg, "texts": clear_texts[:20]},
            )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            (
                f"卖出页：当前执行 {leg.get('buy_city') or '-'} -> {leg.get('sell_city') or '-'}，"
                "准备全选货仓商品。"
            ),
            event="manual_two_city_sell_page_ready",
            data={
                "active_leg_index": _manual_two_city_state().get("active_leg_index"),
                "leg": leg,
                "texts": texts[:40],
            },
        )
        _json_payload("manual_two_city_business_sell_page_ready", {"ok": True, "leg": leg})
        return True


@AgentServer.custom_action("manual_two_city_business_apply_sell_haggle")
class ManualTwoCityBusinessApplySellHaggleAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        use_haggle_book = _manual_two_city_bool(state.get("use_haggle_book"), False)
        cleanup = bool(state.get("pre_buy_cleanup"))
        if cleanup:
            target_percent = _manual_two_city_haggle_count(state.get("pre_buy_cleanup_raise_percent"))
        else:
            target_percent = _manual_two_city_sell_raise_percent(leg)
        if target_percent <= 0:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    "买入前清仓：货仓残留未超过 50%，不抬价直接卖出。"
                    if cleanup
                    else f"抬价：{leg.get('sell_city') or '当前城市'} 本段无需抬价。"
                ),
                event="manual_two_city_sell_haggle_skipped",
                data={"leg": leg, "pre_buy_cleanup": cleanup, "cargo_load": state.get("pre_buy_cleanup_cargo")},
            )
            _json_payload("manual_two_city_business_apply_sell_haggle", {"ok": True, "target_percent": 0})
            return True

        book_budget = _manual_two_city_haggle_book_budget(state, "sell")
        try:
            click_count = 0
            haggle_books_used = book_budget["used"]
            current_percent: float | None = None
            final_percent: float | None = None
            stop_reason = ""
            start_time = time.perf_counter()
            while time.perf_counter() - start_time < HAGGLE_ACTION_TIMEOUT_SECONDS:
                # Only the immediate response to this iteration's request can
                # use its reservation. Never reconfirm after page recovery.
                can_request = (use_haggle_book and not book_budget.get("requested")
                               and haggle_books_used < HAGGLE_BOOK_MAX_USES_PER_TRADE)
                popup, current_percent = _manual_two_city_read_haggle_state(
                    context,
                    leg=leg,
                    target_percent=target_percent,
                    current_percent=current_percent,
                    click_count=click_count,
                    probe_name=f"ManualTwoCitySellHaggleBookBeforeRead{click_count + 1:03d}",
                    allow_confirm=can_request,
                    book_budget=book_budget,
                    deadline=start_time + HAGGLE_ACTION_TIMEOUT_SECONDS,
                )
                if popup.get("status") == "confirmed":
                    haggle_books_used = max(haggle_books_used + 1, book_budget["used"])
                    book_budget["used"] = haggle_books_used
                    continue
                haggle_books_used = book_budget["used"]
                if popup.get("status") in {"skipped", "unavailable", "confirm_failed"}:
                    if popup.get("status") == "skipped":
                        stop_reason = "book_disabled" if not use_haggle_book else "book_limit_reached"
                    else:
                        stop_reason = str(popup.get("status") or "haggle_book_unavailable")
                    closed, close_texts = _manual_two_city_cancel_haggle_book_popup(
                        context,
                        f"ManualTwoCitySellHaggleBookStop{click_count + 1:03d}",
                    )
                    if not closed:
                        raise RuntimeError(f"cannot close sell haggle book popup: {close_texts[:12]}")
                    break

                _append_user_log(
                    MANUAL_TWO_CITY_TASK_ENTRY,
                    f"抬价：当前 {_manual_two_city_format_percent(current_percent)}%，目标 {target_percent}%。",
                    event="manual_two_city_sell_haggle_progress",
                    data={"current_percent": current_percent, "target_percent": target_percent, "click_count": click_count, "leg": leg},
                )
                if current_percent is not None and current_percent >= target_percent:
                    break

                stop_reason = _manual_two_city_click_haggle_button(
                    context, f"ManualTwoCitySellHaggleButton{click_count + 1:03d}",
                    current_percent, use_haggle_book, book_budget,
                )
                if stop_reason:
                    break
                click_count += 1

                popup = _manual_two_city_confirm_buy_haggle_book_popup(
                    context,
                    leg=leg,
                    target_percent=target_percent,
                    current_percent=current_percent,
                    click_count=click_count,
                    probe_name=f"ManualTwoCitySellHaggleBookAfterClick{click_count:03d}",
                    allow_confirm=can_request,
                    book_budget=book_budget,
                )
                if popup.get("status") == "confirmed":
                    haggle_books_used = max(haggle_books_used + 1, book_budget["used"])
                    book_budget["used"] = haggle_books_used
                    continue
                haggle_books_used = book_budget["used"]
                if popup.get("status") in {"skipped", "unavailable", "confirm_failed"}:
                    if popup.get("status") == "skipped":
                        stop_reason = "book_disabled" if not use_haggle_book else "book_limit_reached"
                    else:
                        stop_reason = str(popup.get("status") or "haggle_book_unavailable")
                    closed, close_texts = _manual_two_city_cancel_haggle_book_popup(
                        context,
                        f"ManualTwoCitySellHaggleBookStop{click_count:03d}",
                    )
                    if not closed:
                        raise RuntimeError(f"cannot close sell haggle book popup: {close_texts[:12]}")
                    break

                unavailable_hit, _, unavailable_texts = _manual_two_city_ocr_entries(
                    context,
                    f"ManualTwoCitySellHaggleUnavailable{click_count:03d}",
                    BUY_HAGGLE_UNAVAILABLE_TEXTS,
                )
                if unavailable_hit:
                    _append_user_log(
                        MANUAL_TWO_CITY_TASK_ENTRY,
                        f"抬价：识别到次数不足提示，但没有发现请求书确认弹窗，当前 {_manual_two_city_format_percent(current_percent)}%。",
                        level="warning",
                        event="manual_two_city_sell_haggle_unavailable_without_book_popup",
                        data={
                            "target_percent": target_percent,
                            "current_percent": current_percent,
                            "click_count": click_count,
                            "texts": unavailable_texts[:20],
                            "leg": leg,
                        },
                    )
                    stop_reason = "attempts_unavailable"
                    break

                time.sleep(0.35)
            else:
                stop_reason = "timeout"

            final_percent = _manual_two_city_read_buy_haggle_percent(context)
            if final_percent is None:
                final_percent = current_percent
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"抬价操作失败：{error}",
                level="error",
                event="manual_two_city_sell_haggle_failed",
                data={"leg": leg, "target_percent": target_percent, "traceback": traceback.format_exc(limit=6)},
            )
            _json_payload("manual_two_city_business_apply_sell_haggle_failed", {
                "ok": False, "error": error, "haggle_books_used": book_budget["used"],
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
            })
            if click_count or current_percent is not None or book_budget.get("requested"):
                return _manual_two_city_stop_checkout(state, "抬价结果未核实，停止交易并保留当前页面。")
            return False

        target_reached = final_percent is not None and final_percent >= target_percent
        if not target_reached:
            reason_label = {
                "book_disabled": "未开启再交涉请求书",
                "book_limit_reached": ("已预留请求书额度，等待结算" if book_budget.get("requested")
                                       else "本次请求书额度已用完"),
                "unavailable": "议价书不足",
                "confirm_failed": "议价书确认未生效",
                "attempts_unavailable": "议价次数不足",
                "timeout": "议价耗时较长",
            }.get(stop_reason, "未达到目标")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"抬价：{reason_label}，当前 {_manual_two_city_format_percent(final_percent)}%（目标 {target_percent}%），"
                    "将按当前结果继续卖出，避免退出交易所后议价效果清零。"
                ),
                level="warning",
                event="manual_two_city_sell_haggle_partial",
                data={
                    "target_percent": target_percent,
                    "final_percent": final_percent,
                    "click_count": click_count,
                    "haggle_books_used": haggle_books_used,
                    "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                    "use_haggle_book": use_haggle_book,
                    "stop_reason": stop_reason,
                    "leg": leg,
                },
            )
            _json_payload(
                "manual_two_city_business_apply_sell_haggle",
                {
                    "ok": True,
                    "target_reached": False,
                    "target_percent": target_percent,
                    "final_percent": final_percent,
                    "click_count": click_count,
                    "haggle_books_used": haggle_books_used,
                    "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                    "use_haggle_book": use_haggle_book,
                    "stop_reason": stop_reason,
                    "leg": leg,
                },
            )
            return True

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"抬价：已达到 {_manual_two_city_format_percent(final_percent if final_percent is not None else target_percent)}%（目标 {target_percent}%），继续全部卖出。",
            event="manual_two_city_sell_haggle_done",
            data={
                "target_percent": target_percent,
                "final_percent": final_percent,
                "click_count": click_count,
                "haggle_books_used": haggle_books_used,
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                "use_haggle_book": use_haggle_book,
                "leg": leg,
            },
        )
        _json_payload(
            "manual_two_city_business_apply_sell_haggle",
            {
                "ok": True,
                "target_reached": True,
                "target_percent": target_percent,
                "final_percent": final_percent,
                "click_count": click_count,
                "haggle_books_used": haggle_books_used,
                "haggle_books_reserved": int(bool(book_budget.get("requested"))),
                "use_haggle_book": use_haggle_book,
                "leg": leg,
            },
        )
        return True


def _manual_two_city_sell_wallet(entries: list[dict[str, Any]]) -> int | None:
    return _manual_two_city_trade_amount(entries, 1100, 10, 170, 36)


def _manual_two_city_read_sell_wallet(context: Context) -> int | None:
    # This optional baseline is used only if the normal settlement times out.
    if context is None:
        return None
    _, entries, _ = _manual_two_city_ocr_entries(
        context, "ManualTwoCityWalletBeforeSell", ".+", roi=[1090, 4, 188, 54], include_score=True,
    )
    return _manual_two_city_sell_wallet(entries)


@AgentServer.custom_recognition("manual_two_city_business_sale_already_settled")
class ManualTwoCityBusinessSaleAlreadySettledRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        done = bool(_manual_two_city_state().get("sale_recovered_without_report"))
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if done else None, detail={"ok": done})


@AgentServer.custom_action("manual_two_city_business_recheck_sale")
class ManualTwoCityBusinessRecheckSaleAction(CustomAction):
    """Recover a missing receipt without leaving the exchange or haggling again."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        old = state.get("trade_preview") or {}
        if old.get("side") != "sell" or not old.get("dispatched") or not old.get("load"):
            return False
        load = old["load"]
        before = old.get("wallet_before")
        try:
            _manual_two_city_validate_checkout_side(state, "sell")
            first_quote = None
            for attempt in range(2):
                if attempt:
                    time.sleep(0.6)
                snapshots = []
                frame = _manual_two_city_raw_exchange_frame(
                    context, f"ManualTwoCityRecheckSale{attempt}", snapshots=snapshots,
                )
                hit, observed, texts = frame
                entries = verified_exchange_entries(observed)
                if not hit:
                    return False
                verified = _verified_texts(entries)
                if _manual_two_city_texts_contain(verified, ["卖出结算报告", "出售结算报告"]):
                    return True  # Normal SellReportReady closes and records it.
                _manual_two_city_check_sell_screen(entries, texts)
                if before is None:
                    return False
                wallet = _manual_two_city_sell_wallet(observed)
                if wallet is None:
                    return False
                if wallet != before:
                    remaining = _manual_two_city_sell_inventory(entries, load["capacity"])
                    if (wallet - before != old["total"] or "全部取消" in verified
                            or not _manual_two_city_texts_contain(verified, ["全部卖出", "全部出售"])
                            or remaining != {"used": load["initial"] - load["delta"], "capacity": load["capacity"]}):
                        return False
                    # Both independent counters moved by the exact quoted values.
                    state["sale_recovered_without_report"] = True
                    state["last_sell_settlement"] = {
                        "side": "sell", "total": wallet - before, "tax": None, "profit": None,
                        "preview": state.pop("trade_preview"), "source": "wallet_and_inventory",
                    }
                    _manual_two_city_haggle_book_budget(state, "sell", settled=True)
                    _append_user_log(
                        _manual_two_city_current_task_entry(state),
                        f"未读到卖出报告，余额已增加 {wallet - before:,}，货仓已减少 {load['delta']}，继续下一段。",
                        event="manual_two_city_sale_recovered", data=state["last_sell_settlement"],
                    )
                    return True
                if old.get("retried") or (old.get("profit") or 0) <= 0:
                    return False
                current = _manual_two_city_trade_preview(
                    context, "sell", full_frame=True, frame=frame, snapshot=snapshots[0] if snapshots else None,
                )
                if not current.get("selected") or current.get("load") != load:
                    return False
                total, profit = current.get("total"), current.get("profit")
                if not total or not profit or profit <= 0 or total <= 0:
                    return False
                if first_quote is not None and first_quote != (total, profit):
                    return False
                first_quote = (total, profit)
                _manual_two_city_validate_sale_load(state, current["load"])
            # The receipt timeout and two independent full frames agree that
            # the original selection is untouched and no money was received.
            _manual_two_city_refresh_sell_cart(
                context, old, selected_frame=frame, selected_snapshot=snapshots[0] if snapshots else None,
            )
            snapshots = []
            fresh = _manual_two_city_raw_exchange_frame(context, "ManualTwoCityRecheckSaleFinal", snapshots=snapshots)
            if not fresh[0] or _manual_two_city_sell_wallet(fresh[1]) != before:
                return False
            current = _manual_two_city_trade_preview(
                context, "sell", full_frame=True, frame=fresh, snapshot=snapshots[0] if snapshots else None,
            )
            _manual_two_city_validate_retry(old, current, None)
            _manual_two_city_validate_sale_load(state, current["load"])
            if current.get("profit") is None:
                return False
            quote = f"刷新后报价 {current['total']:,}，利润 {current['profit']:,}"
            current.update(retried=True, retry_reason="not_applied", wallet_before=before)
            _manual_two_city_dispatch_checkout(context, state, current)
            if state.get("pre_buy_cleanup"):
                state["pre_buy_cleanup_preview"] = current
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"卖出未生效，连续两次核对余额、载量、选中 {load['delta']} 件未变，{quote}，补点一次卖出。",
                event="manual_two_city_sale_not_applied", data={"preview": current, "previous": old},
            )
            return True
        except (ValueError, RuntimeError) as exc:
            _append_user_log(
                _manual_two_city_current_task_entry(state), f"卖出结果复核未通过，{exc}",
                level="warning", event="manual_two_city_sale_recheck_failed",
            )
            return False


@AgentServer.custom_action("manual_two_city_business_sell_report_ready")
class ManualTwoCityBusinessSellReportReadyAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        entries = _ocr_entries_from_detail(getattr(argv, "reco_detail", None), include_score=True)
        # SellReportReady already matched a sale title. Reject contrary labels
        # in the OCR detail even if the pipeline also matched the right one.
        if not _settlement_side_matches(entries, "sell", allow_missing=True):
            entries = []
        rates = _settlement_tax_rates([e for e in entries if trusted_entry(e, min_score=.7)], 555)
        state["sell_report_first_read"] = {
            "preview": state.get("trade_preview"),
            "leg": _manual_two_city_leg_run_marker(state),
            "total": _manual_two_city_trade_amount(entries, 555, 528, 235, 37),
            "tax": _manual_two_city_trade_amount(entries, 555, 495, 235, 33, tax_row=True),
            "profit": _manual_two_city_trade_amount(entries, 975, 484, 170, 55),
            "tax_rate_bp": unique_value(rates),
            "tax_rate_conflict": len(rates) > 1,
            "trade_exp": _manual_two_city_trade_amount(entries, 835, 171, 123, 36),
            "rows": _sell_profit_rows(entries),
        }
        _manual_two_city_haggle_book_budget(state, "sell", settled=True)
        leg = _manual_two_city_active_leg()
        label = (f"{state.get('current_city') or '当前城市'} 买入前清仓" if state.get("pre_buy_cleanup")
                 else f"{leg.get('buy_city') or ''} -> {leg.get('sell_city') or ''}")
        _append_user_log(
            _manual_two_city_current_task_entry(state),
            f"{label} 已收到卖出结算报告，准备核实金额并关闭。",
            event="manual_two_city_sell_report_ready",
            data={"leg": leg, "pre_buy_cleanup": bool(state.get("pre_buy_cleanup")), "texts": _ocr_texts(argv)[:40]},
        )
        _json_payload("manual_two_city_business_sell_report_ready", {"ok": True, "leg": leg})
        return True


@AgentServer.custom_action("manual_two_city_business_close_sell_report")
class ManualTwoCityBusinessCloseSellReportAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        leg = _manual_two_city_active_leg()
        try:
            closed, close_texts = _manual_two_city_close_settlement_report(
                context,
                probe_prefix="ManualTwoCityCloseSellReport",
            )
        except Exception as exc:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"关闭卖出结算报告失败：{type(exc).__name__}: {exc}",
                level="warning",
                event="manual_two_city_close_sell_report_failed",
                data={"leg": leg, "traceback": traceback.format_exc(limit=6)},
            )
            _json_payload("manual_two_city_business_close_sell_report", {"ok": False, "leg": leg, "error": str(exc)})
            state = _manual_two_city_state()
            if state.get("pre_buy_cleanup"):
                return _manual_two_city_stop_checkout(state, "关闭清仓结算报告失败，停止后续买入。")
            return False
        if not closed:
            state = _manual_two_city_state()
            if state.get("pre_buy_cleanup"):
                return _manual_two_city_stop_checkout(state, "清仓结算报告尚未关闭，停止后续买入。")
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "关闭卖出结算报告：多次点击后仍检测到结算报告，继续后续流程并交给入口兜底处理。",
                level="warning",
                event="manual_two_city_close_sell_report_still_visible",
                data={"leg": leg, "texts": close_texts[:20]},
            )
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "已关闭卖出结算报告，准备判断是否进入下一段跑商。",
            event="manual_two_city_close_sell_report",
            data={"leg": leg, "closed": closed},
        )
        _json_payload("manual_two_city_business_close_sell_report", {"ok": True, "leg": leg, "closed": closed})
        return True


def _manual_two_city_cleanup_no_sale(context: Context, state: dict[str, Any]) -> bool:
    """A missed select-all tap alone says nothing about local merchandise."""
    if state.get("pre_buy_cleanup_preview") or state.get("current_city") != state.get("pre_buy_cleanup_city"):
        return False
    hit, entries, texts = _manual_two_city_exchange_frame(context, "ManualTwoCityCleanupNoSale")
    if not hit or _manual_two_city_texts_contain(texts, [*BUY_PAGE_READY_TEXTS, "全部取消", "结算报告", "是否确认"]):
        return False
    if not _manual_two_city_texts_contain(_verified_texts(entries), SELL_PAGE_READY_TEXTS):
        return False
    if not _manual_two_city_cleanup_city_matches(state, entries):
        return False
    cargo = state.get("pre_buy_cleanup_cargo") or {}
    inventory = _manual_two_city_sell_inventory(entries, _manual_two_city_cargo_capacity(cargo))
    if not inventory or inventory != {"used": cargo.get("used"), "capacity": cargo.get("capacity")}:
        return False
    return any(
        430 <= e["center_x"] <= 1100 and 125 <= e["center_y"] <= 570
        and re.fullmatch(
            r"(?:当前)?(?:货[仓舱]中?)?(?:没有|暂无|无)可(?:出?售|卖出|售卖)的?(?:交易品|商品|货物)"
            r"|(?:全部|所有)(?:交易品|商品|货物)均?(?:为|是)本地(?:交易品|商品|货物|货)(?:无法(?:出售|卖出))?",
            clean_text(e["text"]).strip("!！。"),
        ) for e in entries
    )


@AgentServer.custom_action("manual_two_city_business_sell_goods_missing")
class ManualTwoCityBusinessSellGoodsMissingAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        if state.get("pre_buy_cleanup"):
            if not _manual_two_city_cleanup_no_sale(context, state):
                return _manual_two_city_stop_checkout(state, "清仓全选未生效，未确认没有可卖商品，停止买入。")
            switched, switch_texts = _manual_two_city_cleanup_switch(context, selling=False)
            if not switched:
                return _manual_two_city_stop_checkout(state, "清仓无可卖商品，但未能确认切回买入页，停止选货。")
            cargo_load = state.pop("pre_buy_cleanup_cargo", None)
            cleanup_signature = state.pop("pre_buy_cleanup_signature", None)
            state.pop("pre_buy_cleanup", None)
            state.pop("pre_buy_cleanup_city", None)
            state.pop("pre_buy_cleanup_raise_percent", None)
            state.pop("pre_buy_cleanup_strength_required", None)
            state.pop("last_verified_purchase", None)
            state.pop("sell_page_cargo", None)
            _manual_two_city_clear_existing_cargo_limit(state)
            if cleanup_signature:
                state["pre_buy_cleanup_skip_signature"] = cleanup_signature
            state["selected_buy_goods"] = []
            state["trade_phase"] = "buy"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "买入前清仓：已确认没有可卖商品，切回买入页继续补货。",
                level="warning",
                event="manual_two_city_pre_buy_cleanup_local_goods_skip_sell",
                data={
                    "active_leg_index": state.get("active_leg_index"),
                    "leg": leg,
                    "cargo_load": cargo_load,
                    "switch_texts": switch_texts[:20],
                },
            )
            _json_payload(
                "manual_two_city_business_sell_goods_missing",
                {"ok": True, "reason": "local_goods_skip_sell", "pre_buy_cleanup": True, "leg": leg},
            )
            return True

        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "卖出页未能确认全选，本次未提交卖单，将按恢复流程重新检查交易页。",
            level="warning",
            event="manual_two_city_sell_goods_missing",
            data={"active_leg_index": state.get("active_leg_index"), "leg": leg},
        )
        _json_payload(
            "manual_two_city_business_sell_goods_missing",
            {"ok": False, "reason": "sell_goods_not_selected", "leg": leg},
        )
        return False


@AgentServer.custom_action("manual_two_city_business_after_sell")
class ManualTwoCityBusinessAfterSellAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        current_leg = _manual_two_city_active_leg()
        if state.get("pre_buy_cleanup"):
            preview = state.get("pre_buy_cleanup_preview")
            receipt = state.get("last_sell_settlement") or {}
            if (state.get("market_replan_failed") or not preview or not preview.get("dispatched")
                    or not state.get("pre_buy_cleanup_city") or state["pre_buy_cleanup_city"] != state.get("current_city")
                    or receipt.get("side") != "sell" or receipt.get("preview") is not preview
                    or not receipt.get("total") or receipt["total"] != preview.get("total")):
                return _manual_two_city_stop_checkout(state, "本次清仓未核实卖出实收金额，停止后续买入。")
            state.pop("pre_buy_cleanup_preview", None)
            state.pop("pre_buy_cleanup_city", None)
        state.pop("sell_page_cargo", None)
        state.pop("last_verified_purchase", None)
        if state.get("pre_buy_cleanup"):
            cargo_load = state.pop("pre_buy_cleanup_cargo", None)
            state.pop("pre_buy_cleanup_signature", None)
            state.pop("pre_buy_cleanup_skip_signature", None)
            state.pop("pre_buy_cleanup", None)
            state.pop("pre_buy_cleanup_raise_percent", None)
            state.pop("pre_buy_cleanup_strength_required", None)
            _manual_two_city_clear_existing_cargo_limit(state)
            state["selected_buy_goods"] = []
            state["trade_phase"] = "buy"
            # Closing a settlement can reveal the menu, a buy tab or a sell
            # tab. Let AfterSell's normal next nodes identify the live page.
            _append_user_log(
                task_entry, "买入前清仓完成，继续本段买入。",
                event="manual_two_city_pre_buy_cleanup_done",
                data={"active_leg_index": state.get("active_leg_index"), "leg": current_leg, "cargo_load": cargo_load},
            )
            _json_payload(
                "manual_two_city_business_after_sell",
                {
                    "ok": True,
                    "pre_buy_cleanup": True,
                    "active_leg_index": state.get("active_leg_index"),
                    "leg": current_leg,
                },
            )
            return True

        next_index, next_leg = _manual_two_city_next_leg_after_current()
        if next_leg:
            state["round_legs_completed"] = state.get("round_legs_completed", 0) + 1
            state["active_leg_index"] = next_index
            state["selected_buy_goods"] = []
            state["trade_phase"] = "buy"
            state["current_city"] = str(next_leg.get("buy_city") or current_leg.get("sell_city") or "")
            state.pop("strength_recovery_required", None)
            _append_user_log(
                task_entry,
                (
                    f"下一段：准备在 {next_leg.get('buy_city') or '-'} 买入，"
                    f"前往 {next_leg.get('sell_city') or '-'}。"
                ),
                event="manual_two_city_next_leg_ready",
                data={"active_leg_index": next_index, "current_leg": current_leg, "next_leg": next_leg},
            )
            _json_payload("manual_two_city_business_after_sell", {"ok": True, "next_leg": next_leg, "active_leg_index": next_index})
            return True

        legs = _manual_two_city_legs()
        if _manual_two_city_until_fatigue_exhausted(state) and legs:
            completed_rounds = int(state.get("completed_rounds") or 0) + 1
            city = str(current_leg.get("sell_city") or "")
            if not _manual_two_city_recalculate_at_station(city, reason="新一轮跑商规划", new_round=True):
                return False
            next_leg = _manual_two_city_active_leg()
            state["completed_rounds"] = completed_rounds
            state["round_legs_completed"] = 0
            state["selected_buy_goods"] = []
            state["trade_phase"] = "buy"
            state["current_city"] = str(current_leg.get("sell_city") or next_leg.get("buy_city") or "")
            state.pop("strength_recovery_required", None)
            _append_user_log(
                task_entry,
                (
                    f"跑到疲劳耗尽：第 {completed_rounds} 轮已完成，"
                    f"继续下一轮 {next_leg.get('buy_city') or '-'} -> {next_leg.get('sell_city') or '-'}。"
                ),
                event="manual_two_city_loop_next_round_ready",
                data={"completed_rounds": completed_rounds, "last_leg": current_leg, "next_leg": next_leg},
            )
            _json_payload(
                "manual_two_city_business_after_sell",
                {
                    "ok": True,
                    "loop_next_round": True,
                    "completed_rounds": completed_rounds,
                    "next_leg": next_leg,
                    "active_leg_index": state["active_leg_index"],
                },
            )
            return True

        state["round_legs_completed"] = len(legs)
        state["trade_phase"] = "done"
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE
        state["terminal_reason"] = "所有买入、行车和卖出段已执行"
        _append_user_log(
            task_entry,
            f"{_manual_two_city_log_label(state)}完成：所有买入、行车和卖出段已执行。",
            event="manual_two_city_business_complete",
            data={"last_leg": current_leg},
        )
        _json_payload("manual_two_city_business_after_sell", {"ok": False, "reason": "all_legs_complete", "last_leg": current_leg})
        return False


@AgentServer.custom_action("manual_two_city_business_done")
class ManualTwoCityBusinessDoneAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        task_label = _manual_two_city_log_label(state)
        recovery = _manual_two_city_strength_recovery_state(state)
        config_result = {
            "source": "current_run",
            "values": {key: state[key] for key in (
                *(item["limit_key"] for item in FATIGUE_MEDICINE_RESOURCES.values()), "huashi_use_limit"
            ) if key in state},
        }
        used = dict(recovery.get("used") or {})
        terminal_status = str(state.get("terminal_status") or "").strip()
        terminal_reason = str(state.get("terminal_reason") or "").strip()
        run_mode = _manual_two_city_run_mode(state.get("run_mode"))
        is_success = (
            terminal_status == MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE
            and run_mode == MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND
        ) or (
            terminal_status == MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
            and run_mode == MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED
        )
        if is_success:
            result_note = terminal_reason or "已按跑商执行方式正常完成"
            level = "info"
        else:
            result_note = terminal_reason or f"未按跑商执行方式完成，当前阶段 {state.get('trade_phase') or '-'}"
            level = "error"
        result_note = str(result_note).strip().rstrip("。.!！?？")
        _append_user_log(
            task_entry,
            f"{task_label}收尾：{result_note}。",
            level=level,
            event="manual_two_city_business_done",
            data={
                "used": used,
                "huashi_total_cost": recovery.get("huashi_total_cost"),
                "huashi_unknown_cost_count": recovery.get("huashi_unknown_cost_count"),
                "config_result": config_result,
                "trade_phase": state.get("trade_phase"),
                "run_mode": run_mode,
                "terminal_status": terminal_status,
                "terminal_reason": terminal_reason,
                "success": is_success,
            },
        )
        _json_payload(
            "manual_two_city_business_done",
            {
                "ok": is_success,
                "used": used,
                "config_result": config_result,
                "trade_phase": state.get("trade_phase"),
                "run_mode": run_mode,
                "terminal_status": terminal_status,
                "terminal_reason": terminal_reason,
            },
        )
        return is_success


@AgentServer.custom_action("manual_two_city_business_close_sell_page_for_next_leg")
class ManualTwoCityBusinessCloseSellPageForNextLegAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        try:
            _manual_two_city_click(context, (83, 36), 0.75)
        except Exception as exc:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"关闭卖出页失败：{type(exc).__name__}: {exc}",
                level="warning",
                event="manual_two_city_close_sell_page_for_next_leg_failed",
                data={
                    "leg": leg,
                    "active_leg_index": state.get("active_leg_index"),
                    "traceback": traceback.format_exc(limit=6),
                },
            )
            _json_payload(
                "manual_two_city_business_close_sell_page_for_next_leg",
                {"ok": False, "leg": leg, "error": str(exc)},
            )
            return False
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"已关闭卖出页，准备在 {leg.get('buy_city') or '当前城市'} 继续买入。",
            event="manual_two_city_close_sell_page_for_next_leg",
            data={"leg": leg, "active_leg_index": state.get("active_leg_index")},
        )
        _json_payload("manual_two_city_business_close_sell_page_for_next_leg", {"ok": True, "leg": leg})
        return True


def _manual_two_city_replan_after_unavailable_destination(city_name: Any) -> dict[str, Any]:
    state = _manual_two_city_state()
    task_entry = _manual_two_city_current_task_entry(state)
    city = normalize_city_name(str(city_name or "").strip())
    state["destination_unavailable_replan_ready"] = False
    if not city:
        return {"ok": False, "reason": "missing_destination_city"}
    if not state.get("auto_route_enabled"):
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = f"目标城市 {city} 尚未开放，请更换手动跑商城市"
        return {"ok": False, "reason": "manual_route_city_unavailable", "city": city}

    params = dict(state.get("auto_route_params") or {})
    excluded = _manual_two_city_collect_city_options(params, "exclude_city_", "exclude_cities")
    excluded = [normalize_city_name(item) for item in excluded if normalize_city_name(item)]
    if city not in excluded:
        excluded.append(city)
    priority = _manual_two_city_collect_city_options(params, "priority_city_", "priority_cities")
    priority = [
        normalize_city_name(item)
        for item in priority
        if normalize_city_name(item) and normalize_city_name(item) != city
    ]
    params["exclude_cities"] = list(dict.fromkeys(excluded))
    params["priority_cities"] = list(dict.fromkeys(priority))
    params["wulinyuan_enabled"] = _trade_wulinyuan_enabled(state)
    transient_status = state.get("transient_product_status_by_city")
    if isinstance(transient_status, dict) and transient_status:
        params["transient_product_status_by_city"] = transient_status
    params["allow_default_account"] = False
    current_city = normalize_city_name(
        str(
            state.get("current_city")
            or (state.get("initial_transfer_source_city") if state.get("initial_transfer_in_progress") else "")
            or _manual_two_city_active_leg().get("buy_city")
            or ""
        ).strip()
    )

    try:
        new_result = calculate_auto_two_city_trade(**params)
        state["auto_route_params"] = {
            key: copy.deepcopy(value)
            for key, value in params.items()
            if key not in {"allow_default_account", "transient_product_status_by_city"}
        }
        state["result"] = new_result
        state["manual_start_city"] = new_result.get("start_city")
        state["manual_target_city"] = new_result.get("target_city")
        state["start_book"] = new_result.get("start_book", 0)
        state["target_book"] = new_result.get("target_book", 0)
        state["start_bargain_percent"] = new_result.get("start_bargain_percent", 0)
        state["start_raise_percent"] = new_result.get("start_raise_percent", 0)
        state["target_bargain_percent"] = new_result.get("target_bargain_percent", 0)
        state["target_raise_percent"] = new_result.get("target_raise_percent", 0)
        state["manual_params"] = {
            "start_city": new_result.get("start_city"),
            "target_city": new_result.get("target_city"),
            "uid": new_result.get("uid") or params.get("uid"),
            "start_book": new_result.get("start_book", 0),
            "target_book": new_result.get("target_book", 0),
            "start_bargain_percent": new_result.get("start_bargain_percent", 0),
            "start_raise_percent": new_result.get("start_raise_percent", 0),
            "target_bargain_percent": new_result.get("target_bargain_percent", 0),
            "target_raise_percent": new_result.get("target_raise_percent", 0),
            "wulinyuan_enabled": params.get("wulinyuan_enabled"),
        }

        start_city, target_city = _manual_two_city_endpoint_cities()
        if current_city and current_city in {start_city, target_city}:
            next_leg = _manual_two_city_set_active_leg_by_city(current_city)
            next_destination = normalize_city_name(str(next_leg.get("sell_city") or "").strip())
            state["initial_transfer_pending"] = False
            state["initial_transfer_in_progress"] = False
            state["initial_transfer_done"] = True
            state["initial_transfer_needs_recovery"] = False
            state["trade_phase"] = "buy"
            transfer = {"city": next_destination, "fatigue": None, "estimated": False, "already_endpoint": True}
        else:
            state["active_leg_index"] = 0
            transfer = _manual_two_city_choose_initial_transfer_destination(current_city)
            next_destination = normalize_city_name(str(transfer.get("city") or "").strip())
            if not current_city or not next_destination:
                raise RuntimeError("重新规划后无法确定当前位置到新路线端点")
            base_required = _fatigue_int(transfer.get("fatigue"), 0)
            state["initial_transfer_pending"] = False
            state["initial_transfer_in_progress"] = True
            state["initial_transfer_done"] = False
            state["initial_transfer_source_city"] = current_city
            state["initial_transfer_destination_city"] = next_destination
            state["initial_transfer_base_required_fatigue"] = base_required
            state["initial_transfer_required_fatigue"] = _manual_two_city_required_fatigue_with_buffer(base_required)
            state["initial_transfer_required_estimated"] = bool(transfer.get("estimated"))
            state["initial_transfer_needs_recovery"] = False
            state["trade_phase"] = "transfer"

        state["destination_unavailable_replan_ready"] = bool(next_destination)
        state["destination_unavailable_detected_city"] = city
        state["destination_unavailable_next_city"] = next_destination
        recovery_counts = state.get("recovery_attempt_counts")
        if isinstance(recovery_counts, dict):
            recovery_counts["depart"] = 0
        output_path = save_manual_two_city_result(new_result, task_entry=task_entry)
        return {
            "ok": bool(next_destination),
            "city": city,
            "current_city": current_city,
            "next_destination": next_destination,
            "start_city": start_city,
            "target_city": target_city,
            "transfer": transfer,
            "summary": new_result.get("summary") or {},
            "output_path": str(output_path),
        }
    except Exception as exc:
        state["destination_unavailable_replan_ready"] = False
        state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
        state["terminal_reason"] = f"发现目标城市 {city} 未开放，但重新规划路线失败：{exc}"
        return {
            "ok": False,
            "reason": "replan_failed",
            "city": city,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


@AgentServer.custom_action("manual_two_city_business_destination_unavailable")
class ManualTwoCityBusinessDestinationUnavailableAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        task_entry = _manual_two_city_current_task_entry(state)
        destination_city = normalize_city_name(_manual_two_city_travel_target_city())
        texts = _city_panel_texts(getattr(argv, "reco_detail", None), destination_city)
        status = classify_city_unlock_probe(texts)
        if status != "unavailable" or not destination_city:
            _json_payload(
                "manual_two_city_business_destination_unavailable",
                {"ok": False, "reason": "unconfirmed", "status": status, "city": destination_city, "texts": texts[:30]},
            )
            return False

        account_update = _manual_two_city_update_city_unlock_status(
            destination_city,
            "unavailable",
            texts=texts,
            reason="runtime_destination_panel",
        )
        sync_result: dict[str, Any] = {"updated": False, "reason": "manual_route"}
        if state.get("auto_route_enabled"):
            sync_result = _sync_auto_two_city_exclude_cities_from_unavailable(
                [destination_city],
                run_id=str(state.get("run_id") or ""),
            )
        replan = _manual_two_city_replan_after_unavailable_destination(destination_city)
        if replan.get("ok"):
            _append_user_log(
                task_entry,
                (
                    f"发现 {destination_city} 尚未开放，已写回账号配置并从自动路线中排除；"
                    f"路线已改为 {replan.get('start_city')} <-> {replan.get('target_city')}，"
                    f"接下来前往 {replan.get('next_destination')}。"
                ),
                run_id=str(state.get("run_id") or ""),
                level="warning",
                event="manual_two_city_destination_unavailable_replanned",
                data={
                    "city": destination_city,
                    "texts": texts[:30],
                    "account_update": account_update,
                    "auto_exclude_sync": sync_result,
                    "replan": replan,
                },
            )
        else:
            _append_user_log(
                task_entry,
                state.get("terminal_reason") or f"发现目标城市 {destination_city} 尚未开放，已停止。",
                run_id=str(state.get("run_id") or ""),
                level="error",
                event="manual_two_city_destination_unavailable_terminal",
                data={
                    "city": destination_city,
                    "texts": texts[:30],
                    "account_update": account_update,
                    "auto_exclude_sync": sync_result,
                    "replan": replan,
                },
            )
        _json_payload(
            "manual_two_city_business_destination_unavailable",
            {
                "ok": True,
                "city": destination_city,
                "texts": texts[:30],
                "account_update": account_update,
                "auto_exclude_sync": sync_result,
                "replan": replan,
            },
        )
        return True


@AgentServer.custom_action("manual_two_city_business_move_to_destination")
class ManualTwoCityBusinessMoveToDestinationAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _argv_param(argv)
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        destination_city = str(
            params.get("destination_city")
            or (state.get("initial_transfer_destination_city") if state.get("initial_transfer_in_progress") else "")
            or leg.get("sell_city")
            or ""
        ).strip()
        if not destination_city:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "路线图定位失败：当前买卖段没有目标城市。",
                level="warning",
                event="manual_two_city_destination_missing",
                data={"leg": leg},
            )
            _json_payload("manual_two_city_business_move_to_destination", {"ok": False, "reason": "missing_destination_city", "leg": leg})
            return False
        if state.get("initial_transfer_in_progress"):
            message = f"异地开局：正在路线图定位最近端点 {destination_city}"
            event = "manual_two_city_initial_transfer_destination_locating"
        else:
            message = f"正在路线图定位目标城市：{destination_city}"
            event = "manual_two_city_destination_locating"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            message,
            event=event,
            data={"leg": leg, "destination_city": destination_city},
        )
        try:
            payload = destination_map_coordinate_probe(
                context,
                {
                    **params,
                    "destination_city": destination_city,
                    "max_steps": params.get("max_steps") or 6,
                    "drag_distance": params.get("drag_distance") or 520,
                },
            )
        except Exception as exc:
            payload = {
                "ok": False,
                "destination_city": destination_city,
                "reason": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8),
            }
        if payload.get("ok"):
            ready_event = (
                "manual_two_city_initial_transfer_destination_ready"
                if state.get("initial_transfer_in_progress")
                else "manual_two_city_destination_ready"
            )
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"已打开目标城市面板：{destination_city}",
                event=ready_event,
                data={"leg": leg, "payload": payload},
            )
        else:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"路线图定位目标城市失败：{destination_city} ({payload.get('reason') or 'unknown'})",
                level="warning",
                event="manual_two_city_destination_failed",
                data={"leg": leg, "payload": payload},
            )
        _json_payload("manual_two_city_business_move_to_destination", {**payload, "leg": leg})
        return bool(payload.get("ok"))


@AgentServer.custom_action("manual_two_city_business_travel_started")
class ManualTwoCityBusinessTravelStartedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        texts = _ocr_texts(argv)
        status = travel_status_from_texts(texts)
        destination = _manual_two_city_travel_target_city()
        state["travel_started_at"] = time.monotonic()
        state["travel_last_status"] = status
        state["travel_progress_last_log_at"] = 0.0
        _manual_two_city_reset_auto_pickup_state(state)
        state.pop("travel_recovering_from_stall", None)
        _manual_two_city_reset_travel_stall_state(state, reset_restart_count=True)
        if state.get("initial_transfer_in_progress"):
            message = f"异地开局：已出发前往最近端点 {destination or '-'}，开始监听行车状态。"
            event = "manual_two_city_initial_transfer_travel_started"
        else:
            message = f"已出发：{leg.get('buy_city') or '-'} -> {leg.get('sell_city') or '-'}，开始监听行车状态。"
            event = "manual_two_city_travel_started"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            message,
            event=event,
            data={"leg": leg, "destination": destination, "status": status, "texts": texts[:30]},
        )
        _json_payload("manual_two_city_business_travel_started", {"ok": True, "leg": leg, "status": status})
        return True


@AgentServer.custom_action("manual_two_city_business_depart_fatigue_popup")
class ManualTwoCityBusinessDepartFatiguePopupAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        state["recovery_target"] = ""
        recovery = _manual_two_city_strength_recovery_state(state)
        bento = _fatigue_bool(state.get("use_bento"), False) and not recovery["unavailable"].get("便当")
        medicine = any(_manual_two_city_medicine_limit_state(state, resource, huashi=resource == "桦石")[0]
                       for resource in (*FATIGUE_MEDICINE_RESOURCES, "桦石"))
        failure = ""
        if bento or medicine:
            try:
                anchors = ["请选择恢复疲劳值方式", "前往便当柜", "FATIGUE"]
                ready, _, _ = _manual_two_city_ocr_entries(context, "ManualDepartRecoveryPage", anchors)
                if not ready:
                    _, entries, _ = _manual_two_city_ocr_entries(context, "ManualDepartOpenRecovery", ["^恢复疲劳(值)?$", "^前往恢复$"])
                    buttons = [entry for entry in entries if clean_text(entry.get("text")) in ("恢复疲劳", "恢复疲劳值", "前往恢复")]
                    if len(buttons) == 1:
                        _manual_two_city_click(context, (int(buttons[0]["center_x"]), int(buttons[0]["center_y"])), 0.9)
                        ready, _, _ = _manual_two_city_ocr_entries(context, "ManualDepartOpenedRecoveryPage", anchors)
                if not ready:
                    raise RuntimeError("未确认疲劳恢复页")
                required = _manual_two_city_required_fatigue_with_buffer(_manual_two_city_leg_required_fatigue(leg))
                status, _ = _manual_two_city_read_strength_status_with_retry(context, "ManualDepartRecoveryStrength")
                if not status or required <= 0 or _manual_two_city_strength_enough(status, required):
                    raise RuntimeError("弹窗与当前疲劳或路段需求无法核对")
                marker = _manual_two_city_leg_run_marker(state, leg)
                previous = state.get("depart_recovery_progress") or {}
                if previous.get("leg") == marker and status["remaining"] <= previous["remaining"]:
                    raise RuntimeError("上次补给后剩余疲劳未增加")
                state["depart_recovery_progress"] = {"leg": marker, "remaining": status["remaining"]}
                state["strength_recovery_required"] = required
                state["strength_recovery_last_status"] = status
                state["strength_recovery_phase"] = "buy"
                state.pop("strength_recovery_last_resource", None)
                state.pop("strength_recovery_stop_pending", None)
                recovered = ManualTwoCityBusinessRecoverStrengthOnceAction().run(context, None)
                if state.get("strength_recovery_stop_pending"):
                    return ManualTwoCityBusinessStopIfFatigueExhaustedAction().run(context, None)
                if not recovered or not state.get("strength_recovery_last_resource"):
                    raise RuntimeError("补给结果无法确认")
                state["trade_phase"] = "depart"
                state.pop("strength_recovery_required", None)
                state["recovery_target"] = "depart"
                state["recovery_reason"] = "发车前完成疲劳补给，重新进入出发流程"
                _append_user_log(_manual_two_city_current_task_entry(state), state["recovery_reason"],
                                 event="manual_two_city_depart_fatigue_recovered", data={"leg": leg, "required": required})
                return True
            except (RuntimeError, OSError) as exc:
                failure = str(exc)
        state["trade_phase"] = "done"
        if failure:
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["terminal_reason"] = f"发车前补给未核实：{failure}"
            level = "error"
            message = state["terminal_reason"]
        elif _manual_two_city_until_fatigue_exhausted(state):
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED
            state["terminal_reason"] = "出发时触发疲劳不足提示"
            level = "warning"
            message = "跑到疲劳耗尽：出发时识别到疲劳不足/恢复疲劳提示，结束本次跑商。"
        else:
            state["terminal_status"] = MANUAL_TWO_CITY_TERMINAL_FAILED
            state["terminal_reason"] = "跑 1 轮模式下出发前疲劳不足"
            level = "error"
            message = "跑 1 轮失败：出发时识别到疲劳不足/恢复疲劳提示，未完成本轮跑商。"
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            message,
            level=level,
            event="manual_two_city_depart_fatigue_popup",
            data={
                "leg": leg,
                "completed_rounds": state.get("completed_rounds"),
                "run_mode": state.get("run_mode"),
                "texts": _ocr_texts(argv)[:40],
            },
        )
        _json_payload("manual_two_city_business_depart_fatigue_popup", {"ok": True, "leg": leg})
        return True


def _manual_two_city_should_continue_travel(status: dict[str, Any]) -> bool:
    remaining = status.get("remaining_km")
    return bool(
        not status.get("cruising")
        and str(status.get("destination") or "").strip()
        and isinstance(remaining, int)
        and not isinstance(remaining, bool)
        and remaining > 0
    )


def _manual_two_city_brake_selected(image: Any) -> bool:
    if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        return False
    # The selected B has a dark-red disk; the unselected D has a white disk.
    # Sample both the background and the contrasting letter on each disk. A
    # dimmed D must never authorize a tap, even if route OCR remains readable.
    blue, green, red = np.median(image[633:640, 1181:1187], axis=(0, 1))
    drive_white = np.median(image[612:620, 1253:1258], axis=(0, 1))
    brake_letter = image[626:650, 1185:1201].min(axis=2) >= 192
    drive_letter = image[604:626, 1239:1254].max(axis=2) < 72
    return bool(red >= 95 and green < 45 and blue < 45 and drive_white.min() >= 230
                and brake_letter.sum() >= 22 and drive_letter.sum() >= 20)


def _manual_two_city_travel_continue_probe(
    context: Context, image: Any, previous_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # The previous recognition is useful for progress logging. Only observations
    # on this image may authorize a D click.
    status = dict(previous_status or travel_status_from_texts([]))
    if image is None:
        return {"ok": False, "reason": "no_image", "status": status}
    try:
        hud = cruise_hud_state(context, image)
        if hud == "cruising":
            status["cruising"] = True
            return {"ok": False, "reason": "cruising", "status": status}
        if hud != "absent" or not _manual_two_city_brake_selected(image):
            return {"ok": False, "reason": "obscured" if hud == "obscured" else "brake_unconfirmed", "status": status}
        hit, _, texts = _manual_two_city_ocr_entries_from_image(
            context, "ManualTwoCityBusinessTravelContinueProbe", ["目的地", "剩余行程", "巡航"],
            image, roi=[460, 16, 380, 145],
        )
        status = travel_status_from_texts(texts)
        if hit and _manual_two_city_should_continue_travel(status):
            # Encounter, loading and confirmation screens can leave route text
            # behind them. The normal top-bar return button is outside this ROI.
            overlay = _manual_two_city_ocr_detail_from_image(
                context, "ManualTwoCityBusinessTravelContinueOverlay",
                ["^正在", "确认", "确定", "取消", "护卫队迎击", "敌方等级", "应对方式", "请选择", "撞击脱离", "点击空白"],
                image, roi=[200, 155, 1020, 555],
            )
            if overlay is not None and not overlay.hit:
                return {"ok": True, "reason": "continue_available", "status": status}
            return {"ok": False, "reason": "overlay_probe_failed" if overlay is None else "obscured", "status": status}
        return {"ok": False, "reason": "not_stopped_on_route", "status": status}
    except Exception as exc:
        return {"ok": False, "reason": "hud_probe_error", "status": status, "error": str(exc)}


@AgentServer.custom_recognition("manual_two_city_business_travel_continue_available")
class ManualTwoCityBusinessTravelContinueAvailableRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        probe = _manual_two_city_travel_continue_probe(context, getattr(argv, "image", None))
        return CustomRecognition.AnalyzeResult(
            box=(1248, 616, 1, 1) if probe["ok"] else None, detail=probe,
        )


@AgentServer.custom_action("manual_two_city_business_tap_travel_continue")
class ManualTwoCityBusinessTapTravelContinueAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # A PC user may hold the mouse while a recognized travel screen changes.
        # Take the final frame after the release wait, just before sending input.
        if not wait_mouse_button_released(context):
            return False
        probe = _manual_two_city_travel_continue_probe(context, _raw_screencap(context))
        if not probe["ok"]:
            return False
        return run_guarded_click(context, f"{argv.node_name}GuardedTap", 1248, 616, wait_release=False)


@AgentServer.custom_action("manual_two_city_business_travel_continue_if_needed")
class ManualTwoCityBusinessTravelContinueIfNeededAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        texts = _ocr_texts(argv)
        probe = _manual_two_city_travel_continue_probe(
            context, _manual_two_city_screencap(context), travel_status_from_texts(texts),
        )
        status = probe["status"]
        state["travel_last_status"] = status
        state["travel_last_status_at"] = time.monotonic()
        _manual_two_city_log_travel_progress(status, leg)
        should_tap = probe["ok"]
        if should_tap:
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                "行车：已确认列车停在 B 挡，准备挂 D 挡继续前进。",
                event="manual_two_city_travel_continue_needed",
                data={"leg": leg, "status": status, "texts": texts[:20]},
            )
        _json_payload(
            "manual_two_city_business_travel_continue_if_needed",
            {**probe, "should_tap": should_tap, "leg": leg},
        )
        # The next recognition checks a fresh frame before allowing D. A train
        # already in cruise completed this check successfully.
        return True


@AgentServer.custom_action("manual_two_city_business_travel_stall_watchdog")
class ManualTwoCityBusinessTravelStallWatchdogAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        stalled, payload = _manual_two_city_travel_stall_watchdog(context)
        _json_payload(
            "manual_two_city_business_travel_stall_watchdog",
            {"ok": True, "stalled": stalled, **payload},
        )
        return True


@AgentServer.custom_recognition("manual_two_city_business_travel_stall_pending")
class ManualTwoCityBusinessTravelStallPendingRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        state = _manual_two_city_state()
        pending = bool(state.get("travel_stall_restart_pending") or state.get("travel_stall_failed_pending"))
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, 1, 1) if pending else None, detail={"pending": pending},
        )


@AgentServer.custom_action("manual_two_city_business_travel_stall_dispatch")
class ManualTwoCityBusinessTravelStallDispatchAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        if state.pop("travel_stall_failed_pending", False):
            _json_payload(
                "manual_two_city_business_travel_stall_dispatch",
                {"ok": False, "reason": "restart_limit_reached", "terminal_reason": state.get("terminal_reason")},
            )
            return False
        pending = bool(state.pop("travel_stall_restart_pending", False))
        _json_payload(
            "manual_two_city_business_travel_stall_dispatch",
            {"ok": pending, "reason": "restart_pending" if pending else "not_pending"},
        )
        return pending


@AgentServer.custom_action("manual_two_city_business_travel_stuck_restart_done")
class ManualTwoCityBusinessTravelStuckRestartDoneAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        state["trade_phase"] = "travel"
        _manual_two_city_reset_travel_stall_state(state, reset_restart_count=False)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            "行车异常：游戏已重启，准备重新识别当前是否仍在行车途中。",
            level="warning",
            event="manual_two_city_travel_stuck_restart_done",
            data={"restart_count": state.get("travel_stall_restart_count")},
        )
        _json_payload(
            "manual_two_city_business_travel_stuck_restart_done",
            {"ok": True, "restart_count": state.get("travel_stall_restart_count")},
        )
        return True


def _arrival_city_from_title(context: Context) -> str:
    # The line below the city title is the parent station. Mission text on the
    # right may also mention other route endpoints. Neither proves our location.
    image = _manual_two_city_screencap(context)
    if image is None:
        return ""
    detail = _manual_two_city_ocr_detail_from_image(
        context, "ManualTwoCityArrivalTitle", ".+", image, roi=[142, 490, 490, 82],
    )
    return _verified_city_title(detail)


def _verified_city_title(detail: Any) -> str:
    if not getattr(detail, "hit", False):
        return ""
    texts = _verified_texts(_ocr_entries_from_detail(detail, verified=True))
    names = {normalize_city_name(clean_text(text)) for text in texts}
    matches = names.intersection(_manual_two_city_known_city_names())
    return matches.pop() if len(matches) == 1 else ""


@AgentServer.custom_action("manual_two_city_business_travel_arrived")
class ManualTwoCityBusinessTravelArrivedAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _manual_two_city_state()
        leg = _manual_two_city_active_leg()
        texts = _ocr_texts(argv)
        status = travel_status_from_texts(texts)
        remaining = status.get("remaining_km")
        if status.get("cruising") or (isinstance(remaining, int) and remaining > 3):
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                f"行车：检测到仍在路上（剩余 {remaining if remaining is not None else '-'} km），忽略本次到站识别。",
                level="warning",
                event="manual_two_city_travel_arrival_rejected",
                data={"leg": leg, "status": status, "texts": texts[:40]},
            )
            _json_payload(
                "manual_two_city_business_travel_arrived",
                {"ok": False, "reason": "travel_hud_still_active", "leg": leg, "status": status, "texts": texts[:40]},
            )
            return False
        current_city = _arrival_city_from_title(context)
        expected = normalize_city_name(_manual_two_city_travel_target_city())
        has_journey = bool(state.get("startup_travel_in_progress") or state.get("initial_transfer_in_progress")
                           or state.get("travel_started_at") is not None)
        if not current_city or (has_journey and current_city != expected):
            _append_user_log(
                _manual_two_city_current_task_entry(state),
                f"到站核验未通过，实际城市 {current_city or '未读出'}，目标城市 {expected or '未确定'}，暂停交易。",
                level="warning", event="manual_two_city_arrival_city_unverified",
                data={"expected": expected, "actual": current_city},
            )
            return False
        state["current_city"] = current_city
        state["travel_arrived_city"] = current_city
        state.pop("travel_started_at", None)
        if not has_journey:
            # Returning from a startup overlay is not proof of a paid cargo leg.
            # Resume through the ordinary buy-page inventory/cleanup checks.
            state["trade_phase"] = "buy"
            _manual_two_city_set_active_leg_by_city(current_city)
            return True
        if state.get("startup_travel_in_progress"):
            target_city = normalize_city_name(str(state.get("startup_travel_target_city") or current_city or "").strip())
            arrived_city = normalize_city_name(str(current_city or target_city).strip())
            start_city, target_endpoint = _manual_two_city_endpoint_cities()
            endpoint_cities = {city for city in (start_city, target_endpoint) if city}
            next_leg = _manual_two_city_active_leg()
            state["startup_travel_in_progress"] = False
            state["startup_travel_done"] = True
            state["startup_travel_arrived_city"] = arrived_city
            state.pop("strength_recovery_required", None)
            state["trade_phase"] = "buy"
            if arrived_city in endpoint_cities:
                next_leg = _manual_two_city_set_active_leg_by_city(arrived_city)
                state["initial_transfer_pending"] = False
                state["initial_transfer_in_progress"] = False
                state["initial_transfer_needs_recovery"] = False
                message = (
                    f"开局行车到站：已到达端点 {arrived_city}，"
                    f"准备进入交易所开始 {next_leg.get('buy_city') or '-'} -> {next_leg.get('sell_city') or '-'}。"
                )
                event = "manual_two_city_startup_travel_arrived_endpoint"
            else:
                state["current_city"] = arrived_city
                state["initial_transfer_done"] = False
                state["initial_transfer_pending"] = False
                state["initial_transfer_in_progress"] = False
                state["initial_transfer_needs_recovery"] = False
                message = (
                    f"开局行车到站：已到达 {arrived_city or target_city or '未知城市'}，"
                    "不是设定的起点/目标，进入交易所后继续执行异地开局处理。"
                )
                event = "manual_two_city_startup_travel_arrived_non_endpoint"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                message,
                level="warning",
                event=event,
                data={
                    "target_city": target_city,
                    "arrived_city": arrived_city,
                    "start_city": start_city,
                    "target_endpoint": target_endpoint,
                    "next_leg": next_leg,
                    "status": status,
                    "texts": texts[:40],
                },
            )
            _json_payload(
                "manual_two_city_business_travel_arrived",
                {
                    "ok": True,
                    "startup_travel": True,
                    "current_city": arrived_city,
                    "target_city": target_city,
                    "leg": next_leg,
                    "status": status,
                    "texts": texts[:40],
                },
            )
            return True
        if state.get("initial_transfer_in_progress"):
            destination = str(state.get("initial_transfer_destination_city") or current_city or "").strip()
            endpoint_city = current_city or destination
            next_leg = _manual_two_city_set_active_leg_by_city(endpoint_city) if endpoint_city else _manual_two_city_active_leg()
            state["initial_transfer_in_progress"] = False
            state["initial_transfer_done"] = True
            state["initial_transfer_needs_recovery"] = False
            state.pop("strength_recovery_required", None)
            state["trade_phase"] = "buy"
            _append_user_log(
                MANUAL_TWO_CITY_TASK_ENTRY,
                (
                    f"异地开局中转到站：已到达 {endpoint_city or destination or '最近端点'}，"
                    f"准备进入交易所开始 {next_leg.get('buy_city') or '-'} -> {next_leg.get('sell_city') or '-'}。"
                ),
                event="manual_two_city_initial_transfer_arrived",
                data={
                    "source": state.get("initial_transfer_source_city"),
                    "destination": destination,
                    "current_city": current_city,
                    "next_leg": next_leg,
                    "status": status,
                    "texts": texts[:40],
                },
            )
            _json_payload(
                "manual_two_city_business_travel_arrived",
                {"ok": True, "initial_transfer": True, "current_city": endpoint_city, "leg": next_leg, "status": status, "texts": texts[:40]},
            )
            return True
        state["trade_phase"] = "sell"
        state.pop("strength_recovery_required", None)
        _append_user_log(
            MANUAL_TWO_CITY_TASK_ENTRY,
            f"行车到站：已到达 {current_city or leg.get('sell_city') or '目标城市'}，准备进入交易所卖出。",
            event="manual_two_city_travel_arrived",
            data={"leg": leg, "current_city": current_city, "status": status, "texts": texts[:40]},
        )
        _json_payload(
            "manual_two_city_business_travel_arrived",
            {"ok": True, "leg": leg, "current_city": current_city, "status": status, "texts": texts[:40]},
        )
        return True
