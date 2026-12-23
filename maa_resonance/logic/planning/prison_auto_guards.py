"""整顿中心（监狱）Stage 3 实机标定坐标、像素安全护栏与子界面 OCR 解析器。"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from maa_resonance.logic.numeric_ocr import (
    accepted_entries, normalize_number, parse_compact_amount, parse_fraction, parse_integer, read_fraction, unique_value,
)
from maa_resonance.logic.planning.catalogs import load_prison_strategy_catalog
from maa_resonance.logic.planning.ocr_amounts import amount_fragment, amount_text, entry_score, parse_quoted_pair
from maa_resonance.logic.planning.prison_scanner import (
    LOCKED_HINTS,
    ORDER_UI_STOPWORDS,
    REQUIREMENT_LABEL_HINTS,
    _clean_text,
    _entry_box,
    _entry_center,
    _known_order_item_names,
    _merge_horizontal_adjacent,
    _parse_fraction,
    parse_cn_number,
    warehouse_receipt_coins as warehouse_receipt_coins,
)

# ---------------- 1280x720 实机标定坐标与 ROI ----------------

PRISON_DOCK_SHOP_FALLBACK: tuple[int, int] = (430, 616)

# 黑月订单站（2 跳：总览 -> 门面 -> 运输订单）
ORDERS_FOYER_DAILY_POINT: tuple[int, int] = (950, 321)
ORDERS_FOYER_WEEKLY_POINT: tuple[int, int] = (950, 404)
ORDERS_DELIVER_BUTTON_ROI: tuple[int, int, int, int] = (785, 585, 265, 75)
ORDERS_DELIVER_POINT: tuple[int, int] = (955, 622)
ORDERS_SLOT_POINTS: tuple[tuple[int, int], ...] = (
    (1165, 115),
    (1165, 185),
    (1165, 258),
    (1165, 340),
    (1165, 415),
    (1165, 490),
    (1165, 564),
    (1165, 639),
)
ORDERS_RIGHT_SLOTS_ROI: tuple[int, int, int, int] = (1030, 90, 240, 560)

# 仓库与双币扩容弹窗（严守左侧铁盟币页签、绝不触碰右侧桦石页签）
WAREHOUSE_RAW_EXPAND_POINT: tuple[int, int] = (1163, 323)
WAREHOUSE_FIN_EXPAND_POINT: tuple[int, int] = (1163, 654)
WAREHOUSE_BUY_CARD_POINT: tuple[int, int] = (490, 420)
WAREHOUSE_OVERLAY_EXIT_POINT: tuple[int, int] = (200, 360)
WAREHOUSE_MODAL_COIN_TAB_POINT: tuple[int, int] = (503, 443)
WAREHOUSE_MODAL_COIN_PATCH_ROI: tuple[int, int, int, int] = (372, 436, 40, 16)
WAREHOUSE_MODAL_HUASHI_PATCH_ROI: tuple[int, int, int, int] = (870, 436, 40, 16)
WAREHOUSE_MODAL_TABS_ROI: tuple[int, int, int, int] = (350, 415, 590, 130)
WAREHOUSE_MODAL_MIN_POINT: tuple[int, int] = (386, 378)
WAREHOUSE_MODAL_MINUS1_POINT: tuple[int, int] = (452, 378)
WAREHOUSE_MODAL_PLUS1_POINT: tuple[int, int] = (828, 381)
WAREHOUSE_MODAL_MAX_POINT: tuple[int, int] = (892, 378)
WAREHOUSE_MODAL_QTY_ROI: tuple[int, int, int, int] = (555, 342, 170, 42)
WAREHOUSE_MODAL_SLIDER_X_MIN: int = 507
WAREHOUSE_MODAL_SLIDER_X_MAX: int = 773
WAREHOUSE_MODAL_SLIDER_Y: int = 391
WAREHOUSE_MODAL_CANCEL_POINT: tuple[int, int] = (324, 591)
WAREHOUSE_MODAL_CONFIRM_POINT: tuple[int, int] = (958, 588)

# 整顿中心兑换商店（含精确工票 + 铁盟币顶栏）
SHOP_WORK_TICKETS_ROI: tuple[int, int, int, int] = (867, 8, 192, 52)
SHOP_COINS_ROI: tuple[int, int, int, int] = (1075, 8, 192, 52)
SHOP_TAB_RECIPES_POINT: tuple[int, int] = (931, 108)
SHOP_TAB_ITEMS_POINT: tuple[int, int] = (1130, 108)
SHOP_BODY_ROI: tuple[int, int, int, int] = (440, 128, 825, 580)
SHOP_CONFIRM_MODAL_ROI: tuple[int, int, int, int] = (220, 180, 840, 440)
SHOP_MODAL_CANCEL_POINT: tuple[int, int] = (322, 536)
SHOP_MODAL_CONFIRM_POINT: tuple[int, int] = (957, 536)

# 右翼房间缩放、建造升级（含电力中心严禁切换至安装电机页护栏）
PRISON_RIGHT_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((960, 520), (420, 180))
PRISON_UPPER_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((640, 220), (640, 560))
ROOM_BUBBLE_ROI: tuple[int, int, int, int] = (690, 210, 210, 230)
ROOM_BUBBLE_TOP_FALLBACK: tuple[int, int] = (792, 319)
ROOM_BUBBLE_BOTTOM_FALLBACK: tuple[int, int] = (792, 382)
POWER_BUBBLE_BUILD_FALLBACK: tuple[int, int] = (793, 349)
ROOM_UNZOOM_LEFT_COL_POINT: tuple[int, int] = (640, 200)
ROOM_UNZOOM_RIGHT_COL_POINT: tuple[int, int] = (1050, 360)
ROOM_ZOOMED_CLAIM_ROI: tuple[int, int, int, int] = (80, 270, 240, 170)
PRISON_CLAIM_REWARD_ROI: tuple[int, int, int, int] = (340, 100, 600, 260)
PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: tuple[int, int, int, int] = (240, 290, 800, 260)
PRISON_WAREHOUSE_OVERFLOW_CANCEL_POINT: tuple[int, int] = (322, 502)
PRISON_WAREHOUSE_OVERFLOW_CONFIRM_POINT: tuple[int, int] = (958, 502)
POWER_TAB_ROOM_UPGRADE_PATCH_ROI: tuple[int, int, int, int] = (805, 24, 40, 14)
POWER_TAB_MOTOR_PATCH_ROI: tuple[int, int, int, int] = (1180, 24, 40, 14)
POWER_TABS_OCR_ROI: tuple[int, int, int, int] = (770, 10, 480, 62)
ROOM_BUILD_PANEL_ROI: tuple[int, int, int, int] = (720, 60, 540, 580)
ROOM_BUILD_BUTTON_ROI: tuple[int, int, int, int] = (880, 570, 280, 85)
ROOM_BUILD_CONFIRM_POINT: tuple[int, int] = (1020, 612)

# 原料车间预存铁盟币弹窗（x=88 起排除左侧黄色金币图标防误拼首位 "1"）
RAW_PROD_CLAIM_ROI: tuple[int, int, int, int] = (150, 200, 240, 210)
RAW_PROD_WAREHOUSE_ROI: tuple[int, int, int, int] = (740, 10, 320, 65)
RAW_PREDEPOSIT_BAL_ROI: tuple[int, int, int, int] = (88, 405, 232, 65)
RAW_PREDEPOSIT_BTN_POINT: tuple[int, int] = (398, 438)
RAW_PREDEPOSIT_SLIDER_X_MIN: int = 506
RAW_PREDEPOSIT_SLIDER_X_MAX: int = 773
RAW_PREDEPOSIT_SLIDER_Y: int = 396
RAW_PREDEPOSIT_MODAL_QTY_ROI: tuple[int, int, int, int] = (485, 345, 310, 45)
RAW_PREDEPOSIT_CANCEL_POINT: tuple[int, int] = (322, 536)
RAW_PREDEPOSIT_CONFIRM_POINT: tuple[int, int] = (957, 536)

# 生产车间与一键排产面板
WORKSHOP_1_FALLBACK: tuple[int, int] = (950, 260)
WORKSHOP_2_FALLBACK: tuple[int, int] = (950, 150)
WORKSHOP_ENTER_PROD_POINT: tuple[int, int] = (1227, 634)
WORKSHOP_INTERIOR_CHECK_ROI: tuple[int, int, int, int] = (960, 585, 315, 115)
WORKSHOP_INTERIOR_EVENT_ROI: tuple[int, int, int, int] = (285, 585, 225, 120)
WORKSHOP_INTERIOR_EVENT_FALLBACK: tuple[int, int] = (347, 635)
DORM_HEAL_ALL_ROI: tuple[int, int, int, int] = (1020, 615, 250, 90)
DORM_HEAL_ALL_FALLBACK: tuple[int, int] = (1148, 656)
PRISON_LEFT_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((360, 360), (960, 360))
INFIRMARY_REPORT_MODAL_ROI: tuple[int, int, int, int] = (320, 60, 640, 600)
INFIRMARY_REPORT_DISMISS_POINT: tuple[int, int] = (120, 360)
PROD_SELECT_ALL_ROI: tuple[int, int, int, int] = (1090, 465, 180, 125)
PROD_RECIPE_CARDS_ROI: tuple[int, int, int, int] = (10, 575, 760, 145)
PROD_CARDS_SCROLL_LEFT_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((660, 635), (180, 635))
PROD_READY_PANEL_ROI: tuple[int, int, int, int] = (775, 515, 495, 200)
PROD_READY_MAT_ROW_ROI: tuple[int, int, int, int] = (785, 616, 275, 24)
PROD_DUR_2H_POINT: tuple[int, int] = (834, 673)
PROD_DUR_4H_POINT: tuple[int, int] = (932, 673)
PROD_DUR_8H_POINT: tuple[int, int] = (1030, 673)
PROD_CONFIRM_START_POINT: tuple[int, int] = (1184, 673)

# 事项一览领奖、囚犯名册入住、财务中心开关、黑月免费删单与兑换道具页签
PRISON_TODO_BTN_ROI: tuple[int, int, int, int] = (1075, 100, 200, 80)
PRISON_TODO_BTN_POINT: tuple[int, int, int] = (1180, 138)
PRISON_TODO_CLAIM_ROI: tuple[int, int, int, int] = (1110, 40, 165, 660)
PRISON_REWARD_DISMISS_POINT: tuple[int, int] = (640, 650)
PRISON_TOP_LEVEL_BADGE_POINT: tuple[int, int] = (455, 28)
PRISON_TOP_LEVEL_RED_DOT_ROI: tuple[int, int, int, int] = (466, 8, 28, 28)
PRISON_LEVEL_MODAL_HEADER_ROI: tuple[int, int, int, int] = (700, 35, 340, 55)
PRISON_LEVEL_MODAL_CLAIM_ROI: tuple[int, int, int, int] = (730, 625, 280, 65)
PRISON_LEVEL_MODAL_CLAIM_POINT: tuple[int, int] = (871, 657)

PRISON_TOP_PRISONER_BAR_POINT: tuple[int, int] = (910, 38)
PRISON_ROSTER_CHECKIN_BTN_ROI: tuple[int, int, int, int] = (1010, 645, 255, 70)
PRISON_ROSTER_CHECKIN_BTN_POINT: tuple[int, int] = (1152, 686)
PRISON_CHECKIN_RECEIPT_DISMISS_POINT: tuple[int, int] = (1176, 570)
PRISON_CHECKIN_STATUS_ROI: tuple[int, int, int, int] = (15, 650, 720, 65)
PRISON_CHECKIN_SELECT_ALL_POINT: tuple[int, int] = (935, 686)
PRISON_CHECKIN_CONFIRM_POINT: tuple[int, int] = (1152, 686)

FINANCE_MODAL_CHECK_ROI: tuple[int, int, int, int] = (560, 150, 560, 340)
FINANCE_TOGGLE_LEFT_ROI: tuple[int, int, int, int] = (1026, 415, 12, 11)
FINANCE_TOGGLE_MID_ROI: tuple[int, int, int, int] = (1044, 415, 14, 11)
FINANCE_TOGGLE_RIGHT_ROI: tuple[int, int, int, int] = (1058, 415, 12, 11)
FINANCE_TOGGLE_POINT: tuple[int, int] = (1050, 420)
FINANCE_DISMISS_POINT: tuple[int, int] = (120, 660)

ORDERS_DELETE_BTN_ROI: tuple[int, int, int, int] = (595, 585, 115, 95)
ORDERS_DELETE_BTN_POINT: tuple[int, int] = (645, 628)
SHOP_ITEMS_SCROLL_DOWN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((820, 560), (820, 260))

# 原料车间选人开工与生产车间「车间编辑」（快速编队/设组长/机器升级）
RAW_PROD_ACTION_ROI: tuple[int, int, int, int] = (30, 635, 480, 75)
RAW_PROD_START_POINT: tuple[int, int] = (265, 672)
RAW_PROD_WORKERS_ROI: tuple[int, int, int, int] = (530, 260, 420, 55)
RAW_PROD_SELECT_PRISONER_POINT: tuple[int, int] = (885, 668)
RAW_PROD_PICKER_GRID_ROI: tuple[int, int, int, int] = (20, 80, 1240, 455)
RAW_PROD_PICKER_SCROLL_GRID_ROI: tuple[int, int, int, int] = (20, 80, 1240, 550)
PRISONER_PICKER_SCROLL_DOWN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((640, 520), (640, 200))
PRISON_TOOLTIP_EXIT_ROI: tuple[int, int, int, int] = (450, 650, 380, 65)
RAW_PROD_PICKER_CARD_CENTERS: tuple[tuple[int, int], ...] = (
    (118, 190),
    (326, 190),
    (534, 190),
    (742, 190),
    (950, 190),
    (1158, 190),
    (118, 420),
    (326, 420),
    (534, 420),
    (742, 420),
    (950, 420),
    (1158, 420),
)
RAW_PROD_PICKER_COUNT_ROI: tuple[int, int, int, int] = (20, 645, 360, 65)
RAW_PROD_PICKER_QUICK_BTN_ROI: tuple[int, int, int, int] = (810, 640, 240, 70)
RAW_PROD_PICKER_QUICK_BTN_POINT: tuple[int, int] = (932, 672)
RAW_PROD_PICKER_CONFIRM_POINT: tuple[int, int] = (1152, 672)
PRISONER_PICKER_FILTER_BTN_ROI: tuple[int, int, int, int] = (1100, 12, 170, 58)
PRISONER_PICKER_FILTER_BTN_POINT: tuple[int, int] = (1185, 42)
PRISONER_PICKER_FILTER_MODAL_ROI: tuple[int, int, int, int] = (160, 140, 960, 460)
PRISONER_PICKER_FILTER_SPEC_ALL_POINT: tuple[int, int] = (361, 382)
PRISONER_PICKER_FILTER_SPEC_CUT_POINT: tuple[int, int] = (522, 382)
PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT: tuple[int, int] = (685, 382)
PRISONER_PICKER_FILTER_CANCEL_POINT: tuple[int, int] = (320, 561)
PRISONER_PICKER_FILTER_CONFIRM_POINT: tuple[int, int] = (953, 561)

WORKSHOP_ENTER_EDIT_POINT: tuple[int, int] = (1134, 634)
WS_EDIT_PANEL_CHECK_ROI: tuple[int, int, int, int] = (30, 470, 380, 60)
WS_EDIT_QUICK_TEAM_POINT: tuple[int, int] = (120, 496)
WS_EDIT_APPLY_POINT: tuple[int, int] = (1180, 496)
WS_EDIT_LEADER_TOP_ROI: tuple[int, int, int, int] = (770, 8, 250, 62)
WS_EDIT_SET_LEADER_ROI: tuple[int, int, int, int] = (610, 620, 150, 85)
WS_EDIT_SET_LEADER_POINT: tuple[int, int] = (675, 656)
WS_EDIT_MACHINE_COST_ROI: tuple[int, int, int, int] = (945, 610, 185, 95)
WS_EDIT_MACHINE_UPGRADE_ROI: tuple[int, int, int, int] = (1120, 620, 150, 85)
WS_EDIT_MACHINE_UPGRADE_POINT: tuple[int, int] = (1192, 656)
WS_EDIT_MACHINE_SLOT_CENTERS: tuple[tuple[int, int], ...] = (
    (140, 155),
    (140, 275),
    (140, 395),
    (340, 155),
    (340, 275),
    (340, 395),
)
WS_EDIT_QUICK_SORT_EFF_POINT: tuple[int, int] = (885, 42)


# ---------------- 通道无关像素安全护栏 ----------------


def _safe_merge(
    entries: Sequence[Mapping[str, Any]],
    *,
    max_gap_x: int = 10,
    max_row_diff: float = 12.0,
    separate_prices: bool = False,
) -> list[dict[str, Any]]:
    """合并同一行相近带框 OCR 条目，同时保留无坐标框条目以兼容轻量单元测试输入。"""
    boxed: list[Mapping[str, Any]] = []
    unboxed: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if separate_prices:
            entry = dict(entry, text=amount_text(entry.get("text")))
        if _entry_box(entry) is not None:
            boxed.append(entry)
        else:
            text = _clean_text(entry.get("text"))
            if text:
                unboxed.append({"text": text, "score": entry_score(entry)})
    merged = _merge_horizontal_adjacent(
        boxed, max_gap_x=max_gap_x, max_row_diff=max_row_diff, separate_prices=separate_prices,
    )
    return merged + unboxed


def sample_roi_mean_brightness(
    image: Any,
    roi: tuple[int, int, int, int],
) -> Optional[float]:
    """按 1280x720 比例采样区域均值亮度（通道无关，空图或异常形状返回 None）。"""
    if image is None:
        return None
    try:
        arr = np.asarray(image)
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return None
    return float(patch.mean())


def _verify_left_white_right_dark_tabs(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
    *,
    left_roi: tuple[int, int, int, int],
    right_roi: tuple[int, int, int, int],
    required_left_keyword: str,
    context_label: str,
) -> tuple[bool, str]:
    left_mean = sample_roi_mean_brightness(image, left_roi)
    right_mean = sample_roi_mean_brightness(image, right_roi)
    if left_mean is None or right_mean is None:
        return False, f"{context_label}：截图无效，无法完成双重像素校验。"
    joined_ocr = "".join(_clean_text(e.get("text")) for e in tab_ocr_entries if isinstance(e, Mapping))
    if required_left_keyword not in joined_ocr:
        return False, f"{context_label}：OCR 未检测到「{required_left_keyword}」安全页签（当前：{joined_ocr or '空'}）。"
    if left_mean < 215.0 or right_mean > 85.0:
        return (
            False,
            f"{context_label}：左右页签高亮异常（左均值={left_mean:.1f}，右均值={right_mean:.1f}），怀疑处于危险页签，已拦截。",
        )
    return True, "ok"


def warehouse_coin_unit_price(tab_entries: Sequence[Mapping[str, Any]]) -> int | None:
    """Read the unit price printed on the coin tab, excluding the remaining count."""
    prices: set[int] = set()
    for entry in tab_entries:
        center = _entry_center(entry)
        if center is None or not (center[0] < 640 and 410 <= center[1] <= 485):
            continue
        text = re.sub(r"剩余\s*\d+\s*次?", "", amount_text(entry.get("text"))).strip()
        if not re.search(r"\d", text):
            if amount_fragment(text):
                return None
            continue
        price = parse_compact_amount(text.removeprefix("铁盟币").lstrip(":： "), allow_yi=False)
        if entry_score(entry) < 0.8 or price is None or price < 1000:
            return None
        prices.add(price)
    return prices.pop() if len(prices) == 1 else None


def has_warehouse_left_coin_price(tab_ocr_entries: Sequence[Mapping[str, Any]]) -> bool:
    return warehouse_coin_unit_price(tab_ocr_entries) is not None


def verify_warehouse_coins_tab_safe(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
) -> tuple[bool, str]:
    """仓库扩容确认前硬护栏：左侧「铁盟币」必须高亮白底（>=215）且右侧「桦石」必须暗灰（<=85）。"""
    left_mean = sample_roi_mean_brightness(image, WAREHOUSE_MODAL_COIN_PATCH_ROI)
    right_mean = sample_roi_mean_brightness(image, WAREHOUSE_MODAL_HUASHI_PATCH_ROI)
    if left_mean is None or right_mean is None:
        return False, "仓库扩容护栏：截图无效，无法完成双重像素校验。"
    entries = [e for e in tab_ocr_entries if isinstance(e, Mapping)]
    joined_ocr = "".join(_clean_text(e.get("text")) for e in entries)
    for entry in entries:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if "桦石" in text and (center is None or center[0] < 640) and "铁盟币" not in joined_ocr:
            return False, f"仓库扩容护栏：左侧页签疑似出现「桦石」（当前：{joined_ocr}），已拦截。"
    if "铁盟币" not in joined_ocr and not has_warehouse_left_coin_price(entries):
        return False, f"仓库扩容护栏：OCR 未检测到「铁盟币」或左侧合法铁盟币价格（当前：{joined_ocr or '空'}）。"
    if left_mean < 215.0 or right_mean > 85.0:
        return (
            False,
            f"仓库扩容护栏：左右页签高亮异常（左均值={left_mean:.1f}，右均值={right_mean:.1f}），怀疑处于危险页签，已拦截。",
        )
    return True, "ok"


def verify_power_room_upgrade_tab_safe(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
) -> tuple[bool, str]:
    """电力中心建造确认前硬护栏：左侧「房间升级」必须高亮白底（>=215）且右侧「安装电机」必须暗灰（<=85）。"""
    return _verify_left_white_right_dark_tabs(
        image,
        tab_ocr_entries,
        left_roi=POWER_TAB_ROOM_UPGRADE_PATCH_ROI,
        right_roi=POWER_TAB_MOTOR_PATCH_ROI,
        required_left_keyword="房间升级",
        context_label="电力中心护栏",
    )


# ---------------- 子界面 OCR 解析器 ----------------


def is_orders_foyer_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否位于黑月订单站门面页（需再点「运输订单」进入日单卡片页）。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return (
        "运输订单" in joined
        and "需求物资" not in joined
        and "奖励物品" not in joined
    )


def parse_order_stock(raw: str, demand: int) -> int | None:
    """只读独立库存格，兼容件数和已有/需求。分母必须与本张订单的需求量一致。"""
    text = normalize_number(raw)
    text = re.sub(r"^(?:现有|库存)[:：]?", "", text).lstrip("×xX").removesuffix("件")
    if re.search(r"(?:^|/)0\d", text):
        return None  # 数字框裁掉首位时常见 059 等尾数
    if "/" in text:
        pair = parse_fraction(text, max_digits=6)
        return pair[0] if pair and pair[1] == demand else None
    return parse_integer(text, max_digits=6)


def order_stock_digit_count_matches(frame: Any, stock: int) -> bool:
    """确认库存冲突仅因数字行末尾多读一位，不能从像素直接推断库存。"""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[:2] != (720, 1280) or frame.shape[2] < 3:
        return False
    # 交付按钮图标下方为居中的白色数字，背景花纹为金色。只计完整的独立字符。
    strip = frame[640:656, 814:874, :3]
    mask = strip.min(axis=2) > 135
    edges = np.flatnonzero(np.diff(np.r_[0, mask.any(axis=0), 0]))
    if len(edges) != 2 * len(str(stock)) or abs(int(edges[0] + edges[-1]) - 60) > 6:
        return False
    return all(2 <= right - left <= 10 and 8 <= mask[:, left:right].any(axis=1).sum() <= 15
               for left, right in edges.reshape(-1, 2))


def confirm_zero_order_stock(frame: Any, probes: Sequence[tuple[int | None, float]]) -> bool:
    """缺货按钮未读到数量时，仅核对 OCR 提出的单个 0，供规划使用。"""
    # 防弹背心的最窄高度裁剪曾将 0 读作 10。只接受比三个 0 都弱的这个冲突。
    zeros = sorted(score for value, score in probes if value == 0)
    # 第四框也为 0 时，弱读数只作弃权，仍须有三框达标和下方独立字形证据。
    if (len(probes) != 4 or len(zeros) < 3 or not all(0 < score <= 1 for score in zeros)
            or zeros[-3] < .40 or zeros[-2] < .60
            or any(value != 0 and not (value == 10 and 0 < score < .40) for value, score in probes)):
        return False
    if not order_stock_digit_count_matches(frame, 0):
        return False

    # 先排除多位数，再核实白字轮廓。0 的中央两列必须留空，两侧连续，上下封口。
    mask = frame[640:656, 814:874, :3].min(axis=2) > 135
    rows, cols = np.nonzero(mask)
    glyph = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    height, width = glyph.shape
    if not (10 <= height <= 13 and 6 <= width <= 8):
        return False
    center = width // 2
    middle = glyph[2:-2]
    return bool(
        glyph[:2, center:center + 2].all(axis=1).any()
        and glyph[-2:, center:center + 2].all(axis=1).any()
        and not middle[:, center:center + 2].any()
        and middle[:, :center].any(axis=1).all()
        and middle[:, center + 2:].any(axis=1).all()
    )


def planning_zero_score(
    frame: Any, probes: Sequence[tuple[int | None, float]], entries: Sequence[Mapping[str, Any]],
) -> float:
    """四裁、独立文字框及字形均支持 0 时保留独立框的分数，单帧不作结论。"""
    if (len(probes) != 4 or not all(v == 0 and .6 <= s <= 1 for v, s in probes)
            or sum(s >= .7 for _, s in probes) < 2):
        return 0.0
    score = 0.0
    for entry in entries:
        pt = _entry_center(entry)
        if not pt or not (810 <= pt[0] <= 878 and 638 <= pt[1] <= 656):
            continue
        text = normalize_number(entry.get("text"))
        if re.search(r"\d", text) and text != "0":
            return 0.0
        box = _entry_box(entry)
        if (text == "0" and "score" in entry and abs(pt[0] - 844) <= 4 and box
                and 4 <= box[2] <= 12 and 7 <= box[3] <= 16):
            score = max(score, entry_score(entry))
    if (not score or not isinstance(frame, np.ndarray) or frame.ndim != 3
            or frame.shape[:2] != (720, 1280) or frame.shape[2] < 3):
        return 0.0
    # 先在宽框排除多位白字，不能只裁末位。缩放后的 0 两侧可能有少量断笔，
    # 但中间仍应留白，上下有封口，区别于 1、5、8 和空白。
    mask = frame[640:656, 814:874, :3].min(axis=2) > 135
    cols = np.flatnonzero(mask.sum(axis=0) >= 2)
    if (not len(cols) or not 5 <= cols[-1] - cols[0] + 1 <= 11
            or abs(int(cols[0] + cols[-1]) - 59) > 7):
        return 0.0
    strip = mask[:, cols[0]:cols[-1] + 1]
    rows = np.flatnonzero(strip.any(axis=1))
    glyph = strip[rows[0]:rows[-1] + 1]
    h, w = glyph.shape
    if not 8 <= h <= 15:
        return 0.0
    for x in {w // 2, (w - 1) // 2}:
        middle = glyph[2:-2]
        if (not middle[:, x].any() and glyph[:2, x].any() and glyph[-2:, x].any()
                and middle[:, :x].any(axis=1).sum() >= len(middle) - 1
                and middle[:, x + 1:].any(axis=1).sum() >= len(middle) - 1):
            return score
    return 0.0


def selected_order_slot(frame: Any) -> int | None:
    """右侧八行须有唯一蓝底选中行。相同商品的不同订单不能靠名称区分。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[:2] != (720, 1280) or frame.shape[2] < 3):
        return None
    selected = None
    for row, (_, y) in enumerate(ORDERS_SLOT_POINTS):
        # 取标题背景，避开最右侧的商品图标。双端样本选中行覆盖率 79%–89%，其余行低于 1%。
        b, g, r = frame[y - 20:y + 20, 1100:1180, :3].astype(np.int16).transpose(2, 0, 1)
        blue = np.mean((b > 180) & (b - g > 45) & (g - r > 30))
        if blue > .20:
            if selected is not None or blue < .60:
                return None
            selected = row
    return selected


def order_row_labels(entries: Sequence[Mapping[str, Any]], y: int) -> set[str]:
    """只读目标槽的中文标题或调度状态，排除英文副行和相邻订单。"""
    return {
        text for entry in accepted_entries(entries, min_score=.8)
        if (point := _entry_center(entry)) and 1030 <= point[0] < 1270 and abs(point[1] - y) < 32
        and re.search(r"[\u4e00-\u9fff]", text := _clean_text(entry.get("text")))
    }


ORDER_DISPATCHING = "订单调度中"
_DISPATCH_ROW = re.compile(r"(?:订单)?调度中(?:\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)?")


def order_slot_dispatching(entries: Sequence[Mapping[str, Any]], y: int) -> bool:
    labels = order_row_labels(entries, y)
    return bool(labels) and all(_DISPATCH_ROW.fullmatch(text) for text in labels)


def order_slot_titles(entries: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """整列对账必须逐行且唯一；倒计时变化不改变调度身份。"""
    titles = []
    for _, y in ORDERS_SLOT_POINTS:
        labels = order_row_labels(entries, y)
        if len(labels) != 1:
            return ()
        title, = labels
        titles.append(ORDER_DISPATCHING if _DISPATCH_ROW.fullmatch(title) else title)
    return tuple(titles)


def confirmed_order_shift(before: tuple[str, ...], after: tuple[str, ...], index: int) -> bool:
    """两端非末单完成后，后续订单逐行前移，尾部新增一个调度位。"""
    if len(before) != len(ORDERS_SLOT_POINTS) or len(after) != len(before) or after[-1] != ORDER_DISPATCHING:
        return False
    # 只接受连续的有效订单和可选的末尾调度。目标与相邻行同名时仅凭列表不能排除错位。
    count = before.index(ORDER_DISPATCHING) if ORDER_DISPATCHING in before else len(before)
    if not 0 <= index < count - 1 or any(v != ORDER_DISPATCHING for v in before[count:]):
        return False
    removed = [i for i in range(count) if before[:i] + before[i + 1:] == after[:-1]]
    return removed == [index]


def order_detail_matches(body: Sequence[Mapping[str, Any]], item_name: str) -> bool:
    """页首标题和需求行要同时指向该商品，不能将上一单标题拼到下一单数量上。"""
    entries = accepted_entries(body, min_score=.8)
    for left, top, right, bottom in ((450, 150, 1020, 203), (660, 240, 890, 315)):
        labels = {
            text for entry in entries if (point := _entry_center(entry))
            and left <= point[0] <= right and top <= point[1] <= bottom
            and re.search(r"[\u4e00-\u9fff]", text := _clean_text(entry.get("text")))
        }
        if labels != {item_name}:
            return False
    return True


def order_cancel_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    """仅点删除弹窗底部左侧唯一的取消按钮，拒绝仅识别到提示句的画面。"""
    left_buttons = [
        (_clean_text(e.get("text")), pt) for e in accepted_entries(entries, min_score=.8)
        if (pt := _entry_center(e)) and 220 <= pt[0] < 640 and 480 <= pt[1] < 620
        and _clean_text(e.get("text")) in ("取消", "确认", "确定", "兑换")
    ]
    if len(left_buttons) == 1 and left_buttons[0][0] == "取消":
        return left_buttons[0][1]
    return None


def parse_single_order_card(
    body_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
    *,
    order_type: str = "daily",
    catalog: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """从黑月「运输订单」单卡视图解析货物名、需求数量、现有库存与可交付状态。"""
    resolved_type = "weekly" if order_type == "weekly" else "daily"
    merged_body = _merge_horizontal_adjacent(accepted_entries(body_entries), max_gap_x=22, max_row_diff=14.0)
    known_names = _known_order_item_names(catalog)

    item_name = ""
    best_name_y = 10_000
    demands: list[int] = []

    for entry in merged_body:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 550
        cy = center[1] if center else 220

        # 过滤右侧栏与底部奖励栏，避免误读右侧订单列表或底部奖励金币
        if cx > 1030 or cy > 340 or cy < 150:
            continue

        matched_known = next((name for name in known_names if name in text), None)
        if matched_known and cy < best_name_y:
            item_name = matched_known
            best_name_y = cy
        elif (
            not item_name
            and 450 <= cx <= 880
            and 155 <= cy <= 325
            and re.fullmatch(r"[\u4e00-\u9fff]{2,8}", text)
            and text not in ORDER_UI_STOPWORDS
            and not text.endswith("锁")
        ):
            item_name = text
            best_name_y = cy

        # 需求数量单独位于数量框 (x=660..1030, y=215..325)
        if 660 <= cx <= 1030 and 215 <= cy <= 325 and "/" not in text:
            val = parse_integer(text, max_digits=5)
            if val is not None and 10 <= val <= 5000:
                demands.append(val)

    demand_qty = unique_value(demands)
    if not item_name or demand_qty is None:
        return None

    # PC 和 MuMu 都可能把低分的 T/C 或图标数字拼到“物资不足”，应在拼接前剔除。
    merged_btn = _merge_horizontal_adjacent(
        accepted_entries(btn_entries), max_gap_x=20, max_row_diff=14.0, separate_prices=True,
    )
    btn_parts: list[str] = []
    stock_values: list[int] = []
    for entry in merged_btn:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 750
        if 600 <= cx <= 885:
            stock = parse_order_stock(text, demand_qty)
            if stock is not None:
                # 单个弱读数不能证明库存，也不能拼进按钮名阻断独立的数字框核实。
                if entry_score(entry) >= .90:
                    stock_values.append(stock)
                continue
        btn_parts.append(text)

    stock_owned = unique_value(stock_values)
    btn_text = "".join(btn_parts)
    deliverable = ("交付" in btn_text) and ("不足" not in btn_text)
    return {
        "item_name": item_name,
        "quantity": int(demand_qty),
        "stock_owned": stock_owned,
        "stock_known": stock_owned is not None,
        "deliverable": deliverable,
        "button_text": btn_text,
        "order_type": resolved_type,
    }


def is_exchange_shop_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前界面是否为「整顿中心商店 / 研发中心」页面。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return any(kw in joined for kw in ("研发配方", "兑换道具", "整顿中心商店"))


def _extract_pill_numeric(
    entries: Sequence[Mapping[str, Any]],
    *,
    min_num_cx: int,
) -> Optional[int]:
    # 商店右上角的金额在窗口入场时从上方滑入。此时可能同时读到
    # 背景的电力分数和只剩半行的金额，不能按最长数字或历史位数补全。
    candidates: set[int] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        box = _entry_box(entry)
        if box is None:
            continue
        x, y, width, height = box
        if x + width / 2 < min_num_cx:
            continue
        text = normalize_number(str(entry.get("text") or ""))
        if not re.search(r"[0-9]", text):
            if text != "+" and amount_fragment(text):
                return None
            continue
        if (not 14 <= height <= 32 or not 25 <= y + height / 2 <= 46
                or width <= 0 or entry_score(entry) < 0.95):
            return None
        value = parse_integer(text)
        if value is None:
            return None
        candidates.add(value)
    return next(iter(candidates)) if len(candidates) == 1 else None


def parse_exchange_shop_top_bar(
    ticket_entries: Sequence[Mapping[str, Any]],
    coin_entries: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """从整顿中心商店右上角双胶囊读取精确工票与铁盟币数值。"""
    result: dict[str, int] = {}
    tickets = _extract_pill_numeric(ticket_entries, min_num_cx=920)
    if tickets is not None:
        result["work_tickets"] = tickets
    coins = _extract_pill_numeric(coin_entries, min_num_cx=1125)
    if coins is not None:
        result["coins"] = coins
    return result


def parse_exchange_shop_recipe_rows(
    body_entries: Sequence[Mapping[str, Any]],
    *,
    catalog: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """解析整顿中心商店「研发配方」前 4 行商品名称、锁定状态、余量与花费。"""
    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    rush_names = sorted(
        (
            str(item.get("name") or "").strip()
            for item in (strategy.get("rush_leveling_goods") or ())
            if isinstance(item, Mapping) and str(item.get("name") or "").strip()
        ),
        key=len,
        reverse=True,
    )
    row_bands = ((145, 275), (276, 405), (406, 535), (536, 668))
    # 使用紧邻间隔避免把相邻材料格（如 31.8m/180k 与 7.7k/1.8k）误合并
    merged = _safe_merge(body_entries, max_gap_x=6, separate_prices=True)

    buckets: list[list[dict[str, Any]]] = [[] for _ in row_bands]
    for entry in merged:
        center = _entry_center(entry)
        if center is None:
            continue
        cy = center[1]
        for idx, (y1, y2) in enumerate(row_bands):
            if y1 <= cy <= y2:
                buckets[idx].append(entry)
                break

    rows: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        joined = "".join(_clean_text(e.get("text")) for e in bucket)
        upper = joined.upper()

        recipe_name = ""
        for entry in bucket:
            t = _clean_text(entry.get("text"))
            if any(sfx in t for sfx in ("缝制法", "粘制法", "织造法", "剪裁法", "取制法", "制造法", "缝制指南")):
                recipe_name = t
                break
        if not recipe_name:
            continue

        base_good = next((g for g in rush_names if g in recipe_name), "")
        sold_out = "已售罄" in joined or "已兑换完" in joined
        locked = ("LEVEL" in upper) or ("等级" in joined) or sold_out
        rem_match = re.search(r"剩余\s*(\d+)\s*次", joined)
        remaining = 0 if sold_out else int(rem_match.group(1)) if rem_match else 1

        coin_cost = 0
        ticket_cost = 0
        for entry in bucket:
            t = _clean_text(entry.get("text"))
            if "/" not in t:
                continue
            center = _entry_center(entry)
            cx = center[0] if center else 750
            pair = parse_quoted_pair(entry, bucket, _entry_center, billion_balance_side="left" if 650 <= cx < 785 else None)
            cost_val = pair[1] if pair else -1
            if 650 <= cx < 785:
                coin_cost = cost_val if coin_cost == 0 else -1
            elif 785 <= cx < 900:
                ticket_cost = cost_val if ticket_cost == 0 else -1

        if not locked and (coin_cost <= 0 or ticket_cost <= 0):
            continue

        y1, _y2 = row_bands[idx]
        exchange_point = (1152, y1 + 56)
        for entry in bucket:
            if "EXCHANGE" in _clean_text(entry.get("text")).upper():
                center = _entry_center(entry)
                if center is not None:
                    exchange_point = center
                    break
        rows.append(
            {
                "row_index": idx,
                "recipe_name": recipe_name,
                "base_good_name": base_good,
                "locked": locked,
                "remaining": remaining,
                "coin_cost": coin_cost,
                "ticket_cost": ticket_cost,
                "exchange_point": exchange_point,
            }
        )
    return rows


def find_room_bubble_point(
    bubble_entries: Sequence[Mapping[str, Any]],
    keyword: str,
    fallback: tuple[int, int],
) -> Optional[tuple[int, int]]:
    """在聚焦房间右侧黄色气泡区查找指定按钮（「建设」「生产」「详情」），未见则不盲点。"""
    target_kw = _clean_text(keyword)
    if not target_kw:
        return None
    merged = _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if target_kw in text:
            return _entry_center(entry) or fallback
    return None


def parse_room_build_panel(
    panel_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析房间建造面板（建造按钮可行性、所需铁盟币与所需工票）。"""
    merged_panel = _safe_merge(panel_entries, max_gap_x=6, separate_prices=True)
    merged_btn = _safe_merge(btn_entries, max_gap_x=14, max_row_diff=12.0)

    btn_text = "".join(_clean_text(e.get("text")) for e in merged_btn)
    panel_text = "".join(_clean_text(e.get("text")) for e in merged_panel)
    can_build = (
        ("建造" in btn_text)
        and ("已升级" not in btn_text)
        and ("不足" not in btn_text)
        and ("等级不足" not in panel_text)
        and ("桦石" not in panel_text + btn_text)
    )

    required_coins: Optional[int] = None
    required_tickets: int | None = None
    for entry in merged_panel:
        text = _clean_text(entry.get("text"))
        if "/" not in text or "-/-" in text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 820
        cy = center[1] if center else 520
        if not (430 <= cy <= 570):
            continue
        if cx >= 1010:
            continue
        pair = parse_quoted_pair(entry, merged_panel, _entry_center, billion_balance_side="right" if cx < 890 else None)
        if pair is None or (cx < 890 and pair[0] == 0) or (required_coins if cx < 890 else required_tickets) is not None:
            required_coins = required_tickets = None
            break
        if cx < 890:
            required_coins = pair[0]
        else:
            required_tickets = pair[0]

    return {
        "can_build": can_build,
        "required_coins": required_coins,
        "required_tickets": required_tickets,
        "status_text": btn_text or panel_text,
    }


def is_warehouse_purchase_exhausted(entries: Sequence[Mapping[str, Any]]) -> bool:
    """仓库容量购买卡上明确显示左栏可购买容量数为 0 时，不再尝试打开购买弹窗。"""
    left = [
        (pt[1], _clean_text(e.get("text")))
        for e in entries if isinstance(e, Mapping) and entry_score(e) >= 0.5
        if (pt := _entry_center(e)) is not None and 380 <= pt[0] <= 620
    ]
    return (
        any("仓库容量购买" in text for _, text in left)
        and any("可购买容量数" in text for _, text in left)
        and {text for y, text in left if y >= 500 and text.isdigit()} == {"0"}
    )


def parse_warehouse_modal_remaining(
    tab_entries: Sequence[Mapping[str, Any]],
) -> Optional[int]:
    """仅解析仓库购买弹窗左侧「铁盟币」页签下方的剩余购买次数（x < 645）。"""
    merged = _safe_merge(tab_entries, max_gap_x=10, max_row_diff=12.0, separate_prices=True)
    remaining = set()
    for entry in merged:
        center = _entry_center(entry)
        if center is None or center[0] >= 645:
            continue
        text = _clean_text(entry.get("text"))
        match = re.search(r"剩余\s*(\d+)\s*次", text)
        if match and entry_score(entry) >= 0.8:
            remaining.add(int(match.group(1)))
    return unique_value(remaining)


def parse_warehouse_modal_qty(
    qty_entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """解析仓库容量购买弹窗滑条上方的「当前选中 / 上限」分数（如 1/0、100/100）。"""
    # A zero denominator is only the game's explicit sold-out indicator.
    # Runtime callers populate score even if the recognizer omitted it.
    pair = read_fraction(qty_entries, min_score=0.8, max_digits=5, allow_split=True,
                         require_score=False, allow_zero_total=True).value
    if pair == (1, 0):
        return pair
    return pair if pair and pair[1] and pair[0] <= pair[1] else None


def compute_warehouse_slider_x(target_qty: int, max_qty: int) -> int:
    """按目标购买次数与上限计算仓库扩容滑条在 1280x720 坐标中的目标 X 值。"""
    if max_qty <= 1 or target_qty <= 1:
        return WAREHOUSE_MODAL_SLIDER_X_MIN
    if target_qty >= max_qty:
        return WAREHOUSE_MODAL_SLIDER_X_MAX
    ratio = max(0.0, min(1.0, float(target_qty - 1) / float(max_qty - 1)))
    span = WAREHOUSE_MODAL_SLIDER_X_MAX - WAREHOUSE_MODAL_SLIDER_X_MIN
    return int(round(WAREHOUSE_MODAL_SLIDER_X_MIN + ratio * span))


def parse_predeposit_balance(bal_entries: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """解析原料车间生产页左下角「铁盟币存量」数值。"""
    merged = _safe_merge(bal_entries, max_gap_x=14, max_row_diff=12.0, separate_prices=True)
    return unique_value(
        parse_integer(re.sub(r"^铁?盟币存量[：:]?", "", _clean_text(entry.get("text"))), max_digits=8)
        for entry in merged if entry_score(entry) >= 0.8
    )


def parse_predeposit_modal_qty(
    qty_entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """解析原料预存弹窗中的「当前选中 / 上限」分数（如 1 / 2500000）。"""
    pair = read_fraction(qty_entries, min_score=0.8, allow_split=True, require_score=False).value
    return pair if pair and 0 < pair[0] <= pair[1] else None


def predeposit_split_pair(
    whole: Sequence[Mapping[str, Any]], left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]],
    *, expected_limit: int,
) -> tuple[int, int] | None:
    """仅在分区重读取得独立分隔符、两端整数和已知上限一致时接受粘连行。"""
    def digits(entries: Sequence[Mapping[str, Any]]) -> str:
        parts = sorted(entries, key=lambda row: (_entry_center(row) or (0, 0))[0])
        return "".join(_clean_text(e.get("text")) for e in parts).replace(" ", "").replace("／", "/")

    if not whole or any(entry_score(e) < 0.85 for e in (*whole, *left, *right)):
        return None
    # 第一次识别中 OCR 常将斜杠读成 1。分区重读必须独立读到斜杠。
    a, b = digits(left), digits(right)
    if not a.endswith("/") and not b.startswith("/"):
        return None
    a, b = a.removesuffix("/"), b.removeprefix("/")
    current, limit = parse_integer(a, max_digits=8), parse_integer(b, max_digits=8)
    if not current or not limit or current > limit or limit != expected_limit:
        return None
    if digits(whole) not in (a + "1" + b, a + "/" + b, a + b):
        return None
    return current, limit


def compute_predeposit_slider_x(target_coins: int, max_coins: int) -> int:
    """按比例计算预存铁盟币滑块在 1280x720 坐标中的目标 X 值。"""
    if max_coins <= 0 or target_coins <= 1:
        return RAW_PREDEPOSIT_SLIDER_X_MIN
    ratio = max(0.0, min(1.0, float(target_coins) / float(max_coins)))
    span = RAW_PREDEPOSIT_SLIDER_X_MAX - RAW_PREDEPOSIT_SLIDER_X_MIN
    return int(round(RAW_PREDEPOSIT_SLIDER_X_MIN + ratio * span))


def find_production_select_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], str]:
    """动态识别生产面板右上方「一键全选」或「一键取消」按钮位置（兼容选配方后抽屉上移）。"""
    merged = _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if "一键取消" in text:
            return _entry_center(entry) or (1183, 496), "cancel_all"
        if "一键全选" in text:
            return _entry_center(entry) or (1183, 559), "select_all"
    return None, "none"


def find_all_production_recipe_card_points(
    card_entries: Sequence[Mapping[str, Any]],
    preferred_targets: Sequence[str],
    *,
    exclude_targets: Sequence[str] = (),
    catalog: Optional[dict[str, Any]] = None,
) -> list[tuple[str, tuple[int, int]]]:
    """按优先级返回当前页全部已解锁且匹配白名单的配方卡片坐标列表（跳过「获取途径」锁卡）。"""
    merged = _safe_merge(card_entries, max_gap_x=10, max_row_diff=12.0)
    locked_xs: list[int] = []
    text_cards: list[tuple[str, int, int]] = []

    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if not text or center is None:
            continue
        cx, cy = center
        if "获取途径" in text:
            locked_xs.append(cx)
            continue
        if len(text) >= 2:
            text_cards.append((text, cx, cy))

    unlocked_cards = [
        (text, cx, cy)
        for text, cx, cy in text_cards
        if not any(abs(cx - lx) <= 85 for lx in locked_xs)
    ]

    excluded = {_clean_text(t) for t in exclude_targets if _clean_text(t)}
    ordered_targets: list[str] = []
    seen_targets: set[str] = set()
    for t in preferred_targets:
        ct = _clean_text(t)
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)

    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    rush_items = [
        item
        for item in (strategy.get("rush_leveling_goods") or ())
        if isinstance(item, Mapping) and bool(item.get("daily_recommended", True))
    ]
    rush_items.sort(
        key=lambda g: (
            1 if bool(g.get("defer_until_surplus", False)) else 0,
            -int(g.get("rating") if g.get("rating") is not None else 1),
            int(g.get("guide_index") or 99),
        )
    )
    for item in rush_items:
        ct = _clean_text(item.get("name"))
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)
    for item in strategy.get("profit_harvest_goods") or ():
        if not isinstance(item, Mapping):
            continue
        ct = _clean_text(item.get("name"))
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)

    results: list[tuple[str, tuple[int, int]]] = []
    used_cards: set[int] = set()
    for target in ordered_targets:
        for card_idx, (card_text, cx, cy) in enumerate(unlocked_cards):
            if card_idx in used_cards:
                continue
            if target in card_text:
                used_cards.add(card_idx)
                results.append((target, (cx, min(650, max(595, cy - 25)))))
                break
    return results


def find_production_recipe_card_point(
    card_entries: Sequence[Mapping[str, Any]],
    preferred_targets: Sequence[str],
) -> Optional[tuple[str, tuple[int, int]]]:
    """在底部配方栏优先选中已解锁且匹配推荐清单的配方卡片，忽略含「获取途径」锁的卡片。"""
    all_pts = find_all_production_recipe_card_points(card_entries, preferred_targets)
    pref_set = {_clean_text(t) for t in preferred_targets if _clean_text(t)}
    for name, pt in all_pts:
        if name in pref_set:
            return name, pt
    return None


def has_red_shortage_text(
    image: Any,
    roi: tuple[int, int, int, int] = PROD_READY_MAT_ROW_ROI,
) -> bool:
    """检测排产物料数字区是否存在缺料红字（区分实机白字被误识斜杠与真红字 0/req）。"""
    if image is None:
        return False
    try:
        arr = np.asarray(image)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return False
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return False
    b = patch[..., 0].astype(int)
    g = patch[..., 1].astype(int)
    r = patch[..., 2].astype(int)
    red_pixels = int(np.count_nonzero((r >= 165) & (g <= 100) & (b <= 100) & ((r - np.maximum(g, b)) >= 70)))
    min_pixels = max(4, int(round(5.0 * (img_w * img_h) / (1280.0 * 720.0))))
    return red_pixels >= min_pixels


def parse_production_ready_panel(
    panel_entries: Sequence[Mapping[str, Any]],
    *,
    image: Any = None,
) -> dict[str, Any]:
    """解析选定配方与囚犯后右下角面板的原料充足度与「确定」状态。"""
    merged = _safe_merge(panel_entries, max_gap_x=10, max_row_diff=12.0)
    joined = "".join(_clean_text(e.get("text")) for e in merged)
    has_confirm = ("确定" in joined) and ("请先选择生产人员和配方" not in joined)

    ratios: list[tuple[int, int]] = []
    bare_nums: list[int] = []
    has_mat_row_number = False
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or "-/-" in text:
            continue
        center = _entry_center(entry)
        if "/" in text:
            if center is not None:
                cx, cy = center
                if not (545 <= cy <= 650 and cx <= 1065):
                    continue
            frac = _parse_fraction(text)
            if frac is not None and frac[1] > 0:
                ratios.append(frac)
                continue
            lead_slash = re.fullmatch(r"/\s*(\d{1,5})", text)
            if lead_slash is not None:
                req_val = int(lead_slash.group(1))
                if req_val > 0:
                    ratios.append((0, req_val))
            continue

        # 物料数量带孤立整数：可能是缺料红字 "0/" 被吞（如 12/48），也可能是充足白字 "/" 被误识成 "7"（如 1967）
        if center is not None and re.fullmatch(r"\d{1,5}", text):
            cx, cy = center
            if 595 <= cy <= 645 and 785 <= cx <= 1065:
                req_val = int(text)
                if req_val > 0:
                    has_mat_row_number = True
                    bare_nums.append(req_val)

    valid_image = False
    if image is not None:
        try:
            arr = np.asarray(image)
            valid_image = arr.ndim == 3 and arr.shape[2] >= 3 and arr.shape[0] > 0 and arr.shape[1] > 0
        except Exception:
            valid_image = False

    if valid_image:
        if has_red_shortage_text(image, PROD_READY_MAT_ROW_ROI):
            materials_sufficient = False
        elif ratios:
            materials_sufficient = all(owned >= req and req > 0 for owned, req in ratios)
        elif has_mat_row_number or (has_confirm and ("所需材料" in joined or "预估产量" in joined)):
            materials_sufficient = True
        else:
            materials_sufficient = False
    else:
        for val in bare_nums:
            if 1 <= val <= 300:
                ratios.append((0, val))
        has_slashed_concat = any(val > 300 for val in bare_nums)
        if ratios:
            materials_sufficient = all(owned >= req and req > 0 for owned, req in ratios)
        elif has_slashed_concat:
            materials_sufficient = True
        else:
            materials_sufficient = False

    return {
        "has_confirm": has_confirm,
        "materials_sufficient": materials_sufficient,
        "material_ratios": ratios,
    }


def exchange_confirmation_matches(entries: Sequence[Mapping[str, Any]], item: str, coins: int, tickets: int) -> bool:
    """Check an explicit quote or the game's single-item “以上素材” confirmation."""
    target = _clean_text(item)
    text = "".join(_clean_text(entry.get("text")) for entry in entries)
    if not target or "桦石" in text:
        return False
    text = text.replace("，", ",").replace("：", ":")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    # Only a one-item purchase may use the quote from the selected row.
    product = re.search(
        r"兑换[「『【“]?" + re.escape(target) + r"[」』】”]?(?:[×xX*]1)?(?=吗|[？?。！!]|取消|确定|确认|$)", text
    )
    if product is None:
        return False
    text = text[:product.start()] + "兑换" + text[product.end():]
    amount = r"\d+(?:\.\d+)?[kKmMwW万亿]?"
    currency = r"铁盟币|工票"
    quotes = re.compile(rf"({amount})({currency})|({currency})[:×]?({amount})")
    seen = set()
    expected = {"铁盟币": coins, "工票": tickets}
    for quote in quotes.finditer(text):
        unit = quote[2] or quote[3]
        if unit in seen or parse_cn_number(quote[1] or quote[4]) != expected[unit]:
            return False
        seen.add(unit)
    remainder = quotes.sub("", text)
    if re.search(r"[\d￥$]|铁盟币|工票|金币|钻石|贝壳|资材券", remainder):
        return False
    if seen:
        return all(unit in seen for unit, cost in expected.items() if cost > 0)
    return "消耗以上素材兑换" in text or "消耗以上材料兑换" in text


def find_modal_confirm_button_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在全宽确认弹窗底部按钮带查找「确定 / 确认 / 兑换」按钮，避开中部提示句。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or len(text) > 4:
            continue
        center = _entry_center(entry)
        if center is None or center[1] < 480:
            continue
        if text in ("确定", "确认", "兑换"):
            return center
    return None


def find_todo_claim_button_points(
    entries: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int]]:
    """按从上到下顺序返回「事项一览」右侧可点击的「领取」按钮坐标列表。"""
    pts: list[tuple[int, int]] = []
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or "已领取" in text or "领取" not in text:
            continue
        center = _entry_center(entry)
        if center is not None:
            pts.append(center)
    pts.sort(key=lambda pt: pt[1])
    return pts


def parse_prisoner_checkin_counts(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """解析「办理入住」页底栏的待办理与整顿中囚犯人数：(waiting_current, active_current, active_capacity)。"""
    merged = _safe_merge(entries, max_gap_x=18, max_row_diff=14.0)
    joined = " ".join(_clean_text(e.get("text")) for e in merged if _clean_text(e.get("text")))

    waiting: Optional[int] = None
    active_cur: Optional[int] = None
    active_cap: Optional[int] = None

    m_wait = re.search(r"未整顿囚犯数量[^0-9]*([0-9]+)\s*/\s*([0-9]+)", joined)
    if m_wait:
        waiting = int(m_wait.group(1))
    elif "暂无囚犯" in joined:
        waiting = 0

    m_active = re.search(r"整顿中囚犯数量[^0-9]*([0-9]+)\s*/\s*([0-9]+)", joined)
    if m_active:
        active_cur = int(m_active.group(1))
        active_cap = int(m_active.group(2))

    return waiting, active_cur, active_cap


def parse_prisoner_checkin_receipt(entries: Sequence[Mapping[str, Any]]) -> int | None:
    """成功文书与刑满日报都有编号和英文页脚。只认标题人数，不能按可见卡片数推算。"""
    counts: set[int] = set()
    body = False
    for row in entries:
        text = _clean_text(row.get("text"))
        if any(word in text for word in ("确认", "取消", "是否", "消耗", "购买", "刑满", "越狱", "未整顿")):
            return None
        point = _entry_center(row)
        if not point or entry_score(row) < .8:
            continue
        x, y = point
        if 360 <= x <= 800 and 40 <= y <= 105:
            title = re.fullmatch(r"成功办理([1-9][0-9]{0,2})名囚犯入?狱[!！]?", text)
            if title:
                counts.add(int(title[1]))
        if 810 <= x <= 1020 and 120 <= y <= 605:
            body |= bool(re.fullmatch(r"(?:编号[：:]?[0-9]{4,8}|刑期[0-9]+天)", text))
    return counts.pop() if body and len(counts) == 1 else None


def confirmed_recorded_orders(entries: Sequence[Mapping[str, Any]]) -> bool:
    """订单记录窗口必须同时有专属标题和底部退出提示。"""
    title = tip = False
    for row in entries:
        text = _clean_text(row.get("text"))
        if any(word in text for word in ("确认", "取消", "是否", "消耗", "删除", "丢失")):
            return False
        point = _entry_center(row)
        if not point or entry_score(row) < .8:
            continue
        x, y = point
        if 405 <= x <= 705 and 65 <= y <= 145:
            title |= text == "已记录订单"
        if 520 <= x <= 780 and 660 <= y <= 710:
            tip |= text in ("触碰空白区域退出", "触碰空自区域退出")
    return title and tip


def detect_finance_auto_refill_state(image: Any) -> Optional[bool]:
    """用通道无关像素亮度判断财务中心「保证金低于80%自动补满」开关状态（True=已开，False=关闭，None=无法确认）。"""
    left_mean = sample_roi_mean_brightness(image, FINANCE_TOGGLE_LEFT_ROI)
    mid_mean = sample_roi_mean_brightness(image, FINANCE_TOGGLE_MID_ROI)
    if left_mean is None or mid_mean is None:
        return None
    if mid_mean >= 100.0 and left_mean >= 90.0:
        return True
    if mid_mean <= 70.0 and (left_mean - mid_mean) >= 45.0:
        return False
    return None


def parse_exchange_shop_item_rows(
    body_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """严格白名单解析「兑换道具」页可安全兑换的一次性项（仅拉普拉斯协议/自观测胶卷，硬屏蔽桦石与再生项）。"""
    whitelist = ("拉普拉斯协议", "自观测胶卷")
    blocked_keywords = ("桦石", "逮捕令", "帮帮券", "囚服", "LEVEL", "等级", "解锁", "已售罄", "已兑换完")
    row_bands = ((132, 275), (276, 405), (406, 535), (536, 668))
    merged = _safe_merge(body_entries, max_gap_x=6, max_row_diff=12.0, separate_prices=True)

    buckets: list[list[dict[str, Any]]] = [[] for _ in row_bands]
    for entry in merged:
        center = _entry_center(entry)
        if center is None:
            continue
        cy = center[1]
        for idx, (y1, y2) in enumerate(row_bands):
            if y1 <= cy <= y2:
                buckets[idx].append(entry)
                break

    rows: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        joined = "".join(_clean_text(e.get("text")) for e in bucket)
        upper = joined.upper()
        if any(bad in joined or bad in upper for bad in blocked_keywords):
            continue

        item_name = next((name for name in whitelist if name in joined), "")
        if not item_name:
            continue

        rem_match = re.search(r"剩余\s*(\d+)\s*次", joined)
        remaining = int(rem_match.group(1)) if rem_match else 1
        if remaining <= 0:
            continue

        ticket_cost = 0
        for entry in bucket:
            t = _clean_text(entry.get("text"))
            if "/" not in t:
                continue
            center = _entry_center(entry)
            cx = center[0] if center else 760
            if cx >= 920:
                continue
            pair = parse_quoted_pair(entry, bucket, _entry_center)
            if pair is None or ticket_cost:
                ticket_cost = 0
                break
            ticket_cost = pair[1]

        if ticket_cost <= 0:
            continue

        y1, _y2 = row_bands[idx]
        exchange_point = (1152, max(195, y1 + 56))
        for entry in bucket:
            t = _clean_text(entry.get("text")).upper()
            center = _entry_center(entry)
            if "EXCHANGE" in t and center is not None and center[0] >= 1040:
                exchange_point = center
                break

        rows.append(
            {
                "row_index": idx,
                "item_name": item_name,
                "remaining": remaining,
                "ticket_cost": ticket_cost,
                "exchange_point": exchange_point,
            }
        )
    return rows


def parse_raw_workshop_prod_status(
    action_entries: Sequence[Mapping[str, Any]],
    workers_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析原料车间生产页当前是否已在运行、可否点击「开始生产」及已上工人数。"""
    action_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(action_entries, max_gap_x=10, max_row_diff=12.0))
    workers_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(workers_entries, max_gap_x=12, max_row_diff=12.0))

    running = ("终止" in action_text) or ("加速" in action_text)
    can_start = ("开始生产" in action_text) and not running

    assigned = 0
    capacity = 6
    m = re.search(r"(\d+)\s*/\s*(\d+)", workers_text)
    if m:
        assigned = int(m.group(1))
        capacity = max(1, int(m.group(2)))

    return {
        "running": running,
        "can_start": can_start,
        "assigned": assigned,
        "capacity": capacity,
    }


def plan_prisoner_worker_allocation(
    total_prisoners: int,
    built_raw_count: int,
    raw_warehouse_used: int,
    prod_ws_count: int = 2,
    *,
    mode: str = "balanced",
) -> dict[str, int]:
    """根据在监囚犯总数、已建原料车间数、原料仓余量及分配策略规划原料车间配员。"""
    total = max(0, int(total_prisoners))
    raw_cnt = max(0, int(built_raw_count))
    raw_used = max(0, int(raw_warehouse_used))
    _ = prod_ws_count
    norm_mode = str(mode or "balanced").strip().lower()

    if norm_mode == "predeposit_only":
        return {"raw_per_room": 0, "prod_reserve": total}
    if total <= 0 or raw_cnt <= 0:
        return {"raw_per_room": 0, "prod_reserve": total}
    if norm_mode == "raw_priority":
        raw_per_room = min(6, total // raw_cnt)
        if raw_per_room <= 0 and total >= raw_cnt:
            raw_per_room = 1
        return {
            "raw_per_room": raw_per_room,
            "prod_reserve": max(0, total - raw_per_room * raw_cnt),
        }
    if total >= raw_cnt * 6 + 6:
        return {"raw_per_room": 6, "prod_reserve": total - raw_cnt * 6}

    if raw_used < 60:
        prod_reserve = min(3, max(0, total - raw_cnt))
    else:
        prod_reserve = min(6, max(1, total // 2))

    raw_budget = max(0, total - prod_reserve)
    raw_per_room = min(6, raw_budget // raw_cnt)
    if raw_per_room <= 0 and total >= raw_cnt:
        raw_per_room = 1
        prod_reserve = total - raw_cnt
    return {
        "raw_per_room": raw_per_room,
        "prod_reserve": max(0, total - raw_per_room * raw_cnt),
    }


_ASSIGNED_ROOM_BADGE_RE = re.compile(r"[仓合舍金室车厂]\s*[1-6](?!\d)")


def find_idle_prisoner_card_points(
    grid_entries: Sequence[Mapping[str, Any]],
    *,
    max_pick: int = 6,
    allow_scrolled_layout: bool = False,
) -> list[tuple[int, int]]:
    """从「选择囚犯 / 快速编队」网格中挑选未忙碌且未选中的囚犯卡片中心坐标（支持翻页布局）。"""
    if max_pick <= 0:
        return []
    max_y = 630.0 if allow_scrolled_layout else 535.0
    badged_slots: set[tuple[int, int]] = set()
    for entry in grid_entries:
        if not isinstance(entry, Mapping):
            continue
        raw_text = _clean_text(entry.get("text"))
        box = _entry_box(entry)
        if not raw_text or box is None:
            continue
        x, y, w, h = box
        cx = x + w / 2.0
        cy = y + h / 2.0
        if cy < 80.0 or cy > max_y or cx < 20.0 or cx > 1265.0:
            continue
        col = min(5, max(0, int((cx - 20.0) // 208.0)))
        dx = cx - (20.0 + col * 208.0)
        if allow_scrolled_layout:
            row = 0 if cy < 195.0 else (1 if cy < 405.0 else 2)
            # 翻页后中行/底行卡片右下角角标偏移区域
            if w <= 56.0 and 148.0 <= dx <= 195.0 and (
                (row == 1 and 325.0 <= cy <= 365.0) or (row == 2 and 545.0 <= cy <= 590.0)
            ):
                badged_slots.add((row, col))
        else:
            row = 0 if cy < 305.0 else 1
            # 卡片右下角所属房间角标区域（如 合1/金2 或被误识成单字符 '8'）
            if w <= 56.0 and 148.0 <= dx <= 195.0 and (
                (row == 0 and 226.0 <= cy <= 250.0) or (row == 1 and 450.0 <= cy <= 474.0)
            ):
                badged_slots.add((row, col))

    merged = _safe_merge(grid_entries, max_gap_x=10, max_row_diff=12.0)
    slot_texts: dict[tuple[int, int], list[str]] = {}

    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if not text or center is None:
            continue
        cx, cy = center
        if cy < 80 or cy > max_y or cx < 20 or cx > 1265:
            continue
        if allow_scrolled_layout:
            row = 0 if cy < 195 else (1 if cy < 405 else 2)
        else:
            row = 0 if cy < 305 else 1
        col = min(5, max(0, int((cx - 20) // 208)))
        slot_texts.setdefault((row, col), []).append(text)

    populated_hints = ("刑期", "%", "剪裁", "织造", "主管", "经理", "包工头", "0000")
    busy_or_selected_hints = ("生产中", "产中", "忙碌", "工作中", "选中", "号工位", "工位", "车间", "原料")

    row_order = (2, 1) if allow_scrolled_layout else (0, 1)
    picked: list[tuple[int, int]] = []
    for row in row_order:
        for col in range(6):
            if (row, col) in badged_slots:
                continue
            joined = "".join(slot_texts.get((row, col), ()))
            if not joined:
                continue
            if any(bad in joined for bad in busy_or_selected_hints):
                continue
            if _ASSIGNED_ROOM_BADGE_RE.search(joined) is not None:
                continue
            if not any(ok in joined for ok in populated_hints):
                continue
            if allow_scrolled_layout:
                center_y = 295 if row == 1 else 515
                picked.append((118 + col * 208, center_y))
            else:
                picked.append(RAW_PROD_PICKER_CARD_CENTERS[row * 6 + col])
            if len(picked) >= max_pick:
                return picked
    return picked


def parse_workshop_machine_upgrade_cost(
    cost_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析车间编辑「机器升级」按钮可行性与右侧双栏消费（UI 为 owned/required，取后者）。"""
    merged_cost = _safe_merge(cost_entries, max_gap_x=6, separate_prices=True)
    merged_btn = _safe_merge(btn_entries, max_gap_x=12, max_row_diff=12.0)

    btn_text = "".join(_clean_text(e.get("text")) for e in merged_btn)
    cost_text = "".join(_clean_text(e.get("text")) for e in merged_cost)
    combined = btn_text + cost_text

    huashi_blocked = ("桦石" in combined)
    can_upgrade = (
        ("机器升级" in btn_text)
        and (not huashi_blocked)
        and (not any(kw in combined for kw in ("满级", "不足", "锁定", "解锁", "已升级", "需研发")))
    )

    required_coins: Optional[int] = None
    required_tickets: int | None = None
    for entry in merged_cost:
        text = _clean_text(entry.get("text"))
        if "/" not in text or "-/-" in text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 1000
        pair = parse_quoted_pair(entry, merged_cost, _entry_center, billion_balance_side="left" if cx < 1038 else None)
        if pair is None or (cx < 1038 and pair[1] == 0) or (required_coins if cx < 1038 else required_tickets) is not None:
            required_coins = required_tickets = None
            break
        if cx < 1038:
            required_coins = pair[1]
        else:
            required_tickets = pair[1]

    return {
        "can_upgrade": can_upgrade,
        "required_coins": required_coins,
        "required_tickets": required_tickets,
        "huashi_blocked": huashi_blocked,
        "status_text": btn_text or cost_text,
    }


def has_unset_workshop_leader(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定生产车间顶栏「车间组长」是否仍显示「未设置」。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=10, max_row_diff=12.0))
    return "未设置" in joined


def has_workshop_leader_set(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定生产车间顶栏「车间组长」是否已设置有效组长（兼容含「组长」与「安全主管/违规下降」实机样式）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=10, max_row_diff=12.0))
    if not joined or "未设置" in joined:
        return False
    if "组长" in joined:
        remainder = re.sub(r"[\s:：·\-_]+", "", joined.replace("车间组长", "").replace("组长", ""))
        return bool(remainder) and remainder not in {"无", "空", "未"}
    return any(kw in joined for kw in ("主管", "经理", "包工头", "违规", "生产率", "效率", "下降", "提升", "%"))


def find_workshop_claim_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在 WORKSHOP_INTERIOR_CHECK_ROI 中查找「全部领取」图标中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "全部领取" in text:
            pt = _entry_center(entry)
            if pt is None:
                return None
            cx, cy = pt
            if cy >= 650:
                return (cx, max(615, cy - 48))
            return (cx, cy)
    return None


def has_workshop_accelerate_all(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定车间内景右下角是否出现「全部加速」（车间生产运行中、车间编辑被锁定）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0))
    return "全部加速" in joined


def is_claimable_badge_text(text: Any) -> bool:
    """判定总览或放大房间卡片左下角的「可领取」徽标（兼容 OCR 错字并排除已领取）。"""
    cleaned = _clean_text(text)
    if not cleaned:
        return False
    if any(neg in cleaned for neg in ("已领取", "无法领取", "不可领取", "已领")):
        return False
    if "可领取" in cleaned:
        return True
    return re.search(r"可.{0,2}取", cleaned) is not None


def find_zoomed_room_claim_points(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """在 ROOM_ZOOMED_CLAIM_ROI 中定位可领取齿轮中心与「可领取」标签中心 -> (gear_pt, badge_pt)。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        if not is_claimable_badge_text(entry.get("text")):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if box is None or center is None:
            continue
        _bx, by, _bw, bh = box
        cx, cy = center
        gear_pt = (cx, min(425, by + bh + 34))
        return gear_pt, (cx, cy)
    return None, None


def find_raw_prod_claim_points(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """在原料车间「生产」详情页 RAW_PROD_CLAIM_ROI 中定位左侧产物图标中心与「可领取」胶囊中心 -> (icon_pt, badge_pt)。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        if not is_claimable_badge_text(entry.get("text")):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if box is None or center is None:
            continue
        _bx, by, _bw, bh = box
        cx, cy = center
        icon_pt = (cx, min(355, by + bh + 44))
        return icon_pt, (cx, cy)
    return None, None


def parse_raw_prod_warehouse_usage(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[int], Optional[int]]:
    """解析原料车间「生产」详情页顶栏「原料仓库容量 used/cap」。"""
    merged = _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if "/" not in text:
            continue
        frac = _parse_fraction(text)
        if frac is not None and frac[1] > 0:
            return frac
    return None, None


def has_overview_room_claim_badge(
    entries: Sequence[Mapping[str, Any]],
    aliases: Sequence[str],
) -> bool:
    """判定总览网格中匹配 aliases 的房间卡片左下紧邻区是否仍挂有「可领取」徽标。"""
    merged = _safe_merge(entries, max_gap_x=24, max_row_diff=14.0)
    normalized: list[tuple[str, tuple[int, int], Optional[tuple[int, int, int, int]]]] = []
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if text and center is not None:
            normalized.append((text, center, _entry_box(entry)))

    for text, (rx, ry), rbox in normalized:
        if any(hint in text for hint in REQUIREMENT_LABEL_HINTS):
            continue
        if any(hint in text for hint in LOCKED_HINTS):
            continue
        if not any(alias in text for alias in aliases):
            continue
        if is_claimable_badge_text(text):
            return True
        rbx = rbox[0] if rbox is not None else rx
        for nb_text, (nx, ny), nbox in normalized:
            if not is_claimable_badge_text(nb_text):
                continue
            nbx = nbox[0] if nbox is not None else nx
            horiz_ok = (
                (-35 <= (nbx - rbx) <= 125)
                if (rbox is not None and nbox is not None)
                else (-95 <= (nx - rx) <= 95)
            )
            if horiz_ok and 8 <= (ny - ry) <= 65:
                return True
    return False


def confirmed_prison_reward(entries: Sequence[Mapping[str, Any]]) -> bool:
    """点击空白前同时核对奖励标题和底部退出说明，单独的获得字样或提示均不足。"""
    title = tip = False
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if any(word in text for word in ("是否", "消耗", "确认", "取消", "丢失", "购买")):
            return False
        pt = _entry_center(entry)
        if not pt or entry_score(entry) < .8:
            continue
        if 450 <= pt[0] <= 830 and 110 <= pt[1] <= 310:
            title |= text.replace("製作", "制作") in ("获得物品", "获得奖励", "制作完成", "生产完成", "领取成功")
        if 450 <= pt[0] <= 830 and 650 <= pt[1] <= 715:
            tip |= bool(re.fullmatch(r"(?:触碰|点击|轻触)(?:空白区域|空白处|空白|任意位置|任意区域)(?:退出|关闭|继续)", text))
    return title and tip


def confirmed_prison_release_cards(entries: Sequence[Mapping[str, Any]]) -> bool:
    """日报的页眉暂时缺字时，核实底部通缉令字样和右侧的囚犯编号。"""
    warrant = serial = False
    for entry in entries:
        if not isinstance(entry, Mapping) or entry_score(entry) < .8:
            continue
        pt = _entry_center(entry)
        if not pt:
            continue
        text = _clean_text(entry.get("text")).upper().replace(" ", "")
        if any(word in text for word in ("确认", "是否", "取消", "消耗", "购买")):
            return False
        if 250 <= pt[0] <= 560 and 630 <= pt[1] <= 710:
            warrant |= "ARRESTWARRANT" in text
        if 810 <= pt[0] <= 1020 and 110 <= pt[1] <= 550:
            serial |= bool(re.fullmatch(r"编号[：:]?[0-9]{4,8}", text))
    return warrant and serial


def is_prison_reward_popup_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现领取产物/奖励后的「获得物品 / 制作完成 / 触碰空白区域退出」弹层。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    joined = joined.replace("製作", "制作")
    return any(
        kw in joined
        for kw in ("获得物品", "获得奖励", "点击空白", "点击任意", "触碰空白", "制作完成", "生产完成", "领取成功")
    )


def is_raw_prod_detail_entries(
    action_entries: Sequence[Mapping[str, Any]],
    workers_entries: Sequence[Mapping[str, Any]],
    wh_entries: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """严格判定当前画面是否已真正进入原料车间「生产」详情页（严防在总览卡顿时放行）。"""
    action_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(action_entries, max_gap_x=10, max_row_diff=12.0))
    workers_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(workers_entries, max_gap_x=12, max_row_diff=12.0))
    wh_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(wh_entries, max_gap_x=12, max_row_diff=12.0))
    # 若左下动作区仍出现总览底栏文字，说明仍在总览页面，绝非生产详情页
    if any(ov_kw in action_text for ov_kw in ("订单站", "生活技能", "兑换商店")):
        return False
    if any(kw in action_text for kw in ("开始生产", "终止", "加速")):
        return True
    if any(kw in workers_text for kw in ("工作名单", "替补名单")):
        return True
    if "原料仓库" in wh_text:
        return True
    return False


def is_prisoner_picker_entries(
    count_entries: Sequence[Mapping[str, Any]],
    grid_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """严格判定当前画面是否已真正进入「选择囚犯 / 快速编队」界面（排除停留在生产页误点卡片）。"""
    cnt_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(count_entries, max_gap_x=12, max_row_diff=12.0))
    grid_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(grid_entries, max_gap_x=12, max_row_diff=12.0))
    if any(bad in grid_text for bad in ("铁盟币存量", "额外生产率", "电力消耗", "生产速度")):
        return False
    if any(kw in cnt_text for kw in ("囚犯", "已选", "选择", "/")):
        return True
    if any(kw in grid_text for kw in ("刑期", "0000", "号工位")):
        return True
    return False


def parse_picker_quick_select_mode(entries: Sequence[Mapping[str, Any]]) -> str:
    """解析选囚右下角「一键选中 / 一键取消」按钮模式，防止误触一键取消清空已有人员。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    if "取消" in joined:
        return "cancel"
    if "选中" in joined or "全选" in joined:
        return "select"
    return "unknown"


def confirmed_empty_picker(
    buttons: Sequence[Mapping[str, Any]], counts: Sequence[Mapping[str, Any]], capacity: int,
) -> bool:
    """只说明当前筛选下没有可选人员，不能由缺失的计数默认值 0/6 推断。"""
    if capacity <= 0 or not any("一键取消" in _clean_text(row.get("text")) for row in buttons):
        return False
    if any("选中" in _clean_text(row.get("text")) for row in buttons):
        return False
    text = "".join(_clean_text(row.get("text")) for row in _safe_merge(counts, max_gap_x=12, max_row_diff=12.0))
    return text == f"车间囚犯数量0/{capacity}"


def confirmed_unstaffed_workshop(entries: Sequence[Mapping[str, Any]], total_prisoners: int) -> bool:
    """有在监人员时，须核实车间选中数为零且每个工位都提示上阵。"""
    title = selected = False
    slots: set[tuple[int, int]] = set()
    counts: set[str] = set()
    for row in entries:
        point = _entry_center(row)
        if not point or row.get("score") is None or entry_score(row) < .8:
            continue
        x, y = point
        text = _clean_text(row.get("text"))
        if "选择生产人员和配方" in text and 900 <= x <= 1140 and 585 <= y <= 700:
            title = True
        if text == "请先上阵囚犯" and 120 <= y <= 450 and 0 <= x < 1200 and 40 <= x % 200 <= 150:
            slots.add((x // 200, (y - 120) // 120))
        if 465 <= y <= 525:
            if 760 <= x <= 980 and text == "已选中人数":
                selected = True
            if 980 <= x <= 1120 and "/" in text:
                counts.add(text)
    if total_prisoners == 0:
        return title and len({x for x, _ in slots}) >= 2 and (not counts or counts == {"0/18"})
    return title and selected and counts == {"0/18"} and len(slots) == 18


def is_prisoner_filter_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前画面是否已弹出选囚界面的「筛选」弹窗（性格 / 特长 / 稀有度）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    has_specialty = ("特长" in joined) or ("剪裁" in joined and "织造" in joined)
    has_modal_ctrl = ("确认" in joined) or ("取消" in joined) or ("稀有度" in joined)
    return has_specialty and has_modal_ctrl


def find_prisoner_filter_specialty_point(
    entries: Sequence[Mapping[str, Any]],
    specialty: str,
) -> tuple[int, int]:
    """在「筛选」弹窗中定位「特长」行（全部 / 剪裁 / 织造）按钮中心，避开性格/稀有度两行同名全部。"""
    fallbacks = {
        "全部": PRISONER_PICKER_FILTER_SPEC_ALL_POINT,
        "剪裁": PRISONER_PICKER_FILTER_SPEC_CUT_POINT,
        "织造": PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT,
    }
    target = str(specialty or "全部").strip()
    fallback = fallbacks.get(target, PRISONER_PICKER_FILTER_SPEC_ALL_POINT)
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)

    spec_y = float(PRISONER_PICKER_FILTER_SPEC_ALL_POINT[1])
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if "特长" in text:
            pt = _entry_center(entry)
            if pt is not None and 300 <= pt[1] <= 460:
                spec_y = float(pt[1])
                break

    for entry in merged:
        text = _clean_text(entry.get("text"))
        if target and target in text:
            pt = _entry_center(entry)
            if pt is not None and abs(float(pt[1]) - spec_y) <= 45.0 and pt[0] >= 260:
                return pt
    return fallback


def find_prisoner_filter_confirm_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """在「筛选」弹窗底部定位「确认」按钮中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "确认" in text:
            pt = _entry_center(entry)
            if pt is not None and pt[1] >= 490 and pt[0] >= 640:
                return pt
    return PRISONER_PICKER_FILTER_CONFIRM_POINT


def is_warehouse_full_hint_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现「仓库已满 / 容量不足 / 即将达到上限」阻塞提示。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(
        kw in joined
        for kw in ("仓库已满", "容量不足", "已达上限", "超出上限", "即将达到上限", "达到上限", "丢失部分物品")
    )


def is_warehouse_overflow_confirm_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出「仓库容量即将达到上限，领取后将丢失部分物品」的取消/确认模态弹窗。"""
    if not is_warehouse_full_hint_entries(entries):
        return False
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(kw in joined for kw in ("取消", "确认", "丢失部分物品", "即将达到上限"))


def find_warehouse_overflow_cancel_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    """只接受同帧的溢出警告及已落位的左侧取消按钮。入场动画只有警告时不可点。"""
    warnings = []
    targets = set()
    for entry in entries:
        if not isinstance(entry, Mapping) or entry_score(entry) < .8:
            continue
        pt = _entry_center(entry)
        if not pt:
            continue
        text = _clean_text(entry.get("text"))
        if 320 <= pt[0] <= 960 and 325 <= pt[1] <= 380:
            warnings.append(entry)
        if 275 <= pt[0] <= 410 and 480 <= pt[1] <= 520:
            if text in ("确定", "确认"):
                return None
            if text == "取消":
                box = _entry_box(entry)
                targets.add((round(box[0] + box[2] / 2), round(box[1] + box[3] / 2)) if box else pt)
    if len(targets) != 1 or not is_warehouse_full_hint_entries(warnings):
        return None
    return next(iter(targets))


def should_predeposit_raw_workshop(
    cur_bal: Optional[int],
    target_coins: int,
    *,
    is_running: bool,
    refill_ratio: float = 0.5,
) -> tuple[bool, str]:
    """判定原料车间是否需要点击「预存」（运行中或存量 >= target*refill_ratio 时跳过点弹窗）。"""
    if target_coins <= 1 or cur_bal is None:
        return False, "invalid_or_unknown"
    if is_running:
        return False, "already_running"
    threshold = max(1, int(round(float(target_coins) * float(refill_ratio))))
    if int(cur_bal) >= threshold:
        return False, "balance_sufficient"
    return True, "need_refill"


def has_prisoner_checkin_pending_preview(entries: Sequence[Mapping[str, Any]]) -> bool:
    """识别办理入住页点全选后未提交成功的预览态（如 6-6/ 32 11+6/ 24）。"""
    joined = " ".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=18, max_row_diff=14.0))
    return re.search(r"\d+\s*[-+]\s*\d+\s*/\s*\d+", joined) is not None


def has_red_notification_dot(
    image: Any,
    roi: tuple[int, int, int, int],
) -> bool:
    """检测 1280x720 比例区域内是否存在醒目红点角标（按 BGR 红色通道差值判定）。"""
    if image is None:
        return False
    try:
        arr = np.asarray(image)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return False
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return False
    b = patch[..., 0].astype(int)
    g = patch[..., 1].astype(int)
    r = patch[..., 2].astype(int)
    red_pixels = int(np.count_nonzero((r >= 175) & (g <= 90) & (b <= 90) & ((r - np.maximum(g, b)) >= 90)))
    min_pixels = max(8, int(round(12.0 * (img_w * img_h) / (1280.0 * 720.0))))
    return red_pixels >= min_pixels


def is_prison_level_reward_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否已打开顶栏「整顿中心等级奖励」弹窗。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(kw in joined for kw in ("等级奖励", "整顿中心等级"))


def find_level_reward_claim_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在等级奖励页底部按钮区查找未领取的「领取奖励」按钮中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or "已领取" in text or "未达成" in text:
            continue
        if "领取奖励" in text or "领取" in text:
            return _entry_center(entry) or PRISON_LEVEL_MODAL_CLAIM_POINT
    return None


def is_constructing_bubble_entries(bubble_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定房间放大后右侧气泡是否为正在施工升级状态（「加速 / 立即完成」）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0))
    if "立即完成" in joined:
        return True
    return ("加速" in joined) and ("生产" not in joined) and ("建设" not in joined)


def find_workshop_event_or_heal_button(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], str]:
    """扫描 WORKSHOP_INTERIOR_EVENT_ROI（订单记录右侧第 4/5 槽），识别车间「事件处理」或「医疗处理 / 治疗 / 救治」图标中心。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("事件处理", "突发事件")):
            pt = _entry_center(entry) or WORKSHOP_INTERIOR_EVENT_FALLBACK
            if pt[1] >= 650:
                pt = (pt[0], max(615, pt[1] - 48))
            return pt, "event"
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("医疗处理", "医疗", "全部治疗", "治疗", "救治")):
            pt = _entry_center(entry) or WORKSHOP_INTERIOR_EVENT_FALLBACK
            if pt[1] >= 650:
                pt = (pt[0], max(615, pt[1] - 48))
            return pt, "heal"
    return None, "none"


def find_dorm_heal_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """扫描宿舍右下角 DORM_HEAL_ALL_ROI，定位白底红十字「全部治疗」按钮中心。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("全部治疗", "治疗", "救治")):
            return _entry_center(entry) or DORM_HEAL_ALL_FALLBACK
    return None


def is_dorm_interior_entries(
    top_entries: Sequence[Mapping[str, Any]],
    dock_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """判定当前是否已进入「整顿宿舍」内景。"""
    top_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=12, max_row_diff=12.0))
    dock_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(dock_entries, max_gap_x=12, max_row_diff=12.0))
    if any(kw in top_text for kw in ("整顿宿舍", "已解锁床位")):
        return True
    if any(kw in dock_text for kw in ("宿舍导航", "已解锁生活区域")):
        return True
    return False


def is_infirmary_report_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现「医务室情况报告」弹窗。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)).upper()
    return any(
        kw in joined
        for kw in ("医务室情况报告", "INFIRMARYREPORT", "诊断病情", "治愈情况", "报告完毕")
    )


def is_infirmary_interior_entries(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否已停在「医务室（保健室）」内景。"""
    top_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=12, max_row_diff=12.0)).upper()
    if any(kw in top_text for kw in ("保健室", "查看报告", "当前床位数", "等待治疗队列")):
        return True
    if "医务室" in top_text and "LV" in top_text and "整顿中心" not in top_text:
        return True
    return False


def find_infirmary_enter_bubble_point(
    bubble_entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在医务室放大气泡区查找进入内景的气泡中心（排除「建设 / 加速 / 立即完成」）。"""
    merged = _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or any(bad in text for bad in ("建设", "加速", "立即完成")):
            continue
        if any(kw in text for kw in ("进入", "治疗", "查看", "保健", "医务", "详情")):
            return _entry_center(entry) or ROOM_BUBBLE_TOP_FALLBACK
    joined = "".join(_clean_text(e.get("text")) for e in merged)
    if "建设" in joined and not any(bad in joined for bad in ("加速", "立即完成")):
        return ROOM_BUBBLE_TOP_FALLBACK
    return None
