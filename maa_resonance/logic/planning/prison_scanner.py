from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

from maa_resonance.logic.numeric_ocr import (
    accepted_entries, normalize_number, normalize_ratio, parse_compact_amount, parse_fraction, parse_integer, unique_value,
)
from maa_resonance.logic.planning.account_snapshot import PrisonOrder
from maa_resonance.logic.planning.catalogs import load_prison_strategy_catalog
from maa_resonance.logic.planning.ocr_amounts import amount_fragment, entry_score
from maa_resonance.logic.planning.prison_executor import PrisonExecutionPlan, PrisonRunReceipt
from maa_resonance.logic.planning.prison_planner import PrisonPlanReport

# 1280x720 整顿中心及相关页面关键坐标与宽容 OCR 区域（依据 LV2 / LV7 真机换算）
PRISON_TOP_BAR_ROI: tuple[int, int, int, int] = (0, 0, 1280, 96)
PRISON_OVERVIEW_GRID_ROI: tuple[int, int, int, int] = (0, 88, 1280, 632)
PRISON_BOTTOM_DOCK_ROI: tuple[int, int, int, int] = (0, 555, 760, 150)
PRISON_BREAKOUT_MODAL_ROI: tuple[int, int, int, int] = (270, 12, 740, 190)

PRISON_BACK_POINT: tuple[int, int] = (75, 40)
PRISON_BREAKOUT_DISMISS_POINT: tuple[int, int] = (120, 360)
PRISON_DOCK_WAREHOUSE_FALLBACK: tuple[int, int] = (73, 610)
PRISON_DOCK_ORDERS_FALLBACK: tuple[int, int] = (163, 610)
PRISON_DOCK_SHOP_FALLBACK: tuple[int, int] = (430, 616)

PRISON_BREAKOUT_KEYWORDS: tuple[str, ...] = (
    "越狱报告",
    "发生越狱",
    "越狱成功",
    "越狱失败",
    "BREAKOUT",
    "整顿中心日报",
    "刑满释放",
    "囚犯刑满",
    "光荣毕业",
    "改造心得",
    "改造所得",
    "留下了改造",
)

PRISON_PAN_SWIPES: tuple[tuple[str, tuple[int, int], tuple[int, int]], ...] = (
    ("top_left", (360, 220), (960, 500)),
    ("top_right", (960, 300), (300, 300)),
    ("bottom_right", (960, 540), (360, 180)),
    ("bottom_left", (300, 360), (960, 360)),
)

WAREHOUSE_TOP_BAR_ROI: tuple[int, int, int, int] = (240, 0, 1040, 96)
WAREHOUSE_BODY_ROI: tuple[int, int, int, int] = (0, 85, 1280, 580)

ORDERS_HEADER_ROI: tuple[int, int, int, int] = (0, 0, 1280, 145)
ORDERS_BODY_ROI: tuple[int, int, int, int] = (0, 115, 1280, 575)

PRISON_DOCK_KEYWORDS: tuple[str, ...] = (
    "仓库",
    "订单",
    "采购",
    "生活技能",
    "兑换",
    "拼单单",
)

PRISON_EXCLUSIVE_DOCK_KEYWORDS: tuple[str, ...] = (
    "订单",
    "采购",
    "生活技能",
    "兑换",
)

LEFT_DRAWER_EXCLUSION_KEYWORDS: tuple[str, ...] = (
    "制造加工",
    "列车配置",
    "好友",
    "编队",
    "UID",
    "资产",
)

PRISON_INTERIOR_TOP_EXCLUSIONS: tuple[str, ...] = (
    "整顿宿舍",
    "已解锁床位",
    "生产车间",
    "原料车间",
    "一键全选",
    "保健室",
    "查看报告",
    "当前床位数",
    "等待治疗队列",
)

PRISON_ZOOMED_ROOM_TOP_EXCLUSIONS: tuple[str, ...] = (
    "可领取",
    "可升级",
    "可解锁",
    "研发中心",
    "电力中心",
    "财务中心",
    "转运中心",
    "医务室",
    "假释室",
    "禁闭室",
    "安保中心",
    "餐厅",
    "RCB-",
    "RCA-",
)

PRISON_INTERIOR_DOCK_EXCLUSIONS: tuple[str, ...] = (
    "宿舍导航",
    "已解锁生活区域",
    "下一区场",
    "下一区域",
    "前往仓库",
    "车间导航",
    "订单记录",
)

LOCKED_HINTS: tuple[str, ...] = (
    "未解锁",
    "暂未解锁",
    "尚未解锁",
    "可解锁",
    "未开启",
    "需整顿",
    "需研发",
    "整顿中心等级",
    "研发中心等级",
    "需达到",
    "解锁条件",
)

REQUIREMENT_LABEL_HINTS: tuple[str, ...] = (
    "等级",
    "整顿中心等级",
    "研发中心等级",
    "需达到",
    "解锁条件",
)

KNOWN_EXTRA_PRISON_GOODS: tuple[str, ...] = (
    "阿妮塔连体衣",
    "普通布袋",
    "丝绸布料",
    "丝绸",
    "天鹅绒",
    "织锦缎",
    "锦缎",
    "高级女装",
    "防弹背心",
    "抗污染防护服",
    "宇航服",
    "雪金锦袍",
    "岚心锦服",
    "天鹅绒椅披",
    "手工编织地毯",
    "真丝羽绒枕头",
    "花呢",
    "蕾丝花边",
    "西服面料",
    "金丝",
    "绣线",
    "缝纫工具包",
)

ORDER_UI_STOPWORDS: frozenset[str] = frozenset(
    {
        "黑月服装订单站",
        "运输订单",
        "每周订单",
        "每日订单",
        "全部",
        "交付",
        "删除",
        "刷新",
        "记录",
        "再交涉请求书",
        "铁盟币",
        "整顿中心经验",
        "整顿中心工票",
        "工票",
        "经验",
        "奖励",
        "需求物资",
    }
)


def _clean_text(value: Any) -> str:
    return "".join(str(value or "").split()).strip()


def _entry_box(entry: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    box = entry.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return int(box[0]), int(box[1]), int(box[2]), int(box[3])
        except (TypeError, ValueError):
            return None
    if isinstance(box, Mapping):
        try:
            return (
                int(box.get("x", 0) or 0),
                int(box.get("y", 0) or 0),
                int(box.get("w", box.get("width", 0)) or 0),
                int(box.get("h", box.get("height", 0)) or 0),
            )
        except (TypeError, ValueError):
            return None
    if all(k in entry for k in ("x", "y", "w", "h")):
        try:
            return int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])
        except (TypeError, ValueError):
            return None
    if "center_x" in entry and "center_y" in entry:
        try:
            cx = int(round(float(entry["center_x"])))
            cy = int(round(float(entry["center_y"])))
            return cx - 20, cy - 12, 40, 24
        except (TypeError, ValueError):
            return None
    return None


def _entry_center(entry: Mapping[str, Any]) -> tuple[int, int] | None:
    if "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = _entry_box(entry)
    if box is None:
        return None
    x, y, w, h = box
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def _merge_horizontal_adjacent(
    entries: Sequence[Mapping[str, Any]],
    *,
    max_gap_x: int = 34,
    max_row_diff: Optional[float] = None,
    separate_prices: bool = False,
) -> list[dict[str, Any]]:
    """合并同一行相近的 OCR 拆字片段（如 'LV' + '7'、'整顿中心等级' + 'LV11'）。"""
    items: list[tuple[int, int, int, int, str, float]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        box = _entry_box(entry)
        if box is None:
            continue
        items.append((*box, text, entry_score(entry) if separate_prices else 0.0))

    items.sort(key=lambda item: (round(item[1] / 18.0), item[0]))
    merged: list[dict[str, Any]] = []
    for x, y, w, h, text, score in items:
        item = {"text": text, "box": [x, y, w, h]}
        if separate_prices:
            item["score"] = score
        if merged:
            prev = merged[-1]
            px, py, pw, ph = prev["box"]
            row_limit = max_row_diff if max_row_diff is not None else max(18.0, min(h, ph) * 0.9)
            same_row = abs((y + h / 2.0) - (py + ph / 2.0)) <= row_limit
            gap_x = x - (px + pw)
            if same_row and -8 <= gap_x <= max_gap_x:
                # 两个紧贴的价格框各有斜线，合并后中间的余额与下一栏的价格无法区分。
                if separate_prices and "/" in prev["text"] and "/" in text:
                    merged.append(item)
                    continue
                # 防止「医务室LV1」与紧邻纯数字噪点「0」拼成「LV10」
                if re.search(r"(?:LV|Lv|lv)\.?\s*\d+$", prev["text"]) and text.isdigit():
                    merged.append(item)
                    continue
                nx = min(px, x)
                ny = min(py, y)
                nx2 = max(px + pw, x + w)
                ny2 = max(py + ph, y + h)
                prev["text"] = f"{prev['text']}{text}"
                prev["box"] = [nx, ny, nx2 - nx, ny2 - ny]
                if separate_prices:
                    prev["score"] = min(prev["score"], score)
                continue
        merged.append(item)
    return merged


def parse_cn_number(text: Any) -> Optional[int]:
    """解析带千分位或 K/M/万/亿 后缀的中文数值写法。"""
    cleaned = _clean_text(text).replace(",", "").replace("，", "")
    if not cleaned:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*([kKmMwW万亿]?)", cleaned)
    if not match:
        return None
    try:
        num = float(match.group(1))
    except ValueError:
        return None
    unit = match.group(2).lower()
    multiplier = {
        "": 1,
        "k": 1_000,
        "m": 1_000_000,
        "w": 10_000,
        "万": 10_000,
        "亿": 100_000_000,
    }.get(unit, 1)
    return int(round(num * multiplier))


def _parse_fraction(text: str) -> Optional[tuple[int, int]]:
    cleaned = _clean_text(text).replace(",", "").replace("，", "")
    match = re.search(r"(\d+)\s*/\s*(\d+)", cleaned)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _has_prison_overview_dock(dock_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定底栏 OCR 是否包含整顿中心总览 Dock 特征且不含左抽屉/房间内景干扰词。"""
    dock_text = "".join(_clean_text(e.get("text")) for e in dock_entries if isinstance(e, Mapping))
    if any(excl in dock_text for excl in LEFT_DRAWER_EXCLUSION_KEYWORDS):
        return False
    if any(excl in dock_text for excl in PRISON_INTERIOR_DOCK_EXCLUSIONS):
        return False
    # 左抽屉入口卡本身包含「整顿中心」，整顿中心底栏绝无此词
    if "整顿中心" in dock_text:
        return False
    dock_hits = sum(1 for kw in PRISON_DOCK_KEYWORDS if kw in dock_text)
    return dock_hits >= 2 and any(kw in dock_text for kw in PRISON_EXCLUSIVE_DOCK_KEYWORDS)


def _has_prison_overview_top_bar(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定顶栏 OCR 是否仍显示总览顶栏，而非房间放大聚焦态下的空顶栏或房间底角残片。"""
    top_text = "".join(_clean_text(e.get("text")) for e in top_entries if isinstance(e, Mapping))
    if not top_text:
        return False
    if any(excl in top_text for excl in LEFT_DRAWER_EXCLUSION_KEYWORDS):
        return False
    if any(excl in top_text for excl in PRISON_INTERIOR_TOP_EXCLUSIONS):
        return False
    if any(excl in top_text for excl in PRISON_ZOOMED_ROOM_TOP_EXCLUSIONS):
        return False
    if "帮助" in top_text:
        return True
    if any(kw in top_text for kw in ("整顿", "电力", "事项")):
        return True
    if re.search(r"LV\.?\s*\d+", top_text.upper()) is not None:
        return True
    return len(re.findall(r"\d+\s*/\s*\d+", top_text)) >= 2


def is_prison_overview_entries(
    top_entries: Sequence[Mapping[str, Any]],
    dock_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """判定当前界面是否为整顿中心（监狱）总览界面，严防误判左抽屉、3D 房间内景或房间放大聚焦态。"""
    if is_prison_breakout_modal_entries(top_entries):
        return False
    dock_text = "".join(_clean_text(e.get("text")) for e in dock_entries if isinstance(e, Mapping))
    top_text = "".join(_clean_text(e.get("text")) for e in top_entries if isinstance(e, Mapping))
    all_text = f"{top_text}{dock_text}"
    if any(excl in all_text for excl in LEFT_DRAWER_EXCLUSION_KEYWORDS):
        return False
    if any(excl in top_text for excl in PRISON_INTERIOR_TOP_EXCLUSIONS):
        return False
    if any(excl in top_text for excl in PRISON_ZOOMED_ROOM_TOP_EXCLUSIONS):
        return False
    if any(excl in dock_text for excl in PRISON_INTERIOR_DOCK_EXCLUSIONS):
        return False
    # 左抽屉入口卡本身包含「整顿中心」，整顿中心底栏绝无此词
    if "整顿中心" in dock_text:
        return False

    if _has_prison_overview_dock(dock_entries) and _has_prison_overview_top_bar(top_entries):
        return True
    dock_hits = sum(1 for kw in PRISON_DOCK_KEYWORDS if kw in dock_text)
    top_upper = top_text.upper()
    # 平移后的白色底栏有时仅有一个可读按钮。仅当完整等级和三个数值栏均可核实时允许降级。
    if dock_hits and any(k in dock_text for k in PRISON_EXCLUSIVE_DOCK_KEYWORDS):
        hud = parse_prison_top_bar(top_entries)
        if all(key in hud for key in ("level", "exp_next", "prisoners_capacity", "power_max")):
            return True
    return (
        "LV" in top_upper
        and ("事项" in top_upper or "电力" in top_upper or "整顿" in top_upper)
        and (dock_hits >= 1 or not dock_text)
    )


def is_prison_room_zoomed_entries(
    top_entries: Sequence[Mapping[str, Any]],
    dock_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """判定当前界面是否处于整顿中心房间放大聚焦态（顶栏隐藏或变为上方房间残片，但底部 Dock 仍在）。"""
    if is_prison_overview_entries(top_entries, dock_entries):
        return False
    top_text = "".join(_clean_text(e.get("text")) for e in top_entries if isinstance(e, Mapping))
    if any(excl in top_text for excl in LEFT_DRAWER_EXCLUSION_KEYWORDS):
        return False
    return _has_prison_overview_dock(dock_entries)


def is_prison_breakout_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出「整顿中心 越狱报告 / 整顿中心日报（刑满释放报告）」模态弹窗（严禁单独用整顿中心或禁闭室触发）。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping)).upper()
    if not joined:
        return False
    return any(kw in joined for kw in PRISON_BREAKOUT_KEYWORDS)


def find_dock_button_point(
    dock_entries: Sequence[Mapping[str, Any]],
    keywords: Sequence[str],
    fallback: tuple[int, int],
) -> tuple[int, int]:
    """从底部 Dock 识别目标按钮可点击图标中心（文字标签在 y>=645 时自动上移到图标区）。"""
    for entry in dock_entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if not any(kw in text for kw in keywords):
            continue
        box = _entry_box(entry)
        pt = _entry_center(entry)
        # 多个底栏按钮被 OCR 拼成一个宽框时（如「订单站RCA-F02-B采购」），退回已标定图标中心
        if box is not None and box[2] > 80 and len(text) > 5:
            return fallback
        if pt is not None:
            if pt[1] >= 645:
                return pt[0], max(595, pt[1] - 58)
            return pt
    return fallback


def find_city_prison_npc_point(city_entries: Sequence[Mapping[str, Any]]) -> Optional[tuple[int, int]]:
    """在城市页面地标 OCR 中定位「整顿中心」点击点。"""
    for entry in city_entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if "整顿中心" in text and "订单" not in text:
            return _entry_center(entry)
    return None


def is_warehouse_screen_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前界面是否为整顿中心「仓库」页面。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return ("原料仓库" in joined and "成品仓库" in joined) or ("仓库容量" in joined and "扩容" in joined)


def is_orders_screen_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前界面是否为「黑月服装订单站」页面（兼容英文标题 COLUMBA 艺术字）。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    if "黑月服装订单" in joined or ("运输订单" in joined and "每周订单" in joined):
        return True
    upper = joined.upper()
    if "需求物资" in joined and "删除订单" in joined and any(k in joined for k in ("物资不足", "交付订单", "记录订单")):
        return True
    return "COLUMBA" in upper and any(kw in joined for kw in ("帮助", "订单", "交付", "删除"))


def find_weekly_orders_tab_point(header_entries: Sequence[Mapping[str, Any]]) -> Optional[tuple[int, int]]:
    """在订单页顶部栏寻找「每周订单」页签中心点。"""
    for entry in header_entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if "每周订单" in text or text == "每周":
            return _entry_center(entry)
    return None


def parse_prison_top_bar(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """解析整顿中心顶栏等级、经验、囚犯数、电力及可选资产字段。"""
    combined = list(entries) + _merge_horizontal_adjacent(entries)
    result: dict[str, Any] = {}

    for entry in combined:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 0

        if "level" not in result:
            lv_match = re.search(r"(?:LV|Lv|lv)\.?\s*(\d{1,3})", text)
            if lv_match:
                result["level"] = int(lv_match.group(1))

        if "work_tickets" not in result and ("工票" in text):
            num = parse_cn_number(text.split("工票", 1)[-1])
            if num is not None:
                result["work_tickets"] = num

        if "coins" not in result and ("铁盟币" in text):
            num = parse_cn_number(text.split("铁盟币", 1)[-1])
            if num is not None:
                result["coins"] = num

        frac = _parse_fraction(text)
        if frac is None:
            continue
        cur, cap = frac
        # 高等级的经验上限同样超过 1000，不可按分母大小当作电力。
        if "电力" in text or (cx >= 980 and cap >= 1000):
            fields = ("power_used", "power_max")
        elif "囚犯" in text or (cx >= 580 and cap <= 300):
            fields = ("prisoners_current", "prisoners_capacity")
        elif "经验" in text or (cx < 580 and cap > 0):
            fields = ("exp", "exp_next")
        else:
            continue
        if fields[0] not in result:
            result[fields[0]], result[fields[1]] = cur, cap

    return result


def _building_keyword_pairs(catalog: Optional[dict[str, Any]] = None) -> list[tuple[str, str]]:
    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    bcat = strategy.get("building_catalog") if isinstance(strategy.get("building_catalog"), dict) else {}
    pairs: list[tuple[str, str]] = []
    for bid, info in bcat.items():
        if not isinstance(info, Mapping):
            continue
        names = [info.get("name"), *(info.get("aliases") or ())]
        for raw_name in names:
            clean = _clean_text(raw_name)
            if len(clean) >= 2:
                pairs.append((clean, str(bid)))
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return pairs


def _has_any_hint(text: str, hints: Sequence[str]) -> bool:
    return any(hint in text for hint in hints)


def parse_prison_grid_buildings(
    entries: Sequence[Mapping[str, Any]],
    *,
    catalog: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """解析单屏整顿中心四翼网格中的建筑解锁状态、等级与宿舍/车间数量。"""
    keyword_pairs = _building_keyword_pairs(catalog)
    filtered_entries: list[Mapping[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        # 过滤底栏文字区，避免把底栏按钮或状态标签误认作建筑节点
        if center[0] < 560 and center[1] >= 655:
            continue
        filtered_entries.append(entry)

    merged_entries = _merge_horizontal_adjacent(filtered_entries, max_gap_x=24, max_row_diff=14.0)
    normalized_entries: list[tuple[str, tuple[int, int]]] = []
    for entry in merged_entries:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if text and center is not None:
            normalized_entries.append((text, center))

    buildings: dict[str, int] = {}
    locked_buildings: set[str] = set()
    unlocked_dorm_indices: set[int] = set()
    unlocked_workshop_indices: set[int] = set()

    for text, (cx, cy) in normalized_entries:
        # 跳过「整顿中心等级LV11 / 研发中心等级LV4」等前置提示条，防止把其中的「研发中心」当成本体建筑
        if _has_any_hint(text, REQUIREMENT_LABEL_HINTS):
            continue

        matched_bid: Optional[str] = None
        dorm_match = re.search(r"([1-6])号整顿宿舍", text)
        workshop_match = re.search(r"([1-6])号生产车间", text)
        if dorm_match:
            matched_bid = "dormitory"
        elif workshop_match:
            matched_bid = "production_workshop"
        elif re.fullmatch(r"造纤维(?:原料)?车间\s*LV\.?\s*(?:10|[1-9])", text, re.I):
            # 总览右下翼可能切掉「人」字。仅完整后缀与有效等级并存时补认。
            matched_bid = "raw_synthetic"
        else:
            for kw, bid in keyword_pairs:
                if kw in text:
                    matched_bid = bid
                    break

        if matched_bid is None:
            continue

        is_locked = _has_any_hint(text, LOCKED_HINTS)
        detected_level: Optional[int] = None
        if not is_locked:
            inline_lv = re.search(r"(?:LV|Lv|lv)\.?\s*(\d{1,2})", text)
            if inline_lv:
                detected_level = int(inline_lv.group(1))

        best_lv_dist = 10_000.0
        for nb_text, (nx, ny) in normalized_entries:
            dx = abs(nx - cx)
            dy = ny - cy
            # 同一水平行放宽 dx<=165；正下方锁定/等级副标签收紧到 dx<=95, 0<=dy<=60 防止邻列误伤
            same_row = abs(dy) <= 18 and dx <= 165
            directly_below = 0 <= dy <= 60 and dx <= 95
            if not (same_row or directly_below):
                continue
            if _has_any_hint(nb_text, LOCKED_HINTS):
                is_locked = True
                continue
            if "等级" in nb_text:
                continue
            lv_m = re.search(r"(?:LV|Lv|lv)\.?\s*(\d{1,2})", nb_text)
            if lv_m and (dx + abs(dy)) < best_lv_dist:
                best_lv_dist = float(dx + abs(dy))
                detected_level = int(lv_m.group(1))

        if is_locked:
            locked_buildings.add(matched_bid)
            continue

        if dorm_match:
            unlocked_dorm_indices.add(int(dorm_match.group(1)))
        if workshop_match:
            unlocked_workshop_indices.add(int(workshop_match.group(1)))

        lv = max(1, detected_level or 1)
        buildings[matched_bid] = max(buildings.get(matched_bid, 0), lv)

    return {
        "buildings": buildings,
        "locked_buildings": sorted(locked_buildings),
        "unlocked_dorm_indices": sorted(unlocked_dorm_indices),
        "unlocked_workshop_indices": sorted(unlocked_workshop_indices),
    }


def merge_prison_grid_scans(scans: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """合并多视角平移扫描得到的整顿中心建筑与阶梯数量。"""
    buildings: dict[str, int] = {}
    locked: set[str] = set()
    dorm_indices: set[int] = set()
    workshop_indices: set[int] = set()

    for scan in scans:
        if not isinstance(scan, Mapping):
            continue
        for bid, lv in (scan.get("buildings") or {}).items():
            try:
                buildings[str(bid)] = max(buildings.get(str(bid), 0), int(lv))
            except (TypeError, ValueError):
                continue
        for bid in scan.get("locked_buildings") or ():
            locked.add(str(bid))
        for idx in scan.get("unlocked_dorm_indices") or ():
            dorm_indices.add(int(idx))
        for idx in scan.get("unlocked_workshop_indices") or ():
            workshop_indices.add(int(idx))

    # 若在其它视角中确认已解锁并识别到建筑条目，从 locked 中剔除
    for bid in buildings:
        locked.discard(bid)

    result: dict[str, Any] = {
        "buildings": buildings,
        "locked_buildings": sorted(locked),
        "unlocked_dorm_indices": sorted(dorm_indices),
        "unlocked_workshop_indices": sorted(workshop_indices),
    }
    if dorm_indices:
        result["dorm_count"] = len(dorm_indices)
    elif "dormitory" in buildings:
        result["dorm_count"] = 1
    if workshop_indices:
        result["production_workshop_count"] = len(workshop_indices)
    elif "production_workshop" in buildings:
        result["production_workshop_count"] = 1
    return result


def _filter_top_bar_icon_noise(entries: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """过滤仓库/通用顶栏里高框低字数的图标误识别噪点（如高度>=34px 的单字 '1'/'?'）。"""
    cleaned: list[Mapping[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        box = _entry_box(entry)
        if box is not None and len(text) <= 2 and (box[3] >= 34 or min(box[2:]) >= 30):
            continue
        cleaned.append(entry)
    return cleaned


def _warehouse_balances(entries: Sequence[Mapping[str, Any]], *, exact: bool) -> dict[str, int]:
    """Resolve currency identity once, both for the scan and for post-payment reads."""
    top = _filter_top_bar_icon_noise(entries)
    fields: dict[str, set[int | None]] = {}

    def record(key: str, text: str, score: float, *, compact: bool = False) -> None:
        amount = None
        if score >= .8:
            amount = parse_compact_amount(text) if compact and not exact else parse_integer(text)
        fields.setdefault(key, set()).add(amount)

    labels = {"铁盟币": "coins", "金币": "coins", "桦石": "huashi", "工票": "work_tickets"}
    if any(label in str(e.get("text") or "") for e in top for label in labels):
        # Do not fall back to positions on a partially read labelled bar.
        labeled = _merge_horizontal_adjacent(top, max_gap_x=10, max_row_diff=12, separate_prices=True)
        labeled.extend(dict(e) for e in top if _entry_box(e) is None)
        for entry in labeled:
            text = normalize_number(entry["text"])
            for label, key in labels.items():
                if text.startswith(label):
                    raw = text[len(label):].lstrip(":：")
                    if key == "huashi":
                        raw = raw.removesuffix("+").removesuffix("十")
                    record(key, raw, entry_score(entry), compact=True)
                    break
    else:
        numeric = []
        for entry in top:
            center = _entry_center(entry)
            text = normalize_number(entry.get("text"))
            if (center and 10 <= center[1] <= 60 and center[0] >= 500
                    and (re.search(r"[0-9]", text) or (text != "+" and amount_fragment(text)))):
                numeric.append((center[0], text, entry_score(entry)))
        numeric.sort()
        if numeric and numeric[0][0] < 885:
            # The old work-ticket slot overlaps the current coin slot. Never
            # interpret the last number of an incomplete legacy bar as coins.
            if not (len(numeric) == 3 and numeric[0][0] < 720 <= numeric[1][0] < 885
                    <= numeric[2][0] < 1070):
                return {}
            for key, (_, text, score) in zip(("coins", "huashi", "work_tickets"), numeric):
                record(key, text, score, compact=True)
        elif any(x >= 1070 and re.search(r"[0-9]", text) for x, text, _ in numeric):
            # One isolated number in the overlap cannot identify the layout.
            for x, text, score in numeric:
                if x < 1070:
                    record("coins", text, score)
                else:
                    record("huashi", text.removesuffix("+").removesuffix("十"), score)

    return {key: value for key, values in fields.items() if len(values) == 1
            for value in values if value is not None}


def warehouse_receipt_coins(entries: Sequence[Mapping[str, Any]]) -> int | None:
    return _warehouse_balances(entries, exact=True).get("coins")


def parse_warehouse_screen(
    top_entries: Sequence[Mapping[str, Any]],
    body_entries: Sequence[Mapping[str, Any]],
    *, exact_balances: bool = False,
) -> dict[str, Any]:
    """只读解析整顿中心「仓库」页面中的两仓库存占用、铁盟币、桦石与工票。"""
    result: dict[str, Any] = {}
    clean_top_entries = [
        entry for entry in _filter_top_bar_icon_noise(top_entries)
        if entry_score(entry) >= 0.80
    ]
    all_entries = _merge_horizontal_adjacent(list(clean_top_entries) + list(body_entries))

    def _nearest_fraction_for(keyword: str) -> Optional[tuple[int, int]]:
        anchors: list[tuple[int, int, str]] = []
        fracs: list[tuple[int, int, tuple[int, int]]] = []
        for entry in all_entries:
            text = _clean_text(entry.get("text"))
            center = _entry_center(entry)
            if not text or center is None:
                continue
            if keyword in text:
                inline = _parse_fraction(text)
                if inline is not None:
                    return inline
                anchors.append((center[0], center[1], text))
            f = _parse_fraction(text)
            if f is not None:
                fracs.append((center[0], center[1], f))
        best: Optional[tuple[float, tuple[int, int]]] = None
        for ax, ay, _ in anchors:
            for fx, fy, frac in fracs:
                dist = math.hypot(fx - ax, fy - ay)
                if dist <= 260.0 and (best is None or dist < best[0]):
                    best = (dist, frac)
        return best[1] if best else None

    raw_frac = _nearest_fraction_for("原料仓库")
    if raw_frac is not None:
        result["raw_warehouse_used"], result["raw_warehouse_cap"] = raw_frac

    fin_frac = _nearest_fraction_for("成品仓库")
    if fin_frac is not None:
        result["finished_warehouse_used"], result["finished_warehouse_cap"] = fin_frac

    result.update(_warehouse_balances(top_entries, exact=exact_balances))
    return result


def _known_order_item_names(catalog: Optional[dict[str, Any]] = None) -> list[str]:
    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    names: set[str] = set(KNOWN_EXTRA_PRISON_GOODS)
    for item in strategy.get("rush_leveling_goods") or ():
        if isinstance(item, Mapping) and item.get("name"):
            names.add(str(item["name"]).strip())
    for item in strategy.get("profit_harvest_goods") or ():
        if isinstance(item, Mapping) and item.get("name"):
            names.add(str(item["name"]).strip())
    return sorted((n for n in names if n), key=len, reverse=True)


def _match_order_quantity_token(text: str) -> Optional[tuple[Optional[int], int]]:
    cleaned = normalize_ratio(text).removesuffix("件")
    fraction = re.search(r"(?<![\d,./+-])([\d,]+/[\d,]+)$", cleaned)
    if fraction:
        pair = parse_fraction(fraction[1])
        if pair is not None and pair[1] <= 10_000:
            return pair
    # “×120”或只剩分母时只能证明需求量，不能推断库存为零。
    qty_match = re.search(r"(?:[xX×*：:]|^/|(?<=[\u4e00-\u9fff])/)([\d,]+)$", cleaned)
    if qty_match:
        needed = parse_integer(qty_match[1])
        if needed and needed <= 10_000:
            return None, needed
    return None


def parse_orders_screen(
    header_entries: Sequence[Mapping[str, Any]],
    body_entries: Sequence[Mapping[str, Any]],
    *,
    order_type: str = "daily",
    catalog: Optional[dict[str, Any]] = None,
) -> list[PrisonOrder]:
    """只读解析黑月服装订单站可见订单（货物名、需求量与当前持仓）。"""
    resolved_type = "weekly" if order_type == "weekly" else "daily"
    if resolved_type == "daily":
        header_text = "".join(_clean_text(e.get("text")) for e in header_entries if isinstance(e, Mapping))
        if "每周订单" in header_text and "运输订单" not in header_text:
            resolved_type = "weekly"

    known_names = _known_order_item_names(catalog)
    merged_body = _merge_horizontal_adjacent(accepted_entries(body_entries))
    qty_tokens: list[tuple[int, int, Optional[int], int, str]] = []
    name_tokens: list[tuple[str, int, int, Optional[tuple[Optional[int], int]]]] = []

    for entry in merged_body:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if not text or center is None:
            continue
        cx, cy = center
        qty_pair = _match_order_quantity_token(text)
        matched_name = next((name for name in known_names if name in text), None)
        if matched_name is not None:
            name_tokens.append((matched_name, cx, cy, qty_pair))
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,8}", text) and text not in ORDER_UI_STOPWORDS:
            # 对目录尚未收录的新成品名保留保守中文词匹配（必须与数量框近距配对才生效）
            name_tokens.append((text, cx, cy, None))

        if qty_pair is not None:
            qty_tokens.append((cx, cy, qty_pair[0], qty_pair[1], text))

    orders: list[PrisonOrder] = []
    seen: set[tuple[str, int, str]] = set()
    used_qty_indices: set[int] = set()

    for name, nx, ny, inline_qty in name_tokens:
        stock_owned = None
        req_qty = 0
        if inline_qty is not None:
            stock_owned, req_qty = inline_qty
        else:
            best_idx: Optional[int] = None
            best_dist = 10_000.0
            for idx, (qx, qy, q_stock, q_req, _) in enumerate(qty_tokens):
                if idx in used_qty_indices:
                    continue
                if abs(qx - nx) > 260 or abs(qy - ny) > 150:
                    continue
                dist = math.hypot(qx - nx, qy - ny)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is None:
                continue
            used_qty_indices.add(best_idx)
            _, _, stock_owned, req_qty, _ = qty_tokens[best_idx]

        key = (name, req_qty, resolved_type)
        if req_qty <= 0 or key in seen:
            continue
        seen.add(key)
        orders.append(
            PrisonOrder(
                item_name=name,
                quantity=req_qty,
                order_type=resolved_type,  # type: ignore[arg-type]
                stock_owned=stock_owned,
                stock_source="screen",
            )
        )
    return orders


def parse_target_crews_text(raw_text: str) -> list[str]:
    """解析 MXU 输入框中的乘员名单（逗号/顿号/换行分隔并去重）。"""
    seen: set[str] = set()
    names: list[str] = []
    for part in re.split(r"[,，、;\n\r]+", str(raw_text or "")):
        clean = part.strip()
        if clean and clean not in seen:
            seen.add(clean)
            names.append(clean)
    return names


def parse_drawer_clarity(drawer_entries: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """从左抽屉顶部资产区解析当前澄明度数值（按 X 坐标优先取最左侧的澄明度，如 '57/292+' -> 57）。"""
    candidates: list[tuple[int, int]] = []
    for entry in drawer_entries:
        if not isinstance(entry, Mapping):
            continue
        center = _entry_center(entry)
        if center is not None and center[1] >= 360:
            continue
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        frac = _parse_fraction(text)
        if frac is None:
            continue
        cur, cap = frac
        if cap >= 60 and 0 <= cur <= 9999:
            cx = center[0] if center is not None else 0
            candidates.append((cx, cur))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_drawer_wallet(drawer_entries: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """从左抽屉顶部「资产」栏解析铁盟币、桦石与澄明度（未扫到某项时不写入）。"""
    result: dict[str, int] = {}
    clarity = parse_drawer_clarity(drawer_entries)
    if clarity is not None:
        result["clarity_estimate"] = clarity

    asset_y: Optional[int] = None
    for entry in drawer_entries:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if "资产" in text and center is not None:
            asset_y = center[1]
            break

    coin_candidates: list[tuple[int, int]] = []
    huashi_candidates: list[tuple[int, int]] = []
    for entry in drawer_entries:
        if not isinstance(entry, Mapping):
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        cx, cy = center
        if asset_y is not None:
            if abs(cy - asset_y) > 24:
                continue
        elif not (185 <= cy <= 240):
            continue
        if not (145 <= cx <= 560) or entry_score(entry) < 0.5:
            continue
        text = _clean_text(entry.get("text"))
        upper = text.upper()
        if not text or "/" in text or "LV" in upper or "UID" in upper:
            continue
        val = parse_cn_number(text)
        if val is None:
            continue
        if cx < 315:
            coin_candidates.append((cx, val))
        elif cx >= 390:
            huashi_candidates.append((cx, val))

    if len({value for _, value in coin_candidates}) == 1:
        result["coins"] = coin_candidates[0][1]
    if len({value for _, value in huashi_candidates}) == 1:
        result["huashi"] = huashi_candidates[0][1]
    return result


def _short_coin_str(amount: int) -> str:
    if amount >= 100_000_000:
        return f"{amount / 100_000_000:.2f}亿"
    if amount >= 10_000:
        return f"{amount // 10_000:,}万"
    return f"{amount:,}"


_SHORT_BUILDING_NAMES: dict[str, str] = {
    "research_center": "研发中心",
    "power_center": "电力中心",
    "raw_sewing": "缝纫原料",
    "raw_synthetic": "人造原料",
    "raw_plant": "植物原料",
    "raw_animal": "动物原料",
    "dormitory": "宿舍/车间",
    "transfer_center": "转运中心",
    "confinement_room": "禁闭室",
    "infirmary": "医务室",
}


def _short_building_step(rec: Any) -> str:
    short_name = _SHORT_BUILDING_NAMES.get(rec.building_id, rec.name)
    action = str(rec.action or "")
    if rec.building_id == "dormitory":
        if rec.priority == "warning":
            return f"{short_name}(勿增)"
        if rec.priority == "high":
            return f"{short_name}(核实数量)"
    if rec.building_id in ("confinement_room", "infirmary") and rec.priority == "blocker":
        return f"{short_name}(建LV1)"
    lv_match = re.search(r"LV(\d+)(?:[^→\d]*→[^L\d]*(?:先冲\s*)?(?:LV)?(\d+))?", action)
    if lv_match:
        cur_lv, nxt_lv = lv_match.group(1), lv_match.group(2)
        if nxt_lv:
            return f"{short_name}(LV{cur_lv}→{nxt_lv})"
        return f"{short_name}(LV{cur_lv})"
    return short_name


def _ladder_short_tag(prison_report: PrisonPlanReport) -> str:
    dorm_n = prison_report.dorm_count
    ws_n = prison_report.production_workshop_count
    cap_n = prison_report.recommended_dorm_and_workshop_cap
    next_lv = prison_report.next_ladder_unlock_level
    if dorm_n > cap_n or ws_n > cap_n:
        return f"超上限{cap_n}勿增"
    if dorm_n < cap_n or ws_n < cap_n:
        return f"识别数低于上限{cap_n}，核实后再补开"
    if next_lv is not None:
        return f"LV{next_lv}开下套"
    return "已满6套"


def _fallback_produce_targets(prison_report: PrisonPlanReport) -> list[str]:
    strategy = load_prison_strategy_catalog()
    if prison_report.phase == "profit_harvest":
        return [
            str(item.get("name") or "")
            for item in (strategy.get("profit_harvest_goods") or ())[:3]
            if isinstance(item, Mapping) and item.get("name")
        ]
    eff_lv = max(1, int(prison_report.prison_level))
    items = [
        item
        for item in (strategy.get("rush_leveling_goods") or ())
        if isinstance(item, Mapping)
        and int(item.get("guide_index") or 1) <= eff_lv
        and bool(item.get("daily_recommended", True))
        and not (eff_lv >= 20 and bool(item.get("early_only_overflow_risk", False)))
    ]
    items.sort(
        key=lambda g: (
            1 if bool(g.get("defer_until_surplus", False)) else 0,
            -int(g.get("rating") if g.get("rating") is not None else 1),
            int(g.get("guide_index") or 99),
        )
    )
    return [str(item.get("name") or "") for item in items[:3] if item.get("name")]


def format_mxu_plain_summary(
    prison_report: PrisonPlanReport,
    growth_report: Any = None,
    report_path: Optional[Path] = None,
    *,
    execution_plan: Optional[PrisonExecutionPlan] = None,
    run_receipt: Optional[PrisonRunReceipt] = None,
    semi_auto_guides: Optional[Sequence[Any]] = None,
    issue_bundle_path: Optional[Path] = None,
) -> list[str]:
    """生成适配 MXU 右侧窄日志栏的精简短行摘要（默认纯监狱 6 行）。"""
    if isinstance(growth_report, Path) and report_path is None:
        report_path = growth_report
        growth_report = None

    phase_short = "冲级期" if prison_report.phase == "rush_leveling" else "毕业赚钱期"
    title_tag = "整顿中心（实验型）" if growth_report is None else "整顿与养成规划"
    lines = [
        f"【{title_tag}】UID {prison_report.uid} · LV{prison_report.prison_level}（{phase_short}）",
        (
            f"资产：可用 {_short_coin_str(prison_report.spendable_coins)}币"
            f"（底线{_short_coin_str(prison_report.reserve_coins)}）| "
            f"{prison_report.huashi_total:,}桦石 | 工票{prison_report.work_ticket_label}"
        ),
    ]

    high_recs = [r for r in prison_report.building_recommendations if r.priority in ("blocker", "high")]
    build_steps = " / ".join(_short_building_step(r) for r in high_recs[:3]) if high_recs else "按阶梯稳步维护"
    lines.append(
        f"造什么：{build_steps}（宿舍/车间 {prison_report.dorm_count}/{prison_report.production_workshop_count} · {_ladder_short_tag(prison_report)}）"
    )

    do_parts: list[str] = []
    if prison_report.order_decisions or prison_report.unread_order_slots:
        do_parts.append(prison_report.order_scan_summary)
    if prison_report.order_decisions:
        ods = prison_report.order_decisions
        n_del = sum(1 for o in ods if o.action == "deliver")
        n_prod = sum(1 for o in ods if o.action == "produce_then_deliver")
        n_free = sum(1 for o in ods if o.action == "delete_free")
        do_parts.append(f"黑月建议直交{n_del}/排产{n_prod}/免费删{n_free}")
        for action, count in (("deliver", n_del), ("produce_then_deliver", n_prod), ("delete_free", n_free)):
            note = prison_report.order_scope_note(action)
            if count and note and note not in do_parts:
                do_parts.append(note)
    if run_receipt is not None:
        unresolved = [o.target for o in run_receipt.skipped
                      if o.action_type == "order_deliver" and o.target.startswith("槽位#")]
        if unresolved:
            do_parts.append(f"{'、'.join(unresolved)}库存未核实")

    if execution_plan is not None:
        prod_targets = [s.target for s in execution_plan.do_actions if s.allowed and s.action_type == "produce_good"][:3]
    else:
        prod_targets = _fallback_produce_targets(prison_report)
    if prod_targets:
        do_parts.append(f"轮换造 {'/'.join(prod_targets)}")
    elif prison_report.module_disabled("ws_start_prod"):
        do_parts.append("本次未启用排产")
    elif not do_parts:
        do_parts.append("按高效白名单轮换排产")
    lines.append(f"做什么：{'；'.join(do_parts)}")

    huashi_guarded = all(g.status != "opt_in_enabled" for g in prison_report.guarded_huashi_actions)
    guard_note = "零桦石保护已开" if huashi_guarded else "已放行指定桦石项"
    buy_parts: list[str] = []
    if execution_plan is not None:
        allowed_buys = [s for s in execution_plan.buy_actions if s.allowed]
        warehouse = next((s for s in execution_plan.buy_actions if s.action_type == "warehouse_coin_expand"), None)
        if warehouse and warehouse.allowed:
            buy_parts.append("仓库仅点铁盟币扩容")
        elif warehouse and warehouse.blocked_reason:
            buy_parts.append(warehouse.blocked_reason.rstrip("。"))
        ticket_buys = [s.target for s in allowed_buys if s.action_type == "exchange_ticket_buy"]
        if ticket_buys:
            buy_parts.append(f"工票兑{'/'.join(ticket_buys[:2])}")
        elif any(s.target == "研发配方" and "没有可兑换" in s.blocked_reason for s in execution_plan.buy_actions):
            buy_parts.append("本页无可兑配方，保留工票")
        else:
            buy_parts.append("保留工票")
        if any(s.action_type == "purchase_convert" for s in allowed_buys):
            buy_parts.append("采购安全转换")
    else:
        if prison_report.warehouses_exhausted:
            buy_parts.append("两仓本次可购买容量均为 0")
        elif prison_report.module_disabled("warehouse_coin_expand"):
            buy_parts.append("本次未启用铁盟币扩容")
        else:
            buy_parts.append("仓库仅点铁盟币扩容")
        buy_parts.append("工票留换配方/拉普拉斯/胶卷")
    lines.append(f"买什么：{'；'.join(buy_parts)}（{guard_note}）")

    if growth_report is not None and growth_report.stage_allocations:
        stages_short = " → ".join(f"{s.stage_name}×{s.runs}" for s in growth_report.stage_allocations[:4])
        lines.append(f"{growth_report.weekday_name}体力：{stages_short}（+{growth_report.expected_total_prisoners}囚犯）")

    if run_receipt is not None and run_receipt.entry_coins_delta:
        lines.append(f"入场至自动操作前铁盟币变化 {run_receipt.entry_coins_delta:+,}，原因未核实，单独记录。")
    if run_receipt is not None and run_receipt.interrupted_reason:
        lines.append(f"流程中断：{run_receipt.interrupted_reason}")
    if run_receipt is not None and run_receipt.mode == "execute_safe_auto":
        spent_coins = "未核实" if run_receipt.coins_before is None or run_receipt.coins_after is None else f"{max(0, run_receipt.coins_before - run_receipt.coins_after):,}"
        spent_tickets = "未核实" if run_receipt.tickets_before is None or run_receipt.tickets_after is None else f"{max(0, run_receipt.tickets_before - run_receipt.tickets_after):,}（账本）"
        spent_huashi = "未复测" if run_receipt.huashi_before is None or run_receipt.huashi_after is None else f"{max(0, run_receipt.huashi_before - run_receipt.huashi_after):,}"
        lines.append(
            f"本次执行：完成 {len(run_receipt.executed)} 项 / 跳过 {len(run_receipt.skipped)} 项 / "
            f"护栏拦截 {len(run_receipt.guard_aborts)} 项（花币 {spent_coins}、工票 {spent_tickets}、桦石 {spent_huashi}）"
        )

    guides = (
        list(semi_auto_guides)
        if semi_auto_guides is not None
        else (list(run_receipt.semi_auto_guides) if run_receipt is not None and getattr(run_receipt, "semi_auto_guides", None) else [])
    )
    if guides:
        pri_map = {"urgent": "优先", "recommended": "建议", "optional": "可选"}
        for g_idx, guide in enumerate(guides[:2]):
            if isinstance(guide, Mapping):
                pri = str(guide.get("priority") or "recommended")
                title = str(guide.get("title") or "")
                g_steps = list(guide.get("steps") or ())
                why = str(guide.get("why_manual") or "")
            else:
                pri = str(getattr(guide, "priority", "recommended"))
                title = str(getattr(guide, "title", ""))
                g_steps = list(getattr(guide, "steps", ()) or ())
                why = str(getattr(guide, "why_manual", ""))
            first_step = str(g_steps[0]).rstrip("。；") if g_steps else why
            prefix_idx = f"#{g_idx + 1}" if len(guides) > 1 else ""
            lines.append(f"手动接力{prefix_idx}[{pri_map.get(pri, pri)}]：{title}（{first_step}）")

    report_name = report_path.name if report_path is not None else "latest_report.html"
    lines.append(f"详细看板：{report_name}（config/planning/）")
    if issue_bundle_path is not None:
        if issue_bundle_path.suffix.lower() == ".zip":
            lines.append(f"排错日志：{issue_bundle_path.name}（config/planning/logs/，提Issue请附此包）")
        else:
            lines.append(f"排错日志：{issue_bundle_path.name}（config/planning/logs/）")
    return lines
