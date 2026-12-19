"""Pure logic and OCR helpers for WakeUp (开始唤醒 / 过登录与弹窗进大厅)."""
from __future__ import annotations

import re
from typing import Any

from maa_resonance.logic.daily_routine import TOP_BACK_POINT, TOP_HOME_POINT
from maa_resonance.logic.consumption_ocr import trusted_entry

WAKEUP_DOWNLOAD_CONFIRM_POINT: tuple[int, int] = (640, 505)
WAKEUP_NEWS_DISMISS_POINT: tuple[int, int] = (40, 360)
WAKEUP_TITLE_TAP_POINT: tuple[int, int] = (640, 520)
WAKEUP_POPUP_SAFE_POINT: tuple[int, int] = (40, 360)
WAKEUP_BLIND_DISMISS_POINT: tuple[int, int] = (40, 360)
WAKEUP_POPUP_DISMISS_POINTS: tuple[tuple[int, int], ...] = (
    (40, 360),
    (640, 28),
    (40, 220),
    (640, 120),
)


def _clean(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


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


def _download_prompt(entries: list[dict[str, Any]]) -> str | None:
    # The label, amount and unit may be in three separate OCR boxes.
    text = "".join(_clean(e.get("text")) for e in entries if isinstance(e, dict))
    match = re.search(r"需要下载(?:更新|资源包?)?|下载资源包", text)
    return text[match.end():].upper().replace("，", ",") if match else None


def _download_failed(entries: list[dict[str, Any]]) -> bool:
    text = "".join(_clean(e.get("text")) for e in entries if isinstance(e, dict))
    return "下载失败" in text and ("重试" in text or "存储空间" in text)


def parse_resource_download_mb(entries: list[dict[str, Any]]) -> float | None:
    """Read the complete size. An unreadable prompt is never a zero-byte update."""
    prompt = _download_prompt(entries)
    if prompt is None or prompt != _download_prompt([e for e in entries if trusted_entry(e)]):
        return None
    # Bind the amount to the download label. A capacity or transfer speed
    # elsewhere in the dialog cannot establish the download size.
    match = re.match(
        r"[（(,：:]*(?:大小|总大小|下载大小)?[：:]?(?:共计|共|约|为)?"
        r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(\.[0-9]+)?(GB|MB|KB)"
        r"(?![/／每A-Z])",
        prompt,
    )
    if not match or re.search(r"\d(?:GB|MB|KB)", prompt[match.end():]):
        return None
    integer, fraction, unit = match.groups()
    size = float(integer.replace(",", "") + (fraction or ""))
    return size * {"GB": 1024, "MB": 1, "KB": 1 / 1024}[unit] if size > 0 else None


def is_login_auth_blocker(entries: list[dict[str, Any]]) -> bool:
    """Return True when login credentials, CAPTCHA, or real-name auth require manual user input."""
    texts = [_clean(e.get("text")) for e in entries if isinstance(e, dict)]
    blockers = ("验证码", "请输入密码", "手机号登录", "实名认证", "扫码登录", "账号登录", "请输入账号")
    return any(b in t for t in texts for b in blockers)


def is_news_announcement_popup(entries: list[dict[str, Any]]) -> bool:
    """Return True when the title screen '资讯 | 公告' dialog is visible."""
    texts = [_clean(e.get("text")) for e in entries if isinstance(e, dict)]
    if any("触碰空白区域退出" in t for t in texts) and any("资讯" in t or "公告" in t for t in texts):
        return True
    has_news = any("资讯" in t for t in texts)
    has_ann = any("公告" in t for t in texts)
    if has_news and has_ann:
        return True
    return any(kw in t for t in texts for kw in ("更新公告", "活动公告", "维护公告"))


def is_title_start_screen(entries: list[dict[str, Any]]) -> bool:
    """Return True when the title '点击屏幕进入游戏' screen is visible."""
    texts = [_clean(e.get("text")) for e in entries if isinstance(e, dict)]
    return any(
        kw in t
        for t in texts
        for kw in ("点击屏幕进入游戏", "屏幕进入游戏", "点击任意位置进入游戏", "任意位置进入游戏", "下载已经完成")
    )


def is_loading_screen(entries: list[dict[str, Any]], *, include_progress: bool = True) -> bool:
    """Return True when a loading progress bar or percentage overlay is active."""
    texts = [_clean(e.get("text")) for e in entries if isinstance(e, dict)]
    if any(
        kw in t
        for t in texts
        for kw in ("正在加载", "正在检查", "正在检测", "正在连接", "正在进入", "资源解压", "请稍作等待", "请稍候",
                   "形态场", "正在下载", "下载进度", "列车调度指令传输中", "正在环境中生成", "正在为列车内")
    ):
        return True
    if not include_progress or is_subpage_screen(entries):
        return False
    # A product list has several percentage fields. Loading has one reading,
    # normally near the bottom. Keep support for text-only captures of that field.
    readings = [e for e in entries if isinstance(e, dict)
                and re.fullmatch(r"\d{1,3}(?:\.\d+)?[%％]", _clean(e.get("text")))]
    if len(readings) != 1 or not trusted_entry(readings[0]) or float(_clean(readings[0]["text"])[:-1]) > 100:
        return False
    center = _entry_center(readings[0])
    return len(texts) == 1 if center is None else 500 <= center[1] < 720


def has_promotion(entries: list[dict[str, Any]]) -> bool:
    return any(trusted_entry(e) and _clean(e.get("text")) in ("前往活动", "前往活動") for e in entries)


def promotion_dismiss_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Dismiss a launch promotion by the close control or empty left margin only."""
    items = [(_clean(e.get("text")), _entry_center(e)) for e in entries if isinstance(e, dict) and trusted_entry(e)]
    if not any(t in ("前往活动", "前往活動") and pt and 180 <= pt[0] < 1240 and 360 <= pt[1] < 700
               for t, pt in items):
        return None
    if any(t in ("确认", "确定", "取消", "同意", "拒绝", "购买", "支付", "充值") for t, _ in items):
        return None
    for t, pt in items:
        if t in ("关闭", "關閉", "×", "X", "x") and pt and 900 <= pt[0] <= 1235 and 30 <= pt[1] <= 235:
            return pt
    if any(pt and pt[0] < 145 and abs(pt[1] - WAKEUP_POPUP_SAFE_POINT[1]) < 60 for _, pt in items):
        return None
    return WAKEUP_POPUP_SAFE_POINT


def _popup_lines(entries: list[dict[str, Any]]) -> list[str]:
    """Join adjacent fragments of one dismissal prompt, never distant HUD labels."""
    lines: list[list[tuple[int, int, str]]] = []
    for e in entries:
        center = _entry_center(e)
        if center is None:
            continue
        x, y = center
        for line in lines:
            if abs(y - line[0][1]) <= 12:
                line.append((x, y, _clean(e.get("text"))))
                break
        else:
            lines.append([(x, y, _clean(e.get("text")))])
    joined = []
    for line in lines:
        if len(line) < 2:
            continue
        ordered = sorted(line)
        previous_x, _, previous_text = ordered[0]
        joined.append(previous_text)
        for x, _, text in ordered[1:]:
            if x - previous_x > 36 + 16 * (len(previous_text) + len(text)):
                joined.append(text)
            else:
                joined[-1] += text
            previous_x, previous_text = x, text
    return joined


def is_android_launcher(entries: list[dict[str, Any]]) -> bool:
    icons = {_clean(e.get("text")) for e in entries if isinstance(e, dict)}
    return len(icons & {"系统应用", "应用中心", "浏览器", "应用商店", "Play商店", "设置"}) >= 2


def is_victory_result(entries: list[dict[str, Any]], *, require_next: bool = False) -> bool:
    """The full-frame OCR often splits 下一步 on MuMu. Require both halves of the result panel."""
    if any(re.search(r"确认|确定|取消|消耗|购买|支付|花费|充值", _clean(e.get("text")))
           for e in entries if isinstance(e, dict)):
        return False
    marks = [(_clean(e.get("text")), _entry_center(e)) for e in entries
             if isinstance(e, dict) and trusted_entry(e, min_score=0.75)]

    def at(pattern: str, x: int, y: int) -> bool:
        return any(p and abs(p[0] - x) <= 69 and abs(p[1] - y) <= 26 and re.fullmatch(pattern, t)
                   for t, p in marks)

    return (at("作战胜利", 191, 451) and at("MVP", 119, 504) and at("作战数据", 1060, 664)
            and (not require_next or at("下?一步", 1180, 663)))


def is_game_screen_entries(entries: list[dict[str, Any]]) -> bool:
    """Return True when full-screen OCR shows any recognizable game state (not OS launcher)."""
    if is_android_launcher(entries):
        return False
    texts = [_clean(e.get("text")).upper() for e in entries if isinstance(e, dict)]
    game_markers = (
        "整备列车",
        "客运管理",
        "STARTENGINE",
        "点击屏幕进入游戏",
        "屏幕进入游戏",
        "下载资源包",
        "资讯",
        "公告",
        "活动",
        "限时活动",
        "访问城市",
        "访问地区",
        "作息",
        "作战终端",
        "任务完成",
        "RESONANCESOLSTICE",
    )
    return (any(m in t for t in texts for m in game_markers) or is_loading_screen(entries)
            or is_subpage_screen(entries) or _download_failed(entries) or is_victory_result(entries))


def is_subpage_screen(entries: list[dict[str, Any]]) -> bool:
    """Return True when full-screen OCR shows a non-lobby in-game sub-page (e.g. 列车电力)."""
    texts = [_clean(e.get("text")) for e in entries if isinstance(e, dict)]
    subpage_markers = (
        "列车电力",
        "模块供电",
        "电力等级",
        "耗电占比",
        "引擎核心",
        "派遣委托",
        "一键领取",
        "删除已读",
        "每日活跃",
        "行动汇总",
        "环游手册",
        "开拓手册",
        "营运总览",
        "近期营收统计",
        "无垠补给",
        "总部商店",
        "赴命商店",
        "好友列表",
        "我的名片",
        "整顿中心",
        "区域作战中心",
        "虚演刻录",
        "路线图",
        "交易所",
        "交易品",
        "我要买",
        "我要卖",
        "砍价幅度",
        "抬价幅度",
        "预计买入",
        "预计卖出",
        "税率",
        "载货量",
    )
    return any(m in t for t in texts for m in subpage_markers)


def _station_arrival(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Require independent HUD and destination controls. Avoid the change-destination row."""
    arrived = alternate = False
    enter = None
    for e in entries:
        if not isinstance(e, dict):
            continue
        text = _clean(e.get("text")).translate(str.maketrans("進點車經換確轉動", "进点车经换确转动"))
        if text in ("取消", "确认", "确定", "返回", "放弃") or "转动" in text:
            return None
        pt = _entry_center(e)
        if not pt or not trusted_entry(e):
            continue
        x, y = pt
        if text in ("列车已经到站", "列车已到站") and 540 <= x <= 740 and 40 <= y <= 108:
            arrived = True
        if text == "进入站点" and 840 <= x <= 955 and 337 <= y <= 382:
            enter = (827, y)
        if text == "更换目的地" and 840 <= x <= 970 and 405 <= y <= 455:
            alternate = True
    return enter if arrived and alternate else None


def choose_wake_up_action(
    full_entries: list[dict[str, Any]],
    *,
    max_download_mb: float = 200.0,
    auto_confirm_small_update: bool = True,
    allow_blind_dismiss: bool = True,
    unknown_streak: int = 0,
    dismiss_attempt: int = 0,
    has_top_back: bool = False,
    has_top_home: bool = False,
    allow_subpage_back: bool = True,
) -> dict[str, Any]:
    """Decide the next WakeUp action from full-screen OCR entries."""
    if is_login_auth_blocker(full_entries):
        return {"action": "stop_auth", "point": None}

    if _download_failed(full_entries):
        return {"action": "stop_download_failed", "point": None}

    dl_mb = parse_resource_download_mb(full_entries)
    if dl_mb is None and _download_prompt(full_entries) is not None:
        return {"action": "stop_unknown_download", "point": None}
    if dl_mb is not None:
        if auto_confirm_small_update and dl_mb <= max_download_mb:
            confirm_pt = WAKEUP_DOWNLOAD_CONFIRM_POINT
            for entry in full_entries:
                if isinstance(entry, dict) and _clean(entry.get("text")) in ("确认", "确定"):
                    center = _entry_center(entry)
                    if center is not None:
                        confirm_pt = center
                        break
            return {"action": "confirm_download", "point": confirm_pt, "size_mb": dl_mb}
        return {"action": "stop_large_download", "point": None, "size_mb": dl_mb}

    dismiss_pt = WAKEUP_POPUP_DISMISS_POINTS[
        max(0, int(dismiss_attempt)) % len(WAKEUP_POPUP_DISMISS_POINTS)
    ]

    if has_promotion(full_entries):
        promo_close = promotion_dismiss_point(full_entries)
        if promo_close:
            return {"action": "dismiss_popup", "point": promo_close}
        return {"action": "stop_promotion", "point": None}

    if is_news_announcement_popup(full_entries):
        return {
            "action": "dismiss_news",
            "point": WAKEUP_NEWS_DISMISS_POINT if dismiss_attempt <= 0 else dismiss_pt,
        }

    if is_title_start_screen(full_entries):
        return {"action": "tap_title", "point": WAKEUP_TITLE_TAP_POINT}

    texts = [_clean(e.get("text")) for e in full_entries if isinstance(e, dict)]
    texts.extend(_popup_lines(full_entries))
    if any(
        kw in t
        for t in texts
        for kw in (
            "获得物品",
            "触碰空白区域退出",
            "空白区域退出",
            "触碰空白",
            "点击空白处关闭",
            "点击任意位置继续",
            "月卡",
            "每日签到",
            "签到奖励",
            "生日快乐",
            "生日祝福",
            "生日贺礼",
        )
    ):
        return {"action": "dismiss_popup", "point": dismiss_pt}

    if is_victory_result(full_entries):
        if is_victory_result(full_entries, require_next=True):
            return {"action": "battle_next", "point": (1178, 610)}
        return {"action": "wait", "point": None}

    if not (has_top_back or has_top_home) and not is_loading_screen(full_entries, include_progress=False):
        arrival = _station_arrival(full_entries)
        if arrival:
            return {"action": "enter_station", "point": arrival}

    if is_loading_screen(full_entries, include_progress=not (has_top_home or has_top_back)):
        return {"action": "wait", "point": None}

    if allow_subpage_back:
        if has_top_home:
            return {"action": "nav_home", "point": TOP_HOME_POINT}
        if has_top_back or is_subpage_screen(full_entries):
            return {"action": "nav_back", "point": TOP_BACK_POINT}

    if allow_blind_dismiss and unknown_streak >= 2:
        return {"action": "blind_dismiss", "point": dismiss_pt}

    return {"action": "wait", "point": None}
