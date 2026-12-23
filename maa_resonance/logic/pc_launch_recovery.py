"""Interpret the Windows client's launch screens before permitting input."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from maa_resonance.logic.activity_hub import is_activity_hub_entries
from maa_resonance.logic.numeric_ocr import trusted_entry
from maa_resonance.logic.wake_up import (
    WAKEUP_POPUP_SAFE_POINT, has_promotion, is_loading_screen, is_login_auth_blocker,
    is_title_start_screen, promotion_dismiss_point,
)


@dataclass(frozen=True)
class LaunchScreen:
    kind: str
    point: tuple[int, int] | None = None
    stage: str = ""
    progress: tuple[float, int, float] = (-1.0, -1, -1.0)  # percent, completed files, downloaded bytes

    @property
    def past_download_prompt(self) -> bool:
        return self.kind == "progress" and self.stage not in ("check", "version", "prepare")


_GLYPHS = str.maketrans("資載確認進遊戲碼號帳戶錄實驗證機掃擊點經螢觸區關閉獲勵簽維檔檢準裝緩強製開離訊獎處",
                       "资载确认进游戏码号账户录实验证机扫击点经屏触区关闭获励签维档检准装缓强制开离讯奖处")
_AUTH = re.compile(r"密码|短信|验证码|实名|手机号|身份证|(?:安全|滑动|人机|身份|请完成|请进行)验证|"
                   r"(?:账号|帐号|账户|帐户|手机|扫码|密码|微信|QQ)(?:登录|登入)|^(?:登录|登入)$", re.I)
_MANUAL = re.compile(r"客户端版本过低|下载最新客户端|前往(?:官网|应用商店)|清除.*(?:下载|缓存)|清空.*缓存|"
                     r"退出游戏|系统即将退出|自行重启|(?:下载|安装|校验|连接服务器|请求服务器)失败|校验不通过|"
                     r"网络不可用|边下边玩|完整资源版|下载将消耗流量")
_DOWNLOAD_PROMPT = re.compile(r"^(?:需要下载(?:资源包?|更新)|下载资源包)(?:$|[（(，,:：]|共|\d)")
_EXIT = re.compile(r"(?:请)?(?:触碰|点击|轻触)空白(?:区域|处|位置)?(?:退出|关闭)[。！!]?")
_NEWS = {"资讯", "咨询", "公告", "更新公告", "活动公告", "维护公告", "ANNOUNCEMENT"}
_REWARD = re.compile(r"月卡(?:每日|奖励)|每日签到|签到奖励|生日(?:祝福|贺礼|快乐)|获得物品")
_STAGES = {
    "正在检测更新": "check", "获取版本信息": "version", "准备下载更新": "prepare",
    "下载资源": "download", "正在下载": "download", "下载进度": "download", "安装资源": "install",
    "正在安装资源": "install", "正在解压资源": "unpack", "资源解压": "unpack",
    "校验文件完整性": "verify", "文件完整性校验": "verify",
    "加载配置": "configure", "初始化": "initialize",
}
_LOADING_TIP = re.compile(
    r"形态共振|列车暂时|列车可能短暂|请勿在车厢|禁止在车厢|形态污染|正在为列车|"
    r"正在环境中|波克士正在清灰|正在合理化波克士|食物摄入热量是否达标"
)
_PERCENT = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)%")
_FILES = re.compile(r"(?<![\d.])(\d+)\s*/\s*(\d+)(?![\d.])")
_SIZES = re.compile(r"(\d+(?:\.\d+)?)\s*([KMGT]?B)\s*/\s*(\d+(?:\.\d+)?)\s*([KMGT]?B)", re.I)


def _update_progress(texts: list[str]) -> LaunchScreen | None:
    # The client can show just "(percent) files/total (bytes/total) speed/s",
    # with separate OCR boxes for each field and no "downloading" label.
    line = " ".join(texts).replace("／", "/")
    percent = _PERCENT.search(line)
    files = _FILES.search(line)
    sizes = _SIZES.search(line)
    stage = next((stage for label, stage in _STAGES.items() if any(t.startswith(label) for t in texts)), "")
    if not stage:
        if not sizes or not (percent or files):
            return None
        stage = "download"
    value = float(percent[1]) if percent and float(percent[1]) <= 100 else -1.0
    count = int(files[1]) if files and int(files[1]) <= int(files[2]) else -1
    size = -1.0
    if sizes:
        units = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
        size = float(sizes[1]) * units[sizes[2].upper()]
    return LaunchScreen("progress", stage=stage, progress=(value, count, size))


def _is_exchange_screen(items: list[tuple[str, tuple[int, int]]]) -> bool:
    # Match separate controls, not a quest mentioning the exchange.
    tabs = {t for t, (x, y) in items if 10 <= x < 430 and 625 <= y < 715}
    return ({"我要买", "我要卖"} <= tabs
            and any(t == "交易所" and 120 <= x < 330 and 510 <= y < 610 for t, (x, y) in items)
            and any(t in ("预计买入", "预计卖出") and 830 <= x < 1020 and 65 <= y < 140
                    for t, (x, y) in items))


def classify_launch_screen(entries: list[dict[str, Any]]) -> LaunchScreen:
    items = [(re.sub(r"\s+", "", e["text"]).translate(_GLYPHS), (round(e["center_x"]), round(e["center_y"])))
             for e in entries]
    texts = [text for text, _ in items]
    exchange = _is_exchange_screen(items)
    # Only the specific toolbar button is exempt. Credentials over that page
    # (including a second password label) still take priority.
    if is_login_auth_blocker(entries) or any(
        _AUTH.search(text) for text, (x, y) in items
        if not (exchange and text == "财富密码" and 240 <= x < 420 and 0 <= y < 65)
    ):
        return LaunchScreen("auth")
    if any(_MANUAL.search(text) for text in texts):
        return LaunchScreen("manual")
    prompts = [i for i, text in enumerate(texts) if _DOWNLOAD_PROMPT.match(text)]
    # "下载资源包" can be the prompt itself, not a "下载资源" progress label.
    progress = _update_progress([text for i, text in enumerate(texts) if i not in prompts])

    # The animation can obscure the downloaded byte count. A lone
    # percentage (e.g. train durability) is not evidence of an update.
    if any(x < 235 and 630 <= y < 709 and re.match(r"Ver[:：]\d+\.\d+", t, re.I)
           for t, (x, y) in items):
        for t, (x, y) in items:
            if (x >= 1110 and 570 <= y < 630 and (match := _PERCENT.fullmatch(t))
                    and 0 < float(match[1]) <= 100):
                # The counter resets for verification, unpacking and installation.
                # Keep the explicit stage and use this corner only for the percent.
                stage = progress.stage if progress else "download"
                _, files, size = progress.progress if progress else LaunchScreen("progress").progress
                return LaunchScreen("progress", stage=stage, progress=(float(match[1]), files, size))

    loading_tip = any(120 <= x < 1152 and 605 <= y < 720 and _LOADING_TIP.search(t)
                      for t, (x, y) in items)
    if prompts:
        if progress:
            return progress
        # A second modal can leave the download text visible underneath it.
        # The update dialog on both clients has only one confirmation button.
        if any(220 <= x < 1060 and 220 <= y < 620 and
               (text == "取消" or re.search(r"支付|购买|消耗|桦石|删除|付款|移动网络|蜂窝", text))
               for text, (x, y) in items):
            return LaunchScreen("manual")
        buttons = [i for i, text in enumerate(texts) if text in ("确认", "确定")]
        if (len(prompts) == len(buttons) == 1 and not loading_tip
                and not is_loading_screen(entries, include_progress=False)
                and all(trusted_entry(entries[i], min_score=.8) for i in (prompts[0], buttons[0]))):
            x, y = items[buttons[0]][1]
            tx, ty = items[prompts[0]][1]
            if 260 <= tx < 1020 and 260 <= ty < 480 and ty < y and 320 <= x < 960 and 440 <= y < 570:
                return LaunchScreen("download", (x, y))
        return LaunchScreen("wait")

    if has_promotion(entries):
        close = promotion_dismiss_point(entries)
        return LaunchScreen("promotion", close) if close else LaunchScreen("wait")
    headers = {text.upper() for text, (x, y) in items if 120 <= x <= 1060 and 35 <= y <= 300}
    news = not _NEWS.isdisjoint(headers)
    reward = any(_REWARD.fullmatch(t) or t in ("月卡每日领取", "每日签到奖励", "月卡每日奖励") for t in headers)
    has_exit_hint = any(_EXIT.fullmatch(text) and 190 <= x <= 1090 and 510 <= y < 720 for text, (x, y) in items)
    if news or reward:
        kind = "notice" if news else "reward"
        for text, (x, y) in items:
            if text in ("关闭", "×", "X", "x") and 900 <= x <= 1235 and 30 <= y <= 235:
                return LaunchScreen(kind, (x, y))
        if has_exit_hint:
            return LaunchScreen(kind, WAKEUP_POPUP_SAFE_POINT)
        # A lone "公告" may also be a navigation icon on the title screen.
        if reward or len(headers & _NEWS) >= 2 or headers & {"更新公告", "活动公告", "维护公告", "ANNOUNCEMENT"}:
            return LaunchScreen("wait")

    if has_exit_hint or any(t in ("确认", "确定", "取消", "同意", "拒绝", "关闭") for t in texts):
        return LaunchScreen("wait")
    # Preserve the update high-water timer. During the title fade, loading
    # evidence takes precedence over an old "enter game" label.
    if progress:
        return progress
    # A lone percentage can also be the train durability meter in the lobby.
    if loading_tip or is_loading_screen(entries, include_progress=is_title_start_screen(entries)):
        return LaunchScreen("wait")
    if exchange:
        return LaunchScreen("exchange")
    if is_activity_hub_entries(entries):
        return LaunchScreen("activity")
    titles = [(entry, point) for entry, (text, point) in zip(entries, items)
              if "进入游戏" in text and is_title_start_screen([{"text": text}])]
    if titles:
        entry, (x, y) = titles[0]
        if len(titles) == 1 and 460 <= x < 820 and 480 <= y < 630 and trusted_entry(entry, min_score=.8):
            return LaunchScreen("title", (x, y))
        return LaunchScreen("wait")
    return LaunchScreen("observe")
