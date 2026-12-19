"""Custom MaaFramework action for WakeUp (开始唤醒：过登录/热更/公告/月卡弹窗直达大厅)."""
from __future__ import annotations

from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.utils.action_helpers import ocr_roi, parse_action_param, tap_point
from agent.utils.input_guard import get_effective_controller_info, safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import is_drawer, is_lobby, is_stopping, return_to_lobby
from maa_resonance.logic.daily_routine import (
    DRAWER_CLOSE_POINT,
    is_top_back_button_visible,
    is_top_home_button_visible,
)
from maa_resonance.logic.numeric_ocr import entry_score
from maa_resonance.logic.wake_up import (
    WAKEUP_POPUP_SAFE_POINT,
    choose_wake_up_action,
    is_android_launcher,
    is_game_screen_entries,
    is_loading_screen,
    is_victory_result,
)

WAKEUP_ATTACH_NODES: tuple[str, ...] = (
    "WakeUpOptAutoLaunchAdb",
    "WakeUpOptConfirmSmallUpdate",
    "WakeUpOptBlindDismiss",
)


def _resolve_wake_up_params(context: Context, argv: CustomAction.RunArg) -> dict[str, Any]:
    merged = dict(parse_action_param(getattr(argv, "custom_action_param", None)))
    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for node_name in WAKEUP_ATTACH_NODES:
            try:
                node_data = get_node_data(node_name)
            except Exception:
                node_data = None
            if isinstance(node_data, dict) and isinstance(node_data.get("attach"), dict):
                merged.update(node_data["attach"])
    return merged


def _is_adb_controller(context: Context) -> bool:
    info = get_effective_controller_info(context)
    ctrl_type = str(info.get("type") or "").strip().lower() if isinstance(info, dict) else ""
    if ctrl_type:
        return ctrl_type == "adb"
    ctrl = getattr(getattr(context, "tasker", None), "controller", None)
    cls_name = type(ctrl).__name__.lower() if ctrl is not None else ""
    return "adb" in cls_name


def _clear_lobby(entries: list[dict[str, Any]]) -> bool:
    """A lobby label can still show through a login reward or a modal."""
    # The normal train durability display can contain a bare percentage.
    if is_android_launcher(entries) or is_loading_screen(entries, include_progress=False):
        return False
    return choose_wake_up_action(
        entries, auto_confirm_small_update=False, allow_subpage_back=False, allow_blind_dismiss=False,
    )["action"] == "wait"


def _same_home_page(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> bool:
    """Only suppress a fallback on the same text-rich screen, allowing slight OCR jitter."""
    def marks(entries: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
        return sorted(
            (str(row["text"]).strip(), row["center_x"], row["center_y"])
            for row in entries
            if (entry_score(row, require_score=True) or 0) >= 0.85
            and len(str(row.get("text") or "").strip()) >= 2
            and isinstance(row.get("center_x"), (float, int))
            and isinstance(row.get("center_y"), (float, int))
        )

    old, new = marks(before), marks(after)
    return len({text for text, _, _ in old}) >= 4 and len(old) == len(new) and all(
        a == b and abs(x - xx) <= 3 and abs(y - yy) <= 3
        for (a, x, y), (b, xx, yy) in zip(old, new)
    )


def run_wake_up_to_lobby(
    context: Context,
    *,
    prefix: str = "WakeUp",
    auto_launch_adb: bool = True,
    auto_confirm_small_update: bool = True,
    allow_blind_dismiss: bool = True,
    max_download_mb: float = 200.0,
    max_steps: int = 36,
) -> bool:
    """Bring the game to the train lobby cleanly across ADB and Win32 PC."""
    img = safe_screencap(context)
    if img is None:
        return False

    drawer_open, _ = is_drawer(context, f"{prefix}InitDrawer", img)
    if drawer_open:
        tap_point(context, f"{prefix}CloseInitDrawer", DRAWER_CLOSE_POINT)
        if not sleep_with_stop(context, 0.7):
            return False
        img = safe_screencap(context)
        if img is None:
            return False

    initial_lobby = is_lobby(context, f"{prefix}InitLobby", img)
    if not initial_lobby and _is_adb_controller(context) and auto_launch_adb:
        full_entries = ocr_roi(context, img, f"{prefix}InitFull", [0, 0, 1280, 720], include_score=True)
        in_game = is_game_screen_entries(full_entries)
        if not in_game and not is_android_launcher(full_entries):
            # The post-battle selector has no lobby markers. Reuse the
            # launch checks on this exact frame, without running its action.
            selector = context.run_recognition("LaunchGameAlreadyRunningBattleSelector", img)
            in_game = bool(getattr(selector, "hit", False))
        if not in_game:
            print("[WakeUp] 检测到 ADB 未处于游戏画面，尝试拉起《雷索纳斯》...", flush=True)
            detail = context.run_action("WakeUpAdbStartApp", [0, 0, 1280, 720])
            if not getattr(detail, "success", False):
                return False
            if not sleep_with_stop(context, 6.0):
                return False

    unknown_streak = 0
    dismiss_streak = 0
    blind_attempts = 0
    nav_streak = 0
    last_action: str | None = None
    home_page: list[dict[str, Any]] = []
    home_waits = 0
    station_attempts = 0
    victory_advanced = False
    for step in range(max(1, int(max_steps))):
        img = safe_screencap(context)
        if img is None:
            return False

        drawer_open, _ = is_drawer(context, f"{prefix}D{step}", img)
        if drawer_open:
            if not tap_point(context, f"{prefix}CloseD{step}", DRAWER_CLOSE_POINT):
                return False
            unknown_streak = 0
            dismiss_streak = 0
            blind_attempts = 0
            nav_streak = 0
            last_action = None
            if not sleep_with_stop(context, 0.7):
                return False
            continue

        lobby_visible = is_lobby(context, f"{prefix}L{step}", img)
        full_entries = ocr_roi(context, img, f"{prefix}Full{step}", [0, 0, 1280, 720], include_score=True)
        if lobby_visible and _clear_lobby(full_entries):
            # Wait briefly once to catch delayed login/monthly-card overlays right after entering lobby.
            if not sleep_with_stop(context, 1.2):
                return False
            verify_img = safe_screencap(context)
            if (verify_img is not None
                    and is_lobby(context, f"{prefix}LVerify{step}", verify_img)
                    and not is_drawer(context, f"{prefix}DVerify{step}", verify_img)[0]
                    and _clear_lobby(ocr_roi(context, verify_img, f"{prefix}VerifyFull{step}", [0, 0, 1280, 720],
                                             include_score=True))):
                print("[WakeUp] 已稳定停在列车大厅。", flush=True)
                return True
            unknown_streak = 0
            dismiss_streak = 0
            blind_attempts = 0
            nav_streak = 0
            last_action = None
            continue

        if is_android_launcher(full_entries):
            print("[WakeUp] 仍在安卓桌面，停止唤醒。", flush=True)
            return False
        has_top_back = is_top_back_button_visible(img)
        home_visible = has_top_back and is_top_home_button_visible(img)
        if is_victory_result(full_entries) and not is_victory_result(full_entries, require_next=True):
            full_entries = full_entries + ocr_roi(
                context, img, f"{prefix}VictoryNext{step}", [1100, 635, 175, 65], include_score=True,
            )
        decision = choose_wake_up_action(
            full_entries,
            max_download_mb=max_download_mb,
            auto_confirm_small_update=auto_confirm_small_update,
            allow_blind_dismiss=allow_blind_dismiss,
            unknown_streak=unknown_streak,
            dismiss_attempt=dismiss_streak,
            has_top_back=has_top_back,
            has_top_home=home_visible and last_action != "nav_home",
            allow_subpage_back=nav_streak < 3,
        )
        action = decision["action"]
        # After Home the previous page can remain visible for several captures.
        # Keep the existing Back fallback for a changed page or a missed tap.
        if (action == "nav_back" and last_action == "nav_home" and home_waits < 4
                and home_visible and _same_home_page(home_page, full_entries)):
            home_waits += 1
            if not sleep_with_stop(context, 1.05):
                return False
            continue
        if action == "nav_home":
            home_page, home_waits = full_entries, 0
        if action == "enter_station":
            if station_attempts >= 2:
                print("[WakeUp] 已到站但未能进入站点，停止重复操作。", flush=True)
                return False
            station_attempts += 1
        if action == "battle_next":
            if victory_advanced:
                action = "wait"
            victory_advanced = True
        if action == "stop_promotion":
            print("[WakeUp] 活动宣传页未能定位安全退出区域，已停止等待人工处理。", flush=True)
            return False
        if action == "stop_auth":
            print("[WakeUp] 检测到账号登录/验证码/实名界面，已安全停止等待人工处理。", flush=True)
            return False
        if action == "stop_download_failed":
            print("[WakeUp] 游戏资源下载失败，已停止。请检查网络、存储空间和游戏目录写入权限。", flush=True)
            return False
        if action == "stop_unknown_download":
            print("[WakeUp] 无法确认资源更新包大小，请手动检查后继续。", flush=True)
            return False
        if action == "stop_large_download":
            print(
                f"[WakeUp] 资源更新包过大或未开启自动确认（{decision.get('size_mb')} MB），已停止。",
                flush=True,
            )
            return False

        if action == "wait":
            if is_loading_screen(full_entries):
                unknown_streak = 0
                blind_attempts = 0
                nav_streak = 0
            else:
                unknown_streak += 1
            if not allow_blind_dismiss and unknown_streak >= 4:
                print("[WakeUp] 连续无法识别当前页面，已关闭陌生弹窗处理，停止等待人工确认。", flush=True)
                return False
            if not sleep_with_stop(context, 2.0):
                return False
            continue

        unknown_streak = 0
        if action == "blind_dismiss":
            dismiss_streak += 1
            blind_attempts += 1
            nav_streak = 0
        elif action in ("dismiss_popup", "dismiss_news"):
            if lobby_visible and dismiss_streak >= 4:
                print("[WakeUp] 大厅仍有遮罩，停止重复点击。", flush=True)
                return False
            dismiss_streak += 1
            blind_attempts = 0
            nav_streak = 0
        elif action in ("nav_back", "nav_home"):
            dismiss_streak = 0
            blind_attempts = 0
            nav_streak += 1
        else:
            dismiss_streak = 0
            blind_attempts = 0
            nav_streak = 0
        last_action = action

        point = decision.get("point")
        if point is not None:
            print(f"[WakeUp] 执行唤醒动作：{action} @ {point}", flush=True)
            if not tap_point(context, f"{prefix}Act{step}_{action}", point):
                return False
            wait_sec = (
                4.0
                if action == "confirm_download"
                else 2.0
                if action == "tap_title"
                else 1.05
                if action in ("nav_back", "nav_home")
                else 2.5 if action == "enter_station" else 1.2
            )
            if not sleep_with_stop(context, wait_sec):
                return False

        if action == "blind_dismiss" and blind_attempts >= 3 and (bool(full_entries) or blind_attempts >= 4):
            blind_attempts = 0
            if return_to_lobby(
                context,
                f"{prefix}TryBack{step}",
                max_steps=2,
                dismiss_point=WAKEUP_POPUP_SAFE_POINT,
            ):
                # The fallback only checks lobby markings. Verify the next frame here.
                unknown_streak = 0
                dismiss_streak = 0

    print("[WakeUp] 超时未能确认到达列车大厅。", flush=True)
    return False


@AgentServer.custom_action("wake_up_to_lobby")
class WakeUpToLobbyAction(CustomAction):
    """Bring the game to the train lobby cleanly across ADB and Win32 PC."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        prefix = f"{argv.node_name}"
        params = _resolve_wake_up_params(context, argv)
        auto_launch_adb = bool(params.get("auto_launch_adb", True))
        auto_confirm_update = bool(params.get("auto_confirm_small_update", True))
        allow_blind_dismiss = bool(params.get("allow_blind_dismiss", True))
        max_download_mb = float(params.get("max_download_mb", 200.0) or 200.0)
        ok = run_wake_up_to_lobby(
            context,
            prefix=prefix,
            auto_launch_adb=auto_launch_adb,
            auto_confirm_small_update=auto_confirm_update,
            allow_blind_dismiss=allow_blind_dismiss,
            max_download_mb=max_download_mb,
        )
        return CustomAction.RunResult(success=ok)
