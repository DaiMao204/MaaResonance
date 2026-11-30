"""MXU pretask: start the Windows client before MXU looks for its window."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maa_resonance.logic.pc_game_launch import PcGameLaunchError, find_game_shortcut, start_game_shortcut


def game_window_state() -> str:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.IsIconic.argtypes = user32.IsWindowVisible.argtypes = [wintypes.HWND]
    hwnd = user32.FindWindowW("UnityWndClass", "雷索纳斯")
    if not hwnd:
        return "missing"
    if user32.IsIconic(hwnd):
        raise PcGameLaunchError("游戏窗口已最小化。请还原游戏窗口后重新运行。")
    return "ready" if user32.IsWindowVisible(hwnd) else "opening"


@contextmanager
def launch_slot():
    """Only the first simultaneous MXU instance may submit the shortcut."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, False, r"Local\MaaResonance.PcGameLaunch")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    first = ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
    try:
        yield first
    finally:
        kernel32.CloseHandle(handle)


def ensure_game_window(shortcut_path: str, timeout: float = 90.0) -> str:
    with launch_slot() as first:
        state = game_window_state()
        if state == "ready":
            return "游戏窗口已打开，直接连接。"
        if first and state == "missing":
            try:
                shortcut = find_game_shortcut(shortcut_path)
                if game_window_state() == "missing":
                    start_game_shortcut(shortcut)
            except PcGameLaunchError as exc:
                raise PcGameLaunchError(
                    f"{exc}\n\n请在「打开 PC 游戏（连接前）」中填写或修改客户端 .lnk 的完整路径，再点击开始运行。"
                ) from exc
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if game_window_state() == "ready":
                return "已找到游戏窗口，可以连接。"
            time.sleep(0.5)
        raise PcGameLaunchError(f"等待 {timeout:g} 秒仍未找到可连接的雷索纳斯游戏窗口。请检查启动器或登录界面后重试。")


def main(args: list[str]) -> int:
    try:
        options = json.loads(args[0]) if args else {}
        shortcut_path = options.get("PcGameShortcut", {}).get("path", "")
        if not isinstance(shortcut_path, str):
            raise ValueError("快捷方式路径应为文本")
        message = ensure_game_window(shortcut_path)
    except (ValueError, AttributeError, OSError, PcGameLaunchError) as exc:
        message = str(exc)
        print(message, file=sys.stderr)
        # MXU redirects pretask stdout/stderr. Show the actionable error to the user.
        if sys.platform == "win32":
            ctypes.windll.user32.MessageBoxW(None, message, "MaaResonance · 启动游戏", 0x30)
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
