from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import sys
import threading
import time
from typing import Any, Callable, Iterator

DEFAULT_DISPLAY_SHORT_SIDE = 720
_VK_LBUTTON = 0x01
_VK_RBUTTON = 0x02

# MaaWin32InputMethodEnum background cursor/window-pos methods:
# SendMessageWithCursorPos=32, PostMessageWithCursorPos=64,
# SendMessageWithWindowPos=128, PostMessageWithWindowPos=256.
WIN32_CURSOR_POS_MOUSE_METHODS = frozenset({32, 64})
WIN32_WINDOW_POS_MOUSE_METHODS = frozenset({128, 256})
WIN32_BG_MOUSE_METHODS = WIN32_CURSOR_POS_MOUSE_METHODS | WIN32_WINDOW_POS_MOUSE_METHODS

WIN32_BG_CLICK_DURATION_MS = 160
WIN32_CURSOR_PRE_HOVER_SEC = 0.045
WIN32_CURSOR_POST_UP_SETTLE_SEC = 0.075

_CONTROLLER_LOCK = threading.RLock()
_LAST_CONTROLLER_INFO: dict[str, Any] | None = None

if sys.platform == "win32":
    from ctypes import wintypes

    _DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)

    class _POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _USER32.IsWindow.argtypes = [wintypes.HWND]
    _USER32.IsWindow.restype = wintypes.BOOL
    _USER32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _USER32.GetClientRect.restype = wintypes.BOOL
    _USER32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    _USER32.ClientToScreen.restype = wintypes.BOOL
    _USER32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _USER32.GetCursorPos.restype = wintypes.BOOL
    _USER32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _USER32.SetCursorPos.restype = wintypes.BOOL
    _USER32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _USER32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _USER32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _USER32.IsIconic.argtypes = _USER32.IsWindowVisible.argtypes = [wintypes.HWND]
    _USER32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    _USER32.MonitorFromWindow.restype = wintypes.HANDLE
    _USER32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MonitorInfo)]
    if hasattr(_USER32, "SetThreadDpiAwarenessContext"):
        _USER32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _USER32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p


def _round_coord(val: float) -> int:
    return int(val + 0.5) if val >= 0.0 else int(round(val))


def logical_point_to_client_point(
    px: int,
    py: int,
    client_w: int,
    client_h: int,
    *,
    short_side: int = DEFAULT_DISPLAY_SHORT_SIDE,
) -> tuple[int, int] | None:
    """Scale logical screenshot coordinates (e.g. 1280x720) to Win32 window client pixels."""
    if client_w <= 0 or client_h <= 0 or short_side <= 0:
        return None
    scale = float(client_w) / float(client_h)
    if client_w > client_h:
        target_w = _round_coord(float(short_side) * scale)
        target_h = int(short_side)
    else:
        target_w = int(short_side)
        target_h = _round_coord(float(short_side) / scale)
    if target_w <= 0 or target_h <= 0:
        return None
    cx = _round_coord(float(px) * (float(client_w) / float(target_w)))
    cy = _round_coord(float(py) * (float(client_h) / float(target_h)))
    cx = max(0, min(int(client_w) - 1, cx))
    cy = max(0, min(int(client_h) - 1, cy))
    return (cx, cy)


def parse_hwnd(raw: Any) -> int:
    """Parse an integer or decimal/hex string HWND into a positive int, or 0 if invalid."""
    if isinstance(raw, bool) or raw is None:
        return 0
    if isinstance(raw, int):
        return raw if raw > 0 else 0
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return 0
        try:
            value = int(text, 0)
            return value if value > 0 else 0
        except ValueError:
            return 0
    return 0


def is_physical_mouse_button_down() -> bool:
    """Return True when the user is holding the physical left or right mouse button on Windows."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        return bool(
            (user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
            or (user32.GetAsyncKeyState(_VK_RBUTTON) & 0x8000)
        )
    except Exception:
        return False


def record_controller_info(info: Any) -> None:
    """Cache the latest controller metadata emitted by MaaFramework events."""
    if not isinstance(info, dict):
        return
    with _CONTROLLER_LOCK:
        global _LAST_CONTROLLER_INFO
        _LAST_CONTROLLER_INFO = dict(info)


def clear_recorded_controller_info() -> None:
    """Clear cached controller metadata (primarily for deterministic unit tests)."""
    with _CONTROLLER_LOCK:
        global _LAST_CONTROLLER_INFO
        _LAST_CONTROLLER_INFO = None


def _win32_mouse_method(info: Any) -> int | None:
    if not isinstance(info, dict):
        return None
    if str(info.get("type") or "").strip().lower() != "win32":
        return None
    try:
        return int(info.get("mouse_method") or 0)
    except (TypeError, ValueError):
        return None


def get_effective_controller_info(context: Any, *, controller: Any = None) -> dict[str, Any] | None:
    """Return cached controller metadata from events, falling back to context.tasker.controller.info."""
    with _CONTROLLER_LOCK:
        cached = dict(_LAST_CONTROLLER_INFO) if _LAST_CONTROLLER_INFO is not None else None
    if cached is not None:
        return cached

    if controller is None:
        tasker = getattr(context, "tasker", None)
        controller = getattr(tasker, "controller", None)
    if controller is None:
        return None
    try:
        raw_info = getattr(controller, "info", None)
    except Exception:
        return None
    if isinstance(raw_info, dict):
        return dict(raw_info)
    return None


def is_win32_bg_controller_info(info: Any) -> bool:
    """Return True when info describes a Win32 controller using CursorPos or WindowPos background input."""
    method = _win32_mouse_method(info)
    return method is not None and method in WIN32_BG_MOUSE_METHODS


def is_win32_cursor_pos_controller_info(info: Any) -> bool:
    """Return True when info describes a Win32 controller using WithCursorPos background input."""
    method = _win32_mouse_method(info)
    return method is not None and method in WIN32_CURSOR_POS_MOUSE_METHODS


def _extract_rect(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw, dict) and all(k in raw for k in ("x", "y", "w", "h")):
        try:
            return (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
        except (TypeError, ValueError):
            return None
    if all(hasattr(raw, attr) for attr in ("x", "y", "w", "h")):
        try:
            return (float(raw.x), float(raw.y), float(raw.w), float(raw.h))
        except (TypeError, ValueError):
            return None
    return None


def _parse_xy_or_rect(raw: Any) -> tuple[int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return (int(round(float(raw[0]))), int(round(float(raw[1]))))
        except (TypeError, ValueError):
            return None
    rect = _extract_rect(raw)
    if rect is not None:
        x, y, w, h = rect
        return (int(round(x + w / 2.0)), int(round(y + h / 2.0)))
    return None


def resolve_click_target_point(
    box: Any,
    param: dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Resolve click target center from custom_action_param target/offset or recognized box."""
    cfg = param if isinstance(param, dict) else {}
    base = _parse_xy_or_rect(cfg.get("target"))
    if base is None:
        rect = _extract_rect(box)
        if rect is not None:
            bx, by, bw, bh = rect
            if bw > 0 or bh > 0 or bx > 0 or by > 0:
                base = (int(round(bx + bw / 2.0)), int(round(by + bh / 2.0)))
    if base is None:
        return None

    offset = _parse_xy_or_rect(cfg.get("target_offset"))
    if offset is not None:
        return (base[0] + offset[0], base[1] + offset[1])
    return base


def resolve_swipe_endpoints(
    param: dict[str, Any] | None,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Resolve begin/end points from custom_action_param swipe settings."""
    cfg = param if isinstance(param, dict) else {}
    begin = _parse_xy_or_rect(cfg.get("begin"))
    end = _parse_xy_or_rect(cfg.get("end"))
    if begin is None or end is None:
        return None

    begin_offset = _parse_xy_or_rect(cfg.get("begin_offset"))
    if begin_offset is not None:
        begin = (begin[0] + begin_offset[0], begin[1] + begin_offset[1])

    end_offset = _parse_xy_or_rect(cfg.get("end_offset"))
    if end_offset is not None:
        end = (end[0] + end_offset[0], end[1] + end_offset[1])

    return (begin, end)


def _is_stopping(context: Any) -> bool:
    tasker = getattr(context, "tasker", None)
    return getattr(tasker, "stopping", False) is True


def wait_mouse_button_released(
    context: Any,
    *,
    max_wait_sec: float = 1.2,
    poll_sec: float = 0.03,
    is_button_down: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait briefly if the physical mouse button is held down; return False if task is stopping."""
    if _is_stopping(context):
        return False

    probe = is_button_down or is_physical_mouse_button_down
    if not probe():
        return True

    deadline = clock() + max(0.0, float(max_wait_sec))
    interval = max(0.005, float(poll_sec))
    while probe():
        if _is_stopping(context):
            return False
        if clock() >= deadline:
            return True
        sleep(interval)

    return not _is_stopping(context)


def sleep_with_stop(
    context: Any,
    seconds: float,
    *,
    step: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Sleep in small chunks, returning False promptly if the task starts stopping."""
    remaining = max(0.0, float(seconds))
    chunk_size = max(0.01, float(step))
    while remaining > 0.0:
        if _is_stopping(context):
            return False
        chunk = min(remaining, chunk_size)
        sleep(chunk)
        remaining -= chunk
    return not _is_stopping(context)


@contextmanager
def pin_cursor_for_win32_click(
    context: Any,
    info: dict[str, Any] | None,
    px: int,
    py: int,
    *,
    pre_hover_sec: float = WIN32_CURSOR_PRE_HOVER_SEC,
    post_up_settle_sec: float = WIN32_CURSOR_POST_UP_SETTLE_SEC,
    short_side: int = DEFAULT_DISPLAY_SHORT_SIDE,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[bool]:
    """Keep the physical cursor pinned over the target button across a Win32 WithCursorPos click."""
    if sys.platform != "win32" or not is_win32_cursor_pos_controller_info(info):
        yield False
        return

    hwnd = parse_hwnd((info or {}).get("hwnd"))
    if hwnd <= 0:
        yield False
        return

    set_dpi_ctx = getattr(_USER32, "SetThreadDpiAwarenessContext", None)
    prev_dpi_ctx: Any = None
    try:
        if set_dpi_ctx is not None:
            try:
                prev_dpi_ctx = set_dpi_ctx(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            except Exception:
                prev_dpi_ctx = None

        rect = wintypes.RECT()
        orig_pt = _POINT()
        screen_pt = _POINT()
        moved = False
        try:
            if _USER32.IsWindow(hwnd) and _USER32.GetClientRect(hwnd, ctypes.byref(rect)):
                client_w = int(rect.right - rect.left)
                client_h = int(rect.bottom - rect.top)
                client_pt = logical_point_to_client_point(px, py, client_w, client_h, short_side=short_side)
                if client_pt is not None:
                    screen_pt.x, screen_pt.y = int(client_pt[0]), int(client_pt[1])
                    if (
                        _USER32.ClientToScreen(hwnd, ctypes.byref(screen_pt))
                        and _USER32.GetCursorPos(ctypes.byref(orig_pt))
                        and _USER32.SetCursorPos(screen_pt.x, screen_pt.y)
                    ):
                        moved = True
        except Exception:
            moved = False

        if not moved:
            yield False
            return

        try:
            if pre_hover_sec > 0 and not sleep_with_stop(context, pre_hover_sec, step=0.015, sleep=sleep):
                yield False
                return
            yield True
            if not _is_stopping(context) and post_up_settle_sec > 0:
                sleep_with_stop(context, post_up_settle_sec, step=0.02, sleep=sleep)
        finally:
            try:
                _USER32.SetCursorPos(orig_pt.x, orig_pt.y)
            except Exception:
                pass
    finally:
        if prev_dpi_ctx is not None and set_dpi_ctx is not None:
            try:
                restore_arg = ctypes.c_void_p(prev_dpi_ctx) if isinstance(prev_dpi_ctx, int) else prev_dpi_ctx
                set_dpi_ctx(restore_arg)
            except Exception:
                pass


@dataclass(frozen=True)
class _WindowPlacement:
    hwnd: int
    pid: int
    window: tuple[int, int, int, int]
    client: tuple[int, int, int, int]
    monitor: tuple[int, int, int, int]
    desktop: tuple[int, int, int, int]
    cursor: tuple[int, int]

    def describe(self) -> str:
        return f"窗口={self.window} 客户区={self.client} 显示器={self.monitor} 虚拟桌面={self.desktop}"

    def same_target(self, other: "_WindowPlacement") -> bool:
        return (self.hwnd, self.pid, self.client[2:]) == (other.hwnd, other.pid, other.client[2:])

    def aligned(self, point: tuple[int, int]) -> bool:
        x, y, width, height = self.client
        offset = logical_point_to_client_point(*point, width, height)
        return bool(offset and abs(x + offset[0] - self.cursor[0]) <= 4
                    and abs(y + offset[1] - self.cursor[1]) <= 4)


def _game_window_placement(info: dict[str, Any] | None) -> _WindowPlacement | None:
    if sys.platform != "win32" or _win32_mouse_method(info) not in WIN32_WINDOW_POS_MOUSE_METHODS:
        return None
    hwnd = parse_hwnd((info or {}).get("hwnd"))
    if not hwnd:
        return None
    set_dpi = getattr(_USER32, "SetThreadDpiAwarenessContext", None)
    old_dpi = None
    try:
        if set_dpi:
            old_dpi = set_dpi(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        if not _USER32.IsWindow(hwnd) or _USER32.IsIconic(hwnd) or not _USER32.IsWindowVisible(hwnd):
            return None
        cls, title = ctypes.create_unicode_buffer(128), ctypes.create_unicode_buffer(128)
        _USER32.GetClassNameW(hwnd, cls, len(cls))
        _USER32.GetWindowTextW(hwnd, title, len(title))
        if cls.value != "UnityWndClass" or title.value != "雷索纳斯":
            return None
        pid, rect, client = wintypes.DWORD(), wintypes.RECT(), wintypes.RECT()
        origin, cursor = _POINT(), _POINT()
        monitor = _MonitorInfo()
        monitor.cbSize = ctypes.sizeof(monitor)
        if not (_USER32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                and _USER32.GetWindowRect(hwnd, ctypes.byref(rect))
                and _USER32.GetClientRect(hwnd, ctypes.byref(client))
                and _USER32.ClientToScreen(hwnd, ctypes.byref(origin))
                and _USER32.GetCursorPos(ctypes.byref(cursor))
                and _USER32.GetMonitorInfoW(_USER32.MonitorFromWindow(hwnd, 2), ctypes.byref(monitor))):
            return None
        screen = monitor.rcMonitor
        return _WindowPlacement(
            hwnd, pid.value, (rect.left, rect.top, rect.right, rect.bottom),
            (origin.x, origin.y, client.right, client.bottom),
            (screen.left, screen.top, screen.right, screen.bottom),
            tuple(_USER32.GetSystemMetrics(i) for i in (76, 77, 78, 79)), (cursor.x, cursor.y),
        )
    except (AttributeError, OSError, ValueError, OverflowError):
        return None
    finally:
        if old_dpi:
            set_dpi(old_dpi)


def _release_window_position(controller: Any, current: _WindowPlacement, *, before: _WindowPlacement | None = None) -> bool:
    """Ask the original Maa controller to release its own temporary move. Never set coordinates ourselves."""
    try:
        info = controller.info
        if _win32_mouse_method(info) not in WIN32_WINDOW_POS_MOUSE_METHODS or parse_hwnd(info.get("hwnd")) != current.hwnd:
            print("[WindowPos] 控制器或目标句柄已变化，跳过释放。", flush=True)
            return False
        latest = _game_window_placement(info)
        if latest is None or not current.same_target(latest) or latest.window != current.window:
            print("[WindowPos] 游戏窗口位置或身份已变化，跳过释放。", flush=True)
            return False
        if is_physical_mouse_button_down():
            print("[WindowPos] 鼠标按键尚未松开，跳过释放。", flush=True)
            return False
        # A title-bar drag never places the pointer inside the client area.
        x, y, width, height = latest.client
        if not (x <= latest.cursor[0] < x + width and y <= latest.cursor[1] < y + height):
            print("[WindowPos] 光标在客户区外，跳过释放。", flush=True)
            return False
        ok = controller.post_inactive().wait().succeeded
        restored = _game_window_placement(info)
        released = bool(ok and restored and current.same_target(restored))
        at_origin = bool(before and restored and before.window == restored.window and before.client == restored.client)
        if not released:
            status = "未能核实释放结果"
        elif before is None:
            status = "未记录原位，等待新截图确认"
        elif at_origin:
            status = "已回到输入前位置"
        else:
            status = "未回到输入前位置，等待新截图确认"
        print(f"[WindowPos] 输入前 {before.describe() if before else '未记录'}，移窗后 {current.describe()}，"
              f"释放后 {restored.describe() if restored else '未读到目标窗口'}，{status}。", flush=True)
        return released and (before is None or at_origin)
    except (OSError, AttributeError, RuntimeError, ValueError) as exc:
        print(f"[WindowPos] 释放临时移窗失败（{type(exc).__name__}）。", flush=True)
        return False


@contextmanager
def _guard_window_position(
    context: Any, info: dict[str, Any] | None, *targets: tuple[int, int],
) -> Iterator[None]:
    before = _game_window_placement(info)
    try:
        yield
    finally:
        if before is not None:
            # The game consumes posted button-up messages asynchronously. Give
            # them a short settle time even on cancellation, then release once.
            time.sleep(WIN32_CURSOR_POST_UP_SETTLE_SEC)
            after = _game_window_placement(info)
            if after is not None and before.same_target(after) and before.window != after.window:
                if any(after.aligned(target) for target in targets):
                    try:
                        _release_window_position(context.tasker.controller, after, before=before)
                    except (OSError, AttributeError, RuntimeError):
                        pass
                else:
                    print(f"[WindowPos] 光标已偏离输入目标，跳过释放。输入前 {before.describe()}，"
                          f"移窗后 {after.describe()}。", flush=True)


def run_guarded_click(
    context: Any,
    tap_node: str,
    px: int,
    py: int,
    *,
    duration_ms: int | None = None,
    pre_hover_sec: float = WIN32_CURSOR_PRE_HOVER_SEC,
    post_up_settle_sec: float = WIN32_CURSOR_POST_UP_SETTLE_SEC,
    wait_release: bool = True,
    max_wait_sec: float = 1.2,
    wait_release_fn: Callable[..., bool] | None = None,
) -> bool:
    """Execute a click with Win32 background duration/cursor-pin protection and release waiting."""
    if _is_stopping(context):
        return False

    px_i, py_i = int(px), int(py)
    info = get_effective_controller_info(context)

    release_probe = wait_release_fn or wait_mouse_button_released
    if wait_release and not release_probe(context, max_wait_sec=max_wait_sec):
        return False
    if _is_stopping(context):
        return False

    if not _allow_frame_input(context, info):
        return False
    is_win32_bg = is_win32_bg_controller_info(info)

    use_duration = 0
    if duration_ms is not None and int(duration_ms) > 0:
        use_duration = int(duration_ms)
    elif duration_ms is None and is_win32_bg:
        use_duration = WIN32_BG_CLICK_DURATION_MS

    if use_duration > 0:
        node_cfg: dict[str, Any] = {
            "action": "LongPress",
            "target": [px_i, py_i, 1, 1],
            "duration": use_duration,
            "pre_delay": 0,
            "post_delay": 0,
        }
    else:
        node_cfg = {
            "action": "Click",
            "target": [px_i, py_i, 1, 1],
            "pre_delay": 0,
            "post_delay": 0,
        }

    with _guard_window_position(context, info, (px_i, py_i)), pin_cursor_for_win32_click(
        context,
        info,
        px_i,
        py_i,
        pre_hover_sec=pre_hover_sec,
        post_up_settle_sec=post_up_settle_sec,
    ):
        if _is_stopping(context):
            return False
        detail = context.run_action(
            tap_node,
            (px_i, py_i, 1, 1),
            "",
            {tap_node: node_cfg},
        )
    return detail is not None and detail.success


def run_controller_click_guarded(
    context: Any,
    px: int,
    py: int,
    *,
    tap_node: str = "ControllerGuardedTap",
    max_wait_sec: float = 1.2,
    wait_release: bool = True,
) -> bool:
    """Click via guarded Win32 background helper or controller.post_click."""
    if _is_stopping(context):
        return False

    px_i, py_i = int(px), int(py)
    info = get_effective_controller_info(context)

    if (
        is_win32_bg_controller_info(info)
        and callable(getattr(context, "run_action", None))
    ):
        return run_guarded_click(
            context,
            tap_node,
            px_i,
            py_i,
            wait_release=wait_release,
            max_wait_sec=max_wait_sec,
        )

    if wait_release and not wait_mouse_button_released(context, max_wait_sec=max_wait_sec):
        return False
    if _is_stopping(context):
        return False
    tasker = getattr(context, "tasker", None)
    controller = getattr(tasker, "controller", None)
    if controller is None:
        return False
    if not _allow_frame_input(context, info):
        return False
    with _guard_window_position(context, info, (px_i, py_i)):
        job = controller.post_click(px_i, py_i).wait()
        return job is not None and job.succeeded


def run_guarded_swipe(
    context: Any,
    swipe_node: str,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    duration_ms: int = 500,
    end_hold_ms: int = 120,
    wait_release: bool = True,
    max_wait_sec: float = 1.2,
    use_controller_post_swipe: bool = False,
    wait_release_fn: Callable[..., bool] | None = None,
) -> bool:
    """Execute a swipe/drag after waiting for physical mouse release."""
    if _is_stopping(context):
        return False

    x1, y1 = int(start[0]), int(start[1])
    x2, y2 = int(end[0]), int(end[1])
    dur_ms = max(0, int(duration_ms))
    hold_ms = max(0, int(end_hold_ms))

    release_probe = wait_release_fn or wait_mouse_button_released
    if wait_release and not release_probe(context, max_wait_sec=max_wait_sec):
        return False
    if _is_stopping(context):
        return False

    info = get_effective_controller_info(context)
    if not _allow_frame_input(context, info):
        return False
    if use_controller_post_swipe or not callable(getattr(context, "run_action", None)):
        tasker = getattr(context, "tasker", None)
        controller = getattr(tasker, "controller", None)
        if controller is None:
            return False
        with _guard_window_position(context, info, (x1, y1), (x2, y2)):
            job = controller.post_swipe(x1, y1, x2, y2, dur_ms).wait()
            return job is not None and job.succeeded

    with _guard_window_position(context, info, (x1, y1), (x2, y2)):
        detail = context.run_action(
            swipe_node,
            (0, 0, 0, 0),
            "",
            {
                swipe_node: {
                    "action": "Swipe",
                    "begin": [x1, y1, 1, 1],
                    "end": [x2, y2, 1, 1],
                    "duration": dur_ms,
                    "end_hold": hold_ms,
                    "pre_delay": 0,
                    "post_delay": 0,
                }
            },
        )
        return detail is not None and detail.success


def cropped_pc_edge(image: Any) -> str:
    """Detect FramePool clipping. Ignore symmetric letterboxing and dark scene gradients."""
    if getattr(image, "ndim", 0) != 3 or image.shape[:2] != (720, 1280):
        return ""
    # Downsample across the entire edge, not just the (often black) HUD corners.
    sample = image[::6, ::4, :3].max(axis=2)
    for plane, sides in ((sample, ("左", "右")), (sample.T, ("上", "下"))):
        visible = (plane > 3).mean(axis=0) > 0.02
        if not visible.any():
            continue
        left, right = int(visible.argmax()), int(visible[::-1].argmax())
        if abs(left - right) < len(visible) * 0.055:
            continue
        edge = max(left, right)
        if edge >= len(visible) * 0.06:
            oriented = plane if left > right else plane[:, ::-1]
            # A sharp cut back to rendered pixels distinguishes clipping from a fade.
            if (oriented[:, edge:edge + 5] > 12).mean() >= 0.45:
                return sides[int(right > left)]
    return ""


def _window_geometry(info: dict[str, Any]) -> str:
    if sys.platform != "win32":
        return ""
    hwnd = parse_hwnd(info.get("hwnd"))
    if not hwnd or not _USER32.IsWindow(hwnd):
        return ""
    rect, origin = wintypes.RECT(), _POINT()
    if not (_USER32.GetClientRect(hwnd, ctypes.byref(rect))
            and _USER32.ClientToScreen(hwnd, ctypes.byref(origin))):
        return ""
    desktop = tuple(_USER32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
    return f" 客户区={(origin.x, origin.y, rect.right, rect.bottom)} 虚拟桌面={desktop}"


def _allow_frame_input(context: Any, info: dict[str, Any] | None) -> bool:
    if _win32_mouse_method(info) not in WIN32_WINDOW_POS_MOUSE_METHODS:
        return True
    try:
        image = getattr(context.tasker.controller, "cached_image", None)
    except (AttributeError, OSError, RuntimeError):
        return False
    if (getattr(image, "ndim", 0) != 3 or image.shape[:2] != (720, 1280)
            or image.shape[2] < 3 or not image[:, :, :3].any()):
        print("[FramePool] 未能核实 1280×720 的有效画面，已取消本次输入。", flush=True)
        return False
    side = cropped_pc_edge(image)
    if side:
        print(f"[FramePool] {side}侧画面被裁切，已取消本次输入。可改用后台-移光标。"
              f"{_window_geometry(info)}", flush=True)
        return False
    return True


def check_pc_game_frame(context: Any) -> tuple[bool, str]:
    """Check a fresh, normalized PC frame. An empty failure reason means cancellation."""
    max_captures = 4
    try:
        for attempt in range(1, max_captures + 1):
            if context.tasker.stopping:
                return False, ""
            job = context.tasker.controller.post_screencap().wait()
            if context.tasker.stopping:
                return False, ""
            image = job.get() if job.succeeded else None
            if image is None:
                return False, "未能获取游戏窗口截图"
            height, width = image.shape[:2]
            if (width, height) != (1280, 720):
                return False, f"控制器输出的截图为 {width}×{height}"
            side = cropped_pc_edge(image)
            if image.any() and not side:
                return True, ""
            if side and attempt == max_captures:
                return False, f"游戏窗口{side}侧画面被裁切，请还原窗口或改用后台-移光标"
            if attempt < max_captures:
                time.sleep(0.5)
    except Exception as exc:
        return False, f"读取游戏窗口截图失败（{exc}）"
    return False, f"连续 {max_captures} 次收到纯黑截图，请还原游戏窗口，必要时切至前台重试"


def _raw_screencap(context: Any) -> Any | None:
    """Capture a frame safely without crashing if the task stops or controller disconnects."""
    if _is_stopping(context):
        return None
    tasker = getattr(context, "tasker", None)
    controller = getattr(tasker, "controller", None)
    if controller is None:
        return None
    try:
        max_frames = 4
        window_frames = 6
        shifted = None
        for attempt in range(1, window_frames + 1):
            job = controller.post_screencap().wait()
            if _is_stopping(context) or job is None or getattr(job, "succeeded", None) is False:
                return None
            if callable(getattr(job, "get", None)):
                image = job.get()
            elif hasattr(job, "result"):
                image = job.result
            elif getattr(job, "succeeded", None) is True and max_frames != window_frames:
                # Once a temporary displacement is detected, only a result
                # belonging to the next capture can prove the frame is usable.
                image = getattr(controller, "cached_image", None)
            else:
                return None
            # First capture can precede the first controller event. Keep one IPC
            # handle for this capture and only then probe its metadata if needed.
            info = get_effective_controller_info(context, controller=controller)
            if _win32_mouse_method(info) is None or image is None:
                return image
            side = cropped_pc_edge(image)
            if not side:
                return image
            if attempt == 1 and _win32_mouse_method(info) in WIN32_WINDOW_POS_MOUSE_METHODS:
                # A native click or a busy mouse can leave the controller
                # shifted. Preserve the first placement across retries so a
                # manually moved window never becomes the new release target.
                shifted = _game_window_placement(info)
                if shifted is not None:
                    max_frames = window_frames
            if attempt in (1, max_frames):
                action = "等待窗口复位" if attempt == 1 else "放弃残帧，建议改用后台-移光标"
                print(f"[FramePool] {side}侧画面被裁切（{attempt}/{max_frames}），{action}。{_window_geometry(info)}", flush=True)
            if attempt == max_frames:
                return None
            if shifted is not None and _release_window_position(controller, shifted):
                shifted = None
            if not sleep_with_stop(context, 0.18):
                return None
    except (OSError, RuntimeError, AttributeError) as exc:
        print(f"[Screencap] 截图失败（{type(exc).__name__}）", flush=True)
    return None


def safe_screencap(context: Any) -> Any | None:
    """Capture a frame safely and handle network reconnect popups when NetworkReconnectGuard is enabled."""
    image = _raw_screencap(context)
    if image is None:
        return None
    try:
        from agent.utils.network_guard import guard_screencap_frame
    except ImportError:
        from .network_guard import guard_screencap_frame
    return guard_screencap_frame(context, image, raw_screencap_fn=_raw_screencap)
