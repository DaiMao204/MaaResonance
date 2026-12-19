from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

try:
    from maa.controller import Controller, ControllerEventSink
except ImportError:  # pragma: no cover - lightweight test stubs without maa.controller
    Controller = Any  # type: ignore[assignment,misc]
    ControllerEventSink = None  # type: ignore[assignment,misc]

from agent.utils.action_helpers import parse_action_param
from agent.utils.input_guard import (
    record_controller_info,
    resolve_click_target_point,
    resolve_swipe_endpoints,
    run_guarded_click,
    run_guarded_swipe,
    wait_mouse_button_released,
)


def _parse_optional_int(raw: Any, *, min_value: int = 1, default: int | None = None) -> int | None:
    if raw is not None and not isinstance(raw, bool):
        try:
            parsed = int(raw)
            if parsed >= min_value:
                return parsed
        except (TypeError, ValueError):
            pass
    return default


@dataclass
class _SettlementProgress:
    started: float
    last_page: np.ndarray | None = None
    taps: int = 0
    unchanged: int = 0


_SETTLEMENTS: dict[int, _SettlementProgress] = {}


def _settlement_click_allowed(context: Context, argv: CustomAction.RunArg) -> bool | None:
    """Return None to poll without clicking while a submitted page is still visible."""
    # Use the recognition frame, or the same controller frame when debug images
    # are disabled. A new screencap could already show the destination page.
    frame = getattr(argv.reco_detail, "raw_image", None)
    if not isinstance(frame, np.ndarray) or not frame.size:
        frame = context.tasker.controller.cached_image
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or not frame.size:
        return False
    key = argv.task_detail.task_id
    now = time.monotonic()
    if key not in _SETTLEMENTS and len(_SETTLEMENTS) >= 32:
        _SETTLEMENTS.pop(next(iter(_SETTLEMENTS)))
    state = _SETTLEMENTS.setdefault(key, _SettlementProgress(now))
    # The OCR and template paths alternate between the same two pipeline
    # nodes. Neither a fresh node timeout nor a different match resets this.
    if now - state.started >= 45 or state.taps >= 8:
        print("[AutoBattle] 结算耗时或操作次数超过上限，停止任务。", flush=True)
        return False
    h, w = frame.shape[:2]
    page = frame[np.linspace(0, h - 1, 54, dtype=int)[:, None],
                 np.linspace(0, w - 1, 96, dtype=int), :3].astype(np.int16)
    if state.last_page is not None:
        changed = np.max(np.abs(page - state.last_page), axis=2) > 20
        if changed.mean() < .04:
            state.unchanged += 1
            if state.unchanged <= 2:
                return None
            print("[AutoBattle] 点击后结算页面未变化，停止任务。", flush=True)
            return False
    state.last_page = page
    state.unchanged = 0
    state.taps += 1
    return True


@AgentServer.custom_action("guarded_click")
class GuardedClickAction(CustomAction):
    """Click action that protects Win32/ADB clicks with release waiting and Win32 background helpers."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = parse_action_param(getattr(argv, "custom_action_param", None))
        point = resolve_click_target_point(getattr(argv, "box", None), params)
        if point is None:
            return False
        if params.get("settlement_guard"):
            allowed = _settlement_click_allowed(context, argv)
            if allowed is not True:
                return allowed is None

        duration_ms = _parse_optional_int(params.get("duration"), min_value=1, default=None)
        px, py = point
        tap_node = f"{argv.node_name}GuardedTap"
        return run_guarded_click(
            context,
            tap_node,
            px,
            py,
            duration_ms=duration_ms,
            wait_release=True,
            wait_release_fn=wait_mouse_button_released,
        )


@AgentServer.custom_action("guarded_swipe")
class GuardedSwipeAction(CustomAction):
    """Swipe action that protects Win32/ADB swipes by waiting for physical mouse release."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = parse_action_param(getattr(argv, "custom_action_param", None))
        endpoints = resolve_swipe_endpoints(params)
        if endpoints is None:
            return False

        start, end = endpoints
        duration_ms = _parse_optional_int(params.get("duration"), min_value=1, default=500) or 500
        end_hold_ms = _parse_optional_int(params.get("end_hold"), min_value=0, default=0)
        if end_hold_ms is None:
            end_hold_ms = 0

        swipe_node = f"{argv.node_name}GuardedSwipe"
        return run_guarded_swipe(
            context,
            swipe_node,
            start,
            end,
            duration_ms=duration_ms,
            end_hold_ms=end_hold_ms,
            wait_release=True,
            wait_release_fn=wait_mouse_button_released,
        )


if ControllerEventSink is not None and hasattr(AgentServer, "controller_sink"):
    if hasattr(AgentServer, "_set_api_properties"):
        AgentServer._set_api_properties()

    @AgentServer.controller_sink()
    class InputGuardControllerSink(ControllerEventSink):
        """Passively cache active controller metadata (type/mouse_method) without reverse IPC."""

        def on_controller_action(
            self,
            controller: Controller,
            noti_type: Any,
            detail: Any,
        ) -> None:
            _ = (controller, noti_type)
            record_controller_info(getattr(detail, "info", None))
