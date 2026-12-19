"""Verify reversible navigation. Never use automatic retries for spending actions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from agent.utils.action_helpers import poll_screen

Point = tuple[int, int]


@dataclass(frozen=True)
class Transition:
    state: Literal["confirmed", "unverified", "aborted"]
    attempts: int
    frame: Any = None
    value: Any = None

    @property
    def confirmed(self) -> bool:
        return self.state == "confirmed"


def navigate(
    context: Any,
    label: str,
    point: Point,
    *,
    send: Callable[[Point, int], bool],
    detect: Callable[[Any, int, int], Any],
    retry_point: Callable[[Any], Point | None] | None = None,
    recover_frame: Callable[[Any], Any] | None = None,
    initial_delay: float,
    interval: float,
    max_checks: int,
    screencap_fn: Callable[[Any], Any],
    sleep_fn: Callable[[Any, float], bool],
) -> Transition:
    """One click, bounded observation, optionally one re-located click.

    A timeout is not evidence that the click did nothing. Recheck the destination
    before re-locating an actionable source on the same fresh frame.
    """
    def stopped() -> bool:
        return getattr(getattr(context, "tasker", None), "stopping", False) is True

    for attempt in range(2):
        if stopped() or not send(point, attempt):
            return Transition("aborted", attempt)
        img, matched, aborted = poll_screen(
            context, lambda frame, idx: detect(frame, attempt, idx),
            initial_delay=initial_delay, interval=interval, max_checks=max_checks,
            screencap_fn=screencap_fn, sleep_fn=sleep_fn,
        )
        if aborted or stopped():
            return Transition("aborted", attempt + 1)
        if matched:
            return Transition("confirmed", attempt + 1, img, matched)
        if attempt or retry_point is None:
            break
        img = screencap_fn(context)
        if img is None or stopped():
            return Transition("aborted", 1)
        matched = detect(img, attempt, max_checks)
        # Only an explicitly opted-in reversible transition may dismiss an
        # interruption. Recheck the destination and source on the resulting frame.
        if not matched and recover_frame is not None:
            recovered = recover_frame(img)
            if recovered is None or stopped():
                return Transition("aborted", 1)
            if recovered is not img:
                img = recovered
                matched = detect(img, attempt, max_checks + 1)
        if stopped():
            return Transition("aborted", 1)
        if matched:
            return Transition("confirmed", 1, img, matched)
        fresh = retry_point(img)
        if fresh is None:
            if stopped():
                return Transition("aborted", 1)
            break
        point = fresh
        print(f"[Navigation] {label} source_confirmed retry=1", flush=True)

    print(f"[Navigation] {label} unverified attempts={attempt + 1}", flush=True)
    return Transition("unverified", attempt + 1, img)
