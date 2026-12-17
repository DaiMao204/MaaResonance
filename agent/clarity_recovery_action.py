from __future__ import annotations

from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from agent.consumption_ocr import ocr_roi
from agent.utils.action_helpers import parse_action_param, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.network_guard import NetworkRestartedToLobbyError, exit_on_network_restart
from maa_resonance.logic.clarity_recovery import (
    CLARITY_BACK_POINT,
    CLARITY_POPUP_ROI,
    choose_clarity_card,
    clarity_popup_item_keys,
    clarity_popup_single_use,
    find_clarity_popup_button,
    has_clarity_popup_context,
    is_clarity_confirm_popup,
    parse_clarity_cards,
    parse_clarity_limits,
    parse_clarity_status,
    popup_reports_no_stock,
)
from maa_resonance.logic.consumption_ocr import trusted_entry

_CLARITY_USED_BY_TASK: dict[int, dict[str, int]] = {}
_EXHAUSTED_TASKS: set[int] = set()
_PENDING_RECOVERY_TASKS: set[int] = set()


def _task_key(context: Context, argv: Any) -> int:
    task_id = getattr(getattr(argv, "task_detail", None), "task_id", None)
    return int(task_id) if task_id is not None else id(context.tasker)


@AgentServer.custom_recognition("clarity_recovery_exhausted")
class ClarityRecoveryExhausted(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult | None:
        if _task_key(context, argv) in _EXHAUSTED_TASKS:
            return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1), detail={"exhausted": True})
        return None


def _cancel_and_stop(context: Context, node_name: str, entries: list[dict[str, Any]], reason: str) -> bool:
    print(f"[ClarityRecovery] {reason}，已停止恢复。", flush=True)
    cancel = find_clarity_popup_button([e for e in entries if trusted_entry(e)], kind="cancel")
    if cancel is not None:
        tap_point(context, node_name, cancel)
    return False


def _inventory_delta(card: dict[str, Any], raw: list[dict[str, Any]]) -> int | None:
    remaining = next(c["count"] for c in parse_clarity_cards(raw) if c["key"] == card["key"])
    return card["count"] - remaining if remaining is not None else None


@AgentServer.custom_action("clarity_recovery_action")
class ClarityRecoveryAction(CustomAction):
    """Consume a Clarity medicine respecting per-item usage limits on the Clarity recovery screen."""

    def _confirm_popup_and_finish(
        self,
        context: Context,
        node_name: str,
        popup_entries: list[dict[str, Any]],
        *,
        task_key: int,
        attempt: int,
        card: dict[str, Any],
        before_status: dict[str, int] | None,
        used_counts: dict[str, int],
    ) -> bool:
        """Send one confirmation, then only observe until the receipt arrives."""
        entries = [e for e in popup_entries if trusted_entry(e)]
        key = card["key"]

        if not is_clarity_confirm_popup(entries) or popup_reports_no_stock(popup_entries):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "无法确认当前恢复弹窗")
        if clarity_popup_item_keys(entries) != {key} or clarity_popup_item_keys(popup_entries) != {key}:
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "弹窗物品与本次选择不符")
        if not clarity_popup_single_use(popup_entries):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "无法确认本次仅使用一份")
        confirm_pt = find_clarity_popup_button(entries, kind="confirm")
        if not tap_point(context, f"{node_name}Confirm{attempt}", confirm_pt):
            return False
        # A timed-out request may already have charged the player. Never retry
        # or report normal exhaustion until this task receives proof of use.
        _PENDING_RECOVERY_TASKS.add(task_key)
        for retry in range(3):
            if not sleep_with_stop(context, 0.85):
                return False
            after_img = safe_screencap(context)
            if after_img is None:
                return False
            raw = ocr_roi(
                context,
                after_img,
                f"{node_name}After{attempt}_{retry}",
                [0, 0, 1280, 720],
            )
            entries = [e for e in raw if trusted_entry(e)]
            if not is_clarity_confirm_popup(raw):
                at_picker = any("请选择恢复方式" in str(e.get("text") or "") for e in entries)
                delta = _inventory_delta(card, raw) if at_picker else None
                if delta == 0 and retry < 2:
                    continue  # The picker can reappear before the stock refreshes.
                if delta is not None and delta != 1:
                    print(f"[ClarityRecovery] 库存差额 {delta} 与单次提交不符，已停止。", flush=True)
                    return False
                break
            if clarity_popup_item_keys(raw) != {key} or popup_reports_no_stock(raw):
                return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "确认后恢复弹窗发生变化")
        else:
            return _cancel_and_stop(
                context, f"{node_name}AbortCancel{attempt}", entries, "等待恢复结果超时，未重复提交",
            )

        if not at_picker and popup_reports_no_stock(entries):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "恢复物品不可用")
        text = " ".join(str(e.get("text") or "") for e in entries)
        recovered = any(word in text for word in ("已恢复", "已消除", "恢复成功", "补充成功", "使用成功"))
        notice = recovered or any(word in text for word in ("触碰空白区域退出", "点击空白处关闭", "点击任意位置继续"))
        if notice:
            if not tap_point(context, f"{node_name}CloseNotice{attempt}", (640, 650)):
                return False
            if not sleep_with_stop(context, 0.5):
                return False
            notice_img = safe_screencap(context)
            if notice_img is None:
                return False
            raw = ocr_roi(
                context,
                notice_img,
                f"{node_name}AfterNotice{attempt}",
                [0, 0, 1280, 720],
            )
            entries = [e for e in raw if trusted_entry(e)]
            at_picker = any("请选择恢复方式" in str(e.get("text") or "") for e in entries)
            delta = _inventory_delta(card, raw) if at_picker else None

        if is_clarity_confirm_popup(raw) or (not at_picker and not recovered):
            print("[ClarityRecovery] 未能核实恢复结果，已停止。", flush=True)
            return False
        if at_picker:
            after_status = parse_clarity_status(entries)
            increased = False
            if before_status and after_status and before_status["total"] == after_status["total"]:
                expected_gain = max(1, min(card["restore"], before_status["remaining_gap"]))
                increased = after_status["current"] - before_status["current"] >= expected_gain
            if delta is not None and delta != 1:
                print(f"[ClarityRecovery] 库存差额 {delta} 与单次提交不符，已停止。", flush=True)
                return False
            if not (recovered or increased or delta == 1):
                print("[ClarityRecovery] 未检测到澄明度增加或所选物品减少，已停止。", flush=True)
                return False
        used_counts[key] = used_counts.get(key, 0) + 1
        _PENDING_RECOVERY_TASKS.discard(task_key)
        if at_picker:
            if not tap_point(context, f"{node_name}Back", CLARITY_BACK_POINT):
                return False
            sleep_with_stop(context, 0.7)
        return True

    @exit_on_network_restart(return_value=True)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = parse_action_param(getattr(argv, "custom_action_param", None))
        limits = parse_clarity_limits(params)
        task_key = _task_key(context, argv)
        _EXHAUSTED_TASKS.discard(task_key)
        if task_key in _PENDING_RECOVERY_TASKS:
            print("[ClarityRecovery] 上次提交结果未核实，本任务不再使用恢复道具。", flush=True)
            return False
        used_counts = _CLARITY_USED_BY_TASK.get(task_key, {})
        excluded_keys: set[str] = set()

        for attempt in range(len(limits) + 1):
            image = safe_screencap(context)
            if image is None:
                return False
            raw = ocr_roi(context, image, f"{argv.node_name}Scan{attempt}", [0, 0, 1280, 720])
            entries = [e for e in raw if trusted_entry(e)]
            if (
                has_clarity_popup_context(raw)
                or find_clarity_popup_button(raw, kind="confirm")
                or find_clarity_popup_button(raw, kind="cancel")
            ):
                return _cancel_and_stop(context, f"{argv.node_name}UnexpectedCancel", entries, "检测到非本次选择打开的确认弹窗")

            if not any("请选择恢复方式" in str(e.get("text") or "") for e in entries):
                return False

            status = parse_clarity_status(entries)
            if status and status["remaining_gap"] == 0:
                print("[ClarityRecovery] 当前澄明度已达到恢复上限，停止使用恢复道具。", flush=True)
                return False
            cards = parse_clarity_cards(raw)
            chosen = choose_clarity_card(
                cards,
                limits=limits,
                used_counts=used_counts,
                excluded_keys=excluded_keys,
            )
            if chosen is None:
                if all(
                    card["key"] in excluded_keys
                    or (card["unavailable"] and card["texts"])
                    or (limits[card["key"]] >= 0 and used_counts.get(card["key"], 0) >= limits[card["key"]])
                    for card in cards
                ):
                    _EXHAUSTED_TASKS.add(task_key)
                print(
                    "[ClarityRecovery] WARNING: 澄明度不足且无可用体力药配额"
                    f"（limits={limits}, used={used_counts}, excluded={sorted(excluded_keys)}），停止推进等待人工处理。",
                    flush=True,
                )
                return False

            key = str(chosen["key"])
            print(
                f"[ClarityRecovery] Clarity {status or 'unknown'} -> trying {chosen['name']} "
                f"(+{chosen['restore']}, count={chosen.get('count')}, limited={chosen.get('is_limited')}, "
                f"used={used_counts.get(key, 0)}/{limits.get(key, 0)})",
                flush=True,
            )

            if not tap_point(context, f"{argv.node_name}Card{attempt}", chosen["tap_point"]):
                return False
            for sample in range(2):
                if not sleep_with_stop(context, 0.65):
                    return False
                popup_img = safe_screencap(context)
                if popup_img is None:
                    return False
                popup_entries = ocr_roi(
                    context,
                    popup_img,
                    f"{argv.node_name}Popup{attempt}_{sample}",
                    list(CLARITY_POPUP_ROI),
                )
                if (
                    popup_reports_no_stock(popup_entries)
                    or find_clarity_popup_button(popup_entries, kind="confirm") is not None
                    or find_clarity_popup_button(popup_entries, kind="cancel") is not None
                ):
                    break

            trusted_popup = [e for e in popup_entries if trusted_entry(e)]
            if popup_reports_no_stock(trusted_popup):
                cancel_pt = find_clarity_popup_button(trusted_popup, kind="cancel")
                if cancel_pt is None or not tap_point(context, f"{argv.node_name}Cancel{attempt}", cancel_pt):
                    return False
                if not sleep_with_stop(context, 0.5):
                    return False
                excluded_keys.add(key)
                continue

            used_counts = _CLARITY_USED_BY_TASK.setdefault(task_key, used_counts)
            uses_before = used_counts.get(key, 0)
            try:
                return self._confirm_popup_and_finish(
                    context, argv.node_name, popup_entries, task_key=task_key, attempt=attempt,
                    card=chosen, before_status=status, used_counts=used_counts,
                )
            except NetworkRestartedToLobbyError:
                # The first guarded frame in this helper is read after sending
                # confirmation. A restart can hide the receipt for a real charge.
                if task_key in _PENDING_RECOVERY_TASKS and used_counts.get(key, 0) == uses_before:
                    used_counts[key] = uses_before + 1
                    print(f"[ClarityRecovery] {chosen['name']} 已提交确认，重启后保留本次配额。", flush=True)
                raise

        return False


if hasattr(AgentServer, "tasker_sink"):
    from maa.event_sink import NotificationType
    from maa.tasker import TaskerEventSink

    @AgentServer.tasker_sink()
    class ClarityQuotaCleanup(TaskerEventSink):
        def on_tasker_task(self, tasker, noti_type, detail):
            if noti_type in (NotificationType.Succeeded, NotificationType.Failed):
                _CLARITY_USED_BY_TASK.pop(detail.task_id, None)
                _EXHAUSTED_TASKS.discard(detail.task_id)
                _PENDING_RECOVERY_TASKS.discard(detail.task_id)
