from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from agent.consumption_ocr import ocr_roi
from agent.utils.action_helpers import parse_action_param, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.network_guard import NetworkRestartedToLobbyError, exit_on_network_restart
from agent.utils.recognition import _ocr_entries
from maa_resonance.logic.clarity_recovery import (
    CLARITY_BACK_POINT,
    CLARITY_POPUP_ROI,
    choose_clarity_card,
    clarity_popup_item_keys,
    clarity_popup_single_use,
    clarity_prompt_confirm_point,
    clarity_restore_receipt,
    find_clarity_popup_button,
    has_clarity_popup_context,
    is_clarity_confirm_popup,
    is_clarity_return_to_formation,
    missing_medicine_digit,
    parse_clarity_cards,
    parse_clarity_limits,
    parse_clarity_status,
    pending_clarity_detail,
    popup_reports_no_stock,
    read_clarity_preview,
    recover_clarity_selector,
)
from maa_resonance.logic.consumption_ocr import trusted_entry

_CLARITY_USED_BY_TASK: dict[int, dict[str, int]] = {}
_EXHAUSTED_TASKS: set[int] = set()
_PENDING_RECOVERY_TASKS: set[int] = set()


def confirmed_clarity_uses(task_key: int) -> int | None:
    """Reserved quota after an interrupted confirmation is not a receipt."""
    if task_key in _PENDING_RECOVERY_TASKS:
        return None
    return sum(_CLARITY_USED_BY_TASK.get(task_key, {}).values())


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


def _picker_gain(
    before: dict[str, int] | None, raw: list[dict[str, Any]], restore: int,
) -> bool | None:
    """None means unavailable or not refreshed yet. Conflicting changes veto other evidence."""
    after = parse_clarity_status(raw)
    if not before or not after:
        return None
    if before["total"] != after["total"]:
        return False
    gain = after["current"] - before["current"]
    if gain == 0:
        return None
    return gain in (restore, min(restore, before["remaining_gap"]))


def _at_picker(entries: list[dict[str, Any]]) -> bool:
    return any("请选择恢复方式" in str(e.get("text") or "") and trusted_entry(e, min_score=.75) for e in entries)


def _has_low_prompt(entries: list[dict[str, Any]]) -> bool:
    return any(word in str(e.get("text") or "") for e in entries for word in ("澄明度不足", "是否补充澄明度"))


def _read_magnified(context: Context, name: str, image: Any, crop: Any) -> str | None:
    """Bypass detection only for an already isolated numeric field."""
    h, w = crop.shape[:2]
    probe = image.copy()
    probe.fill(0)
    probe[300:300+h, 360:360+w] = crop
    detail = context.run_recognition(name, probe, {name: {
        "recognition": "OCR", "only_rec": True, "roi": [360, 300, w, h], "action": "DoNothing",
    }})
    rows = _ocr_entries(SimpleNamespace(reco_detail=detail), include_score=True)
    if (len(rows) == 1 and rows[0].get("score") is not None
            and trusted_entry(rows[0], min_score=.95)):
        return rows[0]["text"]
    return None


def _select_from_picker(
    context: Context, node: str, raw: list[dict[str, Any]] | None, *,
    limits: dict[str, int], used_counts: dict[str, int], excluded_keys: set[str], task_key: int,
) -> tuple[dict[str, int] | None, dict[str, Any], list[dict[str, Any]]] | None:
    """Wait for one usable frame. Opening the picker and submitting stay outside this loop."""
    seen_picker = False
    previous = {}
    for sample in range(4):
        polling = raw is None
        if polling:
            if not sleep_with_stop(context, .3 if seen_picker else .65):
                return None
            image = safe_screencap(context)
            if image is None:
                return None
            raw = ocr_roi(context, image, f"{node}Picker{sample}", [0, 0, 1280, 720])
        at_picker = _at_picker(raw)
        if polling and not at_picker:
            if seen_picker:
                return None
            raw = None
            continue
        if _has_low_prompt(raw):
            return None
        if (
            has_clarity_popup_context(raw)
            or find_clarity_popup_button(raw, kind="confirm")
            or find_clarity_popup_button(raw, kind="cancel")
        ):
            entries = [e for e in raw if trusted_entry(e)]
            _cancel_and_stop(context, f"{node}UnexpectedCancel", entries, "检测到非本次选择打开的确认弹窗")
            return None
        if not at_picker:
            return None
        seen_picker = True
        status = parse_clarity_status(raw)
        if status and status["remaining_gap"] == 0:
            print("[ClarityRecovery] 当前澄明度已达到恢复上限，停止使用恢复道具。", flush=True)
            return None
        cards = parse_clarity_cards(raw)
        chosen = choose_clarity_card(
            cards, limits=limits, used_counts=used_counts, excluded_keys=excluded_keys, require_ready=True,
        )
        if chosen is not None:
            return status, chosen, raw
        # A lone digit on a yellow stock tag can be absent from all boxes.
        # Stay within the normal poll budget. Require two matching frames
        # before opening details, then separately verify the actual stock.
        probes = {}
        if polling and status:
            for card in cards:
                key = card["key"]
                if key in excluded_keys or 0 <= limits[key] <= used_counts.get(key, 0):
                    continue
                crop = missing_medicine_digit(image, raw, card)
                if crop is None:
                    continue
                text = _read_magnified(context, f"{node}Stock{sample}_{key}", image,
                                       crop.repeat(4, axis=0).repeat(4, axis=1))
                if text is not None and len(text) == 1 and text in "123456789":
                    probes[key] = (text, card["is_limited"])
                    if previous.get(key) == probes[key]:
                        card.update(count=int(text), stock_probed=True)
            if probes:
                chosen = choose_clarity_card(
                    cards, limits=limits, used_counts=used_counts, excluded_keys=excluded_keys, require_ready=True,
                )
                if chosen is not None:
                    return status, chosen, raw
        previous = probes
        if all(
            card["key"] in excluded_keys
            or (card["unavailable"] and card["texts"])
            or (limits[card["key"]] >= 0 and used_counts.get(card["key"], 0) >= limits[card["key"]])
            for card in cards
        ):
            _EXHAUSTED_TASKS.add(task_key)
            break
        raw = None  # The title can appear before the stock labels finish sliding in.
    if not seen_picker:
        print("[ClarityRecovery] 未看到恢复方式选择页，未重复点击。", flush=True)
    else:
        reason = "无可用库存或恢复额度" if task_key in _EXHAUSTED_TASKS else "未能核实恢复道具库存"
        print(
            f"[ClarityRecovery] 澄明度不足，{reason}"
            f"（limits={limits}, used={used_counts}, excluded={sorted(excluded_keys)}），停止推进等待人工处理。",
            flush=True,
        )
    return None


def _verify_current(context: Context, image: Any, node: str, picker: list[dict[str, Any]]) -> int | None:
    """Independently read the entire current-value line on the same popup frame."""
    status = parse_clarity_status(picker, require_strong=True)
    if not status or getattr(image, "shape", ()) != (720, 1280, 3):
        return None
    # The detector sometimes returns a 14x16 fragment of a 24px-high digit.
    # Find the full line, including any extra digits, before magnification.
    line = image[370:410, 410:585]
    ys, xs = (line.min(axis=2) >= 150).nonzero()
    if not len(xs):
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    if (not 6 <= x1 - x0 <= 125 or not 17 <= y1 - y0 <= 32
            or abs((x0 + x1) / 2 - 87) > 6 or abs((y0 + y1) / 2 - 21) > 4):
        return None
    crop = line[max(0, y0 - 5):y1 + 5, x0 - 5:x1 + 5].repeat(3, axis=0).repeat(3, axis=1)
    if _read_magnified(context, node + "CurrentLine", image, crop) != str(status["current"]):
        return None
    return status["current"]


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
        picker_entries: list[dict[str, Any]],
        popup_image: Any,
        used_counts: dict[str, int],
    ) -> bool:
        """Send one confirmation, then only observe until the receipt arrives."""
        entries = [e for e in popup_entries if trusted_entry(e)]
        key = card["key"]

        if not is_clarity_confirm_popup(entries) or popup_reports_no_stock(popup_entries):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "无法确认当前恢复弹窗")
        if clarity_popup_item_keys(entries) != {key} or clarity_popup_item_keys(popup_entries) != {key}:
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "弹窗物品与本次选择不符")
        single = clarity_popup_single_use(popup_entries, require_selector=True)
        repaired = None if single else recover_clarity_selector(popup_image, popup_entries, card)
        if repaired is not None:
            popup_entries = repaired
            single = clarity_popup_single_use(popup_entries, require_selector=True)
        preview = read_clarity_preview(popup_entries, card["restore"])
        if preview.status == "weak" and single and card["kind"] == "medicine" and before_status:
            current = _verify_current(context, popup_image, node_name, picker_entries)
            # A local reading may repair only the current-value field. Require
            # the same title, stock, one-dose slider and preview before spending.
            if current is not None and pending_clarity_detail(popup_entries, card, verified_current=current):
                preview = read_clarity_preview(popup_entries, card["restore"], verified_current=current)
        if not single and (node_name == "AutoBattleClarityRecovery" or preview.status != "missing"
                           or not clarity_popup_single_use(popup_entries)):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "无法确认本次仅使用一份")
        if preview.status not in ("ok", "missing"):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "补充预览与当前澄明度或单份恢复量不符")
        if card.get("stock_probed") or repaired is not None:
            detail = pending_clarity_detail(popup_entries, card, verified_current=preview.value)
            if not detail or detail[1] > card["count"] or not single:
                return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "恢复道具补读库存与详情未能相互核实")
        if preview.value is not None and before_status:
            # The picker may misread 7/366 as 1/366. Use the newer, internally
            # consistent 7 -> 47 pair as the baseline for a later gauge receipt.
            gap = before_status["total"] - preview.value
            if gap <= 0:
                return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "当前澄明度已达恢复上限")
            before_status = dict(before_status, current=preview.value, remaining_gap=gap)
        confirm_pt = find_clarity_popup_button(entries, kind="confirm")
        # A failed or interrupted acknowledgement cannot prove the input was
        # never delivered. Reserve before dispatch, including across re-entry.
        _PENDING_RECOVERY_TASKS.add(task_key)
        if not tap_point(context, f"{node_name}Confirm{attempt}", confirm_pt):
            print("[ClarityRecovery] 补充确认未收到可靠响应，本任务不再重复提交。", flush=True)
            return False
        may_resume = single and before_status is not None and card["kind"] == "medicine" and node_name in {
            "AutoBattleClarityRecovery", "MainlineClarityRecovery",
            "SecurityAgencyClarityRecovery", "EventStageFarmClarityRecovery",
        }
        # Only consecutive observations of the exact submitted detail can
        # extend the normal budget. Never re-arm it after a different frame.
        original = pending_clarity_detail(popup_entries, card) if may_resume else None
        normal_polls = 3
        for retry in range(normal_polls + 3):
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
            if original is not None:
                if pending_clarity_detail(raw, card) == original:
                    if retry == normal_polls - 1:
                        print("[ClarityRecovery] 仍是原道具详情，继续等待恢复回执，未重复提交。", flush=True)
                    continue
                original = None
                # A toast over a changed or half-readable detail is ambiguous,
                # even if OCR missed the depressed confirmation button.
                if has_clarity_popup_context(raw) and (
                    retry >= normal_polls or clarity_restore_receipt(raw, card["restore"]) is not None
                ):
                    print("[ClarityRecovery] 道具详情已变化或与回执重叠，未能核实恢复结果。", flush=True)
                    return False
            if not is_clarity_confirm_popup(raw):
                at_picker = _at_picker(raw)
                receipt = clarity_restore_receipt(raw, card["restore"])
                if receipt is False:
                    print("[ClarityRecovery] 恢复提示与所选物品不符或识别不可靠，已停止。", flush=True)
                    return False
                if retry >= normal_polls and (
                    popup_reports_no_stock(raw)
                    or any(word in str(e.get("text") or "") for e in raw
                           for word in ("不足", "购买", "支付", "兑换", "充值", "是否补充", "取消", "确认"))
                    or (not receipt and not at_picker)
                ):
                    print("[ClarityRecovery] 详情已改变，未核实恢复结果，已停止。", flush=True)
                    return False
                if may_resume and not at_picker and not receipt:
                    if is_clarity_return_to_formation(raw):
                        # No receipt: only the caller may check the start button again.
                        # Leave the pending flag set, including across loop re-entry.
                        print("[ClarityRecovery] 补充已提交并返回编队，实际消耗数量未核实，本任务不再补充。", flush=True)
                        return True
                    if retry < normal_polls - 1 and not popup_reports_no_stock(raw) and not any(
                        word in str(e.get("text") or "") for e in raw
                        for word in ("已恢复", "恢复成功", "补充成功", "使用成功", "不足", "兑换", "购买")
                    ):
                        continue
                delta = _inventory_delta(card, raw) if at_picker else None
                increased = _picker_gain(before_status, raw, card["restore"]) if at_picker else None
                if retry >= normal_polls and not receipt and delta != 1:
                    print("[ClarityRecovery] 未看到恢复提示或所选物品减少一份，已停止。", flush=True)
                    return False
                if increased is False:
                    print("[ClarityRecovery] 澄明度变化与单份恢复量不符，已停止。", flush=True)
                    return False
                if delta == 0 and retry < normal_polls - 1:
                    continue  # The picker can reappear before the stock refreshes.
                if delta is not None and delta != 1:
                    print(f"[ClarityRecovery] 库存差额 {delta} 与单次提交不符，已停止。", flush=True)
                    return False
                break
            if clarity_popup_item_keys(raw) != {key} or popup_reports_no_stock(raw):
                return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "确认后恢复弹窗发生变化")
            if retry >= normal_polls - 1:
                return _cancel_and_stop(
                    context, f"{node_name}AbortCancel{attempt}", entries, "等待恢复结果超时，未重复提交",
                )
        else:
            print("[ClarityRecovery] 等待恢复回执超时，未重复提交。", flush=True)
            return False

        if not at_picker and popup_reports_no_stock(entries):
            return _cancel_and_stop(context, f"{node_name}AbortCancel{attempt}", entries, "恢复物品不可用")
        texts = {str(e.get("text") or "").strip() for e in entries}
        recovered = receipt
        # A recovery toast floats over the team. Tapping below it edits a team member.
        if texts & {"触碰空白区域退出", "点击空白处关闭", "点击任意位置继续"}:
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
            after_receipt = clarity_restore_receipt(raw, card["restore"])
            if after_receipt is False:
                return False
            recovered = recovered or after_receipt
            at_picker = _at_picker(raw)
            delta = _inventory_delta(card, raw) if at_picker else None
            increased = _picker_gain(before_status, raw, card["restore"]) if at_picker else None
            if increased is False:
                print("[ClarityRecovery] 澄明度变化与单份恢复量不符，已停止。", flush=True)
                return False

        if is_clarity_confirm_popup(raw) or (not at_picker and not recovered):
            print("[ClarityRecovery] 未能核实恢复结果，已停止。", flush=True)
            return False
        if at_picker:
            if delta is not None and delta != 1:
                print(f"[ClarityRecovery] 库存差额 {delta} 与单次提交不符，已停止。", flush=True)
                return False
            if not (recovered or increased or delta == 1):
                print("[ClarityRecovery] 未检测到澄明度增加或所选物品减少，已停止。", flush=True)
                return False
        used_counts[key] = used_counts.get(key, 0) + 1
        print(f"[ClarityRecovery] 已核对恢复结果，{card['name']} 本任务计入 1 次使用额度。", flush=True)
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
        if argv.node_name == "AutoBattleClarityRecovery" and any(used_counts.values()):
            _EXHAUSTED_TASKS.add(task_key)
            print("[ClarityRecovery] 独立作战本次已补充一份，不再重复补充。", flush=True)
            return False
        excluded_keys: set[str] = set()

        for attempt in range(len(limits) + 1):
            image = safe_screencap(context)
            if image is None:
                return False
            raw = ocr_roi(context, image, f"{argv.node_name}Scan{attempt}", [0, 0, 1280, 720])
            if _has_low_prompt(raw):
                point = clarity_prompt_confirm_point(raw)
                if point is None or attempt or _at_picker(raw):
                    print("[ClarityRecovery] 未能核实澄明度不足提示和前往按钮，已停止。", flush=True)
                    return False
                if not any(limit < 0 or used_counts.get(key, 0) < limit for key, limit in limits.items()):
                    _EXHAUSTED_TASKS.add(task_key)
                    print("[ClarityRecovery] 澄明度不足，未设置可用的恢复额度或额度已用完。", flush=True)
                    return False
                if not tap_point(context, f"{argv.node_name}OpenPicker", point):
                    return False
                raw = None
            selection = _select_from_picker(
                context, argv.node_name, raw, limits=limits, used_counts=used_counts,
                excluded_keys=excluded_keys, task_key=task_key,
            )
            if selection is None:
                return False
            status, chosen, picker_entries = selection
            if status is None and argv.node_name == "AutoBattleClarityRecovery":
                print("[ClarityRecovery] 未能核实当前澄明度，未选择道具。", flush=True)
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
                    card=chosen, before_status=status, picker_entries=picker_entries, popup_image=popup_img,
                    used_counts=used_counts,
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
