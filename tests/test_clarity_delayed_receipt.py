"""Post-submit observation must never become a second medicine confirmation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_auto_battle_clarity import entry, restore_case
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import clarity_recovery_action as recovery


def dim_button(dialog):
    return [dict(e, text="补态", score=.4624) if e["text"] == "补充" else e for e in dialog]


class DelayedClarityReceiptTest(unittest.TestCase):
    def play(self, picker, popup, after, *, ok, route="SecurityAgency", stops=False,
             missing=False, back=False, submitted=True):
        task = 911
        context = SimpleNamespace()
        args = SimpleNamespace(task_detail=SimpleNamespace(task_id=task), node_name=route + "ClarityRecovery",
                               custom_action_param={"lollipop_use_limit": 1})
        frames = [picker, popup, *after]
        images = [object() for _ in frames]
        waits = [True] * (len(frames) - 1)
        if missing:
            images.append(None)
        if stops or missing or back:
            waits.append(not stops)
        with (
            patch.object(recovery, "_CLARITY_USED_BY_TASK", {}),
            patch.object(recovery, "_PENDING_RECOVERY_TASKS", set()),
            patch.object(recovery, "_EXHAUSTED_TASKS", set()),
            patch.object(recovery, "safe_screencap", side_effect=images) as capture,
            patch.object(recovery, "ocr_roi", side_effect=frames) as ocr,
            patch.object(recovery, "sleep_with_stop", side_effect=waits) as sleep,
            patch.object(recovery, "tap_point", return_value=True) as tap,
        ):
            action = recovery.ClarityRecoveryAction()
            self.assertIs(action.run(context, args), ok)
            self.assertEqual(recovery.confirmed_clarity_uses(task), 1 if ok else None if submitted else 0)
            if submitted and not ok:
                self.assertFalse(action.run(context, args))  # No re-entry, even with an available quota.
                self.assertEqual(recovery._CLARITY_USED_BY_TASK[task], {})
            self.assertEqual(ocr.call_count, len(frames))
            self.assertEqual(capture.call_count, len(images))
            self.assertEqual([c.args[1] for c in sleep.call_args_list],
                             [.65] + [.85] * (len(after) + int(stops or missing)) + ([.7] if back else []))
            self.assertEqual([c.args[2] for c in tap.call_args_list],
                             [(195, 585), (983, 583) if submitted else (348, 583)] + ([(63, 32)] if back else []))

    def test_receipt_from_first_to_sixth_poll_on_all_medicine_routes(self):
        for pc in (False, True):
            picker, popup, toast = restore_case(pc)
            for node in ("SecurityAgency", "EventStageFarm", "AutoBattle", "Mainline"):
                for delay in (0, 2, 3, 5):
                    with self.subTest(pc=pc, node=node, delay=delay):
                        pending = [popup if i % 2 else dim_button(popup) for i in range(delay)]
                        self.play(picker, popup, pending + [[toast]], route=node, ok=True)

    def test_expired_timeout_stop_and_missing_frame_keep_reservation(self):
        for pc in (False, True):
            picker, popup, _ = restore_case(pc)
            for frame in (dim_button(popup), popup):
                self.play(picker, popup, [frame] * 6, ok=False)
                self.play(picker, popup, [frame] * 3, ok=False, stops=True)
                self.play(picker, popup, [frame] * 4, ok=False, missing=True)

    def test_dimmed_confirmation_is_never_a_pre_submit_target(self):
        for pc in (False, True):
            picker, popup, _ = restore_case(pc)
            self.play(picker, dim_button(popup), [], ok=False, submitted=False)

    def test_only_uninterrupted_evidence_of_the_same_item_gets_extra_time(self):
        for pc in (False, True):
            picker, popup, _ = restore_case(pc)
            frame = dim_button(popup)
            mutations = [
                [], [entry("52/318+", 1140, 36)],
                [e for e in frame if "持有数量" not in e["text"]],
                [dict(e, score=.2) if "棒棒糖" in e["text"] else e for e in frame],
                [dict(e, score=None) if "使用后" in e["text"] else e for e in frame],
                [dict(e, text="持有数量：7") if "持有数量" in e["text"] else e for e in frame],
                [dict(e, text="仙人掌跳跳卷") if "棒棒糖" in e["text"] else e for e in frame],
                [dict(e, text="1/9") if e["text"] == "1/10" else e for e in frame],
                [dict(e, text="2/10") if e["text"] == "1/10" else e for e in frame],
                [dict(frame[0], text="14"), dict(frame[1], text="54"), *frame[2:]],
                frame + [entry("1", 742, 390, .16)],
                frame + [entry("支付桦石", 680, 316, .3)],
            ]
            for i, changed in enumerate(mutations):
                with self.subTest(pc=pc, mutation=i):
                    self.play(picker, popup, [frame, changed, frame], ok=False)
                    self.play(picker, popup, [frame] * 3 + [changed], ok=False)
            # A weak original cannot be upgraded using later frames.
            weak = [dict(e, score=.25) if "持有数量" in e["text"] else e for e in popup]
            self.play(picker, weak, [frame] * 3, ok=False)

    def test_extended_wait_preserves_receipt_evidence_and_conflict_veto(self):
        for pc in (False, True):
            picker, popup, toast = restore_case(pc)
            frame = dim_button(popup)
            current, total = map(int, picker[1]["text"].split("/"))
            stock = int(picker[2]["text"])
            amount = f"{current + 40}/{total}"
            updated = [picker[0], dict(picker[1], text=amount), dict(picker[2], text=str(stock - 1))]
            self.play(picker, popup, [frame] * 3 + [updated], ok=True, back=True)
            for bad in (
                [entry(amount + "+", 1140, 36)], [dict(toast, score=.1)],
                [dict(toast, text="已恢复60点澄明度")], [entry("恢复成功", 638, 360)],
                updated[:2], [toast, entry("确认购买", 935, 496)], [toast, entry("取消", 340, 455)],
                [*frame, toast], [*frame, entry("库存不足", 640, 320)],
                [*updated[:2], picker[2], toast], [*updated[:2], dict(picker[2], text=str(stock - 2)), toast],
                [updated[0], dict(updated[1], text=f"{current + 80}/{total}"), updated[2], toast],
            ):
                self.play(picker, popup, [frame] * 3 + [bad], ok=False)


if __name__ == "__main__":
    unittest.main()
