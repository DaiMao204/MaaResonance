"""Replay the MuMu low-clarity dialog and the PC formation/receipt paths."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maa_resonance.logic.clarity_recovery import (
    clarity_popup_single_use, clarity_prompt_confirm_point, is_clarity_return_to_formation,
    parse_clarity_cards, parse_clarity_limits, parse_clarity_status,
)
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import clarity_recovery_action as recovery


RESOURCES = Path(__file__).resolve().parents[1] / "assets/resource"


def read(name):
    return json.loads((RESOURCES / f"{name}.json").read_text(encoding="utf-8"))


def entry(text, x, y, score=.99, w=24):
    return dict(text=text, box=[x - w // 2, y - 10, w, 20], score=score)


# MaaOCR on normalized 1280x720 frames from package 53. Keep the low-score
# digit between the gauge and the cards to exercise local field isolation.
LOW = [
    entry("您当前的澄明度不足，是否补充澄明度？", 682, 358),
    entry("取消", 350, 506), entry("确认", 984, 506), entry("今日不再提示", 668, 652),
]
PICKER = [
    entry("请选择恢复方式", 446, 367), entry("2/318", 234, 435),
    entry("2", 335, 494, .24), entry("105", 80, 636), entry("109", 380, 634),
    entry("69983", 680, 638, .913), entry("每日限购8/8", 1004, 523),
]
DIALOG = [
    entry("仙人掌能量跳糖", 590, 242), entry("持有数量：69983", 820, 242),
    entry("使用后恢复180点澄明度", 619, 285), entry("最少", 386, 477),
    entry("当前澄明度", 496, 418), entry("2", 496, 390), entry("补充后澄明度", 781, 416),
    entry("182", 784, 390), entry("最多", 892, 477), entry("取消", 348, 583),
    entry("补充", 983, 583), entry("1/10", 640, 466, .965),
]
FORMATION = [
    entry("快速编队", 1078, 51), entry("开始", 1200, 348, .885),
    entry("作战", 1199, 390, .979), entry("START BATTLE", 1200, 417), entry("-30", 1202, 436),
]

# #50 MuMu, 02:11:16–19. Preserve the original OCR boxes and confidence.
PICKER_50 = [
    dict(box=[62, 626, 36, 23], score=.993080, text="108"),
    dict(box=[164, 399, 164, 70], score=.990671, text="12/318"),
    dict(box=[350, 349, 192, 36], score=.989372, text="请选择恢复方式"),
]
DIALOG_50 = [
    dict(box=[323, 568, 51, 31], score=.999723, text="取消"),
    dict(box=[363, 463, 47, 28], score=.999936, text="最少"),
    dict(box=[454, 405, 85, 24], score=.999768, text="当前澄明度"),
    dict(box=[473, 371, 47, 36], score=.999103, text="12"),
    dict(box=[509, 229, 184, 26], score=.999789, text="仙人掌能量棒棒糖"),
    dict(box=[510, 273, 206, 24], score=.999915, text="使用后恢复40点澄明度"),
    dict(box=[613, 452, 53, 27], score=.964761, text="1/10"),
    dict(box=[732, 407, 100, 21], score=.999604, text="补充后澄明度"),
    dict(box=[761, 372, 44, 34], score=.999593, text="52"),
    dict(box=[869, 463, 46, 28], score=.999979, text="最多"),
    dict(box=[957, 565, 53, 36], score=.999317, text="补充"),
]
TOAST_50 = [
    dict(box=[544, 346, 193, 27], score=.999751, text="已恢复40点澄明度"),
    dict(box=[1045, 29, 67, 18], score=.999618, text="快速编队"),
    dict(box=[1154, 292, 92, 40], score=.669349, text="無始"),
]
TOAST_FORMATION_50 = [
    dict(box=[545, 345, 192, 26], score=.999695, text="已恢复40点澄明度"),
    dict(box=[1045, 41, 68, 21], score=.999396, text="快速编队"),
    dict(box=[1164, 410, 70, 13], score=.975328, text="START BATTLE"),
    dict(box=[1165, 42, 67, 18], score=.999137, text="清空编队"),
]


def restore_case(pc):
    # #69 PC EventStageFarm (tail) and MuMu AutoBattle (recovery). Keep the
    # actual numeric boxes, slider position, arrow and stray PC plus sign.
    if pc:
        picker = [entry("请选择恢复方式", 446, 367), entry("23/366", 236, 435), entry("116", 80, 636)]
        fields = [
            dict(box=[472, 371, 47, 36], score=.999322, text="23"),
            dict(box=[761, 373, 44, 32], score=.999932, text="63"),
            dict(box=[612, 452, 54, 27], score=.978498, text="1/10"),
            dict(box=[813, 475, 9, 6], score=.128116, text="+"),
            dict(box=[765, 232, 108, 20], score=.993038, text="持有数量：116"),
        ]
        toast = dict(box=[541, 346, 197, 27], score=.9999, text="已恢复40点澄明度")
    else:
        picker = [entry("请选择恢复方式", 446, 367), entry("22/318", 236, 435), entry("84", 80, 636)]
        fields = [
            dict(box=[472, 371, 47, 36], score=.998652, text="22"),
            dict(box=[761, 372, 44, 34], score=.999894, text="62"),
            dict(box=[613, 452, 53, 27], score=.964745, text="1/10"),
            dict(box=[771, 233, 95, 18], score=.994832, text="持有数量：84"),
        ]
        toast = dict(box=[544, 346, 193, 27], score=.999751, text="已恢复40点澄明度")
    common = [e for e in DIALOG_50 if e["text"] not in ("12", "52", "1/10", "补充", "取消")]
    buttons = [entry("取消", 348, 583), entry("补充", 983, 583), entry("》", 638, 401)]
    return picker, fields + common + buttons, toast


class CombatClarityTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace()
        self.args = SimpleNamespace(node_name="AutoBattleClarityRecovery",
                                    task_detail=SimpleNamespace(task_id=913),
                                    custom_action_param={"candy_use_limit": 1})
        self.action = recovery.ClarityRecoveryAction()
        for key, value in (("_PENDING_RECOVERY_TASKS", set()), ("_EXHAUSTED_TASKS", set()),
                           ("_CLARITY_USED_BY_TASK", {})):
            self.enterContext(patch.object(recovery, key, value))
        self.enterContext(patch.object(recovery, "safe_screencap", return_value=object()))
        self.enterContext(patch.object(recovery, "sleep_with_stop", return_value=True))
        self.ocr = self.enterContext(patch.object(recovery, "ocr_roi"))
        self.tap = self.enterContext(patch.object(recovery, "tap_point", return_value=True))

    def play(self, *frames):
        self.ocr.side_effect = frames
        self.tap.reset_mock()
        ok = self.action.run(self.ctx, self.args)
        return ok, [call.args[2] for call in self.tap.call_args_list]

    def test_mumu_returns_to_formation_without_receipt_never_taps_back_or_refills_twice(self):
        self.assertEqual(self.play(LOW, LOW, PICKER, DIALOG, DIALOG, [], FORMATION),
                         (True, [(984, 506), (790, 585), (983, 583)]))
        self.assertEqual(recovery._PENDING_RECOVERY_TASKS, {913})
        self.assertEqual(recovery._CLARITY_USED_BY_TASK[913], {})
        self.assertEqual(self.play(), (False, []))
        self.assertFalse(recovery._EXHAUSTED_TASKS)

    def test_picker_receipt_charges_a_single_configured_use(self):
        after = [dict(e, text="69982") if e["text"] == "69983" else e for e in PICKER]
        self.assertEqual(self.play(PICKER, DIALOG, PICKER, after),
                         (True, [(790, 585), (983, 583), (63, 32)]))
        self.assertEqual(recovery._CLARITY_USED_BY_TASK[913], {"candy": 1})
        self.assertEqual(self.play(LOW), (False, []))
        self.assertEqual(recovery._EXHAUSTED_TASKS, {913})

    def test_picker_waits_for_high_priority_stock_once_and_never_combines_frames(self):
        self.args.custom_action_param = dict(lollipop_use_limit=2, roll_use_limit=2,
                                             candy_use_limit=1, huashi_use_limit=1)
        for pc in (False, True):
            picker, dialog, toast = restore_case(pc)
            self.args.node_name = "EventStageFarmClarityRecovery" if pc else "SecurityAgencyClarityRecovery"
            # #97 MuMu: x=38 is outside both the card and its stock ROI.
            late = picker[:2] + [dict(text="60", box=[28, 641, 21, 18], score=.997),
                                 entry("剩余时间1天", 59, 524), entry("117", 379, 639),
                                 entry("69982", 680, 634), entry("每日限购8/8", 1004, 523)]
            self.assertIsNone(parse_clarity_cards(late)[0]["count"])
            ready = picker + late[3:]
            for frames, waits in (((LOW, ready), [.65]), ((LOW, late, ready), [.65, .3]),
                                  ((late, ready), [.3]), ((ready,), [])):
                with self.subTest(pc=pc, waits=waits):
                    self.args.task_detail.task_id += 1
                    recovery.sleep_with_stop.reset_mock()
                    expected = ([(984, 506)] if frames[0] is LOW else []) + [(195, 585), (983, 583)]
                    self.assertEqual(self.play(*frames, dialog, [toast]), (True, expected))
                    self.assertEqual([c.args[1] for c in recovery.sleep_with_stop.call_args_list],
                                     waits + [.65, .85])
                    self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 1)
            for frames in ([late]*4, [late, picker[1:]], [late, []], [late, ready + LOW],
                           [late, ready + [entry("1", 80, 635, .1)]] * 2):
                self.args.task_detail.task_id += 1
                self.assertEqual(self.play(LOW, *frames), (False, [(984, 506)]))
                self.assertFalse(recovery._EXHAUSTED_TASKS)
                self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 0)

    def test_picker_missing_preferred_stock_respects_stop_and_time_limited_priority(self):
        self.args.custom_action_param = dict(lollipop_use_limit=1, roll_use_limit=1, huashi_use_limit=1)
        # A limited roll outranks a non-limited lollipop, even when only its
        # expiry and not its inventory has arrived. Disabled items do not block.
        pending = PICKER_50 + [entry("剩余时间1天", 390, 522), entry("每日限购8/8", 1004, 523)]
        self.assertEqual(self.play(*([pending]*4)), (False, []))
        with patch.object(recovery, "sleep_with_stop", return_value=False):
            self.assertEqual(self.play(pending), (False, []))
        self.args.custom_action_param["roll_use_limit"] = 0
        self.assertEqual(self.play(pending, DIALOG_50, TOAST_50), (True, [(195, 585), (984, 583)]))

    def test_mumu_recovery_toast_on_formation_counts_once_and_does_not_open_crew_menu(self):
        self.args.node_name = "MainlineClarityRecovery"
        self.args.custom_action_param = {"lollipop_use_limit": 2}
        for count, result in enumerate((TOAST_FORMATION_50, TOAST_50), 1):
            self.assertEqual(self.play(PICKER_50, DIALOG_50, result), (True, [(195, 585), (984, 583)]))
            self.assertEqual(recovery._CLARITY_USED_BY_TASK[913], {"lollipop": count})
            self.assertFalse(recovery._PENDING_RECOVERY_TASKS)
        self.assertEqual(self.play(LOW), (False, []))
        self.assertEqual(recovery._EXHAUSTED_TASKS, {913})

    def test_preview_contradictions_cancel_before_submission_on_all_routes(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (False, True):
            picker, dialog, toast = restore_case(pc)
            wrong = str(int(dialog[0]["text"]) + 80)
            for route in ("Mainline", "EventStageFarm", "SecurityAgency", "AutoBattle"):
                self.args.node_name = route + "ClarityRecovery"
                for extra in (
                    [dialog[0], dict(dialog[1], text=wrong)],
                    [dict(dialog[0], text="0"), dialog[1]],
                    [dialog[0], dict(dialog[1], score=.1)],
                    [dialog[0], dialog[1], entry("1", 751, 390, .15)],
                    [dialog[0]],
                    [dialog[0], dialog[1], entry("使用后恢复80点澄明度", 611, 284)],
                ):
                    self.args.task_detail.task_id += 1
                    with self.subTest(pc=pc, route=route, extra=extra):
                        self.assertEqual(self.play(picker, extra + dialog[2:], [toast]),
                                         (False, [(195, 585), (348, 583)]))
                        self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 0)

    def test_weak_current_can_only_be_verified_on_the_same_popup_frame(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (True, False):
            self.args.node_name = "EventStageFarmClarityRecovery" if pc else "SecurityAgencyClarityRecovery"
            self.args.task_detail.task_id += 1
            picker, dialog, toast = restore_case(pc)
            picker[1].update(text="6/366" if pc else "6/318", score=.9963)
            # #98 PC: the whole-popup detector cropped the 6 to a 14x16 fragment.
            dialog[0] = dict(text="6", box=[490, 383, 14, 16], score=.1863)
            dialog[1].update(text="46")
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[379:403, 489:504] = 255
            self.ctx.run_recognition = Mock(return_value=SimpleNamespace(all_results=[entry("6", 390, 345)]))
            recovery.safe_screencap.side_effect = [object(), frame, object()]
            self.assertEqual(self.play(picker, dialog, [toast]), (True, [(195, 585), (983, 583)]))
            self.ctx.run_recognition.assert_called_once()
            name, probe, override = self.ctx.run_recognition.call_args.args
            self.assertTrue(override[name]["only_rec"])
            self.assertEqual(override[name]["roi"], [360, 300, 75, 102])
            self.assertEqual(np.count_nonzero(probe), 24 * 15 * 3 * 9)
            self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 1)

    def test_pc_mumu_partial_digit_requires_independent_read_and_complete_preview(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (True, False):
            self.args.node_name = "EventStageFarmClarityRecovery" if pc else "SecurityAgencyClarityRecovery"
            picker, dialog, toast = restore_case(pc)
            picker[1].update(text="9/366" if pc else "9/318", score=.9969)
            # PC #116 detected only a 7x10 fragment inside the 24px numeral.
            fragment = dict(text="0", box=[492, 384, 7, 10], score=.493767)
            dialog[0] = fragment
            dialog[1].update(text="49")
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[379:403, 489:504] = 255
            for name, local, popup in (
                ("complete", "9", dialog),
                ("different full digit", "0", dialog),
                ("strong conflict", "9", [dict(fragment, score=.88), *dialog[1:]]),
                ("larger fragment", "9", [dict(fragment, box=[490, 383, 14, 16]), *dialog[1:]]),
                ("extra digit", "9", [*dialog, entry("1", 482, 390, .24)]),
                ("missing label", "9", [e for e in dialog if e["text"] != "当前澄明度"]),
                ("wrong increase", "9", [fragment, dict(dialog[1], text="40"), *dialog[2:]]),
                ("wrong quantity", "9", [dict(e, text="2/10") if e["text"] == "1/10" else e for e in dialog]),
                ("missing stock", "9", [e for e in dialog if "持有数量" not in e["text"]]),
            ):
                self.args.task_detail.task_id += 1
                self.ctx.run_recognition = Mock(return_value=SimpleNamespace(all_results=[entry(local, 390, 345)]))
                recovery.safe_screencap.return_value = frame
                ok = name == "complete"
                with self.subTest(pc=pc, name=name):
                    self.assertEqual(self.play(picker, popup, [toast]),
                                     (ok, [(195, 585), (983, 583) if ok else (348, 583)]))
                    self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), int(ok))

    def test_weak_preview_never_overrides_conflicting_or_missing_evidence(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (False, True):
            self.args.node_name = "EventStageFarmClarityRecovery" if pc else "SecurityAgencyClarityRecovery"
            picker, dialog, toast = restore_case(pc)
            picker[1].update(text="6/366" if pc else "6/318")
            dialog[0].update(text="6", score=.1863)
            dialog[1].update(text="46")
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[379:403, 489:504] = 255
            local = [entry("6", 390, 345)]
            for status, popup, rows, pixels in (
                (picker, dialog, [], frame),
                (picker, dialog, [entry("6", 390, 345, .93)], frame),
                (picker, dialog, [entry("7", 390, 345)], frame),
                (picker, dialog, local + [entry("1", 370, 345)], frame),
                (picker, dialog, local, np.zeros_like(frame)),
                (picker, dialog, local, np.roll(frame, 30, axis=1)),
                (picker, dialog, local, object()),
                ([picker[0], dict(picker[1], score=.83), picker[2]], dialog, local, frame),
                ([picker[0], dict(text="6/366", score=.99), picker[2]], dialog, local, frame),
                ([picker[0], dict(picker[1], text="7/366"), picker[2]], dialog, local, frame),
                (picker, [dict(dialog[0], text="7")] + dialog[1:], local, frame),
                (picker, [dialog[0], dict(dialog[1], text="47")] + dialog[2:], local, frame),
                (picker, [dialog[0], dict(dialog[1], score=.7)] + dialog[2:], local, frame),
                (picker, [dialog[0], dict(text="46", box=dialog[1]["box"])] + dialog[2:], local, frame),
                (picker, dialog + [entry("6", 500, 390)], local, frame),
                (picker, dialog[:2] + [dict(dialog[2], text="2/10")] + dialog[3:], local, frame),
                (picker, [e for e in dialog if "使用后恢复" not in e["text"]], local, frame),
                (picker, dialog + [entry("×2", 715, 242)], local, frame),
            ):
                self.args.task_detail.task_id += 1
                self.ctx.run_recognition = Mock(return_value=SimpleNamespace(all_results=rows))
                recovery.safe_screencap.return_value = pixels
                with self.subTest(pc=pc, task=self.args.task_detail.task_id):
                    self.assertEqual(self.play(status, popup, [toast]), (False, [(195, 585), (348, 583)]))
                    self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 0)

    def test_pc_popup_pair_supersedes_a_misread_picker_digit_for_the_receipt(self):
        # #66 PC EventStageFarm, both picker frames read 1/366,
        # but the foreground confirmation clearly showed 7 -> 47.
        self.args.node_name = "EventStageFarmClarityRecovery"
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        picker, dialog, toast = restore_case(True)
        picker[1] = dict(box=[165, 398, 153, 73], score=.931381, text="1/366")
        dialog[0] = dict(box=[487, 378, 19, 23], score=.997345, text="7")
        dialog[1] = dict(box=[760, 373, 43, 31], score=.999596, text="47")
        self.assertEqual(self.play(picker, dialog, [toast]), (True, [(195, 585), (983, 583)]))
        self.args.task_detail.task_id += 1
        refreshed = [picker[0], dict(picker[1], text="47/366"), entry("115", 80, 636)]
        self.assertEqual(self.play(picker, dialog, refreshed),
                         (True, [(195, 585), (983, 583), (63, 32)]))
        self.args.task_detail.task_id += 1
        dialog[:2] = [dict(dialog[0], text="366"), dict(dialog[1], text="406")]
        self.assertEqual(self.play(picker, dialog, [toast]), (False, [(195, 585), (348, 583)]))

    def test_receipt_tokens_must_be_adjacent_trusted_and_equal_to_the_selected_dose(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (False, True):
            picker, dialog, toast = restore_case(pc)
            x, y, w, h = toast["box"]
            left = dict(toast, box=[x, y, 61, h], text="已恢复")
            right = dict(toast, box=[x + 66, y, w - 66, h], text="４０点澄明度")
            number = dict(toast, box=[x + 66, y, 25, h], text="40")
            tail = dict(toast, box=[x + 93, y, w - 93, h], text="点澄明度")
            for frames, valid in (
                ([toast], True), ([right, left], True), ([number, left, tail], True),
                ([left, dict(right, text="80点澄明度")], False),
                ([left, dict(number, text="80"), tail], False),
                ([left, dict(right, score=.2)], False),
                ([left, dict(right, box=[x + 66, y + 30, 121, h])], False),
                ([left, dict(right, box=[x + 135, y, 121, h])], False),
                ([left], False), ([entry("补充成功", 617, 360)], False),
            ):
                self.args.task_detail.task_id += 1
                with self.subTest(pc=pc, frames=frames):
                    self.assertEqual(self.play(picker, dialog, frames, [], []),
                                     (valid, [(195, 585), (983, 583)]))
                    self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id),
                                     1 if valid else None)
                    if not valid:
                        self.assertEqual(self.play(), (False, []))

    def test_picker_gain_cannot_contradict_inventory_or_an_exact_toast(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for with_toast in (True, False):
            self.args.task_detail.task_id += 1
            bad = [dict(e, text={"108": "107", "12/318": "92/318"}.get(e["text"], e["text"])) for e in PICKER_50]
            if with_toast:
                bad.append(TOAST_50[0])
            self.assertEqual(self.play(PICKER_50, DIALOG_50, bad), (False, [(195, 585), (984, 583)]))
            self.assertIsNone(recovery.confirmed_clarity_uses(self.args.task_detail.task_id))
            self.assertEqual(self.play(), (False, []))

    def test_standalone_never_uses_a_second_item_when_reentered_with_unlimited_config(self):
        self.args.custom_action_param = {"lollipop_use_limit": -1, "candy_use_limit": -1}
        self.assertEqual(self.play(PICKER_50, DIALOG_50, TOAST_50), (True, [(195, 585), (984, 583)]))
        self.assertEqual(self.play(PICKER, DIALOG), (False, []))
        self.assertEqual(recovery.confirmed_clarity_uses(913), 1)

    def test_item_multiplier_is_checked_even_above_the_slider(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for pc in (False, True):
            picker, dialog, toast = restore_case(pc)
            for extra in ([entry("×2", 715, 242)], [entry("ｘ２", 715, 242, .1)],
                          [entry("×", 704, 242), entry("2", 720, 242)], [entry("×1", 715, 242, .2)]):
                self.args.task_detail.task_id += 1
                self.assertEqual(self.play(picker, dialog + extra, [toast]), (False, [(195, 585), (348, 583)]))
                self.assertEqual(recovery.confirmed_clarity_uses(self.args.task_detail.task_id), 0)
            safe = [entry("×1", 715, 242), entry("×", 283, 572, .4)]
            self.assertEqual(self.play(picker, dialog + safe, [toast]), (True, [(195, 585), (983, 583)]))

    def test_failed_confirmation_acknowledgement_blocks_reentry_in_all_tasks(self):
        self.args.custom_action_param = {"lollipop_use_limit": 2}
        for route in ("Mainline", "EventStageFarm", "SecurityAgency", "AutoBattle"):
            self.args.node_name = route + "ClarityRecovery"
            self.args.task_detail.task_id += 1
            self.tap.side_effect = lambda ctx, tag, pt: "Confirm" not in tag
            self.assertEqual(self.play(PICKER_50, DIALOG_50), (False, [(195, 585), (984, 583)]))
            self.assertIsNone(recovery.confirmed_clarity_uses(self.args.task_detail.task_id))
            self.assertEqual(self.play(), (False, []))

    def test_standalone_formation_receipt_requires_matching_amount_and_confidence(self):
        self.args.custom_action_param = {"lollipop_use_limit": 1}
        for i, bad in enumerate((dict(text="已恢复180点澄明度"), dict(score=.3), dict(box=[0, 10, 30, 20]))):
            self.args.task_detail.task_id = i
            result = TOAST_FORMATION_50 + [dict(TOAST_50[0], **bad)]
            self.assertEqual(self.play(PICKER_50, DIALOG_50, result), (False, [(195, 585), (984, 583)]))
            self.assertEqual(recovery._CLARITY_USED_BY_TASK[i], {})
            self.assertEqual(self.play(), (False, []))
        self.args.task_detail.task_id = 913
        self.assertEqual(self.play(PICKER_50, DIALOG_50, TOAST_FORMATION_50), (True, [(195, 585), (984, 583)]))
        self.assertEqual(recovery._CLARITY_USED_BY_TASK[913], {"lollipop": 1})

    def test_pc_formation_requires_title_and_start_after_medicine(self):
        # #50 PC native, before 8-2. These two labels are separate OCR boxes.
        pc = [entry("快速编队", 1079, 52), entry("清空编队", 1198, 51, .998),
              entry("作战", 1198, 389, .897), entry("开始", 1200, 348, .862),
              entry("START BATTLE", 1200, 416, .969), entry("-30", 1202, 436)]
        self.assertFalse(is_clarity_return_to_formation(pc[:3]))
        self.assertTrue(is_clarity_return_to_formation(pc[:4]))
        self.args.node_name = "MainlineClarityRecovery"
        self.assertEqual(self.play(LOW, PICKER, DIALOG, pc),
                         (True, [(984, 506), (790, 585), (983, 583)]))
        self.assertEqual(self.play(), (False, []))

    def test_disabled_quota_and_ambiguous_navigation_never_open_the_picker(self):
        self.args.custom_action_param = {}
        self.assertEqual(self.play(LOW), (False, []))
        self.assertEqual(recovery._EXHAUSTED_TASKS, {913})
        self.args.custom_action_param = {"candy_use_limit": 1}
        for screen in (LOW[:2], LOW + [entry("兑换桦石", 624, 400)],
                       [dict(LOW[0], score=None), *LOW[1:]], LOW + [entry("确定", 928, 507)]):
            with self.subTest(screen=screen):
                self.assertIsNone(clarity_prompt_confirm_point(screen))
                self.assertEqual(self.play(screen), (False, []))
                self.assertFalse(recovery._EXHAUSTED_TASKS)
        self.assertEqual(self.play(LOW, LOW, LOW, [], []), (False, [(984, 506)]))

    def test_block_weak_conflicting_stale_or_multiple_item_evidence(self):
        for extra in (entry("2/318", 234, 435, .2), entry("1022/318", 256, 430)):
            self.assertEqual(self.play(PICKER + [extra]), (False, []))
        for dialog in (DIALOG[:-1], DIALOG + [entry("2/10", 640, 466, .1)],
                       DIALOG + [entry("购买", 811, 289)], DIALOG + [entry("兑换", 800, 320)],
                       DIALOG[:-1] + [entry("2/10", 640, 466)]):
            self.assertEqual(self.play(PICKER, dialog), (False, [(790, 585), (348, 583)]))
        self.assertEqual(self.play(PICKER, DIALOG, [], FORMATION[1:], FORMATION + LOW),
                         (False, [(790, 585), (983, 583)]))
        self.assertEqual(self.play(), (False, []))

    def test_local_split_fraction_and_control_rows_on_both_layouts(self):
        self.assertEqual(parse_clarity_status(PICKER)["current"], 2)
        split = [entry("2", 200, 431), entry("/318", 227, 432)]
        self.assertEqual(parse_clarity_status(split)["total"], 318)
        self.assertIsNone(parse_clarity_status(split + [entry("3", 265, 430, .1)]))
        pieces = [entry("1", 613, 470), entry("/", 638, 470), entry("10", 663, 470)]
        self.assertTrue(clarity_popup_single_use(DIALOG[:-1] + pieces))
        self.assertFalse(clarity_popup_single_use(DIALOG[:-1] + pieces[:-1] + [dict(pieces[-1], score=None)]))
        self.assertIsNone(parse_clarity_cards(PICKER + [entry("7/8", 1004, 523)])[-1]["count"])
        for value in (False, True, .9, -2, "1.0"):
            self.assertEqual(parse_clarity_limits({"huashi_use_limit": value})["huashi"], 0)
        self.assertTrue(is_clarity_return_to_formation(FORMATION[:3]))
        self.assertTrue(is_clarity_return_to_formation([entry("清空编队", 1194, 52), entry("开始作战", 1198, 367)]))
        self.assertFalse(is_clarity_return_to_formation(FORMATION[:2]))
        self.assertFalse(is_clarity_return_to_formation(FORMATION + LOW))

    def test_pipeline_retries_only_after_formation_then_requires_active_battle(self):
        cfg = read("tasks/AutoBattle")
        switch = cfg["option"]["AutoBattleUseClarityMedicine"]
        self.assertEqual(switch["default_case"], "No")
        self.assertIn("AutoBattleUseClarityMedicine", cfg["task"][0]["option"])
        self.assertEqual(switch["cases"][1]["option"], ["AutoBattleClarityLimits"])
        nodes = read("base/pipeline/combat/battle_autoplay")
        self.assertEqual(nodes["AutoBattleEntry"]["next"], ["AutoBattleStart"])
        trigger = nodes["AutoBattleClarityRecovery"]
        self.assertFalse(trigger["enabled"])
        self.assertEqual(trigger["custom_action_param"], {
            row["name"]: int(row["default"]) for row in cfg["option"]["AutoBattleClarityLimits"]["inputs"]
        })
        self.assertEqual(set(trigger["custom_action_param"].values()), {0})
        self.assertEqual(nodes["AutoBattleWaitCombatReady"]["next"][:2],
                         ["AutoBattleClarityRecovery", "AutoBattleClarityDisabledStop"])
        self.assertEqual(trigger["next"], ["AutoBattleWaitAfterClarity"])
        story = "AutoBattleAfterClarityStorySkip"
        self.assertEqual(nodes["AutoBattleWaitAfterClarity"]["next"],
                         ["AutoBattleClarityRetryFailed", "AutoBattleStart", "AutoBattleRetryFormation", story])
        retry = nodes["AutoBattleRetryFormation"]
        self.assertEqual(retry["recognition"], "And")
        self.assertEqual(retry["all_of"], ["AutoBattleRecoveryFormationTitle", "AutoBattleRecoveryStartButton"])
        self.assertEqual(retry["next"], ["CombatEquipmentFullStop", "AutoBattleWaitRetriedCombatAfterCapacity"])
        self.assertEqual(nodes[retry["next"][1]]["next"], ["CombatEquipmentFullStop", "AutoBattleWaitRetriedCombat"])
        last = nodes["AutoBattleWaitRetriedCombat"]
        self.assertEqual(last["next"], ["AutoBattleClarityRetryFailed", "AutoBattleStart", story])
        self.assertEqual(nodes[story]["custom_action"], "story_skip_loop")
        self.assertGreater(nodes[story]["custom_action_param"]["max_steps"], 0)
        self.assertEqual(nodes[story]["next"], ["AutoBattleClarityRetryFailed", "AutoBattleStart"])
        self.assertEqual(nodes[story]["on_error"], ["AutoBattleResumeFailed"])
        self.assertEqual(nodes["AutoBattleStart"]["custom_recognition"], "manual_two_city_business_fight_active")
        for name in [*trigger["on_error"], *last["on_error"], "AutoBattleClarityDisabledStop", last["next"][0]]:
            self.assertEqual(nodes[name]["custom_action"], "combat_task_failed")
            self.assertIn("Node.Action.Failed", nodes[name]["focus"])

    def test_enabled_clarity_prompt_uses_the_same_recovery_gate_across_tasks(self):
        for path, prefix in (("combat/battle_autoplay", "AutoBattle"), ("combat/security_agency", "SecurityAgency"),
                             ("mainline/mainline_advance", "Mainline"), ("daily/event_stage_farm", "EventStageFarm")):
            nodes = read("base/pipeline/" + path)
            check = nodes[prefix + "ClarityRecovery"]
            self.assertIn("澄明度不足", check["expected"])
            self.assertIn("请选择恢复方式", check["expected"])
            self.assertEqual(check["custom_action"], "clarity_recovery_action")
            self.assertEqual(check["custom_action_param"]["huashi_use_limit"], 0)
            self.assertNotIn(prefix + "ClarityLowPromptConfirm", nodes)
