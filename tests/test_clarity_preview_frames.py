"""PC missed glyphs and MuMu preview frames. No device or input service."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_auto_battle_clarity import entry, recovery, restore_case


def case(pc, current, glyph):
    picker, popup, receipt = restore_case(pc)
    picker[1] = dict(picker[1], text=f"{current}/{366 if pc else 318}")
    popup[1] = dict(popup[1], text=str(current + 40))
    popup.pop(0)
    if glyph is not None:
        popup.insert(0, dict(text=glyph, box=[491, 383, 12, 16], score=.076))
    return picker, popup, [receipt]


def read_current(text, score=.998):
    return SimpleNamespace(all_results=[entry(str(text), 390, 345, score)])


def observe(picker, popup, after, *, context, image, route="EventStageFarm"):
    args = SimpleNamespace(task_detail=SimpleNamespace(task_id=104), node_name=route + "ClarityRecovery",
                           custom_action_param={"lollipop_use_limit": 1})
    with (
        redirect_stdout(StringIO()),
        patch.object(recovery, "_CLARITY_USED_BY_TASK", {}),
        patch.object(recovery, "_PENDING_RECOVERY_TASKS", set()),
        patch.object(recovery, "_EXHAUSTED_TASKS", set()),
        patch.object(recovery, "safe_screencap", side_effect=[object(), image, *[object() for _ in after]]),
        patch.object(recovery, "ocr_roi", side_effect=[picker, popup, *after]),
        patch.object(recovery, "sleep_with_stop", return_value=True),
        patch.object(recovery, "tap_point", return_value=True) as tap,
    ):
        action = recovery.ClarityRecoveryAction()
        success = action.run(context, args)
        uses = recovery.confirmed_clarity_uses(104)
        if uses is None:
            assert not action.run(context, args)
        return success, uses, [call.args[1].split("Recovery")[-1] for call in tap.call_args_list]


class ClarityPreviewFramesTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.image[379:403, 489:505] = 255
        self.ctx = SimpleNamespace(run_recognition=Mock(return_value=read_current(6)))
        self.accept = (True, 1, ["Card0", "Confirm0"])
        self.cancel = (False, 0, ["Card0", "AbortCancel0"])

    def test_single_weak_glyph_or_missed_box_require_an_independent_current_read(self):
        for pc, value in ((True, 6), (False, 12), (True, 0), (False, 123)):
            for glyph in ("?", "？", "B", None):
                for route in ("EventStageFarm", "AutoBattle", "SecurityAgency", "Mainline"):
                    with self.subTest(pc=pc, current=value, glyph=glyph, route=route):
                        picker, popup, receipt = case(pc, value, glyph)
                        self.ctx.run_recognition = Mock(return_value=read_current(value))
                        self.assertIsNone(recovery.read_clarity_preview(popup, 40).value)
                        self.assertEqual(observe(picker, popup, [receipt], context=self.ctx,
                                                image=self.image, route=route), self.accept)
                        self.ctx.run_recognition.assert_called_once()

    def test_never_infer_from_dose_and_total_or_replace_conflicting_digits(self):
        for pc in (False, True):
            for glyph in ("?", None):
                picker, popup, receipt = case(pc, 6, glyph)
                for bad in (read_current(5), read_current(6, .94), read_current("06"),
                            SimpleNamespace(all_results=[]),
                            SimpleNamespace(all_results=[entry("6", 390, 345), entry("7", 412, 345)])):
                    self.ctx.run_recognition = Mock(return_value=bad)
                    self.assertEqual(observe(picker, popup, [receipt], context=self.ctx, image=self.image), self.cancel)
                self.ctx.run_recognition = Mock(return_value=read_current(6))
                for pixels in (object(), np.zeros_like(self.image), np.roll(self.image, 48, axis=1)):
                    self.assertEqual(observe(picker, popup, [receipt], context=self.ctx, image=pixels), self.cancel)
                for patch_fields in ({"score": .89}, {"text": "5/366"}, {"score": None}):
                    gauge = [picker[0], dict(picker[1], **patch_fields), picker[2]]
                    self.assertEqual(observe(gauge, popup, [receipt], context=self.ctx, image=self.image), self.cancel)
                for extra in (entry("5", 497, 390, .08), entry("5", 497, 390),
                              entry("6?", 497, 390, .04), entry("?", 497, 390, .96),
                              entry("?", 497, 390, None), entry("?", 497, 390, .08, w=12) if glyph else
                              entry("?", 431, 390, .08), entry("1", 776, 390, .22), entry("?", 785, 390, .1)):
                    self.assertEqual(observe(picker, popup + [extra], [receipt],
                                             context=self.ctx, image=self.image), self.cancel)
                if glyph:
                    self.assertEqual(observe(picker, popup + [entry("6", 497, 390)], [receipt],
                                             context=self.ctx, image=self.image), self.cancel)

    def test_recovery_requires_the_two_labels_stock_item_dose_single_selector_and_total(self):
        for pc in (False, True):
            picker, popup, receipt = case(pc, 6, "?")
            for text, change in (
                ("46", dict(text="47")), ("46", dict(score=.76)),
                ("使用后恢复40点澄明度", dict(text="使用后恢复80点澄明度")),
                ("使用后恢复40点澄明度", dict(score=None)),
                ("1/10", dict(text="2/10")), ("1/10", dict(score=.25)),
                ("仙人掌能量棒棒糖", dict(text="仙人掌跳跳卷")),
                ("持有数量", dict(text="持有数量：66")),
                ("当前澄明度", dict(score=.27)), ("补充后澄明度", dict(score=.27)),
            ):
                with self.subTest(pc=pc, field=text):
                    damaged = [dict(e, **change) if text in e["text"] else e for e in popup]
                    self.assertNotEqual(damaged, popup)
                    self.assertEqual(observe(picker, damaged, [receipt], context=self.ctx, image=self.image),
                                     self.cancel)

    def test_local_read_is_never_a_receipt_and_does_not_rearm_submission(self):
        picker, popup, _ = case(True, 6, None)
        self.assertEqual(observe(picker, popup, [[], [], []], context=self.ctx, image=self.image),
                         (False, None, ["Card0", "Confirm0"]))
