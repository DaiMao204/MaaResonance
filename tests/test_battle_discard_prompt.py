"""Replay the build 47 MuMu redraw prompt without sending input."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import battle_autoplay_action as battle


def label(text, x, y, score=.99):
    return dict(text=text, center_x=x, center_y=y, score=score)


class BattleDiscardPromptTest(unittest.TestCase):
    def setUp(self):
        self.game = np.zeros((720, 1280, 3), np.uint8)
        self.modal = self.game.copy()
        self.modal[470:536, 20:630] = 78
        self.modal[470:536, 650:1260] = (223, 113, 57)
        # Actual OCR output from the packaged model on 1-AutoBattle-end.png.
        self.labels = [
            label("X", 293, 502, .22), label("取消", 348, 503),
            label("丢弃的同时，可以抽1张牌", 641, 383),
            label("是否丟弃所有手牌", 639, 333, .96),
            label("下次弃牌不再提示", 653, 585), label("确认", 982, 502),
        ]

    def test_dialog_requires_right_blue_and_left_grey_buttons(self):
        self.assertTrue(battle.has_discard_dialog_buttons(self.modal))
        for image in (None, self.game, self.modal[:, ::-1], self.modal[:, :, ::-1], self.modal[:500]):
            self.assertFalse(battle.has_discard_dialog_buttons(image))

    def test_confirmation_requires_exact_redraw_copy_and_layout(self):
        match = battle.is_discard_hand_dialog
        self.assertTrue(match(self.labels))
        self.assertTrue(match([*self.labels[:3], label("是否丢弃所有手牌？", 640, 334), *self.labels[4:]]))
        for extra in (label("消耗桦石", 697, 402, .1), label("购买", 682, 380), self.labels[-1]):
            self.assertFalse(match([*self.labels, extra]))
        for key, value in (("score", .45), ("score", None), ("score", True), ("center_y", 586),
                           ("center_x", 348), ("text", "支付")):
            self.assertFalse(match([*self.labels[:-1], dict(self.labels[-1], **{key: value})]))
        for idx in (1, 2, 3, 5):
            self.assertFalse(match(self.labels[:idx] + self.labels[idx+1:]))

    def test_build50_checkbox_caption_is_not_a_condition_for_current_discard(self):
        # The six MuMu frames read the footer as 下次弃牌不再提, score .994949.
        # The narrower capture ends before the checkbox and contains just four labels.
        x, y, width, height = battle.DISCARD_DIALOG_ROI
        self.assertGreater(x, 310)
        self.assertLess(y + height, 570)
        self.assertGreater(x + width, 1010)
        cropped = [label("取消", 348, 502), label("丢弃的同时，可以抽1张牌", 641, 382),
                   label("是否丢弃所有手牌", 639, 333, .933497), label("确认", 983, 501)]
        wide = [*self.labels[:4], label("下次弃牌不再提", 653, 585, .994949), self.labels[-1]]
        for entries in (wide, cropped):
            ok, taps, reads = self.replay([self.game, self.modal, self.modal, object()], labels=entries)
            self.assertEqual((ok, taps, reads), (True, [(1070, 560), (982, 503)], 1))
            self.assertFalse(battle.is_discard_hand_dialog(entries[:-1]))
            self.assertFalse(battle.is_discard_hand_dialog([*entries, label("消耗桦石", 651, 586, .2)]))
        self.assertFalse(battle.is_discard_hand_dialog([*cropped, label("下次弃牌不再提", 982, 503)]))

    def replay(self, frames, *, labels=None, discard=True, clicked=True, expired=False):
        clock = [100.]

        def sleep(_, seconds, **kwargs):
            clock[0] += 3 if expired else seconds
            return True

        def fight(_, image, node, **kwargs):
            if image is self.game:
                return True, False
            return False, True

        decision = dict(action="discard", point=(1070, 560), reason="fast_rush_stuck_discard") if discard else dict(action="wait")
        with (
            patch.object(battle, "_resolve_action_params", return_value={"prefer_native_auto": False}),
            patch.object(battle, "safe_screencap", side_effect=frames + [None]),
            patch.object(battle, "_check_fight_status", side_effect=fight),
            patch.object(battle, "decide_battle_action", return_value=decision),
            patch.object(battle, "_tap_point", return_value=clicked) as tap,
            patch.object(battle, "_drag_card") as drag,
            patch.object(battle, "ocr_roi", return_value=self.labels if labels is None else labels) as read,
            patch.object(battle, "sleep_with_stop", side_effect=sleep),
            patch.object(battle.time, "monotonic", side_effect=lambda: clock[0]),
        ):
            ok = battle.BattleAutoplayLoopAction().run(None, SimpleNamespace(node_name="AutoBattleStart"))
        drag.assert_not_called()
        return ok, [call.args[-2:] for call in tap.call_args_list], read.call_count

    def test_own_click_then_one_confirmation_even_if_dialog_lingers(self):
        result = self.replay([self.game, self.modal, self.modal, self.modal, object()])
        self.assertEqual(result, (True, [(1070, 560), (982, 503)], 1))

    def test_no_prompt_no_extra_ocr_or_input(self):
        self.assertEqual(self.replay([self.game, object()]), (True, [(1070, 560)], 0))
        self.assertEqual(self.replay([self.game, self.modal], discard=False), (True, [], 0))

    def test_failed_expired_or_unrelated_prompt_never_confirms(self):
        for kwargs in ({"clicked": False}, {"expired": True}, {"labels": [*self.labels, label("充值", 655, 400)]}):
            ok, taps, _ = self.replay([self.game, self.modal], **kwargs)
            self.assertFalse(ok)
            self.assertEqual(taps, [(1070, 560)])
