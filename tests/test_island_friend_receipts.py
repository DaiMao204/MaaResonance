"""The #99 coin overlap and a friend's victory without a stability line."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import island_plan_action as action


def field(text, x, y, w, h, score=.998):
    return dict(text=text, box=[x, y, w, h], score=score)


def battle(frames, *, own=False):
    """Run the settlement loop with successive (center OCR, next-button OCR) pairs."""
    stream = iter(["formation", *frames, "home"])
    state = action._IslandExecState()

    def read(_, frame, node, roi, **kwargs):
        if "FormBtn" in node:
            return [field("开始作战", 1140, 342, 100, 35)]
        if "FormCost" in node:
            return [field("-0", 1195, 431, 10, 10)]
        if "SettleCenter" in node:
            assert kwargs.get("include_score")
            return frame[0]
        if "SettleRight" in node:
            return frame[1]
        if node.endswith("Stability"):
            return [field("0", 60, 340, 370, 50, .22)]
        return []

    with (
        patch.object(action, "safe_screencap", side_effect=lambda _: next(stream)),
        patch.object(action, "sleep_with_stop", return_value=True),
        patch.object(action, "ocr_roi", side_effect=read),
        patch.object(action, "_is_on_island_main", side_effect=lambda _, f, tag: f == "home"),
        patch.object(action, "tap_point", return_value=True) as taps,
        patch.object(action.BattleAutoplayLoopAction, "run", return_value=True),
    ):
        result = action._run_zero_cost_monster_battle(None, "Replay", state=state, is_friend_island=not own)
    assert result == (True, "ok"), result
    assert state.own_stability_after is None
    return state.battle_rewards, [call.args[1] for call in taps.call_args_list]


class IslandReceiptsTest(unittest.TestCase):
    def test_overlapping_icon_needs_a_real_gap_and_matching_full_amount(self):
        # Use the independent former PC fixture with its six-digit amount.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with np.load(Path(__file__).parent / "fixtures/numeric_ocr/island_revenue_pc.npz") as data:
            frame[610:705, 600:1260] = data["footer"]
        rows = [field("当前收益", 681, 630, 87, 28), field("396664", 970, 626, 98, 25),
                field("（税后分成）", 994, 650, 78, 21), field("收钱", 1146, 633, 46, 27)]
        icon = [field("3", 956, 633, 19, 13, .08)]
        split = [field("x", 956, 633, 14, 13, .12), field("1", 968, 636, 5, 5, .25)]
        for pixels in (frame, frame.repeat(2, 0).repeat(2, 1)):
            for parts in (icon, split):
                for answer, expected in (([rows[1]], 396664), ([], None), ([dict(rows[1], text="96664")], None)):
                    with patch.object(action, "_spending_ocr", return_value=answer) as reread:
                        self.assertEqual(action._reread_ops_revenue(None, pixels, "", rows + parts), expected)
                        self.assertEqual(reread.call_args.args[-1], (970, 621, 112, 33))
        covered = frame.copy()
        covered[632:649, 972:981] = (5, 177, 220)
        for image, parts in ((covered, icon), (frame, [dict(icon[0], score=.5)]),
                             (frame, [dict(icon[0], box=[956, 628, 19, 22])]),
                             (frame, [dict(icon[0], box=[962, 633, 15, 13])]),
                             (frame, [split[0], dict(split[1], box=[973, 636, 5, 5])]),
                             (frame, split + icon), (frame, [dict(icon[0], text="12")])):
            with patch.object(action, "_spending_ocr") as reread:
                self.assertIsNone(action._reread_ops_revenue(None, image, "", rows + parts))
                reread.assert_not_called()

    def test_friend_only_two_matching_complete_frames_and_one_next(self):
        labels = [field("作战胜利", 83, 424, 216, 58), field("MVP", 96, 493, 54, 22)]
        button = [field("下一步", 1153, 652, 53, 21)]
        coins, shells, tickets = (field("14008", 772, 501, 46, 17), field("15", 904, 502, 20, 15),
                                 field("450", 998, 501, 31, 17))
        good = labels + [coins, shells, tickets]
        confirmed = [dict(coins=14008, shells=15, tickets=450)]
        frames = [(labels, button), (good, []), (good, button)]
        self.assertEqual(battle(frames), (confirmed, ["ReplayStartBattle", "ReplaySettleNext2"]))
        self.assertFalse(battle(frames, own=True)[0])
        for bad in (good[1:], good[:-1], good + [coins], good + [field("1", 751, 501, 6, 17)],
                    labels + [dict(coins, score=.88), shells, tickets],
                    labels + [dict(coins, text="1400"), shells, tickets],
                    labels + [coins, dict(shells, box=[816, 501, 20, 15]), tickets],
                    labels + [coins, shells, dict(tickets, text=".450")],
                    labels + [coins, shells, dict(tickets, score=None)]):
            with self.subTest(bad=bad):
                rewards, taps = battle([(good, button), (bad, button)] * 3)
                self.assertEqual(rewards, [])
                self.assertEqual(taps, ["ReplayStartBattle", "ReplaySettleNext5"])

    def test_friend_drops_need_two_complete_frames_after_weak_or_changing_numbers(self):
        labels = [field("作战胜利", 83, 424, 216, 58), field("MVP", 96, 493, 54, 22)]
        button = [field("下一步", 1153, 652, 53, 21)]
        for x in (997, 998):
            items = [field("16935", 772, 501, 46, 17), field("15", 904, 502, 20, 15)]
            good = labels + items + [field("450", x, 501, 31, 17)]
            weak = labels + items + [field("490", x, 501, 31, 17, .835)]
            wrong = labels + items + [field("490", x, 501, 31, 17)]
            for slow in ([labels, weak], [labels, weak, wrong, weak], [labels, good, wrong]):
                rewards, taps = battle([(frame, button) for frame in [*slow, good, good]])
                self.assertEqual(rewards, [dict(coins=16935, shells=15, tickets=450)])
                self.assertEqual(taps, ["ReplayStartBattle", f"ReplaySettleNext{len(slow)+1}"])
            for unstable in ([weak] * 6, [good, wrong] * 3, [labels] * 5 + [good]):
                rewards, taps = battle([(frame, button) for frame in unstable + [good, good]])
                self.assertEqual(rewards, [])
                self.assertEqual(taps, ["ReplayStartBattle", "ReplaySettleNext5"])
            # Two complete reads do not license a tap at an old position.
            self.assertEqual(battle([(labels, button), (good, button), (good, [])]),
                             ([], ["ReplayStartBattle"]))

    def test_incomplete_battle_summary_never_invents_the_missing_amount(self):
        reward = dict(coins=13200, tickets=450, shells=15)
        receipt = action.IslandRunReceipt(friend_monsters_helped=2, battle_rewards=[reward])
        self.assertEqual(receipt.battle_reward_summary(),
                         "铁盟币 +13,200 · 资材券 +450 · 贝币 +15（共 2 场，1 场未完整核实）")
        receipt.battle_rewards = []
        self.assertIn("2 场未完整核实", receipt.battle_reward_summary())
        self.assertEqual(action.IslandRunReceipt().battle_reward_summary(), "")
