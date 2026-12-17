"""Replay the missed zero and the late formation cost in the island run."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.planning.island_scanner import has_visible_island_zero_revenue
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import island_plan_action as action


# 16:10:51. Actual OCR boxes and gold pixels from the 1280×720 footer crop (1025, 631).
FOOTER = [
    {"text": "当前收益", "score": 1., "box": [681, 630, 85, 28]},
    {"text": "（税后分成）", "score": .921, "box": [994, 650, 78, 21]},
    {"text": "收钱", "score": 1., "box": [1146, 633, 46, 27]},
]
GOLD = (
    "...................................####......",
    "........#..........#.............########....",
    ".........############............###..####...",
    ".....###...........##.#.........###....####..",
    "......#...............#........####.....###..",
    ".....##...###..##....#.........###.......##..",
    ".....#...##.....##....#........###.......##..",
    "....#########..######.#........##........##..",
    "....#########.########.........##........##..",
    ".....##....#####.....#.........##........##..",
    ".....##......##......#.........##........##..",
    "......#....#####.....#.........##........##..",
    "......#.#####..####..#.........##........##..",
    ".....................#.........###.......##..",
    "...............................###.......##..",
    ".................###............###.....###..",
    ".................###............###....###...",
    ".................................########....",
    ".................................########....",
)


def footer_frame():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[631:650, 1025:1070][np.array([list(row) for row in GOLD]) == "#"] = (22, 187, 237)
    return frame


class IslandFooterRecoveryTests(unittest.TestCase):
    def test_zero_and_missing_amount_skip_collection_with_distinct_reports(self):
        for frame, expected in ((footer_frame(), 0), (np.zeros_like(footer_frame()), None)):
            with self.subTest(amount=expected), ExitStack() as stack:
                stack.enter_context(patch.object(action, "poll_screen", return_value=(frame, True, False)))
                stack.enter_context(patch.object(action, "_ensure_on_island_main", return_value=True))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=lambda _, f, n, *a, **kw:
                                                 FOOTER if n == "OpsFooter" else []))
                tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                state = action._IslandExecState()
                ops, _ = action._scan_and_maybe_claim_ops(None, "", claim_revenue=True, state=state)
                self.assertEqual(ops.get("pending_revenue_coins"), expected)
                self.assertIn("未读" if expected is None else "为 0", state.skipped[0].detail)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["OpenOps", "TapInvestTab"])
                self.assertEqual(state.revenue_claimed_coins, 0)

    def test_requires_coin_separate_closed_zero_and_reliable_footer(self):
        frame = footer_frame()
        self.assertTrue(has_visible_island_zero_revenue(frame, FOOTER))
        self.assertTrue(has_visible_island_zero_revenue(frame.repeat(2, axis=0).repeat(2, axis=1), FOOTER))
        for rows in (FOOTER[1:], [*FOOTER, {"text": "10", "score": .3}],
                     [*FOOTER, {"text": "9", "score": .99}],
                     [dict(FOOTER[0], score=.3), *FOOTER[1:]],
                     [dict(FOOTER[0], box=[10, 10, 20, 20]), *FOOTER[1:]]):
            with self.subTest(rows=rows):
                self.assertFalse(has_visible_island_zero_revenue(frame, rows))
        for region, color in (
            (np.s_[630:651, 1025:1050], 0),  # no coin
            (np.s_[630:651, 1053:1070], 0),  # no digit
            (np.s_[640:643, 1054:1060], 0),  # broken outline
            (np.s_[639:642, 1056:1067], (22, 187, 237)),  # eight
            (np.s_[632:648, 1010:1013], (22, 187, 237)),  # preceding digit
        ):
            with self.subTest(region=region):
                changed = frame.copy()
                changed[region] = color
                self.assertFalse(has_visible_island_zero_revenue(changed, FOOTER))

    def test_one_fresh_quote_on_empty_formation_only(self):
        # 16:13:17. Formation was visible on the first frame, but the cost ROI was empty.
        form = [{"text": "开始"}, {"text": "作战"}, {"text": "START BATTLE"}]
        free = [{"text": "-0", "score": .99}]
        paid = [{"text": "-20", "score": .99}]
        for frames, allowed in (
            ([(form, []), (form, free)], True),
            ([([], []), (form, []), (form, free)], True),
            ([(form, []), (form, [])], False),
            ([(form, []), ([], free)], False),
            ([(form, []), (form, paid)], False),
            ([(form, paid)], False),
            ([(form, [{"text": "-0", "score": .3}])], False),
            ([(form, [*free, *paid])], False),
        ):
            with self.subTest(frames=frames), ExitStack() as stack:
                capture = stack.enter_context(patch.object(action, "safe_screencap", side_effect=frames))
                stack.enter_context(patch.object(action, "sleep_with_stop", return_value=True))
                stack.enter_context(patch.object(action, "_ensure_on_island_main", return_value=True))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=lambda _, f, n, *a, **kw:
                                                 f[0] if "ChkForm" in n else f[1]))
                tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                battle = stack.enter_context(patch.object(action, "_run_zero_cost_monster_battle",
                                                         return_value=(True, "ok")))
                entered, won, _ = action._try_enter_and_fight_monster(
                    None, "", [(189, 366)], is_friend_island=False, max_tries=1)
                self.assertEqual((entered, won), (allowed, allowed))
                self.assertEqual(capture.call_count, len(frames))
                self.assertEqual(battle.call_count, int(allowed))
                self.assertEqual([c.args[1] for c in tap.call_args_list],
                                 ["TapM0"] if allowed else ["TapM0", "PaidBack0"])
