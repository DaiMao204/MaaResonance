"""Replay the missed zero and the late formation cost in the island run."""
import unittest
from contextlib import ExitStack
from pathlib import Path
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
    # PC #58 and both #63 OpsFooter calls. The preceding "3" belongs
    # to a much smaller box, not to the reliable amount at its right.
    pc_footer = [
        dict(text="当前收益", box=[681, 630, 87, 28], score=.9999),
        dict(text="3", box=[955, 633, 15, 13], score=.110073),
        dict(text="396664", box=[971, 627, 99, 25], score=.998686),
        dict(text="（税后分成）", box=[994, 650, 78, 21], score=.913),
        dict(text="收钱", box=[1146, 633, 46, 27], score=.9999),
    ]

    def setUp(self):
        self.pc = np.zeros((720, 1280, 3), dtype=np.uint8)
        path = Path(__file__).parent / "fixtures/numeric_ocr/island_revenue_pc.npz"
        with np.load(path, allow_pickle=False) as crop:
            self.pc[610:705, 600:1260] = crop["footer"]

    def test_small_box_must_contain_the_coin_not_a_leading_digit(self):
        self.assertTrue(action._ops_coin_visible(self.pc, 962))
        self.assertTrue(action._ops_coin_visible(self.pc.repeat(2, 0).repeat(2, 1), 962))
        for replacement in (0, (22, 187, 237), self.pc[630:651, 975:996]):
            frame = self.pc.copy()
            frame[630:651, 952:973] = replacement
            with patch.object(action, "_spending_ocr") as probe:
                self.assertIsNone(action._reread_ops_revenue(None, frame, "", self.pc_footer))
                probe.assert_not_called()

    def test_coin_like_box_needs_independent_same_frame_amount_and_separate_receipt(self):
        # Actual #63 native OCR of the narrow area (971, 621, 111, 33).
        amount = dict(text="396664", box=[972, 626, 101, 25], score=.999049)
        for reread, after, delta, expected in (
            ([], [], 396664, None),
            ([dict(amount, score=.3)], [], 396664, None),
            ([dict(amount, text="39666")], [], 396664, None),
            ([dict(amount, box=[904, 627, 99, 25])], [], 396664, None),
            ([amount, dict(amount, text="3")], [], 396664, None),
            ([amount], [], 0, 0),
            ([amount], self.pc_footer, 0, 0),
            ([amount], FOOTER, 396663, 0),
            ([amount], FOOTER, 396664, 396664),
            ([amount], [dict(text="当前收益0", score=.99)], 0, 396664),
        ):
            with self.subTest(reread=reread, after=after, delta=delta), ExitStack() as stack:
                frame = self.pc
                probes = []

                def ocr(_, image, name, roi, **kwargs):
                    if name == "OpsRevenueDigits":
                        self.assertIs(image, frame)
                        self.assertTrue(kwargs["include_score"])
                        probes.append(roi)
                        return reread
                    return {"OpsFooter": self.pc_footer, "OpsAfterFoot": after}.get(name, [])

                for name, result in (
                    ("poll_screen", (frame, True, False)), ("safe_screencap", footer_frame()),
                    ("_ensure_on_island_main", True), ("sleep_with_stop", True),
                    ("dismiss_reward_popup_if_present", True),
                    ("_read_investment", {"cards": [], "live_coins": 800000 + delta}),
                ):
                    stack.enter_context(patch.object(action, name, return_value=result))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=ocr))
                tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                state = action._IslandExecState()
                action._scan_and_maybe_claim_ops(None, "", claim_revenue=True, drawer_coins=800000, state=state)
                self.assertEqual(probes, [(971, 621, 111, 33)])
                self.assertEqual([c.args[2] for c in tap.call_args_list if c.args[1] == "ClaimRev"],
                                 [] if expected is None else [(1169, 646)])
                self.assertEqual(state.revenue_claimed_coins, expected or 0)

    def test_unknown_amount_or_possible_leading_digit_never_gets_trimmed(self):
        label, tiny, amount, tax, claim = self.pc_footer
        for rows in (
            # #53 PC had only two fragments. Neither establishes a positive amount.
            [label, dict(text="1", box=[1034, 633, 9, 7], score=.112),
             dict(text="-", box=[1057, 634, 8, 10], score=.241), tax, claim],
            [label, dict(tiny, score=.8), amount, tax, claim],
            [label, dict(tiny, box=[955, 627, 15, 25]), amount, tax, claim],
            [label, dict(tiny, box=[962, 633, 15, 13]), amount, tax, claim],
            [label, tiny, dict(amount, score=.2), tax, claim],
            [label, tiny, amount, tax, dict(claim, score=.3)],
            [label, tiny, amount, tax, claim, dict(amount, text="12")],
            [label, tiny, amount, claim],
        ):
            with self.subTest(rows=rows), patch.object(action, "_spending_ocr") as probe:
                self.assertIsNone(action._reread_ops_revenue(None, self.pc, "", rows))
                probe.assert_not_called()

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
