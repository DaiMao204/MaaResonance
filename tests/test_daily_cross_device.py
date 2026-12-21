"""Replay reduced 720p OCR evidence for the PC and MuMu daily actions.

Supply slot positions are from the local final39 locked grid. Claimed,
claimable and clipped overlay frames model the transitions in the report.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily
    from agent.utils import mall_nav


def label(text, x, y, score=.99):
    return {"text": text, "center_x": x, "center_y": y, "score": score}


def context():
    return SimpleNamespace(tasker=SimpleNamespace(stopping=False))


class MailReplayTest(unittest.TestCase):
    def replay(self, frames):
        pending = [label("未领取", 1129, 140)]
        claimed = [label("已领取", 1129, y) for y in (140, 280, 417, 559)]
        list_reads = []

        def ocr(_ctx, frame, tag, roi):
            if roi == daily.REWARD_POPUP_TITLE_ROI and frame in ("clipped", "hint"):
                return [label("获得物" if frame == "clipped" else "获", 641, 106)]
            if roi == daily.REWARD_POPUP_HINT_ROI and frame == "hint":
                return [label("触碰空白", 617, 686), label("区域退出", 674, 686)]
            if roi == daily.MAIL_BOTTOM_ROI:
                list_reads.append(frame)
                return [label("删除已读", 801, 668), label("一键领取", 1066, 668)]
            if roi == daily.MAIL_STATUS_ROI:
                return pending if frame == "pending" else claimed[:2] if frame == "partial" else claimed
            return []

        screens = iter(["pending", *frames])
        with (
            patch.object(daily, "_open_drawer", return_value=(object(), [])),
            patch.object(daily, "drawer_mail_badge", return_value=True),
            patch.object(daily, "safe_screencap", side_effect=lambda _: next(screens, frames[-1])),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "sleep_with_stop", return_value=True),
            patch.object(daily, "_tap_point", return_value=True) as tap,
            patch.object(daily, "_return_to_lobby", return_value=True),
        ):
            result = daily.DailyRoutineMailAction().run(context(), SimpleNamespace(node_name="Mail"))
        self.assertEqual([c.args[2] for c in tap.call_args_list if "ClaimAll" in c.args[1]], [(1066, 668)])
        self.assertTrue({"clipped", "hint"}.isdisjoint(list_reads))
        return result.success, [c.args[2] for c in tap.call_args_list[2:]]

    def test_partial_title_requires_fresh_uncovered_rows_on_both_devices(self):
        for overlay in ("clipped", "hint"):
            with self.subTest(overlay=overlay):
                self.assertEqual(self.replay([overlay, "partial", "claimed"]), (True, [(640, 120)]))
                self.assertEqual(self.replay([overlay, "pending"]), (False, [(640, 120)]))
                self.assertEqual(self.replay([overlay, "partial"]), (False, [(640, 120)]))
                self.assertEqual(self.replay([overlay]), (False, [(640, 120)] * 2))


class SupplyReplayTest(unittest.TestCase):
    coordinates = [(1222, 334), (530, 434), (878, 434), (1223, 434), (530, 531), (879, 531), (1222, 530)]

    def test_tab_moves_reverses_and_joins_only_adjacent_fragments(self):
        def read(_ctx, frame, name, roi, *, include_score):
            self.assertTrue(include_score)
            if frame == 4 and roi == mall_nav.MALL_WIDE_BAR_ROI:
                return [label("无垠", 1080, 36), label("补给", 1118, 38)]
            return [label("无垠", 352, 36), label("补给", 669, 38),
                    label("无垠补给", 798, 36, .1), label("特惠礼包无垠补给", 740, 36)]

        with (
            patch.object(mall_nav, "safe_screencap", side_effect=range(6)),
            patch.object(mall_nav, "ocr_roi", side_effect=read),
            patch.object(mall_nav, "sleep_with_stop", return_value=True),
            patch.object(mall_nav, "swipe_points", return_value=True) as swipe,
            patch.object(mall_nav, "tap_point", return_value=True) as tap,
        ):
            self.assertTrue(mall_nav.select_mall_tab(context(), "Supply", ("无垠补给",))[0])
        self.assertEqual(tap.call_args.args[2], (1099, 37))
        self.assertEqual(swipe.call_args_list[0].args[2], swipe.call_args_list[-1].args[3])
        self.assertEqual(swipe.call_args_list[0].args[3], swipe.call_args_list[-1].args[2])

    def replay(self, states, *, scale=1, found=True):
        current = iter(states)
        frame = np.zeros((720 * scale, 1280 * scale, 3), dtype=np.uint8)
        frame[405*scale:455*scale, 845*scale:910*scale] = (35, 155, 240)
        state = None

        def capture(_ctx):
            nonlocal state
            state = next(current, states[-1])
            return frame

        def ocr(_ctx, image, tag, roi):
            if roi == daily.MALL_WIDE_BAR_ROI and states[0] == "absent":
                return [label("特惠礼包", 636, 38), label("限定服装", 782, 38), label("外观车间", 926, 38)]
            if roi == daily.REWARD_POPUP_TITLE_ROI and state == "receipt":
                return [label("获得物", 644, 109)]
            if roi == daily.ETERNAL_SUPPLY_HEADER_ROI and state != "wrong":
                return [label("THE ETERNAL SUPPLY PACK", 977, 138), label("无垠补给礼包7日", 981, 190)]
            if roi in (daily.ETERNAL_SUPPLY_GRID_ROI, daily.ETERNAL_SUPPLY_STATUS_ROI):
                if state == "blank":
                    return []
                grid = [label("未解锁", x, y) for x, y in self.coordinates]
                if state == "claim":
                    grid[2] = label("领取", 878, 434)
                elif state == "claimed":
                    grid[2] = label("已领取", 878, 434)
                elif state == "partial":
                    grid[2] = grid[0]
                return grid + [label("领取", 1120, 617)]
            return []

        with (
            patch.object(daily, "open_mall_from_lobby", return_value=(True, "")),
            patch.object(daily, "select_mall_tab", return_value=(found, frame, None)),
            patch.object(daily, "safe_screencap", side_effect=capture),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "sleep_with_stop", return_value=True),
            patch.object(daily, "_tap_point", return_value=True) as tap,
            patch.object(daily, "_return_to_lobby", return_value=True),
            patch("builtins.print") as log,
        ):
            result = daily.DailyRoutineEternalSupplyAction().run(context(), SimpleNamespace(node_name="Supply"))
        return result.success, [c.args[2] for c in tap.call_args_list], str(log.call_args_list)

    def test_no_entitlement_claimed_missing_and_unreadable_are_distinct(self):
        for status, success, marker in (("locked", True, "未解锁"), ("claimed", True, "均已领取"),
                                        ("wrong", False, "未确认"), ("missing", False, "入口"),
                                        ("partial", False, "未读清"), ("blank", False, "未读清")):
            ok, taps, log = self.replay([status], found=status != "missing")
            self.assertEqual((ok, taps), (success, []))
            self.assertIn(marker, log)
            self.assertNotIn("跳过", log)

    def test_pc_has_no_slot_and_mumu_tab_can_need_a_second_tap(self):
        ok, taps, log = self.replay(["absent"], found=False)
        self.assertTrue(ok)
        self.assertEqual(taps, [])
        self.assertIn("没有补给入口", log)
        self.assertIn("无法判断购买状态", log)
        for middle in [label("限定服装", 928, 38), label("限定服装", 782, 38, .15)]:
            self.assertFalse(daily.supply_tab_absent([label("特惠礼包", 636, 38), middle,
                                                       label("外观车间", int(middle["center_x"]) + 144, 38)]))
        ok, taps, log = self.replay(["wrong"] * 4 + ["locked"])
        self.assertTrue(ok)
        self.assertEqual(taps, [])
        self.assertIn("未解锁", log)

    def test_verify_original_day_and_never_repeat_or_tap_purchase(self):
        for scale in (1, 2):
            ok, taps, log = self.replay(["claim", "receipt", "claim", "claimed"], scale=scale)
            self.assertEqual((ok, taps), (True, [(878, 434), (640, 120)]))
            self.assertIn("核实本次领取 1 项", log)
            for after in ("claim", "locked", "partial", "blank", "wrong"):
                self.assertEqual(self.replay(["claim", after], scale=scale)[:2], (False, [(878, 434)]))
        image = np.full((720, 1280, 3), [35, 155, 240], dtype=np.uint8)
        for entries in ([label("领取", 878, 434, .4)], [label("领取", 878, 434), label("未解锁", 878, 434)],
                        [label("领取", 1120, 617)], [label("购买", 878, 434)], [label("领取", 760, 434)]):
            self.assertIsNone(daily.find_eternal_supply_claim_point(image, entries))
        self.assertIsNone(daily.find_eternal_supply_claim_point(None, [label("领取", 878, 434)]))
