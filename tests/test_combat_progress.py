"""Regression cases for stalled battle reports and incomplete assault reward pages."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import coop_assault_action as coop, guarded_click_action as guard


PIPE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/combat/battle_autoplay.json"


class SettlementProgressTest(unittest.TestCase):
    def setUp(self):
        self.nodes = json.loads(PIPE.read_text(encoding="utf8"))
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(cached_image=self.frame)))
        self.argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=1), box=[1155, 590, 44, 40],
                                    reco_detail=SimpleNamespace(raw_image=None))
        self.action = guard.GuardedClickAction()
        self.tap = self.enterContext(patch.object(guard, "run_guarded_click", return_value=True))
        self.enterContext(patch.dict(guard._SETTLEMENTS, clear=True))

    def step(self, suffix):
        self.argv.node_name = "AutoBattleSettle" + suffix
        self.argv.custom_action_param = self.nodes[self.argv.node_name]["custom_action_param"]
        return self.action.run(self.ctx, self.argv)

    def test_same_report_seen_by_both_recognizers_has_one_tap(self):
        self.assertTrue(self.step("NextTapByTemplate"))
        self.frame[580:630, 1150:1250] = 255  # small button animation
        self.assertTrue(self.step("NextTapByOcr"))
        self.assertTrue(self.step("NextTapByTemplate"))
        self.assertFalse(self.step("NextTapByOcr"))
        self.tap.assert_called_once()
        self.argv.task_detail.task_id += 1
        self.assertTrue(self.step("NextTapByTemplate"))
        self.assertEqual(self.tap.call_count, 2)

    def test_mission_can_interrupt_report_and_resume_without_resetting_budget(self):
        self.argv.reco_detail.raw_image = self.frame.copy()
        with patch.object(guard.time, "monotonic", side_effect=[0, 3, 7, 50]):
            self.assertTrue(self.step("NextTapByTemplate"))
            self.argv.reco_detail.raw_image[120:520] = 150
            self.assertTrue(self.step("MissionTap"))
            self.argv.reco_detail.raw_image[120:520] = 0
            self.assertTrue(self.step("NextTapByOcr"))
            self.argv.reco_detail.raw_image[120:520] = 100
            self.assertFalse(self.step("NextTapByTemplate"))
        self.assertEqual(self.tap.call_count, 3)

    def test_missing_frame_and_unbounded_page_changes_fail_closed(self):
        self.ctx.tasker.controller.cached_image = None
        self.assertFalse(self.step("NextTapByTemplate"))
        self.tap.assert_not_called()
        self.argv.reco_detail.raw_image = self.frame
        for i in range(9):
            self.frame.fill((i % 2) * 90)
            self.assertEqual(self.step("NextTapByOcr"), i < 8)
        self.assertEqual(self.tap.call_count, 8)


class CoopRewardProgressTest(unittest.TestCase):
    def replay(self, fault=""):
        tabs = [dict(text=name, box=[x - 40, 627, 80, 29], score=.99)
                for name, x in zip(("莉耶芙", "玛丽·苏", "玛丽·安"), (403, 639, 874))]
        args = SimpleNamespace(node_name="CoopAssaultMapFinish", task_detail=SimpleNamespace(task_id=10),
                               custom_action_param={"claim_rewards": True})
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        visits, claims = [], []
        tab_reads = 0

        def tap(_ctx, name, point):
            if "Tab" in name:
                visits.append(point[0])
            if "TapClaim" in name:
                claims.append(point)
            return True

        def read(_ctx, _img, name, _roi):
            nonlocal tab_reads
            if "RewardBtn" in name:
                return [dict(text="攻坚战果", center_x=1168, center_y=668)]
            if "Check" in name:
                return [] if fault == "lost" and visits else [dict(text="BOSS血量降低至")]
            if "Tabs" in name:
                tab_reads += 1
                if fault == "partial" or (fault == "loading" and tab_reads == 1):
                    return tabs[:1]
                if fault == "duplicate":
                    return [tabs[0], tabs[1], tabs[1]]
                return tabs
            if fault == "empty":
                return []
            if fault == "decoration":
                return [dict(text="ASSAULT REPORT")]
            if visits[-1] == 874 and (not claims or fault == "unchanged"):
                return [dict(text="领取奖励", box=[1100, 121, 92, 28], score=.99)]
            return [dict(text="暂未达成" if visits[-1] == 403 else "已领取", score=.99)]

        with (
            patch.dict(coop._COOP_STATE_BY_TASK, clear=True),
            patch.object(coop, "safe_screencap", return_value=object()),
            patch.object(coop, "sleep_with_stop", return_value=True),
            patch.object(coop, "tap_point", side_effect=tap),
            patch.object(coop, "ocr_roi", side_effect=read),
            patch.object(coop, "return_to_lobby", return_value=True),
            patch.object(coop, "dismiss_reward_popup_if_present", return_value=True),
        ):
            result = coop.CoopAssaultClaimAndFinishAction().run(ctx, args)
            self.assertEqual(result.success, coop._task_state(ctx, args)["done"])
            return result.success, visits, claims

    def test_all_tabs_must_be_read_and_final_claim_verified(self):
        for fault in ("", "loading"):
            self.assertEqual(self.replay(fault), (True, [403, 639, 874], [(1146, 135)]))
        for fault in ("partial", "duplicate", "empty", "decoration", "lost", "unchanged"):
            with self.subTest(fault=fault):
                success, visits, claims = self.replay(fault)
                self.assertFalse(success)
                self.assertEqual(len(claims), int(fault == "unchanged"))
