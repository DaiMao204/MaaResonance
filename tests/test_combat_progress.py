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
    def test_selected_tab_from_pc_and_mumu_reward_strips(self):
        # Only the six text-free BGR strips from each report frame are stored.
        with np.load(Path(__file__).parent / "fixtures" / "coop_reward_tabs.npz", allow_pickle=False) as samples:
            for device in ("pc", "adb"):
                for active in range(3):
                    image = np.zeros((720, 1280, 3), np.uint8)
                    for x, strips in zip((403, 639, 874), samples[f"{device}{active}"]):
                        for offset, strip in zip((-94, 72), strips):
                            image[629:671, x + offset:x + offset + 22] = strip
                    self.assertEqual(coop.selected_coop_reward_tab(image), active)
                    self.assertIsNone(coop.selected_coop_reward_tab(image[:, :, ::-1]))
                    second = (403, 639, 874)[(active + 1) % 3]
                    image[615:685, second - 105:second + 105] = (235, 140, 88)
                    self.assertIsNone(coop.selected_coop_reward_tab(image))

    def replay(self, fault=""):
        # Name and row boxes from the PC and MuMu report OCR. Simulate tab
        # backgrounds independently from click delivery and reward state.
        tabs = [dict(text=name, box=box, score=.99) for name, box in (
            ("莉耶芙", [371, 630, 63, 23]), ("玛丽·苏", [599, 628, 78, 26]), ("玛丽·安", [836, 629, 79, 25]),
        )]
        args = SimpleNamespace(node_name="CoopAssaultMapFinish", task_detail=SimpleNamespace(task_id=10),
                               custom_action_param={"claim_rewards": True})
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        visits, claims = [], []
        tab_reads = 0
        captures = 0
        current = 0

        def capture(_ctx):
            nonlocal current, captures
            captures += 1
            if visits and fault != "stuck" and not (fault == "slow" and captures < 3):
                current = len(visits) - 1
            if claims and fault == "wrong_receipt_tab":
                current = 0
            image = np.zeros((720, 1280, 3), np.uint8)
            x = (403, 639, 874)[current]
            if fault != "ambiguous":
                image[615:685, x - 105:x + 105] = (235, 140, 88)
            if fault == "one_sided":
                image[615:685, x:x + 105] = 0
            return image

        def tap(_ctx, name, point):
            nonlocal captures
            if "Tab" in name:
                visits.append(point[0])
                captures = 0
            if "TapClaim" in name:
                claims.append(point)
            return True

        def visible_tiers():
            # The final boss has five rewards. A claim moves the tier to the end.
            order = [(80, 2), (60, 3), (40, 5), (20, 8), (0, 13)]
            if current == 2 and fault.startswith("shift") and claims:
                count = len(claims)
                order = order[count:] + order[:count]
                if fault == "shift_unrelated":
                    order[0], order[1] = order[1], order[0]
                if fault in ("shift_claimed_in_view", "shift_repeat"):
                    order = [(60, 3), (40, 5), (80, 2)]
            return order[:3]

        def read(_ctx, _img, name, _roi):
            nonlocal tab_reads
            if "RewardBtn" in name:
                return [dict(text="攻坚战果", center_x=1168, center_y=668)]
            if "Receipt" in name:
                if not fault.startswith("shift") or fault in ("shift_no_popup", "shift_claimed_in_view"):
                    return []
                return [dict(text="获得物品", score=.4 if fault == "shift_weak_popup" else .97)]
            if "Check" in name:
                if fault == "lost" and visits:
                    return []
                header = [dict(text="BOSS血量降低至")]
                for (hp, goal), y in zip(visible_tiers(), (135, 279, 422)):
                    header.extend([
                        dict(text=f"{hp}%", box=[499, y-44, 79, 47], score=.94),
                        dict(text=f"需要参与挑战次数2/{goal}", box=[525, y+9, 166, 21], score=.99),
                    ])
                if fault == "shift_conflict" and claims:
                    header.append(dict(text="需要参与挑战次数2/2", box=[525, 144, 166, 21], score=.99))
                return header
            if "Tabs" in name:
                tab_reads += 1
                if fault == "partial" or (fault == "loading" and tab_reads == 1):
                    return tabs[:1]
                if fault == "duplicate":
                    return [tabs[0], tabs[1], tabs[1]]
                if fault == "changed_labels" and visits:
                    return [dict(tabs[0], text="其他目标"), *tabs[1:]]
                return tabs
            if fault == "empty":
                return []
            if fault == "decoration":
                return [dict(text="ASSAULT REPORT")]
            entries = []
            for i, y in enumerate((135, 279, 422)):
                pt = (1146, y)
                label = "已领取"
                if current == 2 and fault.startswith("shift"):
                    tier = visible_tiers()[i][1]
                    label = "领取奖励" if tier == 2 or fault == "shift_five" else "暂未达成"
                    if tier in (2, 3, 5, 8, 13)[:len(claims)] and fault != "shift_repeat":
                        label = "已领取"
                elif current == 2 and (i == 0 or fault == "three"):
                    if pt not in claims or fault == "unchanged":
                        label = "领取奖励"
                    elif fault == "wrong_receipt_status":
                        label = "暂未达成"
                    elif fault == "missing_receipt_row":
                        continue
                entries.append(dict(text=label, box=[1100, y - 14, 92, 28], score=.99))
                if label == "领取奖励" and fault == "conflict":
                    entries.append(dict(text="CLAIMD", box=[1141, y - 26, 46, 15], score=.99))
            return entries

        with (
            patch.dict(coop._COOP_STATE_BY_TASK, clear=True),
            patch.object(coop, "safe_screencap", side_effect=capture),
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
        for fault in ("", "loading", "slow"):
            self.assertEqual(self.replay(fault), (True, [402, 638, 876], [(1146, 135)]))
        for fault in ("partial", "duplicate", "empty", "decoration", "lost", "unchanged"):
            with self.subTest(fault=fault):
                success, visits, claims = self.replay(fault)
                self.assertFalse(success)
                self.assertEqual(len(claims), int(fault == "unchanged"))

    def test_same_rewards_on_two_reports_do_not_prove_the_tab_changed(self):
        self.assertEqual(self.replay("stuck"), (False, [402, 638], []))
        for fault in ("ambiguous", "one_sided", "changed_labels", "conflict"):
            with self.subTest(fault=fault):
                success, _, claims = self.replay(fault)
                self.assertFalse(success)
                self.assertEqual(claims, [])

    def test_each_claim_requires_its_own_receipt_on_the_same_boss(self):
        self.assertEqual(self.replay("three"), (True, [402, 638, 876], [(1146, 135), (1146, 279), (1146, 422)]))
        for fault in ("wrong_receipt_tab", "wrong_receipt_status", "missing_receipt_row"):
            with self.subTest(fault=fault):
                self.assertEqual(self.replay(fault), (False, [402, 638, 876], [(1146, 135)]))

    def test_reward_rows_reorder_after_claim(self):
        for fault, count in (("shift", 1), ("shift_claimed_in_view", 1), ("shift_five", 5)):
            with self.subTest(fault=fault):
                self.assertEqual(self.replay(fault), (True, [402, 638, 876], [(1146, 135)] * count))

    def test_pc_five_tier_report_with_a_delayed_refresh(self):
        # PC OCR sequence from the 80% reward. Insert one stale frame after the popup.
        # The order of these observations does not depend on which point was tapped.
        frame = np.zeros((720, 1280, 3), np.uint8)
        with np.load(Path(__file__).parent / "fixtures" / "coop_reward_tabs.npz", allow_pickle=False) as samples:
            for x, strips in zip((403, 639, 874), samples["pc2"]):
                for offset, strip in zip((-94, 72), strips):
                    frame[629:671, x + offset:x + offset + 22] = strip
        names = ["莉耶芙", "玛丽·苏", "玛丽·安"]
        tabs = [dict(text=name, center_x=x, center_y=641, score=.96)
                for name, x in zip(names, (403, 639, 875))]

        def report(tiers):
            header, actions = [], []
            for (hp, count), y in zip(tiers, (134, 279, 422)):
                header.extend([dict(text=f"{hp}%", center_x=538, center_y=y-20, score=.94),
                               dict(text=f"需要参与挑战次数2/{count}", center_x=608, center_y=y+20, score=.99)])
                actions.append(dict(text="领取奖励" if count == 2 else "暂未达成",
                                    center_x=1144, center_y=y, score=.99))
            return [tabs, header, actions]

        before = report([(80, 2), (60, 3), (40, 5)])
        after = report([(60, 3), (40, 5), (20, 8)])
        popup = [dict(text="获得物品", box=[592, 186, 166, 46], score=.97292)]
        with (
            patch.object(coop, "safe_screencap", side_effect=[frame, frame, frame, frame]),
            patch.object(coop, "ocr_roi", side_effect=[*before, popup, *before, *after]),
            patch.object(coop, "sleep_with_stop", return_value=True),
            patch.object(coop, "dismiss_reward_popup_if_present", return_value=True),
            patch.object(coop, "tap_point", return_value=True) as tap,
        ):
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            self.assertTrue(coop.CoopAssaultClaimAndFinishAction()._claim_current_reward_tab(ctx, "T2", 2, names))
            tap.assert_called_once_with(ctx, "T2TapClaim0", (1144, 134))

    def test_unverified_reward_shift_never_authorizes_another_tap(self):
        for fault in ("shift_no_popup", "shift_weak_popup", "shift_conflict", "shift_unrelated", "shift_repeat"):
            with self.subTest(fault=fault):
                self.assertEqual(self.replay(fault), (False, [402, 638, 876], [(1146, 135)]))
