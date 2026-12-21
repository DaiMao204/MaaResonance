"""Exercise reward evidence independently of the controller's click result."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    import agent.daily_routine_action as daily


def text(label, x=680, y=215, score=0.99):
    return {"text": label, "box": [x - 30, y - 10, 60, 20], "score": score}


class DailyReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.args = SimpleNamespace(node_name="DailyPrepEventCheckinStep", custom_action_param={})
        self.img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.checkin = daily.DailyRoutineEventCheckinAction()
        self.ocr = self.enterContext(patch.object(daily, "_ocr_roi", return_value=[]))
        self.tap = self.enterContext(patch.object(daily, "_tap_point", return_value=True))
        self.snap = self.enterContext(patch.object(daily, "safe_screencap", return_value=self.img))
        self.home = self.enterContext(patch.object(daily, "_return_to_lobby", return_value=True))
        for method in ("sleep_with_stop", "_dismiss_reward_popup_if_present", "_swipe_points"):
            self.enterContext(patch.object(daily, method, return_value=True))

    def horizontal(self, *, red=True):
        return self.checkin._claim_horizontal_checkin(
            self.ctx, "Event", self.img, ([text("启程签到")], [text("21 DAY")]), had_red_dot=red,
        )

    def test_unchanged_highlight_and_red_dot_cannot_prove_claim(self):
        self.ocr.side_effect = lambda c, i, n, r: [text("21 DAY")] if r == daily.CHECKIN_CARDS_ROI else []
        for highlighted in (False, True):
            self.tap.reset_mock()
            if highlighted:
                self.img[178:200, 580:820] = (240, 210, 5)
            self.assertEqual(self.horizontal(), (False, 0))
            self.tap.assert_called_once()

    def test_late_receipt_counts_once_even_if_highlight_stays(self):
        self.img[178:200, 580:820] = (240, 210, 5)
        with patch.object(daily, "_reward_overlay", side_effect=[None, "receipt"]):
            self.assertEqual(self.horizontal(red=False), (True, 1))
        self.tap.assert_called_once()

    def test_status_must_belong_to_the_clicked_card(self):
        for x, expected in ((680, (True, 1)), (916, (False, 0))):
            self.ocr.side_effect = lambda c, i, n, r: (
                [text("21 DAY"), text("已领取", x, 335)] if r == daily.CHECKIN_CARDS_ROI else []
            )
            self.assertEqual(self.horizontal(), expected)

    def test_real_pc_split_day_and_mumu_merged_day(self):
        rows = [text("33", 773, 217), text("32.", 597, 218), text("DAY", 818, 232), text("DAY", 636, 231)]
        self.assertEqual(daily.first_checkin_day(rows), ("32", (636, 338)))
        self.assertEqual(daily.first_checkin_day([text("D1 DaY", 706, 218)]), ("1", (706, 338)))
        self.assertIsNone(daily.first_checkin_day([text("12", 540, 222), text("DAY", 811, 230)]))

    def test_unreadable_checkin_page_is_not_done(self):
        self.assertEqual(self.checkin._claim_current_checkin_page(
            self.ctx, "Event", "启程签到", had_red_dot=True,
        ), (False, 0))
        self.tap.assert_not_called()

    def test_missing_generic_button_and_blank_ribbon_are_not_receipts(self):
        self.assertEqual(self.checkin._claim_generic_checkin(
            self.ctx, "Generic", self.img, [text("签到", 640, 580)],
        ), (False, 0))
        self.assertEqual(self.checkin._claim_ribbon_checkin(
            self.ctx, "Ribbon", self.img, ([text("DAY")], [text("可签到", 680, 640)]), had_red_dot=True,
        ), (False, 0))
        self.assertEqual(self.tap.call_count, 2)

    def test_rank_requires_limit_counter_or_toast(self):
        ranking = daily.DailyRoutineRevenueLikeAction()
        self.enterContext(patch.object(ranking, "_enter_revenue_screen", return_value=self.img))
        self.enterContext(patch.object(daily, "is_all_players_tab_selected", return_value=True))
        self.enterContext(patch.object(daily, "find_unliked_leaderboard_points", return_value=[]))
        for badge, toast, expected in (
            ("0/3", "", False), ("2/3", "", False), ("", "", False), ("3/3", "", True),
            ("", "点赞数量已达上限", True),
        ):
            def read(c, i, name, roi):
                if "RankCheckTitle" in name:
                    return [text("营收总和排行榜")]
                if "RankCheckBot" in name:
                    return [text("好友"), text("全部玩家")]
                if "Badge" in name:
                    return [text(badge)]
                return [text(toast)]
            self.ocr.side_effect = read
            self.assertEqual(ranking.run(self.ctx, self.args).success, expected, badge)
        self.tap.assert_not_called()
        self.assertEqual(self.home.call_count, 5)

    def test_weak_or_conflicting_like_counter_is_not_proof(self):
        self.assertIsNone(daily.parse_like_progress([text("3/3", score=0.1)]))
        self.assertIsNone(daily.parse_like_progress([text("3/3"), text("0/3")]))
