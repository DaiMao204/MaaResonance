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

    def test_like_progress_requires_one_whole_visible_counter(self):
        # MuMu v2.1.3 maafw.log, 2027-01-01 05:55:50–05:56:09.
        # Real counter texts, coordinates and scores. Negative controls are simulated.
        for value, bbox, score, expected in (
            ("0/4?", [648, 214, 104, 32], .884411, (0, 4)),
            ("3/4?", [649, 214, 103, 31], .894936, (3, 4)),
            ("4/4?", [653, 218, 95, 25], .871674, (4, 4)),
            ("４／４？", [653, 218, 95, 25], .97, (4, 4)),
            ("得物品", [640, 205, 122, 47], .999433, None),
            ("侍物品", [641, 205, 115, 24], .926412, None),
        ):
            with self.subTest(value=value):
                self.assertEqual(daily.parse_like_progress([dict(text=value, box=bbox, score=score)]), expected)
        self.assertEqual(daily.parse_like_progress([text("4?", x=740), text("4/", x=680)]), (4, 4))
        for group in (["4/4", "3/3"], ["3/3", "1/4"], ["3/3", "4"], ["3/3次"],
                      ["4/4", "得物品"], ["13/3"], ["4/40"], ["4/3"], ["0/0"], ["2/2"], ["4 4"]):
            self.assertIsNone(daily.parse_like_progress([text(label) for label in group]), group)
        self.assertIsNone(daily.parse_like_progress([text("3/3"), text("1/3", score=.2)]))
        self.assertFalse(daily.has_like_limit_toast([text("点赞数量不足")]))
        self.assertFalse(daily.has_like_limit_toast([text("体力已达上限")]))

    def run_leaderboard(self, initial, timeline, *, stop_on=None, toast_on=(), rows=None, reward_on=()):
        # Frames advance in time independently of any tap. The unliked button
        # intentionally remains visible while rewards obscure the counter.
        ranking = daily.DailyRoutineRevenueLikeAction()
        frames = iter(enumerate(timeline))
        self.tap_frames = []
        self.dismiss_frames = []
        current_frame = -1

        def capture(context):
            nonlocal current_frame
            current_frame, label = next(frames, (999, ""))
            return current_frame, label

        self.snap.side_effect = capture

        def tap(*args):
            self.tap_frames.append(current_frame)
            return True

        def dismiss(ctx, name, frame, **kwargs):
            self.dismiss_frames.append(frame[0])
            return True

        self.tap.side_effect = tap
        self.tap.reset_mock()
        self.home.reset_mock()
        self.ctx.tasker.stopping = False

        def buttons(frame):
            index, _ = frame
            row = (rows or {}).get(index, 294)
            return [(791, row)]

        def read(ctx, frame, name, roi):
            index, value = frame
            if roi == daily.REVENUE_REPORT_TITLE_ROI:
                return [text("营收总和排行榜")]
            if roi == daily.REVENUE_BOTTOM_TABS_ROI:
                return [text("好友"), text("全部玩家")]
            if roi == daily.REVENUE_LIMIT_TOAST_ROI and index in toast_on:
                return [text("点赞数量已达上限")]
            if roi == daily.REVENUE_LIKE_BADGE_ROI:
                if index == stop_on:
                    ctx.tasker.stopping = True
                return [text(value)] if value else []
            if roi == daily.REWARD_POPUP_TITLE_ROI and (index in reward_on or value in ("得物品", "侍物品")):
                return [text("获得物品")]
            return []

        self.ocr.side_effect = read
        with (patch.object(ranking, "_enter_revenue_screen", return_value=(-1, initial)),
              patch.object(daily, "is_all_players_tab_selected", return_value=True),
              patch.object(daily, "find_unliked_leaderboard_points", side_effect=buttons),
              patch.object(daily, "_swipe_points") as swipe,
              patch.object(daily, "_dismiss_reward_popup_if_present", side_effect=dismiss)):
            result = ranking.run(self.ctx, self.args).success
            swipe.assert_not_called()
        return result, [call.args[-1] for call in self.tap.call_args_list]

    def test_advance_precedes_reward_wait_for_a_fresh_ranking_frame(self):
        # MuMu, 2027-01-01. The second button remained gray. Input was sent
        # on frame 1 before the first reward covered the badge on frame 2.
        # The repeated final frame represents an unchanged page, not a receipt.
        timeline = ["0/4?", "1/4?", "得物品", "1/4?", "1/4?", "1/4?", "1/4?", "1/4?"]
        rows = {0: 356, 1: 419, 3: 419, 4: 419}
        result = self.run_leaderboard("0/4?", timeline, rows=rows)
        self.assertEqual(result, (False, [(791, 356), (791, 419)]))
        self.assertEqual(self.tap_frames, [0, 3])
        self.home.assert_called_once()

    def test_stop_while_waiting_for_the_reward_prevents_another_like(self):
        result = self.run_leaderboard("0/4?", ["0/4?", "1/4?", "得物品"], stop_on=2)
        self.assertEqual(result, (False, [(791, 294)]))
        self.home.assert_not_called()

    def test_a_transient_increment_does_not_authorize_the_next_like(self):
        for rest in (["0/4?"] * 3, ["1/3?"] * 3, [""] * 3):
            with self.subTest(rest=rest):
                result = self.run_leaderboard("0/4?", ["0/4?", "1/4?", *rest])
                self.assertEqual(result, (False, [(791, 294)]))
                self.assertEqual(self.tap_frames, [0])

    def test_late_reward_can_intercept_a_second_like_after_two_equal_badges(self):
        # Extend the PC and MuMu chronology by one frame before the overlay.
        for limit in (3, 4):
            with self.subTest(limit=limit):
                start, next_count = f"0/{limit}?", f"1/{limit}?"
                result = self.run_leaderboard(
                    start, [start, next_count, next_count, "得物品", next_count],
                    rows={2: 356, 4: 419},
                )
                self.assertEqual(result, (False, [(791, 294), (791, 419)]))
                self.assertEqual(self.tap_frames, [0, 4])
                self.assertEqual(self.dismiss_frames, [3])

    def test_readable_badge_under_reward_never_authorizes_a_tap(self):
        result = self.run_leaderboard(
            "0/4", ["0/4", "1/4", "1/4", "1/4"], rows={2: 356, 3: 419}, reward_on=(2,),
        )
        self.assertEqual(self.dismiss_frames, [2])
        self.assertEqual(self.tap_frames, [0, 3])
        self.assertEqual(result, (False, [(791, 294), (791, 419)]))

    def test_no_reward_needs_stable_final_observations(self):
        result = self.run_leaderboard(
            "0/3", ["0/3", "1/3", "1/3", "1/3", "1/3"], rows={2: 356, 4: 419},
        )
        self.assertEqual(result, (False, [(791, 294), (791, 419)]))
        self.assertEqual(self.tap_frames, [0, 4])
        self.assertFalse(self.dismiss_frames)
        for tail in (["1/3", "1/3", "1/3", "得物品"], ["1/3", "", "", "1/3"]):
            with self.subTest(tail=tail):
                self.assertEqual(self.run_leaderboard("0/3", ["0/3", *tail]), (False, [(791, 294)]))

    def test_changed_limit_reversion_or_unexplained_increment_ends_this_attempt(self):
        for unexpected in ("0/4", "1/3", "2/4", "4/4"):
            with self.subTest(unexpected=unexpected):
                result = self.run_leaderboard("0/4", ["0/4", "1/4", unexpected, "1/4", "1/4"])
                self.assertEqual(result, (False, [(791, 294)]))
                self.assertEqual(self.tap_frames, [0])

    def test_stop_while_late_reward_is_coming_sends_no_more_input(self):
        result = self.run_leaderboard("0/4", ["0/4", "1/4", "1/4", "得物品", "1/4"], stop_on=3)
        self.assertEqual(result, (False, [(791, 294)]))
        self.assertFalse(self.dismiss_frames)
        self.home.assert_not_called()

    def test_four_likes_delayed_rewards_and_repeat_frame(self):
        # The badge can be hidden by the late reward, even after 4/4 was visible.
        timeline = [
            "0/4?", "1/4?", "1/4?", "得物品", "1/4?", "2/4?", "侍物品", "2/4?",
            "侍物品", "3/4?", "得物品", "4/4?",
        ]
        rows = {4: 356, 7: 419, 9: 481}
        result = self.run_leaderboard("0/4?", timeline, rows=rows)
        self.assertEqual(result, (True, [(791, y) for y in (294, 356, 419, 481)]))
        self.assertEqual(self.tap_frames, [0, 4, 7, 9])
        self.home.assert_called_once()
        for limit in ("3/3？", "4/4?"):
            self.assertEqual(self.run_leaderboard(limit, []), (True, []))
        self.assertEqual(self.run_leaderboard("2/3", ["2/3", "得物品", "3/3"]), (True, [(791, 294)]))

    def test_no_second_like_after_stale_lost_or_contradictory_receipt(self):
        for rest in (["3/4?"] * 12, ["得物品", "侍物品"], ["3/3"], ["2/4"], [""] * 12):
            with self.subTest(rest=rest):
                self.assertEqual(self.run_leaderboard("3/4?", ["3/4?", *rest]), (False, [(791, 294)]))
        self.assertEqual(self.run_leaderboard("3/4", ["3/4", "4/4"], stop_on=0), (False, []))
        self.assertEqual(self.run_leaderboard("", ["得物品", "侍物品", ""]), (False, []))

    def test_limit_toast_with_stale_counter_cannot_send_another_like(self):
        self.assertEqual(self.run_leaderboard("3/4", ["3/4", "4/4"], toast_on=(0,)), (True, []))
        self.assertEqual(self.run_leaderboard("3/4", ["3/4"] * 4, toast_on=range(4)), (False, []))
        self.assertEqual(self.run_leaderboard("3/4", ["3/4"] * 4, toast_on=(0,)), (False, []))
        self.assertEqual(self.run_leaderboard("3/4", ["3/4", ""], toast_on=(1,)), (True, [(791, 294)]))
