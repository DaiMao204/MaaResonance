"""Post-claim observation must not change tabs or resubmit under a delayed overlay."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily


def pass_frame(*, button=(), title=(), hints=(), header=(), tabs=()):
    return {
        daily.PASS_CLAIM_ALL_ROI: button,
        daily.REWARD_POPUP_TITLE_ROI: title,
        daily.REWARD_POPUP_HINT_ROI: hints,
        daily.PASS_HEADER_ROI: header,
        daily.PASS_BOTTOM_TABS_ROI: tabs,
    }


def observe_claim(sequence, *, stop_at=None, subtab="DailyAll"):
    """Run one real claim action. Repeat the final state if it never changes."""
    taps, reads, waits = [], [], []
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def read(_):
        index = min(len(reads), len(sequence) - 1)
        reads.append(index)
        return sequence[index]

    def sleep(_, delay):
        waits.append(delay)
        return stop_at != len(waits)

    with (
        redirect_stdout(StringIO()),
        patch.object(daily, "safe_screencap", side_effect=read),
        patch.object(daily, "_ocr_roi", side_effect=lambda _, frame, tag, roi: frame.get(roi, [])),
        patch.object(daily, "sleep_with_stop", side_effect=sleep),
        patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append((tag, pt)) or True),
    ):
        result = daily.DailyRoutineBattlePassAction()._claim_pass_reward(context, "PC_" + subtab)
    return result, [point for tag, point in taps], len(reads)


class DelayedPassTest(unittest.TestCase):
    empty = pass_frame()
    clear = pass_frame(tabs=[dict(text="环游手册"), dict(text="任务列表")])
    popup = pass_frame(title=[dict(text="获得物品", score=.98)])
    hint = pass_frame(hints=[dict(text="触碰空白区域退出", score=.99)])

    def test_one_claim_then_one_dismissal_before_the_next_tab(self):
        for y in (656, 657):
            first = pass_frame(button=[dict(text="键领取", box=[1121, y, 66, 24])])
            expected = [(1154, y + 12), daily.REWARD_POPUP_DISMISS_POINT]
            for subtab in ("DailyAll", "WeeklyAll", "Rewards"):
                for delay in ([], [first, self.empty, self.clear, first], [self.empty] * 5):
                    with self.subTest(y=y, delay=len(delay), subtab=subtab):
                        sequence = [first, *delay, self.hint, self.popup, self.empty, self.clear, self.clear]
                        ok, taps, reads = observe_claim(sequence, subtab=subtab)
                        self.assertTrue(ok)
                        self.assertEqual(taps, expected)
                        self.assertEqual(reads, len(sequence))

    def test_no_button_retry_on_stale_or_ambiguous_page(self):
        button = [dict(text="一键领取", box=[1120, 654, 66, 26])]
        first = pass_frame(button=button, header=[dict(text="环游手册等级")])
        self.assertEqual(observe_claim([self.clear]), (True, [], 1))
        self.assertEqual(observe_claim([pass_frame(button=button, title=[dict(text="获得物品")])]),
                         (False, [], 1))
        for title in (dict(text="获得物品", score=.1), dict(text="获得物", score=.99)):
            self.assertEqual(observe_claim([first, pass_frame(title=[title])]), (False, [(1153, 667)], 11))
        for frames in ([first], [first, self.empty], [first, self.popup],
                       [first, self.popup, first], [first, self.popup, self.clear, self.empty]):
            ok, taps, reads = observe_claim(frames)
            self.assertFalse(ok)
            self.assertEqual(taps.count((1153, 667)), 1)
            self.assertLessEqual(len(taps), 2)
            self.assertEqual(reads, 11)
        # A stable, empty pass tab may reappear without a receipt. Do not
        # resubmit the claim or dismiss a popup that was never observed.
        ok, taps, reads = observe_claim([first, self.clear])
        self.assertTrue(ok)
        self.assertEqual(taps, [(1153, 667)])
        self.assertGreaterEqual(reads, 8)
        for stop in (1, 2, 3):
            ok, taps, _ = observe_claim([first, self.popup, self.clear], stop_at=stop)
            self.assertFalse(ok)
            self.assertEqual(taps.count((1153, 667)), 1)
            self.assertLessEqual(len(taps), 2)

    def test_daily_popup_cannot_consume_weekly_or_tier_navigation(self):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        button = pass_frame(button=[dict(text="一键领取", box=[1120, 654, 66, 26])])
        frames = [
            self.clear, self.clear, button, button, self.empty, self.hint, self.popup, self.clear, self.clear,
            self.clear, self.clear, self.clear, button, self.popup, self.clear, self.clear,
        ]
        for blocked in (False, True):
            with (
                redirect_stdout(StringIO()),
                patch.object(daily, "safe_screencap", side_effect=frames if not blocked else frames[:3] + [self.hint] * 10),
                patch.object(daily, "_ocr_roi", side_effect=lambda _, frame, tag, roi: frame.get(roi, [])),
                patch.object(daily, "is_battle_pass_tasks_tab_selected", return_value=True),
                patch.object(daily, "is_battle_pass_daily_tab_selected", return_value=True),
                patch.object(daily, "is_battle_pass_weekly_tab_selected", return_value=False),
                patch.object(daily, "is_battle_pass_rewards_tab_selected", return_value=False),
                patch.object(daily, "sleep_with_stop", return_value=True),
                patch.object(daily, "_tap_point", return_value=True) as taps,
            ):
                ok = daily.DailyRoutineBattlePassAction()._claim_current_pass(ctx, "P0", "无尽童话")
            self.assertEqual(ok, not blocked)
            positions = [call.args[-1] for call in taps.call_args_list]
            expected = [(1153, 667), daily.REWARD_POPUP_DISMISS_POINT]
            if not blocked:
                expected += [daily.PASS_WEEKLY_TAB_FALLBACK, daily.PASS_REWARDS_TAB_FALLBACK,
                             (1153, 667), daily.REWARD_POPUP_DISMISS_POINT]
            self.assertEqual(positions, expected)
