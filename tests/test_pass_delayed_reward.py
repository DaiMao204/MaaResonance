"""Page and receipt evidence must be independent of the last input."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import
from tests.pass_frames import PassReplay, pass_frame

with offline_agent_import():
    from agent import daily_routine_action as daily


BUTTON = [dict(text="一键领取", box=[1120, 654, 66, 26])]
CLAIM = (1153, 667)
DISMISS = daily.REWARD_POPUP_DISMISS_POINT
POPUP = pass_frame(title=[dict(text="获得物品", score=.98)])
HINT = pass_frame(hints=[dict(text="触碰空白区域退出", score=.99)])
BLANK = pass_frame(None, ready=False)


def observe(sequence, *, stop_at=None, tab=None, input_fails=False):
    """Replay independent snapshots. Repeat the last frame on timeout."""
    taps, reads, waits = [], [], []
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def read(_):
        idx = min(len(reads), len(sequence) - 1)
        reads.append(idx)
        return None if sequence[idx] is None else sequence[idx][0].copy()

    def sleep(_, delay):
        waits.append(delay)
        return stop_at != len(waits)

    def ocr(_, frame, tag, roi):
        return sequence[reads[-1]][1].get(roi, [])

    with (
        redirect_stdout(StringIO()) as log,
        patch.object(daily, "safe_screencap", side_effect=read),
        patch.object(daily, "_ocr_roi", side_effect=ocr),
        patch.object(daily, "sleep_with_stop", side_effect=sleep),
        patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append(pt) or not input_fails),
    ):
        action = daily.DailyRoutineBattlePassAction()
        if tab is None:
            result = action._claim_current_pass(context, "P0", "无尽童话")
        else:
            result = action._claim_pass_reward(context, "PC_" + tab, tab)
    if not result and "检查完毕" in log.getvalue():
        raise AssertionError(log.getvalue())
    return result, taps, len(reads)


class PassNavigationTest(unittest.TestCase):
    day = pass_frame()
    week = pass_frame("weekly")
    tiers = pass_frame("rewards")
    weekly_pt, tier_pt = (1028, 153), (471, 668)

    def test_successful_input_without_page_change_cannot_finish_pass(self):
        for seq, expected in (
            ([self.day], [self.weekly_pt]),
            ([self.tiers], [(706, 668)]),
            ([self.week], [(596, 152)]),
            ([self.day] * 5 + [self.week], [self.weekly_pt, self.tier_pt]),
        ):
            ok, taps, _ = observe(seq)
            self.assertFalse(ok)
            self.assertEqual(taps, expected)

    def test_stuck_page_propagates_to_both_task_summaries(self):
        frame, rows = self.day
        resource = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/daily"
        for task, filename in (("DailyClaim", "daily_claim.json"), ("DailyRoutine", "daily_routine.json")):
            graph = json.loads((resource / filename).read_text("utf8"))
            step = f"{task}BattlePassStep"
            finish = f"{task}Complete"
            self.assertEqual(graph[step]["on_error"], [finish])
            self.assertEqual(graph[finish]["custom_action"], "daily_check_results")
            self.assertIn("检查完毕", graph[step]["focus"]["Node.Action.Succeeded"])
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), get_node_data=graph.get)
            with (
                redirect_stdout(StringIO()) as log,
                patch.object(daily, "_open_drawer", return_value=(object(), [])),
                patch.object(daily, "safe_screencap", side_effect=lambda _: frame.copy()),
                patch.object(daily, "_ocr_roi", side_effect=lambda _, img, tag, roi: rows.get(roi, [])),
                patch.object(daily, "_tap_point", return_value=True),
                patch.object(daily, "sleep_with_stop", return_value=True),
            ):
                result = daily.DailyRoutineBattlePassAction().run(ctx, SimpleNamespace(node_name=step))
                self.assertFalse(result.success)
                nodes = [SimpleNamespace(name=name, action=SimpleNamespace(success=True))
                         for name in graph[f"{task}Start"]["next"] if name not in (step, finish)]
                nodes.append(SimpleNamespace(name=step, action=result))
                final = SimpleNamespace(node_name=finish, task_detail=SimpleNamespace(nodes=nodes))
                self.assertFalse(daily.DailyCheckResultsAction().run(ctx, final))
            self.assertIn(step, log.getvalue())
            self.assertNotIn("检查完毕", log.getvalue())

    def test_wait_for_real_target_before_claiming_on_both_devices(self):
        for device, weekly_pt, tier_pt in (("pc", self.weekly_pt, self.tier_pt), ("adb", (1028, 152), (476, 668))):
            with self.subTest(device=device):
                day = pass_frame(device=device)
                week = pass_frame("weekly", device=device)
                tiers = pass_frame("rewards", device=device)
                stale = pass_frame(button=BUTTON, device=device)
                loading = pass_frame("weekly", button=BUTTON, ready=False, device=device)
                claimed = pass_frame("weekly", button=BUTTON, device=device)
                frames = [day] * 5 + [stale, BLANK, loading, week, week, claimed, claimed, POPUP, week, week,
                                      week, week, tiers, tiers, tiers]
                ok, taps, reads = observe(frames)
                self.assertTrue(ok)
                self.assertEqual(taps, [weekly_pt, CLAIM, DISMISS, tier_pt])
                self.assertEqual(reads, len(frames))

    def test_named_sidebar_pass_did_not_switch(self):
        replay = PassReplay(1)
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        taps = []

        def ocr(_, img, tag, roi):
            if roi == daily.PASS_TITLE_ROI:
                return [dict(text="自箱庭来", box=[99, 499, 159, 46])]
            if roi == daily.PASS_SIDEBAR_ROI:
                return [dict(text="解惑之旅", box=[27, 245, 64, 14])]
            return replay.rows.get(roi, [])

        with (
            redirect_stdout(StringIO()),
            patch.object(daily, "_open_drawer", return_value=(object(), [])),
            patch.object(daily, "safe_screencap", side_effect=replay.capture),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append(pt) or True),
            patch.object(daily, "sleep_with_stop", return_value=True),
            patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True),
            patch.object(daily, "_return_to_lobby", return_value=True),
        ):
            result = daily.DailyRoutineBattlePassAction().run(ctx, SimpleNamespace(node_name="DailyClaimBattlePassStep"))
        self.assertIn((110, 234), taps)
        self.assertFalse(result.success)

    def test_empty_slot_probe_finishes_when_animated_title_roi_keeps_same_pass(self):
        # Real 2026-12-23 PC log: 3 passes claimed (无尽童话 -> 自箱庭来 -> 童真之旅),
        # then probing empty slot (110, 394) stays on 童真之旅 while animated title ROI
        # still differs by >= 8.0 across frames.
        titles = ("无尽童话", "自箱庭来", "童真之旅")
        replay = PassReplay(3)
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        taps = []
        probe_frame_idx = 0

        def capture(_ctx):
            nonlocal probe_frame_idx
            img = replay.capture(_ctx)
            if replay.last_probe:
                probe_frame_idx += 1
                img[488:553, 70:280] = (probe_frame_idx * 37) % 250
            return img

        def ocr(_, img, tag, roi):
            if roi == daily.PASS_TITLE_ROI:
                return [dict(text=titles[replay.slot], box=[96, 497, 162, 48], score=.99)]
            if roi == daily.PASS_SIDEBAR_ROI:
                if replay.slot == 0:
                    return [
                        dict(text="自箱庭来", box=[29, 244, 58, 14], score=.99),
                        dict(text="童真之旅", box=[28, 316, 62, 18], score=.99),
                    ]
                if replay.slot == 1:
                    return [dict(text="童真之放", box=[30, 316, 54, 18], score=.95)]
                return []
            return replay.rows.get(roi, [])

        with (
            redirect_stdout(StringIO()) as log,
            patch.object(daily, "_open_drawer", return_value=(object(), [])),
            patch.object(daily, "safe_screencap", side_effect=capture),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append(pt) or True),
            patch.object(daily, "sleep_with_stop", return_value=True),
            patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True),
            patch.object(daily, "_return_to_lobby", return_value=True) as ret_lobby,
        ):
            result = daily.DailyRoutineBattlePassAction().run(ctx, SimpleNamespace(node_name="DailyClaimBattlePassStep"))
        self.assertTrue(result.success)
        self.assertIn((110, 394), taps)
        ret_lobby.assert_called_once()
        self.assertNotIn("未确认切换到通行证", log.getvalue())

    def test_empty_slot_probe_still_fails_when_animated_probe_loses_current_title(self):
        for case, probe_title_rows in (
            ("blank_title", []),
            ("low_score", [dict(text="童真之旅", box=[96, 497, 162, 48], score=.55)]),
            ("different_title", [dict(text="未知新册", box=[96, 497, 162, 48], score=.99)]),
            ("truncated_title", [dict(text="之旅", box=[96, 497, 162, 48], score=.99)]),
            ("similar_title", [dict(text="童话之旅", box=[96, 497, 162, 48], score=.99)]),
        ):
            with self.subTest(case=case):
                replay = PassReplay(1)
                ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
                probe_frame_idx = 0
                taps = []

                def capture(_ctx):
                    nonlocal probe_frame_idx
                    img = replay.capture(_ctx)
                    if replay.last_probe:
                        probe_frame_idx += 1
                        img[488:553, 70:280] = (probe_frame_idx * 41) % 250
                    return img

                def ocr(_, img, tag, roi):
                    if roi == daily.PASS_TITLE_ROI:
                        # Only the new, unvisited name appears on the final recheck.
                        # Other cases persist across all five simulated probe frames.
                        if replay.last_probe and (case != "different_title" or tag.endswith("LastSlotTitle")):
                            return probe_title_rows
                        return [dict(text="童真之旅", box=[96, 497, 162, 48], score=.99)]
                    if roi == daily.PASS_SIDEBAR_ROI:
                        return []
                    return replay.rows.get(roi, [])

                with (
                    redirect_stdout(StringIO()),
                    patch.object(daily, "_open_drawer", return_value=(object(), [])),
                    patch.object(daily, "safe_screencap", side_effect=capture),
                    patch.object(daily, "_ocr_roi", side_effect=ocr),
                    patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append(pt) or True),
                    patch.object(daily, "sleep_with_stop", return_value=True),
                    patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True),
                    patch.object(daily, "_return_to_lobby", return_value=True) as ret_lobby,
                ):
                    result = daily.DailyRoutineBattlePassAction().run(
                        ctx, SimpleNamespace(node_name="DailyClaimBattlePassStep")
                    )
                self.assertFalse(result.success)
                self.assertEqual(probe_frame_idx, 5)
                self.assertEqual(taps, [(155, 545), (706, 668), self.weekly_pt, self.tier_pt, (110, 318)])
                ret_lobby.assert_not_called()

    def test_no_action_under_obstruction_or_unknown_content(self):
        for blocked in (None, BLANK, POPUP, HINT, pass_frame("conflict"), pass_frame("mixed"),
                        pass_frame(ready=False, button=BUTTON), pass_frame("rewards", ready=False)):
            self.assertEqual(observe([blocked])[:2], (False, []))
            self.assertEqual(observe([self.day] * 5 + [blocked])[:2], (False, [self.weekly_pt]))
        self.assertEqual(observe([self.day], input_fails=True)[:2], (False, [self.weekly_pt]))
        self.assertEqual(observe([self.day], stop_at=1)[:2], (False, []))

    def test_daily_popup_cannot_consume_weekly_or_tier_navigation(self):
        button = pass_frame(button=BUTTON)
        tier_button = pass_frame("rewards", button=BUTTON)
        frames = [self.day, self.day, button, button]
        self.assertEqual(observe(frames + [HINT])[:2], (False, [CLAIM, DISMISS]))
        frames += [button, BLANK, HINT, POPUP, self.day, self.day, self.day]
        frames += [self.week] * 4 + [self.tiers, tier_button, tier_button, POPUP, self.tiers, self.tiers]
        ok, taps, reads = observe(frames)
        self.assertTrue(ok)
        self.assertEqual(reads, len(frames))
        self.assertEqual(taps, [CLAIM, DISMISS, self.weekly_pt, self.tier_pt, CLAIM, DISMISS])


class DelayedPassTest(unittest.TestCase):
    def test_one_claim_then_one_dismissal_before_the_next_tab(self):
        for y in (656, 657):
            for tab in ("daily", "weekly", "rewards"):
                first = pass_frame(tab, button=[dict(text="键领取", box=[1121, y, 66, 24])])
                clear = pass_frame(tab)
                for delay in ([], [first, BLANK, clear, first], [BLANK] * 5):
                    with self.subTest(y=y, delay=len(delay), tab=tab):
                        sequence = [first, first, *delay, HINT, POPUP, BLANK, clear, clear]
                        ok, taps, reads = observe(sequence, tab=tab)
                        self.assertTrue(ok)
                        self.assertEqual(taps, [(1154, y + 12), DISMISS])
                        self.assertEqual(reads, len(sequence))

    def test_no_button_retry_on_stale_or_ambiguous_page(self):
        first, clear = pass_frame(button=BUTTON), pass_frame()
        self.assertEqual(observe([clear], tab="daily"), (True, [], 2))
        overlay = pass_frame(button=BUTTON, title=[dict(text="获得物品")])
        self.assertEqual(observe([overlay], tab="daily")[:2], (False, []))
        for title in (dict(text="获得物品", score=.1), dict(text="获得物", score=.99)):
            self.assertEqual(observe([first, first, pass_frame(title=[title])], tab="daily"),
                             (False, [CLAIM], 12))
        for frames in ([], [BLANK], [POPUP], [POPUP, first], [POPUP, clear, BLANK],
                       [POPUP, pass_frame("weekly")], [pass_frame("rewards")]):
            ok, taps, reads = observe([first, first, *frames], tab="daily")
            self.assertFalse(ok)
            self.assertEqual(taps.count(CLAIM), 1)
            self.assertLessEqual(len(taps), 2)
            self.assertEqual(reads, 12)
        ok, taps, reads = observe([first, first, clear], tab="daily")
        self.assertTrue(ok)
        self.assertEqual(taps, [CLAIM])
        self.assertGreaterEqual(reads, 9)
        for stop in (2, 3, 4):
            ok, taps, _ = observe([first, first, POPUP, clear], stop_at=stop, tab="daily")
            self.assertFalse(ok)
            self.assertEqual(taps.count(CLAIM), 1)
            self.assertLessEqual(len(taps), 2)

    def test_unreliable_button_cannot_count_as_empty_or_submit(self):
        for button in (dict(text="一键领取", box=[100, 654, 66, 26]), dict(text="一键领取", score=.2, box=[1120, 654, 66, 26]),
                       dict(text="一键领取")):
            self.assertEqual(observe([pass_frame(button=[button])], tab="daily")[:2], (False, []))
