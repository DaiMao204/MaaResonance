"""Dispatch transitions using the observed three-slot header and report buttons."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily


class DispatchReplayTest(unittest.TestCase):
    def replay(self, frames, *, reassign=True):
        def ocr(_ctx, frame, tag, roi):
            if frame.startswith("report"):
                if roi == daily.DISPATCH_REPORT_TITLE_ROI:
                    return [{"text": "委托报告", "box": [556, 39, 174, 41]}]
                if roi == daily.DISPATCH_REPORT_BTN_ROI:
                    if frame == "report.loading":
                        return []
                    buttons = [{"text": "关闭", "box": [461, 624, 81, 33]}]
                    if frame != "report.close":
                        text = "不可再次委托" if frame == "report.disabled" else "再次委托"
                        buttons.append({"text": text, "box": [732, 622, 110, 28],
                                        "score": .22 if frame == "report.weak" else .99})
                    return buttons
            if frame in ("ready", "busy", "empty", "incomplete", "overcap", "failed", "partial", "timers", "weak",
                         "conflict", "idle_timers"):
                if roi == daily.DISPATCH_HEADER_ROI:
                    count = {"empty": "0/3", "overcap": "3/2", "failed": "0/2", "partial": "2/2"}.get(frame, "3/3")
                    header = [{"text": "派遣委托", "box": [440, 12, 114, 33]},
                              {"text": "当前委托队伍" + count, "box": [399, 45, 202, 24]}]
                    if frame == "conflict":
                        header.append({"text": "0/2", "box": [540, 45, 59, 24], "score": .99})
                    return header
                if roi == daily.DISPATCH_CLAIM_BTN_ROI:
                    if frame in ("ready", "overcap"):
                        return [{"text": "领取奖励", "box": [958, 628, 98, 24]}]
                    if frame in ("failed", "idle_timers"):
                        return [{"text": "派遣", "box": [1029, 619, 80, 29]}]
                    if frame not in ("empty", "timers", "weak"):
                        return [{"text": "立即完成", "box": [777, 620, 115, 28]},
                                {"text": "召回", "box": [1029, 619, 80, 29]}]
                if roi == daily.DISPATCH_CARD_STRIP_ROI and frame in ("timers", "weak", "conflict", "idle_timers"):
                    return [{"text": "03：59：55", "box": [x, 250, 90, 23], "score": .99 if frame == "timers" else .1}
                            for x in (114, 385, 656)]
                if roi == daily.DISPATCH_CARD_STRIP_ROI and frame == "incomplete":
                    return [{"text": "已完成", "box": [114, 250, 58, 23]}]
            return []

        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        argv = SimpleNamespace(node_name="DailyPrepDispatchStep", custom_action_param={"reassign": reassign})
        screens = iter(frames)
        with (
            patch.object(daily, "_open_drawer", return_value=(object(), [])),
            patch.object(daily, "safe_screencap", side_effect=lambda _: next(screens, frames[-1])),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "_tap_point", return_value=True) as tap,
            patch.object(daily, "sleep_with_stop", return_value=True),
            patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True),
            patch.object(daily, "_return_to_lobby", return_value=True),
        ):
            result = daily.DailyRoutineDispatchAction().run(ctx, argv)
        return result.success, [c.args[2] for c in tap.call_args_list[1:]]

    def test_processes_all_three_teams_and_never_recalls_running_teams(self):
        self.assertEqual(self.replay(["ready", "report"] * 3 + ["busy"]),
                         (True, [(1007, 640), (787, 636)] * 3))
        self.assertEqual(self.replay(["empty"]), (True, []))
        self.assertEqual(self.replay(["busy"]), (True, []))

    def test_waits_for_report_action_and_respects_reassign_switch(self):
        self.assertEqual(self.replay(["report.loading", "report", "busy"]), (True, [(787, 636)]))
        self.assertEqual(self.replay(["report", "empty"], reassign=False), (True, [(502, 640)]))
        self.assertEqual(self.replay(["incomplete", "busy", "ready", "ready", "report", "report", "busy"]),
                         (True, [(143, 262), (1007, 640), (787, 636)]))

    def test_unreadable_missing_or_stuck_report_cannot_confirm_reassignment(self):
        for frame in ("report.loading", "report.close", "report.weak", "report.disabled"):
            with self.subTest(frame=frame):
                self.assertEqual(self.replay([frame]), (False, []))
        self.assertEqual(self.replay(["report"]), (False, [(787, 636)]))

    def test_unresolved_completed_card_or_stuck_claim_does_not_complete(self):
        self.assertEqual(self.replay(["incomplete"]), (False, [(143, 262)]))
        self.assertEqual(self.replay(["ready"]), (False, [(1007, 640)]))

    def test_mumu_over_capacity_to_idle_is_not_a_successful_reassignment(self):
        expected = [(1007, 640), (787, 636)]
        for after in ("failed", "partial", "weak"):
            self.assertEqual(self.replay(["overcap", "report", after]), (False, expected))
        self.assertEqual(self.replay(["overcap", "report", "failed", "busy"]), (True, expected))
        self.assertEqual(self.replay(["ready", "report", "timers"]), (True, expected))
        self.assertEqual(self.replay(["ready", "failed"]), (False, [(1007, 640)]))
        self.assertEqual(self.replay(["failed"]), (True, []))

    def test_conflicting_counter_or_idle_button_cannot_be_overridden_by_timers(self):
        for frame in ("conflict", "idle_timers"):
            with self.subTest(frame=frame):
                self.assertEqual(self.replay(["ready", "report", frame]), (False, [(1007, 640), (787, 636)]))
                self.assertEqual(self.replay(["ready", "report", frame, "busy"]), (True, [(1007, 640), (787, 636)]))
        timers = [{"text": "03:59:59", "box": [x, 250, 90, 23]} for x in (114, 385, 656)]
        counts = [{"text": "当前委托队伍3/3"}, {"text": "0/2", "score": .99}]
        self.assertEqual(daily.dispatch_reassignment_state(counts, [], timers, expected=3), "unknown")
        counts[1]["score"] = .18
        self.assertEqual(daily.dispatch_reassignment_state(counts, [], timers, expected=3), "active")
