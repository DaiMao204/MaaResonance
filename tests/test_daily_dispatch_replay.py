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
            if frame in ("ready", "busy", "empty", "incomplete"):
                if roi == daily.DISPATCH_HEADER_ROI:
                    return [{"text": "派遣委托", "box": [440, 12, 114, 33]},
                            {"text": "当前委托队伍0/3" if frame == "empty" else "当前委托队伍3/3",
                             "box": [441, 45, 160, 23]}]
                if roi == daily.DISPATCH_CLAIM_BTN_ROI:
                    if frame == "ready":
                        return [{"text": "领取奖励", "box": [958, 628, 98, 24]}]
                    if frame != "empty":
                        return [{"text": "立即完成", "box": [777, 620, 115, 28]},
                                {"text": "召回", "box": [1029, 619, 80, 29]}]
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
