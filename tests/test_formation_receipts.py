"""Delayed or partly recognized quick-team badges on PC and MuMu."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import


def item(text, x, y=240, score=.99):
    return {"text": text, "box": [x, y, 40, 18], "score": score}


class FormationReceiptTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(offline_agent_import())
        from agent import team_formation_action as team
        self.team = team
        self.ctx = SimpleNamespace(get_node_data=lambda _: {}, tasker=SimpleNamespace(stopping=False))
        self.args = SimpleNamespace(node_name="TestQuick", custom_action_param={"target_roles": "迪妮莎"})
        self.read = self.enterContext(patch.object(team, "_ocr_quick_team_row"))
        self.wait = self.enterContext(patch.object(team, "sleep_with_stop", return_value=True))
        self.tap = self.enterContext(patch.object(team, "_tap_point", return_value=True))
        self.scroll = self.enterContext(patch.object(team, "_scroll_down_one_row", side_effect=AssertionError))
        self.row = [item("剧情", 77), item("伊卡菈", 124, 291), item("迪妮莎", 660, 291)]
        self.chosen = self.row + [item("已上阵", 616)]
        self.partial = self.row + [item("已上裤", 617, 239, .83)]

    def select(self, frames, expected, taps=1):
        self.tap.reset_mock()
        self.read.reset_mock()
        self.wait.reset_mock()
        self.read.side_effect = frames
        result = self.team.TeamFormationQuickSelectAction().run(self.ctx, self.args)
        self.assertIs(result, expected)
        self.assertEqual(self.tap.call_count, taps)
        if taps:
            self.tap.assert_called_once_with(self.ctx, "TestQuick", 639, 205)

    def test_delayed_selection_stays_read_only_and_normal_first_frame_is_fast(self):
        for x in (616, 617):
            final = self.row + [item("已上阵", x)]
            for stale in ([], [self.partial], [self.row, [], self.partial]):
                self.select([self.row, *stale, final, final], True)
                self.assertEqual(self.wait.call_count, len(stale) + 1)

    def test_no_matching_name_and_badge_in_one_frame(self):
        weak = self.row + [item("已上阵", 616, score=.23)]
        mismatch = self.row + [item("已上阵", 794)]
        name_lost = self.row[:-1] + [item("已上阵", 616)]
        for suffix in ([weak, mismatch, name_lost, self.row], [self.partial] * 4, [[]] * 4,
                       [self.chosen + [item("剧情", 616)]] * 4,
                       [self.row[:-1] + [item("夏娜", 663, 291), item("已上阵", 616)]],
                       [self.row[:-1] + [item("迪妮莎", 854, 291), item("已上阵", 794)]],
                       [None]):
            self.select([self.row, *suffix], False)
        self.select([self.partial] * 4, False, 0)

    def test_uncertain_existing_selection_is_read_only(self):
        number = self.row + [item("3", 620, 214)]
        weak = self.row + [item("已上阵", 616, score=.2)]
        self.select([self.partial, weak, number, self.chosen], True, 0)
        self.select([number] * 4, False, 0)

    def test_badge_loss_after_verified_change_cannot_trigger_another_toggle(self):
        self.select([self.row, self.chosen, self.row], False)

    def test_stop_in_wait_or_read_prevents_all_further_actions(self):
        self.wait.side_effect = [True, False]
        self.select([self.row, self.partial], False)
        self.assertEqual(self.read.call_count, 2)
        self.wait.side_effect = None
        def stop_on_verify(ctx, name):
            if name.endswith("Verify"):
                ctx.tasker.stopping = True
                return self.chosen
            return self.row
        self.select(stop_on_verify, False)
        self.select([], False, 0)

    def test_removal_requires_two_clean_frames_and_never_accepts_a_damaged_badge(self):
        for frames, expected in (([self.partial] * 4, False), ([self.row, self.chosen, [], self.row], False),
                                 ([self.chosen, self.partial, self.row, self.row], True)):
            self.read.side_effect = frames
            self.assertIs(self.team._verify_formation_toggle(
                self.ctx, "Quick", ["迪妮莎"], "迪妮莎", 639, False), expected)
        self.tap.assert_not_called()

    def test_animated_partial_lineup_cannot_fall_through_to_start(self):
        path = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/mainline/mainline_advance.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        for source in ("MainlineStageStartBattle", "MainlineAdvanceLoop"):
            route = nodes[source]["next"]
            self.assertLess(route.index("MainlineFormationEmpty"), route.index("MainlineFormationRosterReady"))
            self.assertNotIn("MainlineFormationReadyCheck", route)
        guard = nodes["MainlineFormationRosterReady"]
        self.assertEqual(guard["recognition"], "And")
        self.assertEqual(guard["all_of"], ["MainlineFormationReadyCheck", "MainlineFormationLineupReady"])
        self.assertEqual(guard["next"], ["MainlineFormationTooFewStop", "MainlineFormationStartBattle"])
        node = {"enabled": True, "recognition": {"param": {"custom_recognition_param": {}}}}
        self.ctx.get_node_data = lambda _: node
        probe = self.team.MainlineFormationLineupReadyRecognition()
        argv = SimpleNamespace(node_name="Ready", image=object())
        with patch.object(self.team, "ocr_roi") as read:
            self.assertTrue(probe.analyze(self.ctx, argv))  # Empty roles keep the current team.
            read.assert_not_called()
            for names in (("伊卡菈", "爱弥儿", "迪妮莎", "露比", "夏娜"),
                          ("夏娜", "陈书闲", "真咲", "奥莉薇恩", "婕丝&西蒙")):
                options = node["recognition"]["param"]["custom_recognition_param"]
                options["target_roles"] = "、".join(names[1:])
                rows = [item(role, 230 + i * 194, 551) for i, role in enumerate(names)]
                for current in (rows[:1], rows[:4], rows[:4] + [dict(rows[4], score=.2)],
                                rows + [item("美琪", 230, 551)], rows[:4] + [dict(rows[4], text=names[0])]):
                    read.return_value = current
                    self.assertFalse(probe.analyze(self.ctx, argv))
                read.return_value = rows
                self.assertTrue(probe.analyze(self.ctx, argv))
            node["enabled"] = False
            read.reset_mock()
            self.assertTrue(probe.analyze(self.ctx, argv))
            read.assert_not_called()
            self.ctx.tasker.stopping = True
            self.assertFalse(probe.analyze(self.ctx, argv))
