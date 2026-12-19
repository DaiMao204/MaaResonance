"""Mainline story-locked teams and one-shot battle launches on both controllers."""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import


class MainlineFixedFormationTest(unittest.TestCase):
    def test_launch_waits_for_a_result_without_reentering_formation(self):
        path = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/mainline/mainline_advance.json"
        nodes = json.loads(path.read_text("utf-8"))
        start = "MainlineFormationStartBattle"
        message = "MainlineFormationTooFewStop"
        for name in ("MainlineFormationConfirm", "MainlineFormationReadyCheck"):
            self.assertEqual(nodes[name]["next"], [message, start])
        for name in (start, "MainlineStageStartBattle"):
            node = nodes[name]
            self.assertNotIn(name, node["next"])
            self.assertNotIn("MainlineAdvanceLoop", node["next"])
            self.assertIn("MainlineClarityRecovery", node["next"])
            self.assertIn("MainlineDifficultyWarnPrompt", node["next"])
            self.assertIn("MainlineBattleAuto", node["next"])
            self.assertIn("MainlineManualStory", node["next"])
            self.assertIn("MainlineStorySkip", node["next"])
            self.assertEqual(node["on_error"], ["MainlineFormationUnconfirmedStop"])
            self.assertLessEqual(node["timeout"], 30000)
        self.assertNotIn("MainlineFormationReadyCheck", nodes[start]["next"])
        self.assertNotIn("MainlineFormationStrict", nodes[start]["next"])
        self.assertNotIn("MainlineFormationEmpty", nodes[start]["next"])
        self.assertIn(message, nodes[start]["next"])
        self.assertEqual(nodes[message]["recognition"], "And")
        self.assertEqual(nodes[message]["all_of"], ["MainlineFormationReadyCheck", "MainlineFormationSizeNotice"])
        self.assertEqual(nodes[message]["custom_action"], "mainline_navigation_failed")
        reject = nodes["MainlineFormationSizeNotice"]
        self.assertEqual(reject["roi"], [360, 314, 560, 90])
        for text, hit in (("出战人数不得低于5人", True), ("出战人数不得低于3人", True),
                          ("剧情固定阵容", False), ("添加", False), ("出战人数不得低于", False)):
            self.assertEqual(bool(re.search(reject["expected"][0], text)), hit)

    def test_lock_banner_with_live_start_button_can_replace_clear_team(self):
        with offline_agent_import():
            from agent import team_formation_action as team
        lock = dict(text="剧情固定阵容", box=[581, 20, 154, 28], score=.99)
        start = dict(text="START BATTLE", box=[1163, 411, 72, 11], score=.98)
        for x in (1042, 1043):
            quick = dict(text="快速编队", box=[x, 41, 72, 22], score=.99)
            for title, button, expected in (
                (lock, start, True), (dict(lock, score=.1), start, False),
                (dict(lock, box=[10, 10, 80, 30]), start, False),
                (lock, dict(start, score=.1), False), (lock, dict(start, text="作战"), False),
                (dict(lock, text="阵容"), start, False),
            ):
                with (patch.object(team, "is_top_back_button_visible", return_value=True),
                      patch.object(team, "ocr_roi", side_effect=[[quick], [title], [button]])):
                    result = team._formation_page(None, "Test", object())
                    self.assertEqual(bool(result), expected)
                    if result:
                        self.assertEqual(result, ("formation", (x + 36, 52)))

    def test_lost_story_badge_never_toggles_the_captain(self):
        with offline_agent_import():
            from agent import team_formation_action as team
        members = [dict(text="伊卡菈", box=[122, 291, 51, 20]), dict(text="爱弥儿", box=[301, 291, 53, 20])]
        first = members + [dict(text="剧情", box=[75, 238, 50, 15])]
        second = members + [dict(text="已上阵", box=[257, 239, 40, 15])]
        ctx = SimpleNamespace(get_node_data=lambda _: {})
        args = SimpleNamespace(node_name="Quick", custom_action_param={"target_roles": "爱弥儿"})
        with (patch.object(team, "_ocr_quick_team_row", side_effect=[first, second, second]),
              patch.object(team, "_tap_point", return_value=True) as tap,
              patch.object(team, "sleep_with_stop", return_value=True)):
            self.assertTrue(team.TeamFormationQuickSelectAction().run(ctx, args))
            tap.assert_called_once_with(ctx, "Quick", 279, 205)
