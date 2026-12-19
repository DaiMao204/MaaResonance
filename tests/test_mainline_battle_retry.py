"""Single retry for an unacknowledged mainline formation launch."""
from pathlib import Path
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import


FLOW = json.loads((Path(__file__).resolve().parents[1] /
                   "assets/resource/base/pipeline/mainline/mainline_advance.json").read_text("utf8"))
START = "MainlineFormationStartBattle"
RETRY = "MainlineFormationRetry"
NAMES = ("伊卡菈", "伊利亚德", "爱弥儿", "迪妮莎", "露比")


class MainlineLaunchRetryTest(TestCase):
    def setUp(self):
        with offline_agent_import():
            from agent import team_formation_action as team
        self.team = team
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.ctx.run_recognition = lambda name, image: SimpleNamespace(hit=True, box=[1164, 410, 70, 12])
        self.image = np.full((720, 1280, 3), 160, np.uint8)
        self.fresh = self.image.copy()
        self.fresh[210:445, 1150:1180] = 164
        self.watch = team.MainlineBattleLaunchRecognition()
        self.now = 0
        self.enterContext(patch.object(team, "time", SimpleNamespace(monotonic=lambda: self.now)))
        self.enterContext(patch.object(team, "sleep_with_stop", return_value=True))
        self.enterContext(patch.object(team, "is_top_back_button_visible", return_value=True))
        self.capture = self.enterContext(patch.object(team, "safe_screencap", return_value=self.fresh))

    def analyze(self, now, node=RETRY, task=1, image=None):
        self.now = now
        return self.watch.analyze(self.ctx, SimpleNamespace(
            node_name=node, task_detail=SimpleNamespace(task_id=task),
            image=self.image if image is None else image))

    def prime(self):
        self.assertTrue(self.analyze(0, START))
        for now in (1, 2, 4, 6, 7.99):
            self.assertIsNone(self.analyze(now))

    def test_only_formation_uses_one_retry_after_every_original_outcome(self):
        first, retry = FLOW[START], FLOW[RETRY]
        self.assertEqual(first["next"], retry["next"] + [RETRY])
        for name in ("CombatEquipmentFullStop", "MainlineFormationTooFewStop", "MainlineClarityRecovery",
                     "MainlineClarityDisabledStop", "MainlineClarityLowPrompt", "MainlineDifficultyWarnPrompt",
                     "MainlineManualStory", "MainlineBattleAuto", "MainlineBattleDefeatStop",
                     "MainlineSettleNextTemplate", "MainlineSettleNextOcr"):
            self.assertIn(name, retry["next"])
        self.assertEqual([k for k,v in FLOW.items() if RETRY in v.get("next", [])], [START])
        for node in (first, retry):
            self.assertEqual(node["custom_recognition"], "mainline_battle_launch")
            self.assertEqual(node["custom_action"], "guarded_click")
            self.assertEqual(node["on_error"], ["MainlineFormationUnconfirmedStop"])
            self.assertEqual(node["post_delay"], 350)
        self.assertNotIn(START, retry["next"])
        self.assertEqual(FLOW["MainlineFormationStartLabel"]["roi"], [1110, 240, 170, 340])

    def test_confirmation_cost_only_on_persistent_unaccepted_launch(self):
        with patch.object(self.team, "_retry_lineup", return_value=NAMES) as check:
            self.prime()
            check.assert_not_called()
            self.capture.assert_not_called()
            self.assertEqual(self.analyze(8.1), [1164, 410, 70, 12])
            self.assertEqual(check.call_count, 3)
            self.capture.assert_called_once()
            self.assertIsNone(self.analyze(9))

    def test_lost_context_or_any_intervening_transition_kills_retry(self):
        with patch.object(self.team, "_retry_lineup", return_value=NAMES):
            for region in ((0, 0, 1280, 720), (350, 320, 570, 80), (430, 150, 143, 365),
                           (1140, 130, 120, 480)):
                x, y, w, h = region
                changed = self.image.copy()
                changed[y:y+h, x:x+w] = 0
                self.prime()
                self.assertIsNone(self.analyze(8.0, image=changed))
                self.assertIsNone(self.analyze(9))
            self.prime()
            self.assertIsNone(self.analyze(8.01, task=2))
            self.assertIsNone(self.analyze(8.40))
            self.prime()
            self.assertIsNone(self.analyze(15))
            self.prime()
            self.ctx.tasker.stopping = True
            self.assertIsNone(self.analyze(8.5))
            self.capture.assert_not_called()

    def test_frozen_invalid_and_obscured_fresh_frames_are_never_retried(self):
        for image in (None, self.image, self.image[:200], np.zeros_like(self.image)):
            with patch.object(self.team, "_retry_lineup", return_value=NAMES):
                self.capture.return_value = image
                self.prime()
                self.assertIsNone(self.analyze(8))
                self.assertIsNone(self.analyze(9))
        self.capture.return_value = self.fresh
        for observation in (None, NAMES[::-1]):
            with patch.object(self.team, "_retry_lineup", side_effect=[NAMES, NAMES, observation]):
                self.prime()
                self.assertIsNone(self.analyze(8))
                self.assertIsNone(self.analyze(9))

    def test_no_inference_from_a_header_or_partial_team(self):
        entries = [dict(text=name, box=[x - 40, 545, 80, 22], score=.99)
                   for name,x in zip(NAMES, (251,445,639,833,1027))]
        with patch.object(self.team, "_formation_page", return_value=("formation", (1076, 51))):
            for rows, expected in ((entries, NAMES), (entries[:-1], None),
                                   (entries+[dict(entries[0], text="夏娜")], None),
                                   (entries[:-1]+[dict(entries[-1], score=.1)], None)):
                with patch.object(self.team, "ocr_roi", side_effect=[[], rows]):
                    self.assertEqual(self.team._retry_lineup(self.ctx, self.image), expected)
            for message in ("装备空间不足", "出战人数不得低于5人", "战斗已开始", "请选择", "网络错误"):
                with patch.object(self.team, "ocr_roi", side_effect=[[dict(entries[0], text=message)], entries]):
                    self.assertIsNone(self.team._retry_lineup(self.ctx, self.image))
