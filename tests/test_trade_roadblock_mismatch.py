"""Watch for a rejected roadblock encounter during the old start delay."""
import json
from pathlib import Path
import re
import unittest


BASE = "ManualTwoCityBusinessFight"
PATH = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
PIPE = json.loads(PATH.read_text("utf-8"))
STOP = BASE + "RoadblockMismatch"


class RoadblockMismatchTests(unittest.TestCase):
    def test_only_this_battle_error_stops_the_trade(self):
        stop = PIPE[STOP]
        ocr = stop["recognition"]
        self.assertEqual(ocr["type"], "Custom")
        self.assertEqual(ocr["param"]["custom_recognition"], "travel_battle_error_ocr")
        self.assertEqual(ocr["param"]["roi"], [315, 324, 650, 73])
        patterns = ocr["param"]["custom_recognition_param"]["expected"]
        for value, accepted in (
            ("拦路怪不匹配 method=battle.start_battle rc=2.2.3", True),
            ("拦路怪不匹配method=battle.start_battlerc=2.2.3", True),
            ("拦路怪不匹配", True),
            ("method=battle.start_battle rc=2.2.3", True),
            ("method=battle.start_battle", False),
            ("rc=2.2.3", False),
            ("method=battle.start_battle rc=2.2.4", False),
            ("method=battle.start_battle rc=2.2.3.1", False),
            ("其他错误 method=battle.start_battle rc=2.2.3", False),
            ("拦路怪不匹配 method=battle.start_battle rc=2.2.30", False),
            ("拦路怪不匹配 method=battle.start_battle rc=2.2.4", False),
            ("开始战斗", False), ("START BATTLE", False), ("", False),
        ):
            with self.subTest(value=value):
                self.assertEqual(any(re.search(p, value) for p in patterns), accepted)
        self.assertEqual(stop["action"]["type"], "Custom")
        action = stop["action"]["param"]
        self.assertEqual(action["custom_action"], "manual_two_city_business_stage")
        self.assertEqual(action["custom_action_param"]["terminal_status"], "failed")
        self.assertIn("重新登录", action["custom_action_param"]["detail"])
        self.assertEqual(stop["next"], "RunManualTwoCityBusinessDone")
        self.assertNotIn("on_error", stop)

    def test_poll_during_startup_then_restore_normal_battle_monitor(self):
        for entry in ("StartButton", "StartByOcr"):
            node = PIPE[BASE + entry]
            self.assertEqual(node["action"]["type"], "Click")
            elapsed = 0
            for target in ("CheckStart", "WaitStart", "Monitor"):
                self.assertNotIn("max_hit", node)
                elapsed += node["post_delay"]
                self.assertEqual(node["next"], [STOP, BASE + target])
                node = PIPE[BASE + target]
                self.assertEqual(node["action"]["type"], "DoNothing")
                if target == "CheckStart":
                    self.assertLessEqual(elapsed, 450)
            self.assertTrue(2000 <= elapsed <= 2500)
            self.assertLess(node["next"].index(STOP), node["next"].index(BASE + "StartByOcr"))
        self.assertNotIn(STOP, PIPE["ManualTwoCityBusinessTravelMonitor"]["next"])
