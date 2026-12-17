"""Replay the standalone AutoBattle return to a city after chapter 8-2."""
import json
from pathlib import Path
import re
import unittest


BASE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/combat"


class AutoBattleCitySettlementTests(unittest.TestCase):
    def setUp(self):
        self.nodes = json.loads((BASE / "battle_autoplay.json").read_text(encoding="utf-8"))

    def test_only_successful_report_next_taps_enable_city_completion(self):
        nodes = self.nodes
        self.assertEqual(nodes["AutoBattleStart"]["custom_recognition"], "manual_two_city_business_fight_active")
        self.assertEqual(nodes["AutoBattleStart"]["next"], ["AutoBattleSettlementPoll01"])
        initial = nodes["AutoBattleSettlementPoll01"]
        after = nodes["AutoBattleSettlementAfterNext"]
        self.assertNotIn("AutoBattleSettleExitedToCity", initial["next"])
        self.assertEqual(after["next"], initial["next"] + ["AutoBattleSettleExitedToCity"])
        self.assertEqual(after["on_error"], ["AutoBattleSettlementFailed"])
        sources = [name for name, node in nodes.items() if "AutoBattleSettlementAfterNext" in node.get("next", [])]
        self.assertCountEqual(sources, ["AutoBattleSettleNextTapByTemplate", "AutoBattleSettleNextTapByOcr"])
        for name in sources:
            self.assertEqual(nodes[name]["custom_action"], "guarded_click")
            self.assertFalse(nodes[name].get("on_error"))
        # PC 02:10:43–50. The mission overlay covers the first result, then
        # the report reappears before returning to the city.
        route = [
            "AutoBattleStart", "AutoBattleSettlementPoll01", "AutoBattleSettleNextTapByTemplate",
            "AutoBattleSettlementAfterNext", "AutoBattleSettleMissionTap", "AutoBattleSettlementPoll01",
            "AutoBattleSettleNextTapByTemplate", "AutoBattleSettlementAfterNext",
            "AutoBattleSettleExitedToCity", "AutoBattleDone",
        ]
        for source, target in zip(route, route[1:]):
            self.assertIn(target, nodes[source]["next"])

    def test_city_requires_both_icon_and_localized_text_not_task_name_or_help(self):
        city = self.nodes["AutoBattleSettleExitedToCity"]
        self.assertEqual(city["recognition"], "And")
        self.assertEqual(city["action"], "DoNothing")
        self.assertEqual(city["next"], ["AutoBattleDone"])
        icon, labels = [self.nodes[name] for name in city["all_of"]]
        self.assertEqual((icon["recognition"], icon["template"]), ("TemplateMatch", "fame.png"))
        self.assertEqual(labels["recognition"], "OCR")

        def contains(region, box):
            x, y, w, h = region
            a, b, c, d = box
            return x <= a and y <= b and a + c <= x + w and b + d <= y + h

        def hit(score, text, box, confidence):
            return (score >= icon["threshold"] and contains(labels["roi"], box)
                    and confidence >= labels["threshold"] and any(re.search(p, text) for p in labels["expected"]))

        # Actual #50 PC screenshot scores from the local OCR and template models.
        fame = [96, 654, 127, 20]
        self.assertTrue(contains(icon["roi"], [38, 647, 45, 44]))
        self.assertTrue(hit(.979615, "声望等级：20级", fame, .989))
        self.assertTrue(hit(.979615, "城市发展度", [175, 593, 101, 25], .997))
        self.assertFalse(hit(.194280, "声望等级：20级", fame, .989))
        self.assertFalse(hit(.979615, "声望等级：20级", fame, .2))
        self.assertFalse(hit(.979615, "城市发展度", [1010, 148, 107, 25], .997))
        for text in ("帮助手册", "作战胜利", "任务完成", "在7号自由港与莉薇娅对话"):
            self.assertFalse(hit(.979615, text, fame, .999))
