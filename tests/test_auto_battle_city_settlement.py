"""Replay standalone AutoBattle returns to the city and dungeon screens."""
import json
from pathlib import Path
import re
import unittest


BASE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/combat"


class AutoBattleCitySettlementTests(unittest.TestCase):
    def setUp(self):
        self.nodes = json.loads((BASE / "battle_autoplay.json").read_text(encoding="utf-8"))

    def test_only_successful_report_next_taps_enable_city_and_dungeon_completion(self):
        nodes = self.nodes
        self.assertEqual(nodes["AutoBattleStart"]["custom_recognition"], "manual_two_city_business_fight_active")
        self.assertEqual(nodes["AutoBattleStart"]["next"], ["AutoBattleSettlementPoll01"])
        initial = nodes["AutoBattleSettlementPoll01"]
        after = nodes["AutoBattleSettlementAfterNext"]
        exits = ["AutoBattleSettleExitedToCity", "AutoBattleSettleExitedToDungeon",
                 "AutoBattleSettleExitedToPollution", "AutoBattleSettleExitedToEventOrBounty"]
        self.assertEqual(after["next"], initial["next"] + exits)
        for target in exits:
            sources = [name for name, node in nodes.items()
                       if target in node.get("next", []) or target in node.get("on_error", [])]
            self.assertEqual(sources, ["AutoBattleSettlementAfterNext"])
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

    def test_dungeon_requires_both_progress_fields_and_both_battle_fields(self):
        dungeon = self.nodes["AutoBattleSettleExitedToDungeon"]
        self.assertEqual(dungeon["recognition"], "And")
        self.assertEqual(dungeon["action"], "DoNothing")
        self.assertEqual(dungeon["next"], ["AutoBattleDone"])
        checks = [self.nodes[name] for name in dungeon["all_of"]]
        self.assertEqual(len(checks), 4)
        for node in checks:
            self.assertEqual((node["recognition"], node["action"]), ("OCR", "DoNothing"))
            self.assertFalse(node.get("next"))

        # Full-screen OCR boxes can extend past a crop during the transition.
        # Use their centres to check field placement independently of OCR cropping.
        def hit(node, row):
            text, score, (x, y, w, h) = row
            left, top, width, height = node["roi"]
            return (left <= x + w / 2 < left + width and top <= y + h / 2 < top + height
                    and score >= node["threshold"] and any(re.search(p, text) for p in node["expected"]))

        def matches(rows):
            return all(any(hit(node, row) for row in rows) for node in checks)

        # MuMu #68, 贡露城海滩. The second frame includes a triangle on the level.
        frames = [
            [("副本进度", .999421, [665, 614, 68, 21]), ("16.67%", .997618, [665, 585, 92, 29]),
             ("敌方等级：69", .996066, [1000, 551, 108, 19]), ("开始作战", .993144, [957, 575, 155, 56])],
            [("副本进度", .999322, [665, 614, 68, 21]), ("16.67%", .997568, [665, 585, 92, 29]),
             ("▲敌方等级：69", .929227, [977, 546, 133, 23]), ("开始作战", .999220, [1009, 586, 99, 38])],
        ]
        for rows in frames:
            self.assertTrue(matches(rows))
            for index, (text, score, box) in enumerate(rows):
                with self.subTest(field=text):
                    others = rows[:index] + rows[index + 1:]
                    self.assertFalse(matches([rows[index]]))
                    self.assertFalse(matches(others))
                    self.assertFalse(matches(others + [(text, .2, box)]))
                    self.assertFalse(matches(others + [(text, score, [1080, 90, 110, 23])]))
        rows = frames[-1]
        for value in ("0%", "0.00%", "16.67", "101%", "体力16%", "100.1%"):
            self.assertFalse(matches([rows[0], (value, .999, rows[1][2]), *rows[2:]]))

    def test_event_detail_or_bounty_needs_this_fights_next_receipt(self):
        from tests.live_acceptance import evaluate

        exit_name = "AutoBattleSettleExitedToEventOrBounty"
        node = self.nodes[exit_name]
        self.assertEqual(node["recognition"], "Or")
        self.assertEqual(node["any_of"], ["LaunchGameEventStageView", "LaunchGameBountyView"])
        self.assertEqual(node["action"], "DoNothing")
        self.assertEqual(node["next"], ["AutoBattleDone"])
        start = ["AutoBattleStart", "AutoBattleSettlementPoll01"]
        receipt = ["AutoBattleSettleNextTapByTemplate", "AutoBattleSettlementAfterNext"]
        end = [exit_name, "AutoBattleDone"]
        self.assertEqual(evaluate("AutoBattle", True, start + receipt + end, "")[0], "confirmed")
        for prefix in ([], start, receipt, start + receipt + start, start + receipt[1:],
                       start + ["EventStageFarmSettleNextTemplate", receipt[-1]],
                       start + ["AutoBattleSettlementFailed", start[-1]] + receipt):
            self.assertEqual(evaluate("AutoBattle", True, prefix + end, "")[0], "unverified", prefix)
