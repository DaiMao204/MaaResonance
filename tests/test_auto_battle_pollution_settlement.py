"""#95 PC and MuMu. The same pollution selector is visible before and after combat."""
import json
from pathlib import Path
import re
import unittest

from tests.live_acceptance import evaluate


BASE = Path(__file__).resolve().parents[1] / "assets/resource"
NODES = json.loads((BASE / "base/pipeline/combat/battle_autoplay.json").read_text("utf8"))
EXIT = "AutoBattleSettleExitedToPollution"
POLL = "AutoBattleSettlementPoll01"
AFTER = "AutoBattleSettlementAfterNext"
TAPS = ("AutoBattleSettleNextTapByTemplate", "AutoBattleSettleNextTapByOcr")


class AutoBattlePollutionSettlementTests(unittest.TestCase):
    def test_selector_requires_active_combat_and_a_successful_report_tap(self):
        self.assertEqual(NODES[EXIT]["action"], "DoNothing")
        self.assertEqual(NODES[EXIT]["next"], ["AutoBattleDone"])
        self.assertNotIn(EXIT, NODES[POLL]["next"])
        self.assertIn(EXIT, NODES[AFTER]["next"])
        self.assertEqual(NODES["AutoBattleStart"]["custom_recognition"], "manual_two_city_business_fight_active")
        for tap in TAPS:
            self.assertEqual(NODES[tap]["next"], [AFTER])
            self.assertEqual(NODES[tap]["custom_action"], "guarded_click")
            self.assertFalse(NODES[tap].get("on_error"))

        # Include the optional formation entrance. Cutting any required step
        # must disconnect the selector on both normal and error routes.
        def reachable(blocked):
            pending = ["AutoBattleEntry", "AutoBattleEnterFromFormation"]
            seen = set(blocked)
            while pending:
                name = pending.pop()
                if name in seen:
                    continue
                seen.add(name)
                for key in ("next", "on_error"):
                    pending.extend(NODES[name].get(key, []))
            return EXIT in seen

        self.assertTrue(reachable([]))
        for cut in (["AutoBattleStart"], [POLL], TAPS, [AFTER]):
            self.assertFalse(reachable(cut), cut)

    def test_cross_device_ocr_fields_must_be_present_on_the_same_frame(self):
        self.assertEqual(NODES[EXIT]["recognition"], "And")
        checks = [NODES[key] for key in NODES[EXIT]["all_of"]]
        self.assertEqual(len(checks), 4)
        for node in checks:
            self.assertEqual(node["recognition"], "OCR")
            self.assertEqual(node["action"], "DoNothing")
            self.assertFalse(node.get("next"))

        def hit(node, row):
            text, score, x, y = row
            a, b, w, h = node["roi"]
            return (a <= x < a + w and b <= y < b + h and score >= node["threshold"]
                    and any(re.search(p, text) for p in node["expected"]))

        def matches(rows):
            return all(any(hit(node, row) for row in rows) for node in checks)

        # Minimal OCR evidence from the two actual failed returns. The level
        # warning triangle is read as 个 on this PC.
        for device, rows in (
            ("MuMu", [("形态污染清理计划", .999870, 1152, 96), ("威胁等级", .997433, 616, 187),
                      ("敌方等级：21", .995022, 1089, 548), ("前往作战", .999326, 1099, 591)]),
            ("PC", [("形态污染清理计划", .999909, 1151, 96), ("威胁等级", .999615, 616, 187),
                    ("个敌方等级：21", .934364, 1089, 548), ("前往作战", .999327, 1099, 591)]),
        ):
            self.assertTrue(matches(rows), device)
            for i, (text, score, x, y) in enumerate(rows):
                with self.subTest(device=device, field=text):
                    rest = rows[:i] + rows[i + 1:]
                    self.assertFalse(matches(rest))
                    self.assertFalse(matches(rest + [(text, .25, x, y)]))
                    self.assertFalse(matches(rest + [(text, score, 210, 365)]))
            for other in ("作战胜利", "区域作战中心", "形态污染清理计划入口", "快速编队"):
                self.assertFalse(matches([(other, .999, 1150, 96), *rows[1:]]))
            for level in ("敌方等级", "敌方等级：0", "敌方等级：20%", "敌方等级：1000"):
                self.assertFalse(matches([*rows[:2], (level, .999, 1090, 549), rows[-1]]))

    def test_acceptance_never_borrows_a_receipt_from_another_fight_or_task(self):
        start = ["AutoBattleStart", POLL]
        end = [EXIT, "AutoBattleDone"]

        def outcome(nodes, success=True):
            return evaluate("AutoBattle", success, nodes, "已识别到战斗结果或退出画面。")[0]

        for tap in TAPS:
            receipt = [tap, AFTER]
            self.assertEqual(outcome(start + receipt + end), "confirmed")
            self.assertEqual(outcome(start + receipt + ["AutoBattleSettleMissionTap", POLL] + receipt + end),
                             "confirmed")
            self.assertEqual(outcome(start + receipt + ["", "AutoBattleSettlementFailed"], False), "failed")
            for prefix in ([], start, receipt, start + [AFTER], start + [tap],
                           start + receipt + start, start + receipt + [POLL],
                           start + ["EventStageFarmSettleNextTemplate", AFTER],
                           start + ["EventStageFarmBattleAuto", POLL] + receipt,
                           start + ["AutoBattleSettlementFailed", POLL] + receipt):
                self.assertEqual(outcome(prefix + end), "unverified", prefix)
