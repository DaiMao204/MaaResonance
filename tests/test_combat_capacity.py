"""Every battle launch handles the transient inventory warning before advancing."""
from pathlib import Path
import json
import re
import unittest


class InventoryNoticeTest(unittest.TestCase):
    def test_inventory_toast_blocks_all_formation_callers(self):
        paths = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline"
        nodes = {}
        for p in paths.rglob("*.json"):
            nodes.update(json.loads(p.read_text("utf-8-sig")))
        stop = "CombatEquipmentFullStop"
        notice = nodes[stop]
        self.assertEqual(notice["custom_action"], "combat_task_failed")
        self.assertNotIn("next", notice)
        self.assertEqual(notice["roi"], [418, 315, 444, 90])
        cases = (("装备空间不足", True), ("装备仓库已满", True), ("装备空缺", False), ("澄明度不足", False),
                 ("已上阵", False), ("仓库容量不足", False), ("前往作战", False))
        for text, expected in cases:
            self.assertEqual(any(re.search(rule, text) for rule in notice["expected"]), expected)
        starts = [key for key in nodes if key.endswith("FormationStartBattle")]
        self.assertGreaterEqual(len(starts), 5)
        for key in starts + ["MainlineStageStartBattle", "AutoBattleEnterFromFormation",
                             "AutoBattleClickTrainingStart", "AutoBattleRetryFormation"]:
            with self.subTest(node=key):
                start = nodes[key]
                self.assertLessEqual(start["post_delay"], 450)
                self.assertEqual(next(x for x in start["next"] if not x.startswith("[JumpBack]")), stop)
                if key.startswith("Mainline"):
                    continue
                settle = nodes[start["next"][1]]
                self.assertEqual(settle["recognition"], "DirectHit")
                self.assertEqual(settle["next"][0], stop)
                self.assertEqual(settle["action"], "DoNothing")
                self.assertNotIn(key, settle["next"])
