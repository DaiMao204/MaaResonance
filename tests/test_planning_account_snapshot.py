import json
import tempfile
import unittest
from pathlib import Path

from maa_resonance.logic.planning.account_snapshot import (
    load_merged_module_snapshot,
    save_account_snapshot_sections,
)


class PlanningAccountIdentityTest(unittest.TestCase):
    def test_rejects_conflicting_account_in_either_source(self):
        with tempfile.TemporaryDirectory() as directory:
            trade = Path(directory) / "trade.json"
            module = Path(directory) / "island.json"
            for wrong_uid_path in (trade, module):
                with self.subTest(path=wrong_uid_path.name):
                    for path in (trade, module):
                        uid = "222222" if path == wrong_uid_path else "111111"
                        path.write_text(json.dumps({"uid": uid}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_merged_module_snapshot(module, trade_account_path=trade, expected_uid="111111")

    def test_preserves_conflicting_or_unreadable_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prison.json"
            for initial in ('{"uid":"222222","prison":{"level":15}}', "{", "[]"):
                with self.subTest(initial=initial):
                    path.write_text(initial, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        save_account_snapshot_sections(path, uid="111111", prison={"level":1})
                    self.assertEqual(path.read_text(encoding="utf-8"), initial)

    def test_verified_account_can_use_legacy_fields_and_create_module_state(self):
        with tempfile.TemporaryDirectory() as directory:
            trade = Path(directory) / "trade.json"
            module = Path(directory) / "prison.json"
            initial = '{"trade":{"available_cities":["海角城"]}}'
            trade.write_text(initial, encoding="utf-8")
            save_account_snapshot_sections(module, uid="111111", prison={"level":8})
            snapshot = load_merged_module_snapshot(module, trade_account_path=trade, expected_uid="111111")
            self.assertEqual((snapshot.uid, snapshot.available_cities, snapshot.prison.level), ("111111", ["海角城"], 8))
            self.assertEqual(trade.read_text(encoding="utf-8"), initial)
