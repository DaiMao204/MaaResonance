"""Only synthetic IDs, schedules and receipts. No game or device access."""
from datetime import datetime, timedelta
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from maa_resonance.logic import auto_shop as store
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


NOW = datetime(2026, 12, 25, 12)
KEY = "black_moon_hq"
ITEM = dict(name="提神棒棒糖", period="weekly", currency="gold")


def post(snapshot, uid, count):
    store.record_shop_receipt(snapshot, uid, KEY, NOW, ITEM, count, "fixture", 100 * count)
    store.update_shop_schedule_state(snapshot, uid, KEY, "schedule", NOW, NOW + timedelta(days=3))


def write_account(path, uid, barrier):
    """Each child takes its own snapshot before either can commit."""
    with store.auto_shop_account_lock(path, uid):
        state = store.load_auto_shop_state(path)
        post(state, uid, 3)
        barrier.wait(timeout=20)
        store.save_auto_shop_state(path, state)


def check_busy(path, uid):
    try:
        with store.auto_shop_account_lock(path, uid):
            raise AssertionError("overlapping purchase session")
    except store.AutoShopBusy:
        return


def exit_with_lock(path):
    with store.auto_shop_account_lock(path, "A"):
        os._exit(0)  # Simulate an Agent crash without running any finally blocks.


class ShopConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "config" / "auto_shop_state.json"

    def test_overlapping_new_and_existing_accounts_keep_both_receipts_and_schedules(self):
        for first, second in (("A", "B"), ("B", "A")):
            a = store.load_auto_shop_state(self.path)
            b = store.load_auto_shop_state(self.path)
            post(a, first, 3)
            post(b, second, 2)
            store.save_auto_shop_state(self.path, a)
            store.save_auto_shop_state(self.path, b)
            # Follow-up balance evidence on the original mutable receipt.
            a["accounts"][first][KEY]["receipts"][-1]["balance_after"] = 10
            store.save_auto_shop_state(self.path, a)
            saved = store.load_auto_shop_state(self.path)
            self.assertEqual(set(saved["accounts"]), {"A", "B"})
            for uid, qty in ((first, 3), (second, 2)):
                self.assertFalse(store.should_run_shop(saved, uid, KEY, "schedule", NOW)[0])
                self.assertEqual(saved["accounts"][uid][KEY]["receipts"][-1]["quantity"], qty)
            self.assertEqual(saved["accounts"][first][KEY]["receipts"][-1]["balance_after"], 10)
        self.assertTrue(all(len(entry[KEY]["receipts"]) == 2 for entry in saved["accounts"].values()))
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_two_processes_can_save_different_accounts_and_never_overlap_one_account(self):
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        children = [ctx.Process(target=write_account, args=(self.path, uid, barrier)) for uid in ("A", "B")]
        for child in children:
            child.start()
        for child in children:
            child.join(35)
            self.assertEqual(child.exitcode, 0)
        self.assertEqual(set(store.load_auto_shop_state(self.path)["accounts"]), {"A", "B"})
        with store.auto_shop_account_lock(self.path, "A"):
            child = ctx.Process(target=check_busy, args=(self.path, "A"))
            child.start()
            child.join(20)
            self.assertEqual(child.exitcode, 0)
        with store.auto_shop_account_lock(self.path, "A"):
            self.assertTrue(self.path.exists())

    def test_unreadable_state_never_becomes_a_first_purchase(self):
        self.path.parent.mkdir()
        for raw in ("{", "[]", '{"accounts": []}', '{"accounts": {"A": null}}',
                    '{"accounts": {"A": {"black_moon_hq": null}}}',
                    '{"accounts": {"A": {"fuming": {"receipts": "bad"}}}}',
                    '{"accounts": {"A": {"chamber_mileage": {"receipts": [null]}}}}',
                    '{"accounts": {"A": {"black_moon_hq": {"receipts": [{}]}}}}'):
            with self.subTest(raw=raw):
                self.path.write_text(raw, encoding="utf8")
                with self.assertRaises(store.AutoShopStateError):
                    store.load_auto_shop_state(self.path)
                with self.assertRaises(store.AutoShopStateError):
                    store.save_auto_shop_state(self.path, {"accounts": {}})
                self.assertEqual(self.path.read_text("utf8"), raw)

    def test_process_exit_releases_lock_and_stale_snapshot_cannot_replace_receipt(self):
        child = multiprocessing.get_context("spawn").Process(target=exit_with_lock, args=(self.path,))
        child.start()
        child.join(20)
        self.assertEqual(child.exitcode, 0)
        with store.auto_shop_account_lock(self.path, "A"):
            a = store.load_auto_shop_state(self.path)
            b = store.load_auto_shop_state(self.path)
            post(a, "A", 3)
            post(b, "A", 2)
            store.save_auto_shop_state(self.path, a)
            with self.assertRaises(store.AutoShopStateError):
                store.save_auto_shop_state(self.path, b)
            self.assertEqual(store.load_auto_shop_state(self.path)["accounts"], a["accounts"])

    def test_failed_replacement_leaves_readable_record_and_no_shared_temporary(self):
        state = store.load_auto_shop_state(self.path)
        post(state, "A", 3)
        store.save_auto_shop_state(self.path, state)
        saved = self.path.read_bytes()
        post(state, "B", 1)
        with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(store.AutoShopStateError):
            store.save_auto_shop_state(self.path, state)
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))
        store.save_auto_shop_state(self.path, state)
        self.assertEqual(set(store.load_auto_shop_state(self.path)["accounts"]), {"A", "B"})

    def test_lock_contention_and_corruption_stop_before_entering_mall(self):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        argv = SimpleNamespace(node_name="AutoShop", custom_action_param=dict(
            hq_enabled=False, chamber_enabled=False, fuming_items="特殊武装改造特许:日*1",
            schedule_mode="force"))
        self.enterContext(patch.object(shop, "DEFAULT_AUTO_SHOP_STATE_PATH", self.path))
        self.enterContext(patch.object(shop, "open_drawer", return_value=(object(), [])))
        self.enterContext(patch.object(shop, "read_drawer_uid", return_value="A"))
        self.enterContext(patch.object(shop, "return_to_lobby"))
        enter = self.enterContext(patch.object(shop, "enter_mall_from_open_drawer", return_value=False))
        tap = self.enterContext(patch.object(shop, "tap_point"))
        action = shop.AutoShopRunAction()
        with store.auto_shop_account_lock(self.path, "A"):
            self.assertFalse(action.run(ctx, argv).success)
        self.path.write_text("{", encoding="utf8")
        self.assertFalse(action.run(ctx, argv).success)
        enter.assert_not_called()
        tap.assert_not_called()
        with store.auto_shop_account_lock(self.path, "A"):
            self.assertEqual(self.path.read_text("utf8"), "{")
