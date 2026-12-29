"""Two writers share a real temporary directory, no game or user configuration."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from maa_resonance.logic.trade_restock import RestockError, RestockJournal


class RestockStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.uid = "70006543"
        self.city = "岚心城"
        self.store = RestockJournal(self.root, self.uid, self.city)

    def race(self, attempt):
        barrier = Barrier(2, timeout=5)

        def run(_):
            store = RestockJournal(self.root, self.uid, self.city)
            barrier.wait()
            try:
                return attempt(store)
            except RestockError:
                return None

        with ThreadPoolExecutor(2) as pool:
            winners = [result for result in pool.map(run, (1, 2)) if result]
        self.assertEqual(len(winners), 1)
        return winners[0]

    def test_competing_instances_may_only_confirm_and_pay_once(self):
        reserved = self.race(lambda store: store.reserve(None, 103, 2))
        with self.assertRaises(RestockError):
            self.store.check()
        stocked = self.store.confirm(reserved, 101)
        paying = self.race(lambda store: store.paying(stocked, retry=False))
        with self.assertRaises(RestockError):
            self.store.verify_reservation(reserved)
        self.assertNotIn(self.uid, str(self.store.path.name) + self.store.path.read_text("utf8"))
        self.store.finish(paying)
        self.assertIsNone(self.store.check())

    def test_completed_visit_does_not_unlock_an_identical_later_order(self):
        def order():
            stocked = self.store.confirm(self.store.reserve(None, 103, 2), 101)
            return self.store.paying(stocked, retry=False)
        earlier = order()
        self.store.finish(earlier)
        later = order()
        self.assertNotEqual(earlier["id"], later["id"])
        with self.assertRaises(RestockError):
            self.store.finish(earlier)
        with self.assertRaises(RestockError):
            self.store.paying(earlier, retry=True)
        self.store.finish(later)

    def test_only_one_authorized_retry_can_claim_the_original_payment(self):
        stocked = self.store.confirm(self.store.reserve(None, 103, 2), 101)
        paying = self.store.paying(stocked, retry=False)
        repeated = self.race(lambda store: store.paying(paying, retry=True))
        with self.assertRaises(RestockError):
            self.store.paying(paying, retry=True)
        with self.assertRaises(RestockError):
            self.store.paying(repeated, retry=True)
        with self.assertRaises(RestockError):
            self.store.finish(paying)
        with self.assertRaises(RestockError):
            self.store.check()
        self.store.finish(repeated)

    def test_every_batch_requires_the_previous_balance(self):
        stocked = self.store.confirm(self.store.reserve(None, 103, 10), 93)
        for before, count in ((92, 1), (94, 1), (93, 0), (93, 11), (True, 1), (93, True)):
            with self.subTest(before=before, count=count), self.assertRaises(RestockError):
                self.store.reserve(stocked, before, count)
        reserved = self.store.reserve(stocked, 93, 2)
        with self.assertRaises(RestockError):
            self.store.confirm(reserved, 92)
        second = self.store.confirm(reserved, 91)
        self.assertEqual(self.store.check(), second)
        self.assertEqual(second["used"], 12)

    def test_invalid_records_are_never_treated_as_no_record(self):
        valid = self.store.confirm(self.store.reserve(None, 103, 2), 101)
        for bad in ("", "{", "null", "[]", *(
            json.dumps(dict(valid, **fields)) for fields in (
                dict(key="unknown"), dict(city="海角城"), dict(phase="unknown"), dict(id=None),
                dict(version=True), dict(version=2), dict(pending=1), dict(used=True),
                dict(initial=1), dict(used=0), dict(used=200), dict(phase="confirming"),
            )
        )):
            with self.subTest(bad=bad):
                self.store.path.write_text(bad, encoding="utf8")
                with self.assertRaises(RestockError):
                    self.store.check()
                with self.assertRaises(RestockError):
                    self.store.reserve(None, 100, 2)
                self.assertEqual(self.store.path.read_text("utf8"), bad)

    def test_failed_flush_keeps_the_preceding_record_and_removes_temporary(self):
        reserved = self.store.reserve(None, 103, 2)
        with patch("maa_resonance.logic.trade_restock.os.fsync", side_effect=OSError("disk full")):
            with self.assertRaises(RestockError):
                self.store.confirm(reserved, 101)
        self.store.verify_reservation(reserved)
        self.assertEqual(list(self.store.path.parent.glob("*.tmp")), [])

    def test_debit_verification_never_accepts_a_boolean_as_a_count(self):
        reserved = self.store.reserve(None, 3, 2)
        with self.assertRaises(RestockError):
            self.store.confirm(reserved, True)
