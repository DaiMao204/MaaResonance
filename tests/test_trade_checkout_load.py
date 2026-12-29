"""MuMu 1600x900 -> 1280x720, 2026-12-30, AutoTwoCityBusiness.

Checkout and line are original MaaFramework boxes. The two subsequent error
screens had byte-identical cargo fields. Store only [1070,360,210,72] BGR.
restock_frames retains only drawer, counter and button boxes from the two
preceding uses (text, rect, score), in time order. PROBE comes from native
5.12.1 replay of the cargo field. Prices for the mock market,
changes to the boxes and the sale layout are synthetic. No account/network I/O.
"""
from contextlib import ExitStack
from copy import deepcopy
import json
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_live_checkout import params
from tests.test_trade_runtime_fix import ROOT, isolated_book_account, trade


DATA = ROOT / "tests/fixtures/numeric_ocr"
SAMPLES = json.loads((DATA / "checkout_load.json").read_text("utf8"))
PROBE = [
    {"text": "12+1242", "box": [1127, 388, 68, 15], "score": .999656},
    {"text": "/1254", "box": [1189, 387, 55, 15], "score": .943759},
]


def detail(rows):
    return SimpleNamespace(hit=bool(rows), all_results=rows)


class CheckoutLoadTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "quote_trade_cart", side_effect=AssertionError("no network")))
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=self.frame))
        self.tap = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def prepare(self, name="mumu_014307"):
        sample = deepcopy(SAMPLES[name])
        with np.load(DATA / "checkout_load.npz", allow_pickle=False) as fields:
            self.frame[360:432, 1070:1280] = fields[name]
        loads = sample["loads"]
        leg = dict(buy_city="岚心城", sell_city="海角城", goods=list(loads),
                   purchase_candidates=[dict(name=n, buy_price=1400, single_profit=1300) for n in loads])
        self.state.clear()
        self.state.update(
            trade_phase="buy", current_city=leg["buy_city"], selected_buy_goods=list(loads),
            selected_buy_goods_actual_load=loads, buy_selection_initial_cargo_load=dict(used=12, capacity=1254),
            buy_selection_verified_cargo_load=dict(used=1254, capacity=1254),
            result=dict(summary=dict(legs=[leg]), market=dict(source="live", refresh_time=int(time.time()), interval=600)),
        )
        self.ctx.tasker.stopping = False
        self.ctx.run_recognition.reset_mock()
        self.tap.reset_mock()
        self.capture.reset_mock()
        return sample

    def submit(self, sample, probe=PROBE, stop=False):
        def observe(node, image, override):
            self.assertIs(image, self.frame)
            if node == "ManualTwoCityCheckoutBuy":
                return detail(sample["checkout"])
            if node == "ManualTwoCityCheckoutBuyLoad":
                return detail(sample["line"])
            self.assertEqual(override[node]["roi"], trade.BUY_PAGE_CARGO_LOAD_PROBE_ROI)
            self.assertFalse(override[node].get("only_rec"))
            if stop:
                self.ctx.tasker.stopping = True
            return detail(probe)

        self.ctx.run_recognition.side_effect = observe
        return trade.ManualTwoCityBusinessSubmitTradeAction().run(self.ctx, params(side="buy"))

    def test_native_overlapping_digit_uses_selection_roi_on_the_same_frame(self):
        for name in SAMPLES:
            with self.subTest(name=name):
                sample = self.prepare(name)
                self.assertTrue(self.submit(sample), self.state.get("terminal_reason"))
                self.capture.assert_called_once()
                self.assertEqual(self.ctx.run_recognition.call_count, 2)
                self.tap.assert_called_once_with(self.ctx, (1074, 647), 0)
                order = self.state["trade_preview"]
                self.assertEqual(order["total"], sample["amount"])
                self.assertEqual(order["load"], dict(initial=12, delta=1242, capacity=1254))
                self.assertEqual(order["goods"], sample["loads"])
                self.assertTrue(order["dispatched"])

    def test_readable_cart_needs_no_probe(self):
        sample = self.prepare()
        sample["checkout"] = [r for r in sample["checkout"] if r["text"] not in ("2/1254", "12+1242")] + PROBE
        self.assertTrue(self.submit(sample))
        self.ctx.run_recognition.assert_called_once()
        self.tap.assert_called_once()

    def test_original_restock_then_cancel_and_restart_before_checkout(self):
        traces = json.loads((DATA / "restock_frames.json").read_text("utf8"))
        self.assertEqual(set(traces), set(SAMPLES))
        account = self.enterContext(ExitStack())
        first = self.prepare("mumu_013359")
        leg = self.state["result"]["summary"]["legs"][0]
        isolated_book_account(account, self.state, leg)
        uid = self.state["uid"]
        leg["restock"] = 2
        self.enterContext(patch.object(trade.time, "sleep"))

        def play(name):
            frames = iter(traces[name])

            def recognize(node, image, override):
                expected, boxes = next(frames)
                self.assertEqual(node, "ManualTwoCity" + expected)
                return detail([dict(text=t, box=b, score=s) for t, b, s in boxes])

            self.ctx.run_recognition.side_effect = recognize
            self.assertTrue(trade.ManualTwoCityBusinessUseBuyBooksAction().run(self.ctx, None),
                            self.state.get("terminal_reason"))
            return trade._manual_two_city_buy_book_usage()

        usage = play("mumu_013359")
        self.assertEqual((usage["checkpoint"]["initial"], usage["used"]), (103, 2))
        self.assertEqual(self.ctx.run_recognition.call_count, 12)
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], [
            (1081, 102), (922, 167), (827, 387), (981, 534), (1081, 102), (1082, 104),
        ])
        self.tap.reset_mock()
        # Simulate an unreadable second crop. No order should be dispatched.
        self.assertFalse(self.submit(first, probe=[]))
        self.tap.assert_not_called()
        second = self.prepare("mumu_014307")
        self.state.update(uid=uid, account_identity_uid=uid, account_identity_confirmed=True)
        self.state["result"]["summary"]["legs"][0]["restock"] = 2
        usage = play("mumu_014307")
        self.assertEqual((usage["used"], usage["previously_stocked"]), (0, True))
        self.ctx.run_recognition.assert_not_called()
        self.tap.assert_not_called()
        self.assertTrue(self.submit(second), self.state.get("terminal_reason"))
        self.tap.assert_called_once_with(self.ctx, (1074, 647), 0)
        self.assertEqual(self.state["trade_preview"]["total"], second["amount"])
        self.assertEqual(self.state["trade_preview"]["goods"], second["loads"])
        self.assertEqual(self.state["trade_preview"]["restock_id"], usage["checkpoint"]["id"])

    def test_other_buy_and_sell_pixels_with_simulated_overlapping_boxes(self):
        # The strips and left operands are from older ADB runs. Only the
        # split boxes are simulated, including the repeated digit.
        cases = (("steady", 0, 206, True), ("auto", 21, 998, True),
                 ("handbook", 1187, 1183, False), ("tower", 800, 798, False),
                 ("loaded", 1009, 1006, False), ("sell23", 1027, 1027, False))
        with np.load(DATA / "trade_720p.npz", allow_pickle=False) as strips:
            for key, base, delta, buying in cases:
                with self.subTest(key=key):
                    self.frame[382:410, 1095:1251] = strips[key]
                    left = str(base) + ("+" if buying else "-") + str(delta)
                    boxes = [dict(PROBE[0], text=left), dict(PROBE[1], text=left[-1] + "/1170")]
                    row = trade._ocr_entries_from_detail(detail(boxes), include_score=True)
                    candidate = trade.overlapping_cart(row, self.frame, buying=buying, initial=base,
                                                       capacity=1170, selected=base + delta if buying else None)
                    self.assertEqual(candidate, (base, delta, 1170))
                    probe = trade._ocr_entries_from_detail(
                        detail([boxes[0], dict(boxes[1], text="/1170")]), include_score=True,
                    )
                    self.assertTrue(trade.confirm_cart_probe(probe, candidate, buying=buying))
                    self.assertFalse(trade.confirm_cart_probe(probe, candidate, buying=not buying))
                    self.assertFalse(trade.confirm_cart_probe(row, candidate, buying=buying))

    def test_any_missing_conflicting_or_weak_evidence_fails_without_payment(self):
        for kind in ("wrong_delta", "wrong_base", "wrong_cap", "score", "unknown", "extra", "weak_extra",
                     "no_overlap", "other_digit", "weak_primary", "clipped", "stale", "blank", "missing",
                     "no_separator", "still_duplicated", "overlay", "no_total", "no_button", "stop", "after_stop",
                     "amount_conflict", "no_initial", "wrong_goods", "bad_position", "weak_sign"):
            with self.subTest(kind=kind):
                sample = self.prepare()
                rows = sample["checkout"]
                suffix = next(r for r in rows if r["text"] == "2/1254")
                probe = deepcopy(PROBE)
                if kind == "wrong_delta":
                    probe[0]["text"] = "12+1241"
                if kind == "wrong_base":
                    probe[0]["text"] = "11+1243"
                if kind == "wrong_cap":
                    probe[1]["text"] = "/1255"
                if kind == "score":
                    probe[1]["score"] = .58
                if kind == "unknown":
                    del probe[0]["score"]
                if kind in ("extra", "weak_extra", "weak_sign"):
                    probe.append(dict(probe[1], text="-" if kind == "weak_sign" else "7",
                                      score=.99 if kind == "extra" else .21))
                if kind == "no_overlap":
                    suffix["box"][0] += 12
                if kind == "other_digit":
                    suffix["text"] = "3/1254"
                if kind == "weak_primary":
                    suffix["score"] = .46
                if kind == "clipped":
                    probe[0]["box"][3] = 2
                if kind == "bad_position":
                    probe[1]["box"][1] += 18
                if kind == "stale":
                    self.state["buy_selection_verified_cargo_load"]["used"] -= 1
                if kind == "no_initial":
                    self.state.pop("buy_selection_initial_cargo_load")
                if kind == "wrong_goods":
                    self.state["selected_buy_goods_actual_load"]["刀具"] -= 1
                if kind == "blank":
                    self.frame.fill(0)
                if kind == "missing":
                    probe.clear()
                if kind == "no_separator":
                    probe = sample["line"]
                if kind == "still_duplicated":
                    probe[1] = suffix
                if kind == "overlay":
                    rows.append(dict(suffix, text="是否确认支付", box=[905, 602, 103, 21]))
                if kind == "no_button":
                    rows.remove(next(r for r in rows if r["text"] == "买入"))
                if kind == "no_total":
                    rows.remove(next(r for r in rows if r["text"] == str(sample["amount"])))
                if kind == "amount_conflict":
                    rows.append(dict(suffix, text="1", box=[1160, 538, 19, 22]))
                if kind == "stop":
                    self.ctx.tasker.stopping = True
                self.assertFalse(self.submit(sample, probe, stop=kind == "after_stop"))
                self.assertNotIn("trade_preview", self.state)
                self.assertFalse(trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None))
                self.tap.assert_not_called()
                self.assertLessEqual(self.capture.call_count, 1)

    def test_quantity_and_price_failure_have_different_explanations(self):
        for remove, expected in (("12+1242", "载货量"), ("1931158", "含税实付")):
            sample = self.prepare()
            sample["checkout"] = [r for r in sample["checkout"] if r["text"] != remove]
            self.assertFalse(self.submit(sample))
            self.assertIn(expected, self.state["terminal_reason"])
            self.tap.assert_not_called()

    def test_selection_crops_share_one_capture_and_reject_conflicting_counts(self):
        for other, accepted in (("12+1242 / 1254", True), ("12+1241 / 1254", False),
                                ("11+1243 / 1254", False), ("12+1242 / 1255", False)):
            self.prepare()
            with self.subTest(other=other):
                wide = [dict(PROBE[0], text=other, box=[1125, 386, 119, 19])]
                self.ctx.run_recognition.side_effect = [detail(PROBE), detail(wide)]
                result, _ = trade._manual_two_city_probe_buy_page_cargo_load(self.ctx, "Selection", 1254)
                self.assertEqual(bool(result), accepted)
                self.capture.assert_called_once()
                self.assertTrue(all(c.args[1] is self.frame for c in self.ctx.run_recognition.call_args_list))
                self.tap.assert_not_called()
