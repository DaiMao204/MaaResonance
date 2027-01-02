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

from maa_resonance.logic.numeric_glyphs import _ROWS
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

    def submit(self, sample, probe=PROBE, stop=False, *, stop_line=False, pending_probe=False,
               reset_line=False, native=None):
        def observe(node, image, override):
            self.assertIs(image, self.frame)
            if node == "ManualTwoCityCheckoutBuy":
                return detail(sample["checkout"])
            if node == "ManualTwoCityCheckoutBuyLoad":
                return detail(sample["line"])
            if node == "ManualTwoCityCheckoutBuyCargoLine":
                self.assertTrue(override[node]["only_rec"])
                self.assertEqual(override[node]["roi"], [1119, 381, 132, 30])
                if stop_line:
                    self.ctx.tasker.stopping = True
                if reset_line:
                    # Even a new task on the same route with identical data
                    # cannot own the checkout frame from the previous task.
                    trade._manual_two_city_state(reset=True).update(deepcopy(self.state))
                if native:
                    return native.run_recognition(node, image, override)
                return detail(sample["line"])
            self.assertEqual(override[node]["roi"], trade.BUY_PAGE_CARGO_LOAD_PROBE_ROI)
            self.assertFalse(override[node].get("only_rec"))
            if stop:
                self.ctx.tasker.stopping = True
            if pending_probe:
                self.state["transaction_verification_required"] = True
            if native:
                return native.run_recognition(node, image, override)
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

    def disputed_buy(self, digit="8"):
        # MuMu, 2027-01-01, Mande. Original load boxes and confidence.
        # The rest of the cart is simulated using the older checkout fixture.
        # Draw existing reference glyphs, not pixels from the incident.
        sample = self.prepare()
        sample["loads"]["刀具"] -= 84
        self.state["buy_selection_initial_cargo_load"]["used"] = 21
        self.state["buy_selection_verified_cargo_load"]["used"] = 1179
        rows = [r for r in sample["checkout"] if r["text"] not in ("12+1242", "2/1254")]
        rows.extend([
            dict(text="21+1158", box=[1126, 387, 70, 17], score=.999056),
            dict(text="3/1254", box=[1187, 386, 57, 17], score=.883952),
        ])
        sample["checkout"] = rows
        sample["line"] = [dict(text="21+1158 / 1254", box=[1119, 381, 132, 30], score=.904451)]
        probe = [
            dict(text="21+1158", box=[1126, 388, 67, 15], score=.997472),
            dict(text="/1254", box=[1189, 388, 55, 15], score=.935817),
        ]
        origins = (1129, 1139, 1147, 1158, 1166, 1175, 1184, 1198, 1208, 1216, 1225, 1235)
        self.frame.fill(0)
        for char, x in zip("21+115" + digit + "/1254", origins):
            bits = _ROWS[char]
            width = max(bits).bit_length()
            mask = np.asarray(bits)[:, None] >> np.arange(width - 1, -1, -1) & 1
            y = 395 - len(bits) // 2
            self.frame[y:y + len(bits), x:x + width] = mask[:, :, None] * 255
        return sample, probe

    def weak_duplicate_buy(self):
        # MuMu 2027-01-02 12:38:01. Checkout boxes from the failed order.
        # Probe and line from MaaFW 5.12.1 on the three later error screens
        # (identical cargo pixels). The rest of the UI uses the older fixture.
        sample = self.prepare("mumu_013359")
        sample["loads"]["画材"] = 72
        self.state["buy_selection_initial_cargo_load"]["used"] = 18
        rows = [r for r in sample["checkout"] if r["text"] not in ("12+1242", "2/1254", str(sample["amount"]))]
        sample["amount"] = 1494833
        rows.extend([
            dict(text=str(sample["amount"]), box=[1178, 539, 67, 18], score=.999867),
            dict(text="18+1236", box=[1125, 386, 70, 17], score=.999275),
            dict(text="6/1254", box=[1188, 387, 57, 18], score=.869007),
        ])
        sample["checkout"] = rows
        sample["line"] = [dict(text="18+1236/1254", box=[1119, 381, 132, 30], score=.982168)]
        probe = [
            dict(text="18+1236", box=[1127, 388, 67, 15], score=.999480),
            dict(text="/1254", box=[1189, 388, 55, 15], score=.940407),
        ]
        with np.load(DATA / "checkout_weak_suffix.npz", allow_pickle=False) as fields:
            self.frame[360:432, 1070:1280] = fields["mumu_123802"]
        return sample, probe

    def test_weak_repeated_digit_only_requests_independent_checkout_reads(self):
        # Keep the actual initial wide-area OCR and run the two new reads
        # natively on the unmodified BGR field from the later error screen.
        from tests.offline_ocr import OfflineOCR
        sample, _ = self.weak_duplicate_buy()
        self.assertTrue(self.submit(sample, native=OfflineOCR(ROOT)), self.state.get("terminal_reason"))
        self.capture.assert_called_once()
        self.assertEqual([c.args[0] for c in self.ctx.run_recognition.call_args_list], [
            "ManualTwoCityCheckoutBuy", "ManualTwoCityCheckoutBuyCargoProbe", "ManualTwoCityCheckoutBuyCargoLine",
        ])
        self.tap.assert_called_once_with(self.ctx, (1074, 647), 0)
        order = self.state["trade_preview"]
        self.assertEqual(order["load"], dict(initial=18, delta=1236, capacity=1254))
        self.assertEqual(order["goods"], sample["loads"])
        self.assertEqual(order["total"], 1494833)

    def test_new_task_with_identical_selection_cannot_submit_old_payment(self):
        sample, probe = self.weak_duplicate_buy()
        with patch.object(trade, "_PROFILE_UID", ""):
            self.assertFalse(self.submit(sample, probe, reset_line=True))
        replacement = trade._manual_two_city_state()
        self.assertIsNot(replacement, self.state)
        self.assertFalse(replacement.get("market_replan_failed"))
        self.assertFalse(self.state.get("trade_preview"))
        self.assertFalse(replacement.get("trade_preview"))
        self.tap.assert_not_called()

    def test_same_wrong_digit_in_both_boxes_does_not_match_the_field(self):
        sample, _ = self.weak_duplicate_buy()
        row = trade._ocr_entries_from_detail(detail(sample["checkout"][-2:]), include_score=True)
        for digit in "0123456789":
            with self.subTest(digit=digit):
                row[0]["text"] = "18+123" + digit
                row[1]["text"] = digit + "/1254"
                self.assertEqual(trade.weak_buy_overlap(row, self.frame), digit == "6")

    def test_old_field_with_weak_suffix_and_no_literal_slash_stays_blocked(self):
        # Only the suffix score is simulated. Native OCR of the earlier
        # fixture reads a confident "12+1242 11254" in the narrow line.
        from tests.offline_ocr import OfflineOCR
        sample = self.prepare()
        next(r for r in sample["checkout"] if r["text"] == "2/1254")["score"] = .86
        self.assertFalse(self.submit(sample, native=OfflineOCR(ROOT)))
        self.assertEqual(self.ctx.run_recognition.call_count, 3)
        self.tap.assert_not_called()
        self.assertNotIn("trade_preview", self.state)

    def test_weak_overlap_never_approves_a_guess_or_a_stale_order(self):
        for case in ("no_overlap", "wrong_digit", "low_left", "low_right", "different_row", "extra_box",
                     "blank", "extra_digit", "weak_probe", "split_probe", "wrong_capacity", "cut_line",
                     "weak_line", "no_slash", "wrong_line", "stale", "wrong_goods", "transfer",
                     "overlay", "stop_probe", "stop_line", "pending", "pending_probe", "no_price",
                     "unknown_score", "nonfinite_score", "missing_probe", "misaligned_probe"):
            with self.subTest(case=case):
                sample, probe = self.weak_duplicate_buy()
                rows = sample["checkout"]
                left, right = rows[-2:]
                line = sample["line"][0]
                if case == "no_overlap":
                    right["box"][0] += 8
                elif case == "wrong_digit":
                    right["text"] = "5/1254"
                elif case == "low_left":
                    left["score"] = .89
                elif case == "low_right":
                    right["score"] = .69
                elif case == "unknown_score":
                    del right["score"]
                elif case == "nonfinite_score":
                    right["score"] = float("nan")
                elif case == "no_price":
                    rows.remove(next(r for r in rows if r["text"] == str(sample["amount"])))
                elif case == "different_row":
                    right["box"][1] += 7
                elif case == "extra_box":
                    rows.append(dict(right, text="7", score=.12))
                elif case == "blank":
                    self.frame.fill(0)
                elif case == "extra_digit":
                    self.frame[390:401, 1194:1196] = 255
                elif case == "weak_probe":
                    probe[1]["score"] = .89
                elif case == "missing_probe":
                    probe.clear()
                elif case == "misaligned_probe":
                    probe[1]["box"][0] += 5
                elif case == "split_probe":
                    probe[1]["text"] = right["text"]
                elif case == "wrong_capacity":
                    probe[1]["text"] = "/1255"
                elif case == "cut_line":
                    line["box"][2] -= 1
                elif case == "weak_line":
                    line["score"] = .89
                elif case == "no_slash":
                    line["text"] = "18+1236 11254"
                elif case == "wrong_line":
                    line["text"] = "18+1235/1254"
                elif case == "stale":
                    self.state["buy_selection_initial_cargo_load"]["used"] = 17
                elif case == "wrong_goods":
                    sample["loads"]["画材"] = 71
                elif case == "transfer":
                    self.state["initial_transfer_pending"] = True
                elif case == "overlay":
                    rows.append(dict(left, text="是否确认支付", box=[905, 602, 103, 21]))
                elif case == "pending":
                    self.state["transaction_verification_required"] = True
                self.assertFalse(self.submit(sample, probe, stop=case == "stop_probe", stop_line=case == "stop_line",
                                             pending_probe=case == "pending_probe"))
                self.tap.assert_not_called()
                self.assertNotIn("trade_preview", self.state)
                self.assertLessEqual(self.capture.call_count, 1)
                self.assertLessEqual(self.ctx.run_recognition.call_count,
                                     2 if case in ("stop_probe", "pending_probe") else 3)

    def test_disputed_last_digit_requires_two_explicit_same_frame_readings(self):
        sample, probe = self.disputed_buy()
        self.assertTrue(self.submit(sample, probe), self.state.get("terminal_reason"))
        self.capture.assert_called_once()
        self.assertEqual([c.args[0] for c in self.ctx.run_recognition.call_args_list], [
            "ManualTwoCityCheckoutBuy", "ManualTwoCityCheckoutBuyCargoProbe", "ManualTwoCityCheckoutBuyCargoLine",
        ])
        self.tap.assert_called_once_with(self.ctx, (1074, 647), 0)
        self.assertEqual(self.state["trade_preview"]["load"], dict(initial=21, delta=1158, capacity=1254))
        self.assertEqual(self.state["trade_preview"]["goods"], sample["loads"])

    def test_disputed_last_digit_never_replaces_an_unverified_quantity(self):
        for kind in ("strong_suffix", "weak_left", "unknown", "misaligned", "no_overlap", "extra", "weak_probe",
                     "still_split", "wrong_probe", "line_weak", "line_cut", "no_slash", "wrong_cap", "wrong_delta",
                     "actual_three", "extra_digit", "blank", "stale", "wrong_goods", "no_initial", "pending",
                     "stop_probe", "stop_line", "amount", "overlay"):
            with self.subTest(kind=kind):
                sample, probe = self.disputed_buy("3" if kind == "actual_three" else "8")
                rows = sample["checkout"]
                left, right = rows[-2:]
                line = sample["line"][0]
                if kind == "strong_suffix":
                    right["score"] = .90
                if kind == "weak_left":
                    left["score"] = .89
                if kind == "unknown":
                    del right["score"]
                if kind == "misaligned":
                    right["box"][1] += 12
                if kind == "no_overlap":
                    right["box"][0] += 10
                if kind == "extra":
                    rows.append(dict(right, text="-", score=.21))
                if kind == "weak_probe":
                    probe[1]["score"] = .89
                if kind == "still_split":
                    probe[1]["text"] = "8/1254"
                if kind == "wrong_probe":
                    probe[0]["text"] = "21+1153"
                if kind == "line_weak":
                    line["score"] = .89
                if kind == "line_cut":
                    line["box"][2] -= 10
                if kind == "no_slash":
                    line["text"] = "21+1158 11254"
                if kind == "wrong_cap":
                    line["text"] = "21+1158 / 1253"
                if kind == "wrong_delta":
                    line["text"] = "21+1153 / 1254"
                if kind == "extra_digit":
                    self.frame[390:401, 1194:1196] = 255
                if kind == "blank":
                    self.frame.fill(0)
                if kind == "stale":
                    self.state["buy_selection_verified_cargo_load"]["used"] -= 1
                if kind == "wrong_goods":
                    sample["loads"]["刀具"] -= 1
                if kind == "no_initial":
                    self.state.pop("buy_selection_initial_cargo_load")
                if kind == "pending":
                    self.state["transaction_verification_required"] = True
                if kind == "amount":
                    rows.remove(next(r for r in rows if r["text"] == str(sample["amount"])))
                if kind == "overlay":
                    rows.append(dict(left, text="是否确认支付", box=[905, 602, 103, 21]))
                self.assertFalse(self.submit(sample, probe, stop=kind == "stop_probe", stop_line=kind == "stop_line"))
                self.assertNotIn("trade_preview", self.state)
                self.tap.assert_not_called()
                self.assertLessEqual(self.capture.call_count, 1)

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
