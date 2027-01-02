"""Sell-side separator replay, with no connection to a game or network.

The 2027-01-02 MuMu run split the counter as A-B1 and C. All amounts,
boxes and scores below are synthetic. The existing tower sample supplies
the independent 800-798/1170 pixels. The wide row alone cannot authorize
a shorter quantity, even if it would match the most recent purchase.
"""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maa_resonance.logic.numeric_glyphs import _ROWS
from tests.offline_ocr import OfflineOCR
from tests.test_trade_live_checkout import params
from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import ROOT, isolated_book_account, trade


def field(text, box, score=.99):
    return dict(text=text, box=list(box), score=score)


class SaleCheckoutLoadTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        with np.load(ROOT / "tests/fixtures/numeric_ocr/trade_720p.npz", allow_pickle=False) as crops:
            self.strip = crops["tower"]
        self.ctx = Mock()
        self.ctx.tasker.controller.cached_image = np.zeros_like(self.frame)
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1200000))
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=self.frame))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.prepare()

    def prepare(self):
        self.ctx.tasker.stopping = False
        self.frame[382:410, 1095:1251] = self.strip
        self.capture.reset_mock()
        self.click.reset_mock()
        self.state.clear()
        self.state.update(
            trade_phase="sell", current_city="淘金乐园",
            result=dict(summary=dict(legs=[dict(buy_city="塔图站", sell_city="淘金乐园")])),
            sell_page_cargo=dict(used=800, capacity=1170),
            last_verified_purchase=dict(added=798, cargo_load=dict(used=800, capacity=1170)),
        )
        self.wide = [
            field("卖出", (1050, 633, 48, 28)), field("全部取消", (1160, 89, 69, 24)),
            field("448753", (1180, 539, 61, 18)), field("851142", (1185, 573, 58, 17)),
            field("800-7981", (1129, 386, 75, 18)), field("1170", (1206, 386, 39, 18)),
        ]
        self.probe = [field("800-798", (1130, 387, 64, 17)), field("/1170", (1190, 387, 55, 17))]
        self.line = field("800-798|1170", (1124, 382, 126, 28))
        self.observed = []
        self.frames = []

    def submit(self, native=None, interrupt=""):
        def recognize(node, image, override):
            self.frames.append(image)
            roi = override[node]["roi"]
            if node == "ManualTwoCityCheckoutSell":
                rows = self.wide
            elif node == "ManualTwoCityCheckoutSellLocation":
                rows = [field("淘金乐园", (180, 603, 99, 21))]
            else:
                self.observed.append(tuple(roi))
                if interrupt == f"stop{len(self.observed)}":
                    self.ctx.tasker.stopping = True
                if interrupt == f"pending{len(self.observed)}":
                    self.state["transaction_verification_required"] = True
                if interrupt == "rebind" and len(self.observed) == 1:
                    self.state["account_identity_uid"] = "70001235"
                if interrupt == "new_leg" and len(self.observed) == 2:
                    self.state["active_leg_index"] = 1
                if interrupt == "reset" and len(self.observed) == 2:
                    trade._manual_two_city_state(reset=True)
                if native:
                    return native.run_recognition(node, image, override)
                if not override[node].get("only_rec"):
                    rows = self.probe
                elif roi == [1095, 381, 158, 30]:
                    rows = [field("800-798 11170", roi, .79)]
                else:
                    rows = [self.line]
            return SimpleNamespace(hit=bool(rows), all_results=rows)

        self.ctx.run_recognition.side_effect = recognize
        result = trade.ManualTwoCityBusinessSubmitTradeAction().run(self.ctx, params(side="sell"))
        for image in self.frames:
            self.assertIs(image, self.frame)
        return result

    def test_split_separator_requires_an_independently_read_sale(self):
        # The simulated split probe covers the field observation from MuMu.
        # The native detector on tower returns a single complete equation.
        for reader in (None, OfflineOCR(ROOT)):
            with self.subTest(native=bool(reader)):
                self.prepare()
                self.assertTrue(self.submit(reader), self.state.get("terminal_reason"))
                self.capture.assert_called_once()
                self.click.assert_called_once_with(self.ctx, (1074, 647), 0)
                order = self.state["trade_preview"]
                self.assertEqual(order["load"], dict(initial=800, delta=798, capacity=1170))
                self.assertEqual((order["total"], order["profit"], order["side"]), (851142, 448753, "sell"))
                self.assertEqual(self.observed, [(1070, 360, 210, 72), (1124, 382, 126, 28)])

    def test_valid_quantity_ending_in_one_keeps_its_last_digit(self):
        self.wide[-2]["text"] = "800-791"
        self.state["last_verified_purchase"]["added"] = 791
        self.assertTrue(self.submit())
        self.capture.assert_called_once()
        self.click.assert_called_once()
        self.assertEqual(self.state["trade_preview"]["load"]["delta"], 791)
        self.assertEqual(self.observed, [])

    def test_dispatched_sale_keeps_the_original_preview_without_retry(self):
        pending = dict(side="sell", dispatched=True, total=851142)
        self.state["trade_preview"] = pending
        self.assertFalse(self.submit())
        self.assertIs(self.state.get("trade_preview"), pending)
        self.assertEqual(self.observed, [])
        self.click.assert_not_called()

    def fresh_cleanup(self, account):
        # A new invocation enters the ordinary buy page, then the sell tab.
        # A stale reading with identical numbers must be discarded before
        # the new, initially unselected sell tab supplies its own evidence.
        self.prepare()
        self.state.clear()
        leg = dict(buy_city="淘金乐园", sell_city="塔图站")
        self.state.update(trade_phase="buy", active_leg_index=0, result=dict(
            start_city=leg["buy_city"], target_city=leg["sell_city"], summary=dict(legs=[leg]),
        ))
        isolated_book_account(account, self.state, leg)
        self.state["sell_page_cargo"] = dict(used=800, capacity=1170)
        buy = page(box("预计买入", 924, 103), box("淘金乐园", 238, 612), box("800/1170", 1196, 395))
        sell = page(box("预计卖出", 924, 103), box("淘金乐园", 238, 612),
                    box("800/1170", 1196, 395), box("全部卖出", 1190, 102))
        with (
            patch.object(trade, "_manual_two_city_refresh_market_before_buy", return_value=True),
            patch.object(trade, "_manual_two_city_check_stock_before_cleanup", return_value=True),
            patch.object(trade, "_manual_two_city_cleanup_switch", return_value=(True, ["预计卖出"])),
            patch.object(trade, "_manual_two_city_clear_top_all_sell_selection", return_value=(True, ["全部卖出"])),
        ):
            self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.ctx, buy))
            self.assertNotIn("sell_page_cargo", self.state)
            self.assertTrue(trade.ManualTwoCityBusinessSellPageReadyAction().run(self.ctx, sell))
        self.assertNotIn("last_verified_purchase", self.state)
        self.assertTrue(self.state["pre_buy_cleanup"])
        self.assertEqual(self.state["pre_buy_cleanup_cargo"]["used"], 800)
        self.assertEqual(self.state["sell_page_cargo"], dict(used=800, capacity=1170))
        self.click.assert_not_called()

    def test_fresh_cleanup_uses_both_inventories_and_requires_its_own_receipt(self):
        for receipt in (True, False):
            with self.subTest(receipt=receipt), ExitStack() as account:
                self.fresh_cleanup(account)
                self.assertTrue(self.submit(), self.state.get("terminal_reason"))
                preview = self.state["trade_preview"]
                self.assertIs(self.state["pre_buy_cleanup_preview"], preview)
                self.assertEqual(preview["load"], dict(initial=800, delta=798, capacity=1170))
                if receipt:
                    self.state["last_sell_settlement"] = dict(side="sell", total=851142, preview=preview)
                self.assertEqual(trade.ManualTwoCityBusinessAfterSellAction().run(self.ctx, None), receipt)
                self.assertEqual(bool(self.state.get("market_replan_failed")), not receipt)
                self.click.assert_called_once_with(self.ctx, (1074, 647), 0)

    def test_cleanup_cannot_use_a_previous_account_leg_or_incomplete_inventory(self):
        for case in ("uid", "unconfirmed", "city", "leg", "missing", "cargo", "capacity", "unbound",
                     "identity_failed", "transfer", "non_integer",
                     "pending_book", "pending_buy", "old_preview", "old_purchase", "no_arrival", "rebind", "new_leg"):
            with self.subTest(case=case), ExitStack() as account:
                self.fresh_cleanup(account)
                if case == "uid":
                    self.state["account_identity_uid"] = "70001235"
                elif case == "unconfirmed":
                    self.state["account_identity_confirmed"] = False
                elif case == "city":
                    self.state["pre_buy_cleanup_city"] = "塔图站"
                elif case == "leg":
                    self.state["active_leg_index"] = 2
                elif case == "unbound":
                    del self.state["active_leg_index"]
                    self.state["pre_buy_cleanup_signature"] = "None|淘金乐园|800|1170"
                elif case == "identity_failed":
                    self.state["account_identity_failed"] = True
                elif case == "transfer":
                    self.state["initial_transfer_in_progress"] = True
                elif case == "non_integer":
                    self.state["sell_page_cargo"]["used"] = 800.0
                elif case == "missing":
                    del self.state["pre_buy_cleanup_cargo"]
                elif case == "cargo":
                    self.state["pre_buy_cleanup_cargo"]["used"] -= 1
                elif case == "capacity":
                    self.state["sell_page_cargo"]["capacity"] += 1
                elif case == "pending_book":
                    trade._manual_two_city_restock_journal(self.state, "淘金乐园").reserve(None, 10, 2)
                elif case == "pending_buy":
                    self.state["buy_cargo_verification_pending"] = True
                elif case == "old_preview":
                    self.state["pre_buy_cleanup_preview"] = dict(dispatched=True)
                elif case == "old_purchase":
                    self.state["last_verified_purchase"] = dict(added=798, cargo_load=self.state["sell_page_cargo"])
                elif case == "no_arrival":
                    del self.state["sell_page_cargo"]
                self.assertFalse(self.submit(interrupt=case))
                self.assertNotIn("trade_preview", self.state)
                self.click.assert_not_called()

    def test_replaced_task_cannot_submit_an_old_sale_or_cleanup(self):
        for cleanup in (False, True):
            with self.subTest(cleanup=cleanup), ExitStack() as stack:
                stack.enter_context(patch.object(trade, "_PROFILE_UID", ""))
                stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
                if cleanup:
                    self.fresh_cleanup(stack)
                else:
                    self.prepare()
                self.assertFalse(self.submit(interrupt="reset"))
                replacement = trade._manual_two_city_state()
                self.assertIsNot(replacement, self.state)
                for state in (self.state, replacement):
                    self.assertFalse(state.get("trade_preview"))
                    self.assertFalse(state.get("pre_buy_cleanup_preview"))
                self.assertFalse(replacement.get("market_replan_failed"))
                self.click.assert_not_called()

    def test_full_frame_and_injected_checkout_cannot_start_recovery(self):
        detail = SimpleNamespace(hit=True, all_results=self.wide)
        entries = trade._ocr_entries_from_detail(detail, include_score=True)
        frame = True, entries, [e["text"] for e in entries]
        for full in (False, True):
            with self.subTest(full_frame=full), self.assertRaisesRegex(ValueError, "载货量"):
                trade._manual_two_city_trade_preview(
                    self.ctx, "sell", frame=frame, snapshot=self.frame, full_frame=full,
                )
        self.capture.assert_not_called()
        self.ctx.run_recognition.assert_not_called()
        self.click.assert_not_called()

    def test_bad_split_evidence_or_interruption_never_dispatches(self):
        for case in (
            "low_left", "low_capacity", "extra", "unknown", "cut", "actual_one", "blank",
            "no_probe", "wrong_sign", "probe_mismatch", "probe_bar", "probe_weak", "off_row",
            "line_weak", "line_digit", "line_wrong", "line_cut", "no_arrival", "wrong_cargo",
            "wrong_capacity", "short_sale", "cleanup", "transfer", "no_purchase", "pending",
            "no_selection", "no_price", "negative", "stop1", "stop2", "pending1", "pending2",
        ):
            with self.subTest(case=case):
                self.prepare()
                if case == "low_left":
                    self.wide[-2]["score"] = .89
                elif case == "low_capacity":
                    self.wide[-1]["score"] = .89
                elif case == "extra":
                    self.wide.append(field("1", (1199, 386, 5, 17), .12))
                elif case == "unknown":
                    del self.wide[-1]["score"]
                elif case == "cut":
                    self.wide[-2]["box"][0] = 1120
                elif case == "actual_one":
                    self.frame[382:410, 1195:1206] = 0
                    glyph = (np.array(_ROWS["1"])[:, None] >> np.arange(4, -1, -1)) & 1
                    self.frame[391:402, 1197:1202] = glyph[:, :, None] * 255
                elif case == "blank":
                    self.frame.fill(0)
                elif case == "no_probe":
                    self.probe.clear()
                elif case == "wrong_sign":
                    self.probe[0]["text"] = "800+798"
                elif case == "probe_mismatch":
                    self.probe[0]["text"] = "800-799"
                elif case == "probe_bar":
                    self.probe[1]["text"] = "|1170"
                elif case == "probe_weak":
                    self.probe[0]["score"] = .94
                elif case == "off_row":
                    self.probe[1]["box"][1] += 5
                elif case == "line_weak":
                    self.line["score"] = .94
                elif case == "line_digit":
                    self.line["text"] = "800-798 11170"
                elif case == "line_wrong":
                    self.line["text"] = "800-798/1171"
                elif case == "line_cut":
                    self.line["box"][2] -= 1
                elif case == "no_arrival":
                    del self.state["sell_page_cargo"]
                elif case == "wrong_cargo":
                    self.state["sell_page_cargo"]["used"] -= 1
                elif case == "wrong_capacity":
                    self.state["sell_page_cargo"]["capacity"] += 1
                elif case == "short_sale":
                    self.state["last_verified_purchase"]["added"] += 1
                elif case == "cleanup":
                    self.state.update(pre_buy_cleanup=True, pre_buy_cleanup_city="淘金乐园")
                elif case == "transfer":
                    self.state["last_verified_purchase"]["transfer"] = True
                elif case == "no_purchase":
                    del self.state["last_verified_purchase"]
                elif case == "pending":
                    self.state["transaction_verification_required"] = True
                elif case == "no_selection":
                    self.wide[1]["text"] = "全部卖出"
                elif case == "no_price":
                    del self.wide[3]
                elif case == "negative":
                    self.wide[2]["text"] = "-448753"
                self.assertFalse(self.submit(interrupt=case))
                self.click.assert_not_called()
                self.assertNotIn("trade_preview", self.state)
                self.assertLessEqual(self.capture.call_count, 1)
                if case in ("stop1", "pending1", "stop2", "pending2"):
                    self.assertEqual(len(self.observed), int(case[-1]))
