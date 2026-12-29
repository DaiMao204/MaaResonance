"""Offline restock and restart tests, with independent chronological OCR frames.

Inventory changes 103 -> 101 and 101 -> 99 come from the 2026-12-30 MuMu
capture. Other counts, UID, shelf, market and failure timing are simulated.
No controller, account record, live quote or shop access.
"""
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_live_checkout import params
from tests.test_trade_runtime_fix import trade


def observation(*values):
    entries = [dict(text=t, center_x=x, center_y=y, score=.99) for t, x, y in values]
    return True, entries, [e["text"] for e in entries]


PAGE = observation(("预计买入", 922, 104), ("全部买入", 1195, 104))
MENU = ("进货采买书", 731, 166)


def book_frames(before, count, *, remaining=None):
    def picker(n):
        return observation(("是否使用进货采买书增加交易品库存？", 635, 447),
                           (f"拥有：{before}", 639, 316), (f"{n}/10", 639, 373),
                           ("取消", 340, 535), ("确认", 975, 535))

    return [PAGE, observation(MENU, (str(before), 664, 191)), picker(1), picker(count),
            PAGE, PAGE, observation(MENU, (str(before - count if remaining is None else remaining), 664, 191))]


class BookRestartTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(trade, "PROJECT_ROOT", self.root))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "quote_trade_cart", side_effect=AssertionError("no quote")))
        self.enterContext(patch.object(trade, "_manual_two_city_existing_cargo_limited_buy", return_value=False))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.text_click = self.enterContext(patch.object(trade, "_manual_two_city_click_ocr_text",
                                                         return_value=(True, [])))
        self.frames = self.enterContext(patch.object(trade, "_manual_two_city_ocr_entries"))
        self.close = self.enterContext(patch.object(trade, "_manual_two_city_close_buy_book_menu",
                                                    return_value=(True, [])))
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", {}))
        self.enterContext(patch.object(trade, "_PROFILE_UID", ""))
        self.restart()

    def restart(self, uid="70001234", city="岚心城", destination="海角城", restock=2, auto=True):
        self.state = trade._manual_two_city_state(reset=True)
        trade._PROFILE_UID = uid
        self.leg = dict(buy_city=city, sell_city=destination, restock=restock, goods=["刀具"],
                        purchase_candidates=[dict(name="刀具", base_lot=80, buy_price=1200, single_profit=500)])
        self.state.update(
            uid=uid, account_identity_confirmed=True, account_identity_uid=uid, current_city=city,
            task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY if auto else trade.MANUAL_TWO_CITY_TASK_ENTRY,
            auto_route_enabled=auto, result=dict(uid=uid, summary=dict(legs=[self.leg]),
                market=dict(source="live", refresh_time=int(time.time()), interval=600)),
        )
        self.frames.reset_mock()
        self.click.reset_mock()
        self.text_click.reset_mock()
        self.close.reset_mock()
        self.ctx.tasker.stopping = False

    def run_books(self, *observations):
        self.frames.side_effect = list(observations)
        return trade.ManualTwoCityBusinessUseBuyBooksAction().run(self.ctx, None)

    def no_actions(self):
        self.click.assert_not_called()
        self.text_click.assert_not_called()
        self.close.assert_not_called()

    def assert_confirmed_once(self):
        self.assertEqual([call.args[2] for call in self.text_click.call_args_list],
                         [["使用道具"], ["确认"], ["使用道具"]])

    def checkout(self, *, ok):
        self.state.update(
            selected_buy_goods=["刀具"], selected_buy_goods_actual_load={"刀具": 100},
            buy_selection_initial_cargo_load=dict(used=12, capacity=1254),
            buy_selection_verified_cargo_load=dict(used=112, capacity=1254),
        )
        cart = dict(side="buy", target=(1074, 646), selected=True, total=120000,
                    load=dict(initial=12, delta=100, capacity=1254) if ok else None)
        self.click.reset_mock()
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=cart):
            return trade.ManualTwoCityBusinessSubmitTradeAction().run(self.ctx, params(side="buy"))

    def settle(self, used=112, *, amount=120000, quantity=100, receipt=True):
        self.assertTrue(trade.ManualTwoCityBusinessBuyReportReadyAction().run(self.ctx, None))
        if receipt:
            entries = observation(("买入报告", 854, 325), ("刀具", 823, 370), ("1200", 919, 370),
                                  (str(1200 * quantity), 1000, 370), (str(amount), 999, 543))[1]
            trade._manual_two_city_record_settlement("buy", entries)
        with patch.object(trade, "_manual_two_city_map_cargo", return_value=(dict(used=used, capacity=1254), [])), \
                patch.object(trade, "_manual_two_city_departure_wallet", return_value=None):
            return trade.ManualTwoCityBusinessVerifyCargoAfterBuyAction().run(self.ctx, params(on_map=True))

    def test_failed_checkout_skips_second_batch_across_restart_and_route_change(self):
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        self.assert_confirmed_once()
        self.assertFalse(self.checkout(ok=False))
        self.click.assert_not_called()
        self.restart(auto=False, destination="修格里城")
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()
        usage = trade._manual_two_city_buy_book_usage()
        self.assertEqual(usage["used"], 0)
        self.assertTrue(usage["previously_stocked"])
        self.assertFalse(trade._manual_two_city_buy_book_shortfall(self.state, self.leg))
        self.assertNotIn("buy_selection_verified_cargo_load", self.state)
        self.assertTrue(trade._manual_two_city_quoted_restock(self.state))
        self.assertTrue(self.checkout(ok=True))
        self.click.assert_called_once()
        self.assertTrue(self.settle())
        self.restart()
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.assert_confirmed_once()

    def test_pending_or_wrong_debit_is_not_replayed_even_after_reset(self):
        self.assertFalse(self.run_books(*book_frames(103, 2, remaining=102)))
        self.assert_confirmed_once()
        for requested in (0, 2):
            self.restart(restock=requested)
            self.assertFalse(self.run_books(*book_frames(102, 2)))
            self.no_actions()
            self.assertIn("进货书", self.state["terminal_reason"])

    def test_write_failure_before_confirmation_or_payment_never_clicks_through(self):
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            self.assertFalse(self.run_books(*book_frames(103, 2)))
        self.assertEqual([call.args[2] for call in self.text_click.call_args_list], [["使用道具"]])
        self.restart()
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            self.assertFalse(self.checkout(ok=True))
        self.click.assert_not_called()
        self.restart()
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()

    def test_corrupt_record_blocks_before_touching_the_menu(self):
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        record, = (self.root / "config/trade_restock").glob("*.json")
        record.write_bytes(b"{")
        self.restart()
        self.assertFalse(self.run_books(*book_frames(101, 2)))
        self.no_actions()
        self.assertEqual(record.read_bytes(), b"{")

    def test_same_cargo_does_not_override_an_absent_or_conflicting_receipt(self):
        for i, changed in enumerate((dict(receipt=False), dict(amount=120001), dict(quantity=99), dict(amount="?"))):
            uid = f"7000334{i}"
            with self.subTest(changed=changed):
                self.restart(uid)
                self.assertTrue(self.run_books(*book_frames(103, 2)))
                self.assertTrue(self.checkout(ok=True))
                self.assertFalse(self.settle(**changed))
                self.restart(uid)
                self.assertFalse(self.run_books(*book_frames(101, 2)))
                self.no_actions()

    def test_restart_needs_current_itemized_quote_and_never_uses_quick_buy(self):
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        self.restart()
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.assertFalse(trade.ManualTwoCityBusinessQuickBuySelectionAction().run(self.ctx, None))
        self.no_actions()
        self.leg["purchase_candidates"] = []
        self.assertFalse(self.checkout(ok=True))
        self.click.assert_not_called()
        self.restart()
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()

    def test_another_instance_cannot_submit_the_same_restock(self):
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        first = self.state
        self.restart()
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()
        self.assertTrue(self.checkout(ok=True))
        self.click.assert_called_once()
        self.state = first
        trade._MANUAL_TWO_CITY_STATE = first
        self.assertFalse(self.checkout(ok=True))
        self.click.assert_not_called()

    def test_interruption_before_any_receipt_preserves_pending_guard(self):
        def interrupt(ctx, name, expected, **kwargs):
            if expected == ["确认"]:
                raise SystemExit("process exited during confirmation")
            return True, []
        self.text_click.side_effect = interrupt
        with self.assertRaises(SystemExit):
            self.run_books(*book_frames(103, 2))
        self.text_click.side_effect = None
        self.restart()
        self.assertFalse(self.run_books(*book_frames(101, 2)))
        self.no_actions()

    def test_submitted_order_without_verified_cargo_blocks_another_purchase(self):
        for uid, check in (("70001111", False), ("70002222", True)):
            self.restart(uid)
            self.assertTrue(self.run_books(*book_frames(103, 2)))
            self.assertTrue(self.checkout(ok=True))
            self.click.assert_called_once()
            if check:
                self.assertFalse(self.settle(111))
            self.restart(uid)
            self.assertFalse(self.run_books(*book_frames(101, 2)))
            self.no_actions()
            self.assertIn("买入", self.state["terminal_reason"])

    def test_record_is_scoped_to_uid_and_origin_and_survives_zero_setting(self):
        for uid, city in (("70001234", "岚心城"), ("70001235", "岚心城"), ("70001234", "修格里城")):
            self.restart(uid, city)
            self.assertTrue(self.run_books(*book_frames(103, 2)))
            self.assert_confirmed_once()
        for count in (0, 3, 1):
            self.restart(restock=count)
            self.assertTrue(self.run_books(*book_frames(101, max(count, 1))))
            self.no_actions()

    def test_city_aliases_share_one_record_across_profiles_and_route_names(self):
        self.restart(city="七号自由港")
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        self.assert_confirmed_once()
        self.restart(city="7号自由港", auto=False)
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()
        self.restart(city="七号自由港", auto=False)
        self.state["current_city"] = "7号自由港"
        self.assertTrue(self.run_books(*book_frames(101, 2)))
        self.no_actions()

    def test_unresolved_payment_stops_at_entry_before_cancelling_a_cart(self):
        self.assertTrue(self.run_books(*book_frames(103, 2)))
        self.assertTrue(self.checkout(ok=True))
        self.restart()
        self.state["trade_phase"] = "buy"
        frame = SimpleNamespace(reco_detail=SimpleNamespace(hit=True, all_results=[
            dict(text="岚心城", box=[194, 599, 83, 28], score=.99),
            dict(text="全部取消", box=[1161, 91, 68, 22], score=.99),
            dict(text="预计买入", box=[876, 93, 93, 22], score=.99),
        ]))
        with patch.object(trade, "_manual_two_city_clear_top_all_buy_selection") as clear:
            self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.ctx, frame))
        self.assertIn("付款", self.state["terminal_reason"])
        clear.assert_not_called()
        self.no_actions()

    def test_no_uid_wrong_city_or_stop_prevents_book_input(self):
        for change in (dict(account_identity_confirmed=False), dict(uid="70001235"),
                       dict(current_city="修格里城"), dict(account_identity_uid=""), dict(stop=True)):
            self.restart()
            self.state.update(change)
            self.ctx.tasker.stopping = bool(change.get("stop"))
            with self.subTest(change=change):
                self.assertFalse(self.run_books(*book_frames(103, 2)))
                self.no_actions()
