"""Replay redacted trade_checkout_amounts fields with synthetic faults and no live inputs."""
import json
import re
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.test_trade_checkout_amounts import SAMPLES, detail, params, trade
from tests.test_trade_runtime_fix import ROOT, isolated_book_account


PIPELINE = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
PREFIX = "ManualTwoCityBusiness"
# PC sell rejection. Same text on buys and conflicting observations below are simulated.
REJECTION = dict(text="交易所行情已经发生变动，请重新交易", box=[434, 346, 408, 27], score=.999449)


BUY, SALE = SAMPLES["adb_buy"], SAMPLES["pc_sell"]
BUY_CITY, SELL_CITY = "岚心城", "修格里城"
SELL_TARGET, TOGGLE = (1074, 647), (1195, 102)
CONFIRM = dict(text="确认", box=[925, 520, 60, 25], score=.99)
CANCEL = dict(text="取消", box=[313, 519, 60, 25], score=.99)


def changed(rows, old, text, box=None):
    return [dict(r, text=text, box=box or r["box"]) if r["text"] == old else r for r in rows]


def full(rows, city=SELL_CITY):
    return [*rows, dict(text=city, box=[193, 602, 87, 18], score=.99),
            dict(text="1200000", box=[1156, 22, 101, 19], score=.99)]


CLEARED = full(changed(changed(SALE, "941-933/1096", "941/1096"), "全部取消", "全部卖出"))


class TradeCheckoutGuardTest(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.enterContext(patch.object(trade, "get_effective_controller_info", return_value={"type": "adb"}))
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1200000))
        self.quote = self.enterContext(patch.object(trade, "quote_trade_cart"))
        self.shots = self.enterContext(patch.object(trade, "_manual_two_city_screencap"))

    def prepare(self, side, frames, *, cleanup=False, auto=False, stop="", margin=222, location=None):
        offers = [dict(name="岚心锦服", buy_price=5554, buy_tax_rate=.05, single_profit=margin)]
        leg = dict(buy_city=BUY_CITY, sell_city=SELL_CITY, purchase_candidates=offers)
        market = dict(source="cache", refresh_time=int(time.time()), interval=600)
        self.quote.return_value = market, offers
        self.state.clear()
        self.state.update(
            task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY if auto else trade.MANUAL_TWO_CITY_TASK_ENTRY,
            trade_phase=side, current_city=BUY_CITY if side == "buy" or cleanup else SELL_CITY,
            result={"summary": {"legs": [leg]}, "market": market}, buy_page_wallet=1200000,
            selected_buy_goods=["岚心锦服"], selected_buy_goods_actual_load={"岚心锦服": 13},
            buy_selection_initial_cargo_load={"used": 1, "capacity": 1217},
            buy_selection_verified_cargo_load={"used": 14, "capacity": 1217},
            sell_page_cargo={"used": 941, "capacity": 1096}, pre_buy_cleanup=cleanup,
        )
        if cleanup:
            self.state.update(pre_buy_cleanup_city=BUY_CITY, pre_buy_cleanup_cargo=self.state["sell_page_cargo"])
        self.tap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True)))
        tasker = SimpleNamespace(stopping=False, controller=SimpleNamespace(post_click=self.tap))
        images = {object(): rows for rows in frames}
        self.shots.side_effect = iter(images)

        def recognize(name, image, pipeline):
            if stop and name.endswith(stop):
                tasker.stopping = True
            if name.endswith("CheckoutTotalRow"):
                return detail(SAMPLES["pc_buy_total_row"])
            if name.endswith("CheckoutSellLocation") and location is not None:
                return detail(location)
            return detail(images[image])

        self.ctx = SimpleNamespace(tasker=tasker, run_recognition=recognize, run_action=Mock())

    def submit(self, retry=False):
        return trade.ManualTwoCityBusinessSubmitTradeAction().run(
            self.ctx, params(side=self.state["trade_phase"], retry=retry),
        )

    def notice(self, *rows, popup=False):
        name = PREFIX + self.state["trade_phase"].title() + ("ConfirmPopup" if popup else "MarketChangeNotice")
        node = PIPELINE[name]
        action = node["action"]["param"]
        self.assertEqual(action["custom_action"], "manual_two_city_business_stage")
        argv = params(**action["custom_action_param"])
        argv.reco_detail = detail(list(rows))
        return trade.ManualTwoCityBusinessStageAction().run(self.ctx, argv)

    def test_unknown_payment_confirm_never_dispatches_or_recovers(self):
        for side, cart in (("sell", SALE), ("buy", BUY)):
            node = PIPELINE[PREFIX + side.title() + "ConfirmPopup"]
            self.assertEqual(node["on_error"], "RunManualTwoCityBusinessDone")
            self.assertEqual(node["next"], "RunManualTwoCityBusinessDone")
            for body in ("", "是否消耗桦石消除疲劳", "退出后议价幅度将重置", "网络不佳", "确认买入 999999"):
                self.prepare(side, [cart])
                self.assertTrue(self.submit())
                order = self.state["trade_preview"]
                self.assertFalse(self.notice(dict(REJECTION, text=body), CONFIRM, popup=True))
                self.assertIs(order, self.state["trade_preview"])
                self.assertTrue(self.state["transaction_verification_required"])
                self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
                self.assertEqual(self.tap.call_count, 1)
        for name in ("TapBuyButton", "InitialTransferTapBuyButton", "WaitSellReportAfterConfirm"):
            candidates = PIPELINE[PREFIX + name]["next"]
            self.assertTrue(candidates[0].endswith("ReportReady"))
            self.assertTrue(candidates[-1].endswith("ConfirmPopup"))

    def test_only_complete_central_rejection_of_the_dispatched_order_allows_retry(self):
        for side, cart in (("sell", SALE), ("buy", BUY)):
            options = PIPELINE[PREFIX + side.title() + "MarketChangeNotice"]["recognition"]["param"]
            for title in ("市场价格变化趋势", "请重新交易", "行情发生变动", REJECTION["text"] + "记录"):
                self.assertFalse(any(re.search(pattern, title) for pattern in options["expected"]))
            for rows in ([dict(REJECTION, score=.5)], [dict(REJECTION, box=[1, 10, 420, 26])],
                         [dict(REJECTION, text="价格变化")], [REJECTION, CONFIRM], [], [REJECTION, dict(REJECTION, box=[400, 370, 410, 28])]):
                self.prepare(side, [cart])
                self.assertTrue(self.submit())
                self.assertFalse(self.notice(*rows))
                self.assertFalse(self.submit(retry=True))
                self.assertEqual(self.tap.call_count, 1)
            for changes in ({"side": "sell" if side == "buy" else "buy"}, {"retried": True}, {"dispatched": False}):
                self.prepare(side, [cart])
                self.assertTrue(self.submit())
                self.state["trade_preview"].update(changes)
                self.assertFalse(self.notice(REJECTION))
                self.assertEqual(self.tap.call_count, 1)

    def test_no_replay_on_missing_baseline_unverified_notice_or_stale_quote(self):
        for auto in (True, False):
            for case in ("missing", "no_notice", "timeout", "incomplete", "expired", "unchanged"):
                with self.subTest(auto=auto, case=case):
                    self.prepare("buy", [BUY, changed(BUY, "75812", "82500") if case == "timeout" else BUY], auto=auto)
                    self.quote.side_effect = None
                    if case == "missing":
                        self.state["buy_page_wallet"] = None
                    self.assertTrue(self.submit())
                    old = self.state["trade_preview"]
                    if case == "timeout":
                        self.quote.side_effect = TimeoutError("offline")
                    if case == "incomplete":
                        self.quote.return_value = self.quote.return_value[0], []
                    if case == "expired":
                        self.quote.return_value[0]["refresh_time"] = 1
                    if case != "no_notice":
                        self.assertEqual(self.notice(REJECTION), case != "missing")
                    self.assertEqual(self.submit(retry=True), case == "unchanged")
                    if case == "unchanged":
                        self.assertFalse(self.submit(retry=True))
                        self.assertEqual(self.tap.call_count, 2)
                    else:
                        self.assertIs(self.state["trade_preview"], old)
                        self.tap.assert_called_once_with(1075, 647)
        self.prepare("sell", [SALE, full(SALE), CLEARED, full(SALE), SALE])
        self.assertTrue(self.submit())
        self.state["trade_preview"]["wallet_before"] = None
        self.assertFalse(self.notice(REJECTION))
        self.assertFalse(self.submit(retry=True))
        self.tap.assert_called_once_with(*SELL_TARGET)

    def test_verified_rejection_can_reprice_an_order_with_a_restock_once(self):
        self.prepare("buy", [BUY, BUY], auto=True)
        leg = self.state["result"]["summary"]["legs"][0]
        isolated_book_account(self.enterContext(ExitStack()), self.state, leg)
        journal = trade._manual_two_city_restock_journal(self.state, BUY_CITY)
        stocked = journal.confirm(journal.reserve(None, 103, 2), 101)
        self.assertTrue(trade.ManualTwoCityBusinessUseBuyBooksAction().run(self.ctx, None))
        self.tap.assert_not_called()
        self.assertTrue(self.submit())
        self.assertTrue(self.notice(REJECTION))
        self.assertTrue(self.submit(retry=True))
        self.assertEqual(self.state["trade_preview"]["restock_id"], stocked["id"])
        self.assertFalse(self.submit(retry=True))
        self.assertEqual(self.tap.call_count, 2)
        with self.assertRaises(trade.RestockError):
            journal.check()

    def test_stop_during_last_read_prevents_submit_and_does_not_record_dispatch(self):
        for side, rows, stop in (("buy", BUY, "CheckoutBuy"), ("sell", SALE, "CheckoutSell"),
                                 ("buy", SAMPLES["pc_buy"], "CheckoutTotalRow")):
            with self.subTest(stop=stop):
                self.prepare(side, [rows], stop=stop)
                if rows is SAMPLES["pc_buy"]:
                    self.state.update(selected_buy_goods_actual_load={"岚心锦服": 998},
                                      buy_selection_verified_cargo_load={"used": 999, "capacity": 1096})
                self.assertFalse(self.submit())
                self.assertTrue(self.ctx.tasker.stopping)
                self.tap.assert_not_called()
                self.assertNotIn("trade_preview", self.state)

    def test_stop_blocks_direct_input_on_foreground_and_background(self):
        self.prepare("sell", [])
        self.ctx.tasker.stopping = True
        for background in (False, True):
            with self.subTest(background=background), \
                    patch.object(trade, "is_win32_bg_controller_info", return_value=background), \
                    patch.object(trade, "run_guarded_click") as guarded:
                with self.assertRaises(RuntimeError):
                    trade._manual_two_city_click(self.ctx, SELL_TARGET)
                guarded.assert_not_called()
                self.tap.assert_not_called()

    def test_sell_recheck_protects_each_cart_action_and_preserves_original_receipt_context(self):
        for index, replacement, stop in (
            (1, full(SALE, BUY_CITY), ""), (2, full(SALE) + [CONFIRM], ""),
            (3, changed(CLEARED, SELL_CITY, BUY_CITY), ""), (4, full(SALE, BUY_CITY), ""),
            (4, full(SALE) + [CONFIRM, CANCEL], ""), (4, full(SALE), "RecheckSaleFinal"),
            (4, full(changed(SALE, "953491", "53491")), ""),
        ):
            with self.subTest(index=index, stop=stop, replacement=replacement[-1]["text"]):
                frames = [SALE, full(SALE), full(SALE), CLEARED, full(SALE)]
                frames[index] = replacement
                self.prepare("sell", frames, stop=stop)
                self.assertTrue(self.submit())
                original = self.state["trade_preview"]
                self.assertFalse(trade.ManualTwoCityBusinessRecheckSaleAction().run(self.ctx, None))
                self.assertEqual([c.args for c in self.tap.call_args_list],
                                 [SELL_TARGET] + [TOGGLE] * max(0, index - 2))
                self.assertIs(self.state["trade_preview"], original)
                self.assertNotIn("last_sell_settlement", self.state)

    def test_stopping_during_buy_timeout_never_replaces_original_preview(self):
        self.prepare("buy", [BUY, full(BUY, BUY_CITY), full(BUY, BUY_CITY)], stop="RecheckBuy1")
        self.assertTrue(self.submit())
        original = self.state["trade_preview"]
        self.assertFalse(trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None))
        self.tap.assert_called_once_with(1075, 647)
        self.assertIs(self.state["trade_preview"], original)

    def test_weak_wallet_prefix_is_not_ignored_on_any_retry_frame(self):
        for side, frames, action in (
            ("buy", [BUY, full(BUY, BUY_CITY), full(BUY, BUY_CITY)], trade.ManualTwoCityBusinessRecheckBuyAction),
            ("sell", [SALE, full(SALE), full(SALE), CLEARED, full(SALE)], trade.ManualTwoCityBusinessRecheckSaleAction),
        ):
            for index in range(1, len(frames)):
                with self.subTest(side=side, index=index):
                    changed_frames = list(frames)
                    changed_frames[index] = [*frames[index], dict(text="2", box=[1110, 22, 17, 19], score=.27)]
                    if side == "sell" and index == 3:
                        # After a reversible deselection the wallet is observed
                        # up to three times before abandoning the reselect.
                        changed_frames[index:] = [changed_frames[index]] * 3
                    self.prepare(side, changed_frames)
                    self.assertTrue(self.submit())
                    original = self.state["trade_preview"]
                    self.assertFalse(action().run(self.ctx, None))
                    self.assertIs(self.state["trade_preview"], original)
                    self.assertEqual(self.tap.call_count, 1 + max(0, index - 2))

    def test_market_retry_requires_the_known_balance_even_with_a_fresh_quote(self):
        for wallet in (None, 1124188, 1200000):
            with self.subTest(wallet=wallet):
                self.prepare("buy", [BUY, BUY])
                self.assertTrue(self.submit())
                self.assertTrue(self.notice(REJECTION))
                original = self.state["trade_preview"]
                with patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=wallet):
                    self.assertEqual(self.submit(retry=True), wallet == 1200000)
                if wallet == 1200000:
                    self.assertEqual(self.tap.call_count, 2)
                else:
                    self.tap.assert_called_once_with(1075, 647)
                    self.assertIs(self.state["trade_preview"], original)

    def test_market_refresh_does_not_touch_a_different_station_or_modal(self):
        for frame in (full(SALE, BUY_CITY), full(SALE) + [CONFIRM], full(SALE) + [CANCEL]):
            self.prepare("sell", [SALE, frame, CLEARED, SALE])
            self.assertTrue(self.submit())
            self.assertTrue(self.notice(REJECTION))
            self.assertFalse(self.submit(retry=True))
            self.tap.assert_called_once_with(*SELL_TARGET)

    def test_first_sale_checks_location_on_same_image_and_standalone_modal_buttons(self):
        for cleanup in (True, False):
            correct = BUY_CITY if cleanup else SELL_CITY
            other = SELL_CITY if cleanup else BUY_CITY
            for rows, extra, allowed in ((SALE, full([], correct), True), (SALE, full([], other), False),
                                         (SALE + [CONFIRM], [], False), (SALE, [CANCEL], False)):
                with self.subTest(cleanup=cleanup, extra=extra):
                    self.prepare("sell", [rows], cleanup=cleanup, location=extra)
                    self.assertEqual(self.submit(), allowed)
                    self.assertEqual(self.tap.call_count, int(allowed))

    def test_negative_implied_cost_and_detached_negative_sign_never_authorize_sale(self):
        for rows in (changed(SALE, "448763", "1448763"), changed(SALE, "953491", "53491"),
                     SALE + [dict(text="‐", box=[1174, 543, 10, 12], score=.55)]):
            for cleanup in (True, False):
                with self.subTest(cleanup=cleanup, rows=rows[-3:]):
                    self.prepare("sell", [rows], cleanup=cleanup)
                    self.assertFalse(self.submit())
                    self.tap.assert_not_called()

    def test_single_high_score_suffix_is_not_a_discount_on_the_same_lots(self):
        lost = changed(BUY, "75812", "5812", [1205, 537, 42, 22])
        for auto in (True, False):
            for margin in (-278, 222):
                with self.subTest(auto=auto, margin=margin):
                    self.prepare("buy", [lost], auto=auto, margin=margin)
                    self.assertFalse(self.submit())
                    self.tap.assert_not_called()
            self.prepare("buy", [BUY, lost], auto=auto)
            self.assertTrue(self.submit())
            self.assertTrue(self.notice(REJECTION))
            self.assertFalse(self.submit(retry=True))
            self.tap.assert_called_once_with(1075, 647)
            self.prepare("buy", [BUY, changed(BUY, "75812", "75422")], auto=auto)
            self.assertTrue(self.submit())
            self.assertTrue(self.notice(REJECTION))
            self.assertTrue(self.submit(retry=True))
            self.assertEqual(self.state["trade_preview"]["total"], 75422)
            self.assertEqual(self.tap.call_count, 2)

    def test_expired_quote_cannot_erase_the_observed_cart_cost(self):
        # MuMu's complete row reads 75812. The page unit price below and the
        # replacement quote are simulated. Only the suffix would turn a loss into a gain.
        for quote, total, allowed in (
            ("loss", "75812", False), ("loss", "5812", False),
            ("profit", "5812", False), ("profit", "75075", True),
            ("offline", "5812", False), ("offline", "75812", True),
        ):
            with self.subTest(quote=quote, total=total):
                box = [1205, 537, 42, 22] if total == "5812" else None
                self.prepare("buy", [changed(BUY, "75812", total, box)], auto=quote == "profit")
                self.state.update(buy_page_price_city=BUY_CITY, buy_page_prices={"岚心锦服": 5554},
                                  buy_page_final_bargain=0, buy_page_tax_rate=.05)
                self.state["result"]["market"] = {"refresh_time": 1, "interval": 600, "source": "cache"}
                self.quote.side_effect = TimeoutError if quote == "offline" else None
                self.quote.return_value = self.quote.return_value[0], [
                    dict(name="岚心锦服", buy_price=5500, sell_price=5500 if quote == "loss" else 6000,
                         buy_tax_rate=.05, single_profit=-275 if quote == "loss" else 225)
                ]
                self.assertEqual(self.submit(), allowed)
                self.assertEqual(self.tap.call_count, int(allowed))
                if total == "5812":
                    self.assertIn("尾数", self.state["terminal_reason"])
                    self.assertNotIn("trade_preview", self.state)
                elif quote == "loss":
                    self.assertIn("-4,312", self.state["terminal_reason"])
                else:
                    self.assertEqual(self.state["trade_preview"]["total"], int(total))

    def test_local_cost_needs_the_same_city_and_all_actual_lots_after_bargaining(self):
        # round(1009 * .8) * 3 + round(704 * .8) * 10 = 8051, plus 5% = 8454.
        for city, prices, allowed in (
            (BUY_CITY, {"甲": 1009, "乙": 704}, False),
            (BUY_CITY, {"甲": 1009}, True), (SELL_CITY, {"甲": 1009, "乙": 704}, True),
        ):
            with self.subTest(city=city, prices=prices):
                self.prepare("buy", [changed(BUY, "75812", "454")])
                self.state.update(buy_page_price_city=city, buy_page_prices=prices, buy_page_final_bargain=20,
                                  selected_buy_goods=["甲", "乙"], selected_buy_goods_actual_load={"甲": 3, "乙": 10})
                self.assertEqual(self.submit(), allowed)
                self.assertEqual(self.tap.call_count, int(allowed))
