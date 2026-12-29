"""Redacted PC/MuMu checkout OCR (1920x1080 -> 1280x720).

Buys are from 2026-12-21, PC sale from 2026-12-17. The small '-' on the
PC buy page and its same-frame reread are real. Split digits, profit signs,
quotes and timeout sequences are synthetic. No controller or market access.
"""
import json
import time
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_live_checkout import params
from tests.test_trade_runtime_fix import ROOT, trade


SAMPLES = json.loads((ROOT / "tests/fixtures/trade_checkout_amounts.json").read_text("utf8"))
COIN = json.loads((ROOT / "tests/fixtures/trade_coin_quote.json").read_text("utf8"))


def detail(rows):
    return SimpleNamespace(hit=bool(rows), all_results=rows)


def split(rows, number, score):
    field, = [r for r in rows if r["text"] == number]
    x, y, w, h = field["box"]
    dx = round(w / len(number))
    return [r for r in rows if r != field] + [
        dict(field, text=number[1:], box=[x + dx, y, w - dx, h]),
        dict(field, text=number[0], box=[x, y, dx - 1, h], score=score),
    ]


class CheckoutAmountTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.ctx = Mock()
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.enterContext(patch.object(trade, "quote_trade_cart", side_effect=AssertionError("unexpected quote")))
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1200000))
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=object()))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def prepare(self, side, *, cleanup=False):
        leg = {"buy_city": "岚心城", "sell_city": "修格里城",
               "purchase_candidates": [{"name": "岚心锦服", "buy_price": 5554, "buy_tax_rate": .05,
                                         "single_profit": -278}]}
        self.state.clear()
        self.state.update(
            current_city=leg["buy_city" if cleanup else side + "_city"], trade_phase=side,
            result={"summary": {"legs": [leg]}, "market": {"source": "cache", "refresh_time": int(time.time()),
                                                            "interval": 600}},
            selected_buy_goods=["岚心锦服"], selected_buy_goods_actual_load={"岚心锦服": 13},
            buy_selection_initial_cargo_load={"used": 1, "capacity": 1217},
            buy_selection_verified_cargo_load={"used": 14, "capacity": 1217},
            sell_page_cargo={"used": 941, "capacity": 1096}, pre_buy_cleanup=cleanup,
        )
        self.click.reset_mock()
        self.capture.reset_mock()
        self.ctx.reset_mock()
        return leg

    def submit(self, side, rows, retry=False):
        if retry:
            self.state["trade_preview"]["market_rejected"] = True
        self.ctx.run_recognition.return_value = detail(rows)
        return trade.ManualTwoCityBusinessSubmitTradeAction().run(self.ctx, params(side=side, retry=retry))

    def coin_cart(self, device="pc"):
        # 2026-12-22, 1280x720 BGR. Only the amount strip of a nearby capture is retained.
        # PC cart OCR is from the failed return leg. Its reread was made offline on the
        # archived frame. MuMu had no false digit, so its extra box below is simulated.
        self.prepare("buy")
        self.state.update(
            current_city=COIN["leg"]["buy_city"], active_leg_index=1,
            selected_buy_goods=list(COIN["loads"]), selected_buy_goods_actual_load=COIN["loads"].copy(),
            buy_selection_initial_cargo_load={"used": 6, "capacity": 1096},
            buy_selection_verified_cargo_load={"used": 731, "capacity": 1096},
        )
        self.state["result"]["summary"]["legs"] = [{}, deepcopy(COIN["leg"])]
        self.ctx.tasker.stopping = False
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with np.load(ROOT / "tests/fixtures/trade_coin_quote.npz", allow_pickle=False) as rows:
            frame[530:565, 1135:1271] = rows[device]
        self.capture.return_value = frame
        return frame

    def test_coin_digits_require_same_frame_confirmation_before_single_payment(self):
        for local in (COIN["row"], COIN["row"][1:]):
            with self.subTest(local=local):
                frame = self.coin_cart()
                self.ctx.run_recognition.side_effect = [detail(COIN["cart"]), detail(local)]
                self.assertTrue(self.submit("buy", COIN["cart"]))
                self.capture.assert_called_once()
                first, second = self.ctx.run_recognition.call_args_list
                self.assertIs(first.args[1], frame)
                self.assertIs(second.args[1], frame)
                self.assertEqual(second.args[2][second.args[0]]["roi"], [1135, 530, 136, 35])
                self.click.assert_called_once_with(self.ctx, (1074, 646), 0)
                preview = self.state["trade_preview"]
                self.assertEqual(preview["total"], 233307)
                self.assertEqual(preview["load"], dict(initial=6, delta=725, capacity=1096))
                self.assertTrue(preview["dispatched"])
                self.assertFalse(preview["retried"])

    def rim_cart(self):
        # MuMu 2026-12-30, 1280x720. The checkout, order and BGR total strip
        # are from the blocked return purchase. The row OCR was replayed on
        # that same frame. No account, wallet, or full screenshot is retained.
        sample = json.loads((ROOT / "tests/fixtures/trade_coin_rim.json").read_text("utf8"))
        self.prepare("buy")
        self.state.update(
            current_city=sample["leg"]["buy_city"], active_leg_index=1,
            selected_buy_goods=list(sample["loads"]), selected_buy_goods_actual_load=sample["loads"],
            buy_selection_initial_cargo_load={"used": 2, "capacity": 399},
            buy_selection_verified_cargo_load={"used": 399, "capacity": 399},
            buy_page_final_bargain=20,
        )
        self.state["result"]["summary"]["legs"] = [{}, sample["leg"]]
        self.ctx.tasker.stopping = False
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with np.load(ROOT / "tests/fixtures/trade_coin_rim.npz", allow_pickle=False) as strips:
            frame[530:565, 1135:1271] = strips["adb"]
        self.capture.return_value = frame
        return frame, sample["cart"], sample["row"]

    def test_gold_rim_does_not_add_a_digit_to_a_verified_full_cart(self):
        frame, cart, local = self.rim_cart()
        self.ctx.run_recognition.side_effect = [detail(cart), detail(local)]
        self.assertTrue(self.submit("buy", cart), self.state.get("terminal_reason"))
        self.capture.assert_called_once()
        first, second = self.ctx.run_recognition.call_args_list
        self.assertIs(first.args[1], frame)
        self.assertIs(second.args[1], frame)
        self.assertEqual(second.args[2][second.args[0]]["roi"], [1135, 530, 136, 35])
        self.click.assert_called_once_with(self.ctx, (1073, 646), 0)
        preview = self.state["trade_preview"]
        self.assertEqual(preview["total"], 540542)
        self.assertEqual(preview["load"], dict(initial=2, delta=397, capacity=399))
        self.assertTrue(preview["dispatched"])
        self.assertFalse(preview["retried"])

    def test_gold_rim_never_hides_signs_digits_or_a_different_currency(self):
        # The mutations below are synthetic. Even matching OCR is not enough.
        for case in ("white rim", "inside", "prefix", "minus", "other currency",
                     "missing digit", "strong mark", "disagreeing reread", "negative"):
            with self.subTest(case=case):
                frame, cart, local = self.rim_cart()
                if case == "white rim":
                    frame[539, 1167:1177] = 240
                elif case == "inside":
                    frame[548:550, 1167:1176] = (138, 192, 204)
                elif case == "prefix":
                    frame[543:555, 1152:1155] = 245
                elif case == "minus":
                    frame[548:550, 1182:1188] = 245
                elif case == "other currency":
                    frame[539:559, 1162:1182] = frame[539:559, 1162:1182, ::-1].copy()
                elif case == "missing digit":
                    frame[542:556, 1188:1197] = 0
                elif case == "strong mark":
                    next(x for x in cart if x["text"] == "2")["score"] = .96
                elif case == "disagreeing reread":
                    local = [dict(local[-1], text="40542")]
                elif case == "negative":
                    local.append(dict(text="-", score=.99, box=[1182, 545, 6, 4]))
                self.ctx.run_recognition.side_effect = [detail(cart), detail(local)]
                self.assertFalse(self.submit("buy", cart))
                self.assertNotIn("trade_preview", self.state)
                self.assertFalse(trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None))
                self.click.assert_not_called()

    def test_sale_coin_requires_independent_total_on_the_original_frame(self):
        # The sale panel has a gold border to the right of the amount.
        # PC 2026-12-22, 14:17:20. Retain only the 35x136 total and relevant OCR.
        # The reread boxes and mutations are simulated. Native OCR is tested separately.
        cart = [
            dict(text="预计卖出", box=[879, 91, 88, 24], score=1.0),
            dict(text="卖出", box=[1050, 633, 48, 27], score=.9999),
            dict(text="596-596/1096", box=[1129, 387, 116, 17], score=.9544),
            dict(text="全部取消", box=[1160, 89, 69, 24], score=.9999),
            dict(text="4.0%", box=[1202, 504, 46, 22], score=.9993),
            dict(text="利润", box=[866, 536, 40, 22], score=.9999),
            dict(text="卖出总价（税后）", box=[868, 573, 129, 19], score=.9743),
            dict(text="74296", box=[1195, 539, 50, 18], score=.9998),
            dict(text="2", box=[1166, 577, 10, 9], score=.2228),
            dict(text="289317", box=[1185, 573, 58, 17], score=.9992),
        ]
        mark, total = cart[-2:]
        city = [dict(text="海角城", box=[217, 602, 44, 18], score=1.0)]
        for case, extra, row in (
            ("clean", [], [total]),
            ("coin twice", [], [mark, total]),
            ("no pixels", [], [total]),
            ("conflict", [], [dict(total, text="289318")]),
            ("minus", [dict(mark, text="-")], [total]),
            ("profit sign", [dict(mark, text="-", box=[1172, 540, 10, 9])], [total]),
            ("profit digit", [dict(mark, box=[1172, 540, 10, 9])], [total]),
            ("prefix", [], [dict(mark, box=[1179, 575, 7, 14]), total]),
            ("white suffix", [], [total]),
            ("low confidence", [], [dict(total, score=.45)]),
            ("stop", [], [total]),
        ):
            with self.subTest(case=case):
                self.prepare("sell")["sell_city"] = "海角城"
                self.state.update(current_city="海角城", sell_page_cargo={"used": 596, "capacity": 1096})
                self.ctx.tasker.stopping = False
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                if case != "no pixels":
                    frame[563:598, 1135:1271] = np.load(ROOT / "tests/fixtures/trade_sell_coin.npy", allow_pickle=False)
                if case == "white suffix":
                    frame[580:582, 1261:1267] = 255
                self.capture.return_value = frame

                def recognize(name, image, pipeline):
                    self.assertIs(image, frame)
                    if name == "ManualTwoCityCheckoutSellLocation":
                        return detail(city)
                    if name == "ManualTwoCityCheckoutTotalRow":
                        self.assertEqual(pipeline[name]["roi"], [1135, 563, 136, 35])
                        self.ctx.tasker.stopping = case == "stop"
                        return detail(row)
                    return detail(cart + extra)

                self.ctx.run_recognition.side_effect = recognize
                ok = self.submit("sell", cart + extra)
                if case in ("clean", "coin twice"):
                    self.assertTrue(ok, self.state.get("terminal_reason"))
                    self.capture.assert_called_once()
                    self.click.assert_called_once_with(self.ctx, (1074, 646), 0)
                    self.assertEqual(self.state["trade_preview"]["total"], 289317)
                    self.assertEqual(self.state["trade_preview"]["profit"], 74296)
                else:
                    self.assertFalse(ok)
                    self.click.assert_not_called()
                    self.assertNotIn("trade_preview", self.state)

    def test_mumu_coin_pixels_with_synthetic_extra_box(self):
        self.coin_cart("adb")
        total = COIN["adb_total"]
        cart = [total if e["text"] == "233307" else e for e in COIN["cart"]]
        self.ctx.run_recognition.side_effect = [detail(cart), detail([total])]
        self.assertEqual(trade._manual_two_city_trade_preview(self.ctx, "buy")["total"], 406157)
        self.assertEqual(self.ctx.run_recognition.call_count, 2)
        self.click.assert_not_called()

    def test_coin_recheck_cannot_override_stop_or_pending_transaction(self):
        for stopping in (True, False):
            with self.subTest(stopping=stopping):
                self.coin_cart()

                def recognize(name, image, pipeline):
                    if name == "ManualTwoCityCheckoutTotalRow":
                        self.ctx.tasker.stopping = stopping
                        self.state["transaction_verification_required"] = not stopping
                        return detail(COIN["row"])
                    return detail(COIN["cart"])

                self.ctx.run_recognition.side_effect = recognize
                self.assertFalse(self.submit("buy", COIN["cart"]))
                self.assertEqual(self.ctx.run_recognition.call_count, 2)
                self.assertNotIn("trade_preview", self.state)
                self.assertFalse(trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None))
                self.click.assert_not_called()

    def test_coin_reread_does_not_override_missing_pixels_signs_or_other_digits(self):
        cart, (mark, amount) = COIN["cart"], COIN["row"]
        for name, initial, local in (
            ("blank", cart, [amount]),
            ("no amount", cart, [amount]),
            ("weak prefix", cart, [amount]),
            ("hidden sign", cart, [amount]),
            ("solid gold rectangle", cart, [amount]),
            ("wrong glyphs", cart, [amount]),
            ("missing row", cart, []),
            ("conflict", cart, [dict(amount, text="233308")]),
            ("weak total", cart, [dict(amount, score=.51)]),
            ("split total", cart, split([amount], "233307", .1)),
            ("outside icon", cart, [dict(mark, box=[1178, 544, 5, 6]), amount]),
            ("strong digit", cart, [dict(mark, score=.91), amount]),
            ("no score", cart, [dict(mark, score=None), amount]),
            ("multiple digits", cart, [dict(mark, text="13"), amount]),
            ("extra minus", cart + [dict(mark, text="-")], [amount]),
        ):
            with self.subTest(name=name):
                frame = self.coin_cart("adb" if name == "wrong glyphs" else "pc")
                if name == "blank":
                    frame.fill(0)
                elif name == "no amount":
                    frame[530:565, 1183:1271] = 0
                elif name == "weak prefix":
                    frame[543:555, 1169:1172] = 240
                elif name == "hidden sign":
                    frame[547:549, 1181:1186] = 240
                elif name == "solid gold rectangle":
                    frame[540:559, 1161:1181] = (15, 155, 220)
                self.ctx.run_recognition.side_effect = [detail(initial), detail(local)]
                self.assertFalse(self.submit("buy", initial))
                self.assertTrue(self.state["market_replan_failed"])
                self.assertNotIn("trade_preview", self.state)
                self.assertFalse(trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None))
                self.click.assert_not_called()

    def test_buy_never_discards_first_digit_even_when_only_the_suffix_is_profitable(self):
        rows = SAMPLES["adb_buy"]
        for score in (.99, .7, .699, .55, None):
            with self.subTest(score=score):
                self.prepare("buy")
                self.assertFalse(self.submit("buy", split(rows, "75812", score)))
                self.click.assert_not_called()
                self.assertNotIn("trade_preview", self.state)
                self.assertTrue(self.state["market_replan_failed"])
        self.prepare("buy")
        self.assertFalse(self.submit("buy", rows))
        self.assertIn("-3,614", self.state["terminal_reason"])
        self.prepare("buy")["purchase_candidates"][0]["single_profit"] = 222
        self.assertTrue(self.submit("buy", rows))
        self.click.assert_called_once_with(self.ctx, (1075, 647), 0)

    def test_pc_coin_mark_needs_matching_complete_row_on_the_same_image(self):
        cart, row = SAMPLES["pc_buy"], SAMPLES["pc_buy_total_row"]
        self.ctx.run_recognition.side_effect = [detail(cart), detail(row)]
        preview = trade._manual_two_city_trade_preview(self.ctx, "buy")
        self.assertEqual(preview["total"], 643062)
        self.capture.assert_called_once()
        self.assertEqual(self.ctx.run_recognition.call_count, 2)
        first, second = self.ctx.run_recognition.call_args_list
        self.assertIs(first.args[1], second.args[1])
        name, _, pipeline = second.args
        self.assertEqual(pipeline[name]["roi"], [1135, 530, 136, 35])
        for other in ([], [dict(row[-1], score=.6)], [dict(row[-1], text="43062")],
                      split(row, "643062", .5), [*row, next(r for r in cart if r["text"] == "-")]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                self.ctx.run_recognition.side_effect = [detail(cart), detail(other)]
                trade._manual_two_city_trade_preview(self.ctx, "buy")
        self.click.assert_not_called()

    def test_nearby_dash_or_digit_is_not_an_icon_even_if_row_reread_would_omit_it(self):
        cart = SAMPLES["pc_buy"]
        for extra in (dict(text="-", box=[1177, 544, 5, 7], score=.16),
                      dict(text="1", box=[1168, 544, 5, 7], score=.16),
                      dict(text="643062", box=[1136, 538, 46, 20], score=.99)):
            with self.subTest(extra=extra):
                self.ctx.reset_mock()
                rows = [e for e in cart if e["text"] != "-"] + [extra]
                self.ctx.run_recognition.side_effect = [detail(rows), detail(SAMPLES["pc_buy_total_row"])]
                with self.assertRaises(ValueError):
                    trade._manual_two_city_trade_preview(self.ctx, "buy")
                self.ctx.run_recognition.assert_called_once()
        self.click.assert_not_called()

    def test_buy_timeout_sees_weak_digit_even_if_remaining_total_matches_previous(self):
        rows = SAMPLES["adb_buy"]
        full = [*rows, dict(text="岚心城", box=[193, 602, 87, 18], score=.99),
                dict(text="1200000", box=[1156, 22, 101, 19], score=.99)]
        changed = [*full, dict(text="1", box=[1184, 537, 10, 22], score=.55)]
        for first, last, expected in ((full, full, True), (changed, full, False), (full, changed, False)):
            with self.subTest(first_changed=first is changed, last_changed=last is changed):
                self.ctx.run_recognition.side_effect = None
                leg = self.prepare("buy")
                leg["purchase_candidates"][0]["single_profit"] = 222
                self.state["buy_page_wallet"] = 1200000
                self.assertTrue(self.submit("buy", rows))
                self.click.reset_mock()
                self.ctx.run_recognition.side_effect = [detail(first), detail(last)]
                quote = self.state["result"]["market"], leg["purchase_candidates"]
                with patch.object(trade, "quote_trade_cart", return_value=quote):
                    result = trade.ManualTwoCityBusinessRecheckBuyAction().run(self.ctx, None)
                self.assertEqual(result, expected)
                self.assertEqual(self.click.call_count, int(expected))
                self.assertEqual(self.state["trade_preview"]["retried"], expected)

    def test_repricing_does_not_estimate_from_a_weak_or_split_profit(self):
        rows = SAMPLES["pc_sell"]
        weak = [dict(e, score=.6) if e["text"] == "448763" else e for e in rows]
        for invalid in (weak, split(rows, "448763", .6), split(rows, "953491", .6)):
            with self.subTest(rows=invalid):
                self.prepare("sell")
                self.assertTrue(self.submit("sell", rows))
                self.click.reset_mock()
                with patch.object(trade, "_manual_two_city_refresh_sell_cart"), \
                        patch.object(trade, "_manual_two_city_estimate_sale_margin") as estimate:
                    self.assertFalse(self.submit("sell", invalid, retry=True))
                    estimate.assert_not_called()
                self.click.assert_not_called()
                self.assertFalse(self.state["trade_preview"]["retried"])

    def test_weak_sign_is_not_a_positive_or_missing_profit_during_cleanup_and_repricing(self):
        rows = SAMPLES["pc_sell"]
        for cleanup in (False, True):
            for retry in (False, True):
                for sign in ("-", "−", "－", "—"):
                    with self.subTest(cleanup=cleanup, retry=retry, sign=sign):
                        self.prepare("sell", cleanup=cleanup)
                        if retry:
                            self.assertTrue(self.submit("sell", rows))
                            self.click.reset_mock()
                        prior = self.state.get("trade_preview")
                        weak = dict(text=sign, score=.55, box=[1174, 543, 10, 12])
                        with patch.object(trade, "_manual_two_city_refresh_sell_cart"):
                            self.assertFalse(self.submit("sell", [*rows, weak], retry=retry))
                        self.click.assert_not_called()
                        self.assertIs(self.state.get("trade_preview"), prior)
                        self.assertTrue(self.state["market_replan_failed"])

    def test_sale_timeout_cannot_discard_the_sign_from_the_full_frame(self):
        self.prepare("sell")
        rows = SAMPLES["pc_sell"]
        self.assertTrue(self.submit("sell", rows))
        self.click.reset_mock()
        self.capture.reset_mock()
        wallet = dict(text="1200000", box=[1156, 22, 101, 19], score=.99)
        sign = dict(text="-", score=.55, box=[1174, 543, 10, 12])
        self.ctx.run_recognition.return_value = detail([*rows, wallet, sign])
        with patch.object(trade, "_manual_two_city_refresh_sell_cart") as refresh:
            self.assertFalse(trade.ManualTwoCityBusinessRecheckSaleAction().run(self.ctx, None))
            refresh.assert_not_called()
        self.click.assert_not_called()
        self.assertFalse(self.state["trade_preview"]["retried"])
