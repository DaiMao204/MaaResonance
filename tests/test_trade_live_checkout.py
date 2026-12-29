from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_runtime_fix import ROOT, trade


def entry(text, x, y):
    return {"text": text, "center_x": x, "center_y": y, "x": x, "y": y}


def params(**kwargs):
    return SimpleNamespace(custom_action_param=kwargs)


class TradeCheckoutTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.logs = self.enterContext(patch.object(trade, "_append_user_log"))
        self.reset_state()

    def reset_state(self):
        self.leg = {
            "buy_city": "塔图站", "sell_city": "淘金乐园", "goods": ["石油", "石蜡"],
            "goods_detail": [{"name": "石油", "num": 63}, {"name": "石蜡", "num": 63}],
            "purchase_candidates": [
                {"name": "石油", "buy_price": 1442, "single_profit": 447},
                {"name": "石蜡", "buy_price": 641, "single_profit": 9},
            ],
        }
        self.now = int(time.time())
        self.state = {
            "trade_phase": "buy", "current_city": "塔图站",
            "result": {
                "market": {"source": "live", "refresh_time": self.now - 300, "interval": 600},
                "summary": {"legs": [self.leg]}, "start_city": "塔图站", "target_city": "淘金乐园",
            },
            "selected_buy_goods": ["石油", "石蜡"],
            "selected_buy_goods_actual_load": {"石油": 43, "石蜡": 23},
            "buy_selection_initial_cargo_load": {"used": 0, "capacity": 1170},
            "buy_selection_last_cargo_load": {"used": 66, "capacity": 1170},
        }
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))

    def rejected(self, order):
        # Direct submit tests start after an authenticated notice. The full
        # first-submit / notice / retry sequence is exercised in checkout_guards.
        self.state["buy_page_wallet"] = 1000000
        self.state["trade_preview"] = dict(
            order, dispatched=True, market_rejected=True, wallet_before=1000000,
            buy_leg=trade._manual_two_city_leg_run_marker(self.state),
        )

    def test_free_drinks_do_not_use_the_silver_branch_material_count(self):
        boxes = [
            ("银枝", [864, 262, 34, 18]), ("0/1", [895, 234, 28, 22]),
            ("银枝气泡水*免", [932, 174, 96, 18]), ("材料次数", [946, 192, 62, 18]),
        ]
        for count, score, expected in (("6/6", .956, 6), ("３／６", .99, 3),
                                       ("0/6", .97, 0), ("6/6", .33, None),
                                       ("66", .99, None), ("0/1", .99, None)):
            self.reset_state()
            detail = SimpleNamespace(all_results=[
                {"text": t, "box": b, "score": .98} for t, b in boxes
            ] + [{"text": count, "box": [937, 216, 80, 58], "score": score}])
            with self.subTest(count=count, score=score):
                self.assertEqual(trade.ManualTwoCityBusinessDrinkInfoReadyAction().run(
                    None, SimpleNamespace(reco_detail=detail)), bool(expected))
                self.assertEqual(self.state.get("drink_info_observed", {}).get("remaining"), expected)
        parse = trade._manual_two_city_drink_remaining_from_texts
        for ratios in (["0/1", "6/6"], ["6/6", "0/1"]):
            self.assertEqual(parse(["银枝气泡水", "免材料次数"] + ratios)["remaining"], 6)
        self.assertIsNone(parse(["免材料次数", "6/6", "0/6"]))
        self.assertIsNone(parse(["银枝", "0/1", "免材料次数"]))

    def test_free_drinks_are_capped_by_current_counter_and_round_limit(self):
        for offered, used, limit in [(2, 0, 2), (6, 4, 2), (0, 0, 0)]:
            self.state.update(drink_info_observed={"remaining": offered}, drink_used_count=used)
            with self.subTest(offered=offered), patch.object(trade, "_run_fatigue_drink_until_cost",
                                                          return_value=limit) as run:
                self.assertEqual(trade.ManualTwoCityBusinessDrinkUntilCostAction().run(
                    None, params(max_attempts=6)), bool(limit))
                self.assertEqual(run.call_count, int(bool(limit)))
                if limit:
                    self.assertEqual(run.call_args.kwargs["max_attempts"], limit)
        pipeline = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json")
                              .read_text(encoding="utf-8-sig"))
        dismiss = pipeline["ManualTwoCityBusinessDrinkInfoReady"]["next"]
        self.assertEqual(dismiss, "ManualTwoCityBusinessDismissDrinkInfoBeforeLoop")
        self.assertEqual(pipeline[dismiss]["next"], "ManualTwoCityBusinessDrinkLoop")

    def test_selected_both_at_reduced_stock_repriced_without_persisting_inventory(self):
        with patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                          return_value=(self.state["buy_selection_last_cargo_load"], [], [])) as read:
            self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
        self.assertEqual(read.call_count, 2)
        self.assertEqual(self.state["buy_selection_rechecked_plan"], {
            "goods": {"石油": 43, "石蜡": 23}, "total": 66, "profit": 19428, "cost": 43 * 1442 + 23 * 641,
        })
        self.assertEqual(self.leg["goods_detail"][1]["num"], 63)

    def test_reduced_inventory_unverified_stops_without_repeating_missing_goods(self):
        for reason in ("stale", "different", "unprofitable", "quantity", "missing"):
            with self.subTest(reason=reason):
                self.reset_state()
                if reason == "unprofitable":
                    self.leg["purchase_candidates"][1]["single_profit"] = 0
                if reason == "quantity":
                    self.state["selected_buy_goods_actual_load"]["石油"] -= 1
                if reason == "missing":
                    self.state["selected_buy_goods"].pop()
                first = None if reason == "stale" else self.state["buy_selection_last_cargo_load"]
                with patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                                  side_effect=[(first, [], []), ({"used": 65, "capacity": 1170}, [], [])]):
                    self.assertFalse(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
                self.assertFalse(trade.ManualTwoCityBusinessBuyGoodsMissingAction().run(None, None))
                self.assertTrue(self.state["market_replan_failed"])
                self.assertNotIn("4 屏", str(self.logs.call_args_list))

    def test_preexisting_stock_excluded_and_map_is_independent(self):
        for base, added in ((2, 446), (5, 944)):
            with self.subTest(base=base):
                used = base + added
                cargo = {"used": used, "capacity": 1170}
                self.state.update(
                    buy_selection_initial_cargo_load={"used": base, "capacity": 1170},
                    buy_selection_last_cargo_load=cargo,
                    buy_selection_market_stock={"initial_used": base, "capacity": 1170,
                                                "expected_load": added, "lots": {"石油": added - 23, "石蜡": 23}},
                    selected_buy_goods_actual_load={"石油": added - 23, "石蜡": 23},
                )
                with patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry", return_value=(cargo, [], [])):
                    self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
                self.assertEqual(self.logs.call_args.kwargs["data"]["planned_load_ratio"], 1)
                self.assertTrue(trade.ManualTwoCityBusinessBuyReportReadyAction().run(None, None))
                with patch.object(trade, "_manual_two_city_ocr_entries", return_value=(True, [entry(f"{used}/1170", 999, 31)], [])):
                    self.assertTrue(trade.ManualTwoCityBusinessVerifyCargoAfterBuyAction().run(None, params(on_map=True)))
                self.assertEqual(self.state["last_verified_purchase"]["added"], added)
                self.assertFalse(self.state.get("buy_cargo_verification_pending"))

    def test_missing_or_conflicting_map_blocks_departure(self):
        for raw in ("", "0/1170", "65/1170", "66/1171", "66+0/1170"):
            with self.subTest(raw=raw):
                self.state.update(buy_selection_verified_cargo_load={"used": 66, "capacity": 1170},
                                  buy_cargo_verification_pending=True)
                with patch.object(trade, "_manual_two_city_ocr_entries", return_value=(True, [entry(raw, 999, 31)], [])):
                    self.assertFalse(trade.ManualTwoCityBusinessVerifyCargoAfterBuyAction().run(None, params(on_map=True)))
                self.assertTrue(self.state["buy_cargo_verification_pending"])

    def test_ocr_crossing_quote_expiry_reprices_then_uses_only_the_new_preview(self):
        # handfinal: 21:40:02 + 600 seconds, with preview OCR from 21:50:01 to 21:50:02.
        old = 1797428402
        boundary = old + 600
        self.state["result"]["market"] = dict(refresh_time=old, interval=600, source="live")
        self.state["buy_selection_verified_cargo_load"] = {"used": 66, "capacity": 1170}
        preview = dict(side="buy", target=(1075, 647), selected=True, total=83000,
                       load={"initial": 0, "delta": 66, "capacity": 1170})
        fresh = dict(refresh_time=boundary, interval=600, source="live"), self.leg["purchase_candidates"]
        for changes, allowed in ((dict(total=82000), True), (dict(total=84000), True), (dict(total=96177), False),
                                 (dict(load={"initial": 0, "delta": 64, "capacity": 1170}), False)):
            with self.subTest(changes=changes), patch.object(trade.time, "time", return_value=boundary - .1) as clock, \
                    patch.object(trade, "quote_trade_cart", return_value=fresh) as refresh, \
                    patch.object(trade, "_manual_two_city_trade_preview") as read, \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.state.update(market_replan_failed=False)

                def preview_at_boundary(*args):
                    clock.return_value = boundary
                    if read.call_count == 1:
                        return dict(preview)
                    return dict(preview, target=(1069, 646), **changes)

                read.side_effect = preview_at_boundary
                self.assertEqual(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy")), allowed)
                self.assertEqual(read.call_count, 2)
                refresh.assert_called_once()
                if allowed:
                    click.assert_called_once_with(None, (1069, 646), 0)
                    self.assertEqual(self.state["trade_preview"]["market_time"], boundary)
                else:
                    click.assert_not_called()

    def test_expiry_during_ocr_does_not_stop_same_cart_if_only_old_cache_available(self):
        old = self.state["result"]["market"]["refresh_time"]
        self.state["buy_selection_verified_cargo_load"] = {"used": 66, "capacity": 1170}
        with patch.object(trade.time, "time", return_value=old + 599) as clock, \
                patch.object(trade, "quote_trade_cart", return_value=(self.state["result"]["market"], [])) as refresh, \
                patch.object(trade, "_manual_two_city_trade_preview") as read, \
                patch.object(trade, "_manual_two_city_click") as click:
            def expire(*args):
                clock.return_value = old + 600
                return dict(side="buy", target=(1075, 647), selected=True, total=83000,
                            load={"initial": 0, "delta": 66, "capacity": 1170})

            read.side_effect = expire
            self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy")))
            self.assertIsNone(self.state["buy_selection_rechecked_plan"])
            refresh.assert_called_once()
            click.assert_called_once()

    def test_market_retry_must_still_have_live_pricing_after_logging(self):
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1000000))
        for retry in (False, True):
            with self.subTest(retry=retry), patch.object(trade.time, "time", return_value=self.now) as clock, \
                    patch.object(trade, "quote_trade_cart") as refresh, \
                    patch.object(trade, "_manual_two_city_trade_preview") as read, \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.reset_state()
                preview = dict(side="buy", target=(1075, 647), selected=True, total=83000,
                               load={"initial": 0, "delta": 66, "capacity": 1170})
                read.return_value = preview
                self.state.update(buy_selection_verified_cargo_load={"used": 66, "capacity": 1170},
                                  trade_preview=dict(preview, market_time=self.now - 300,
                                                     goods=self.state["selected_buy_goods_actual_load"]))
                refresh.return_value = dict(refresh_time=self.now, interval=10, source="cache"), self.leg["purchase_candidates"]

                def cross_boundary(*args, **kwargs):
                    clock.return_value = self.now + (10 if retry else 300)

                self.logs.side_effect = cross_boundary
                if retry:
                    self.rejected(self.state["trade_preview"])
                ok = trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy", retry=retry))
                self.assertEqual(ok, not retry)
                self.assertEqual(refresh.call_count, int(retry))
                self.assertEqual(click.call_count, int(not retry))

    def test_buy_market_retry_checks_for_a_confirmed_debit_even_if_feed_is_down(self):
        # The first observation is exactly one purchase below the old balance.
        # A later stale or missing read cannot prove this payment was rejected.
        for values, allowed in [([917000, 917000], False), ([917000, 1000000], False),
                                ([917000, None], False), ([917000, 917001], False),
                                ([None], False), ([1000000], False)]:
            with self.subTest(values=values), patch.object(trade, "_manual_two_city_read_sell_wallet", side_effect=values) as wallet, \
                    patch.object(trade, "quote_trade_cart", side_effect=TimeoutError()), \
                    patch.object(trade, "_manual_two_city_click") as tap:
                self.reset_state()
                preview = dict(side="buy", target=(1075, 647), selected=True, total=83000,
                               load={"initial": 0, "delta": 66, "capacity": 1170})
                self.state.update(buy_selection_verified_cargo_load={"used": 66, "capacity": 1170},
                                  buy_page_wallet=1000000,
                                  trade_preview=dict(preview, wallet_before=1000000, market_time=self.now - 300,
                                                     goods=self.state["selected_buy_goods_actual_load"]))
                self.rejected(self.state["trade_preview"])
                with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview):
                    ok = trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy", retry=True))
                self.assertEqual((ok, tap.call_count), (allowed, int(allowed)))
                wallet.assert_called_once()

    def test_market_refresh_retries_at_most_once_after_repricing_same_lots(self):
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1000000))
        self.state["buy_page_wallet"] = 1000000
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        self.state["buy_selection_verified_cargo_load"] = {"used": 66, "capacity": 1170}
        entries = [entry("买入", 1070, 646), entry("全部取消", 1190, 102), entry("0+66/1170", 1173, 395)]
        fresh = self.state["result"]["market"], self.leg["purchase_candidates"]
        with patch.object(trade, "_manual_two_city_ocr_entries") as ocr, \
                patch.object(trade, "quote_trade_cart", return_value=fresh) as refresh, \
                patch.object(trade, "_manual_two_city_click") as click:
            ocr.return_value = True, entries + [entry("83,000", 1212, 548)], []
            self.assertTrue(action.run(None, params(side="buy")))
            self.state["trade_preview"]["market_rejected"] = True
            ocr.return_value = True, entries + [entry("84,000", 1212, 548)], []
            self.assertTrue(action.run(None, params(side="buy", retry=True)))
            self.assertFalse(action.run(None, params(side="buy", retry=True)))
            refresh.assert_called_once()
            self.assertEqual(click.call_count, 2)

    def test_transfer_preview_resolves_misread_slash_only_against_same_visit_capacity(self):
        rows = [entry("买入", 1074, 647), entry("全部取消", 1190, 102), entry("656277", 1212, 548),
                entry("0+733", 1164, 395), entry("11170", 1215, 395)]
        self.state.update(initial_transfer_pending=True, buy_selection_initial_cargo_load={"used": 0, "capacity": 1170})
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=(True, rows, [])):
            preview = trade._manual_two_city_trade_preview(None, "buy")
            self.assertEqual(preview["load"], {"initial": 0, "delta": 733, "capacity": 1170})
            self.assertEqual(preview["total"], 656277)
            self.state["buy_selection_initial_cargo_load"]["capacity"] = 1016
            self.assertIsNone(trade._manual_two_city_trade_preview(None, "buy")["load"])
            self.state.pop("buy_selection_initial_cargo_load")
            self.assertIsNone(trade._manual_two_city_trade_preview(None, "buy")["load"])

    def test_checkout_trolley_ocr_requires_exact_position_and_two_purchase_headings(self):
        labels = [entry("预计买入", 922, 104), entry("买入总价（含税）", 930, 548)]
        cart = [entry("全部取消", 1190, 102), entry("8+998/1170", 1194, 395), entry("515993", 1215, 548)]
        button = entry("兴买入", 1050, 648)
        with patch.object(trade, "_manual_two_city_ocr_entries") as ocr:
            ocr.return_value = True, [button, *labels, *cart], []
            preview = trade._manual_two_city_trade_preview(None, "buy")
            self.assertEqual(preview["target"], (1050, 648))
            self.assertEqual(preview["total"], 515993)
            self.assertEqual(preview["load"], {"initial": 8, "delta": 998, "capacity": 1170})
            for invalid in ([button, labels[0]], [button, labels[1]], [button, button, *labels],
                            [entry("取消买入", 1050, 648), *labels], [entry("兴买入", 986, 648), *labels],
                            [button, *labels, entry("预计卖出", 922, 104)]):
                ocr.return_value = True, [*invalid, *cart], []
                with self.assertRaises(ValueError):
                    trade._manual_two_city_trade_preview(None, "buy")

    def test_exchange_preview_reads_split_cargo_numbers_before_and_after_update(self):
        self.state.update(buy_selection_verified_cargo_load={"capacity": 1170},
                          last_verified_purchase={"cargo_load": {"capacity": 1170}})
        for side, parts, initial, delta in (
            ("buy", ["2+446", "117U"], 2, 446),
            ("buy", ["2+446", "1", "1170"], 2, 446),
            ("buy", ["5+944/.1170"], 5, 944),
            ("sell", ["959-954", "1170"], 959, 954),
            ("buy", ["0+547", "11170"], 0, 547),
            ("sell", ["471-471 1 1170"], 471, 471),
            ("sell", ["1009-1009", "11170"], 1009, 1009),
        ):
            with self.subTest(parts=parts):
                entries = [entry("买入" if side == "buy" else "卖出", 1074, 647), entry("全部取消", 1190, 102)]
                entries.extend(entry(t, 1160 + i * 33, 395) for i, t in enumerate(parts))
                with patch.object(trade, "_manual_two_city_ocr_entries", return_value=(True, entries, [])):
                    preview = trade._manual_two_city_trade_preview(None, side)
                self.assertEqual(preview["load"], {"initial": initial, "delta": delta, "capacity": 1170})

    def test_exchange_prices_replace_feed_before_selection_in_both_directions(self):
        # Two consecutive visits with 0% haggling. The feed was current but
        # lower than the prices displayed in the individual merchandise rows.
        for city, expected, rows in (
            ("贡露城", ["轻奢女装"], [
                ("轻奢女装", 1350, 1094, 1418, 93, 1256), ("火腿", 1680, 1529, 1728, 102, 1714),
                ("香水", 1180, 1109, 1251, 103, 1215), ("白兰地", 780, 733, 842, 116, 905),
                ("水晶工艺品", 800, 704, 808, 111, 888), ("日化用品", 170, 146, 166, 108, 184),
            ]),
            ("远星大桥", ["扇贝"], [
                ("玄武岩纤维", 1101, 1112, 1284, 118, 1299), ("陨铁矿", 560, 448, 565, 99, 554),
                ("碳纤维索", 2101, 1786, 1948, 102, 2143), ("扇贝", 168, 161, 197, 107, 180),
                ("玄武岩", 367, 349, 378, 107, 393),
            ]),
        ):
            with self.subTest(city=city):
                self.state.update(buy_page_price_city=city, buy_page_prices={}, buy_page_tax_rate=.05)
                leg = {"buy_city": city, "goods": [row[0] for row in rows], "purchase_candidates": [
                    dict(name=name, base_price=base, buy_price=feed, sell_price=sale, single_profit=10,
                         buy_tax_rate=.05, sell_tax_rate=.05) for name, base, feed, sale, _, _ in rows
                ]}
                for name, _, _, _, percent, price in rows:
                    y = 590 if name == "日化用品" else 270
                    entries = [entry(name, 800, y), entry(f"{percent}%", 755, y+30)]
                    if name != "日化用品":
                        entries.append(entry(str(price), 810, y+60))
                    with patch.object(trade, "_ocr_entries_from_detail", return_value=entries):
                        trade._manual_two_city_capture_offer_prices(self.state, leg, None)
                actual = trade._manual_two_city_apply_offer_prices(self.state, leg)
                self.assertEqual(actual["goods"], expected)
                self.assertEqual(len(leg["goods"]), len(rows))
                self.assertEqual(self.state["buy_page_prices"], {row[0]: row[-1] for row in rows})

    def test_price_capture_uses_verified_whole_label_alias_only(self):
        self.state.update(buy_page_price_city="远星大桥", buy_page_prices={})
        leg = {"buy_city": "远星大桥", "purchase_candidates": [{"name": "竹荚鱼", "base_price": 350}]}
        for label in ("竹英鱼苗", "竹英鱼"):
            entries = [entry(label, 796, 240), entry("102%", 755, 270), entry("357", 811, 300)]
            with patch.object(trade, "_ocr_entries_from_detail", return_value=entries):
                trade._manual_two_city_capture_offer_prices(self.state, leg, None)
            self.assertEqual(self.state["buy_page_prices"], {"竹荚鱼": 357} if label == "竹英鱼" else {})

    def test_price_recheck_observes_actual_haggle_and_does_not_discount_twice(self):
        self.state["result"]["start_bargain_percent"] = 20
        self.state.update(buy_page_price_city="塔图站", buy_page_prices={"石油": 1500}, buy_page_tax_rate=.05)
        self.leg["purchase_candidates"][0].update(sell_price=1390, sell_tax_rate=.05)
        projected = trade._manual_two_city_apply_offer_prices(self.state, self.leg)
        offer = next(row for row in projected["purchase_candidates"] if row["name"] == "石油")
        self.assertEqual(offer["buy_price"], 1200)
        self.state["buy_page_final_bargain"] = 5
        actual = trade._manual_two_city_apply_offer_prices(self.state, self.leg, checkout=True)
        oil = next(item for item in actual["purchase_candidates"] if item["name"] == "石油")
        self.assertEqual(oil["buy_price"], 1425)
        self.assertLess(oil["single_profit"], 0)

    def test_first_payment_must_cover_tax_inclusive_quote(self):
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        preview = dict(side="buy", target=(1074, 647), selected=True, total=384773,
                       load={"initial": 6, "delta": 465, "capacity": 1170})
        # Reproduce the original 312764 pre-tax plan and 34441 projected net
        # profit; even after adding tax back, receipts cannot cover the cart.
        loads = {"轻奢女装": 47, "火腿": 40, "香水": 66, "白兰地": 76, "水晶工艺品": 66, "日化用品": 170}
        self.leg["purchase_candidates"] = [
            dict(name=name, buy_price=price, single_profit=profit, buy_tax_rate=.05)
            for name, price, profit in zip(loads, (1094, 1529, 1109, 733, 704, 146), (259, 120, 85, 71, 67, 12))
        ]
        self.state.update(selected_buy_goods=list(loads), selected_buy_goods_actual_load=loads,
                          buy_selection_initial_cargo_load={"used": 6, "capacity": 1170},
                          buy_selection_verified_cargo_load={"used": 471, "capacity": 1170})
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                patch.object(trade, "_manual_two_city_click") as click:
            self.assertFalse(action.run(None, params(side="buy")))
            self.assertIn("384,773", self.state["terminal_reason"])
            self.assertIn("预计净收益 -", self.state["terminal_reason"])
            click.assert_not_called()

    def test_first_payment_rejects_unreadable_or_unaccounted_items(self):
        self.state.update(buy_selection_verified_cargo_load={"used": 66, "capacity": 1170})
        preview = dict(side="buy", target=(1074, 647), selected=True, total=70000,
                       load={"initial": 0, "delta": 66, "capacity": 1170})
        for changes in ({"total": None}, {"load": None}, {"total": 0}, {"total": 96177}):
            with self.subTest(changes=changes), patch.object(trade, "_manual_two_city_trade_preview",
                    return_value={**preview, **changes}), patch.object(trade, "_manual_two_city_click") as click:
                self.state["market_replan_failed"] = False
                self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy")))
                click.assert_not_called()

    def test_negative_zero_or_unknown_profit_never_sells_even_during_cleanup(self):
        for profit in (-2951, -21762, 0, None, 203716):
            for cleanup in (True, False):
                with self.subTest(profit=profit, cleanup=cleanup), patch.object(trade, "_manual_two_city_click") as click:
                    self.state.update(pre_buy_cleanup=cleanup, market_replan_failed=False, trade_phase="sell",
                                      current_city="塔图站" if cleanup else "淘金乐园")
                    preview = dict(side="sell", target=(1074, 647), selected=True, total=363499, profit=profit,
                                   load={"initial": 471, "delta": 471, "capacity": 1170})
                    with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview):
                        result = trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="sell"))
                    self.assertEqual(result, profit == 203716)
                    self.assertEqual(click.call_count, int(profit == 203716))

    def test_unexpected_trade_page_cannot_take_over_existing_selection(self):
        navigation = trade.ManualTwoCityBusinessShouldOpenSellAction()
        for phase, cleanup, expected in (("buy", False, "Buy"), ("sell", False, "Sell"), ("buy", True, "Sell")):
            self.state.update(trade_phase=phase, pre_buy_cleanup=cleanup, market_replan_failed=False)
            with patch.object(trade, "_manual_two_city_open_navigation", return_value={"ok": True, "clicks": 0}) as nav:
                self.assertTrue(navigation.run(None, None))
                self.assertEqual(nav.call_args.kwargs["ready_nodes"], [f"ManualTwoCityBusiness{expected}PageReady"])
            with patch.object(trade, "_manual_two_city_clear_top_all_sell_selection") as clear_sell, \
                    patch.object(trade, "_manual_two_city_clear_top_all_buy_selection") as clear_buy, \
                    patch.object(trade, "_ocr_texts", return_value=["全部取消"]):
                wrong_page = (trade.ManualTwoCityBusinessSellPageReadyAction if expected == "Buy"
                              else trade.ManualTwoCityBusinessBuyPageReadyAction)
                self.assertFalse(wrong_page().run(None, None))
                clear_buy.assert_not_called()
                clear_sell.assert_not_called()
                self.assertTrue(self.state["market_replan_failed"])

    def test_checkout_rechecks_phase_and_city_before_using_the_cart(self):
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        for phase, city, side in (("buy", "塔图站", "sell"), ("sell", "淘金乐园", "buy"),
                                  ("sell", "塔图站", "sell"), ("buy", "淘金乐园", "buy"),
                                  ("travel", "塔图站", "buy"), ("sell", "", "sell")):
            self.state.update(market_replan_failed=False, trade_phase=phase, current_city=city)
            with self.subTest(phase=phase, city=city, side=side), \
                    patch.object(trade, "_manual_two_city_trade_preview") as preview, \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.assertFalse(action.run(None, params(side=side)))
                preview.assert_not_called()
                click.assert_not_called()

    def test_first_sale_requires_verified_quantity_and_room_for_local_stock(self):
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        self.state.update(trade_phase="sell", current_city="淘金乐园", last_verified_purchase={
            "added": 446, "cargo_load": {"capacity": 1170, "used": 448},
        })
        for load, valid in (
            (None, False), ({"initial": 468, "delta": 1, "capacity": 1170}, False),
            ({"initial": 467, "delta": 463, "capacity": 1170}, False),
            ({"initial": 468, "delta": 463, "capacity": 1016}, False),
            ({"initial": 468, "delta": 463, "capacity": 1170}, True),
        ):
            self.state.update(market_replan_failed=False, sell_page_cargo={"used": 468, "capacity": 1170})
            preview = dict(side="sell", target=(1074, 647), selected=True, total=525416, profit=203716, load=load)
            with self.subTest(load=load), patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.assertEqual(action.run(None, params(side="sell")), valid)
                self.assertEqual(click.call_count, int(valid))

    def test_transfer_cleanup_and_normal_sale_replay_live_cargo_ocr(self):
        for cleanup, bought, loaded, load_text, sale in (
            (True, 733, 733, "785-77711170", 777), (False, 446, 448, "468-463/1170", 463),
            (False, 944, 949, "959-954/1170", 954), (False, 998, 1006, "1009-1009 11170", 1009),
        ):
            self.state.update(
                pre_buy_cleanup=cleanup, pre_buy_cleanup_city="海角城", trade_phase="buy" if cleanup else "sell",
                current_city="海角城" if cleanup else "淘金乐园",
                pre_buy_cleanup_cargo={"used": 785, "capacity": 1170} if cleanup else None,
                last_verified_purchase={"added": bought, "cargo_load": {"used": loaded, "capacity": 1170}},
            )
            entries = [entry("卖出", 1073, 647), entry("全部取消", 1190, 102), entry(load_text, 1180, 395),
                       entry("217494", 1213, 548), entry("829704", 1213, 581)]
            with self.subTest(load_text=load_text), patch.object(trade, "_manual_two_city_ocr_entries",
                    return_value=(True, entries, [])), patch.object(trade, "_manual_two_city_click") as click:
                self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="sell")))
                self.assertEqual(self.state["trade_preview"]["load"]["delta"], sale)
                click.assert_called_once()

    def test_split_sale_capacity_needs_agreeing_full_screen_checkout(self):
        self.state.update(trade_phase="sell", current_city="淘金乐园",
                          sell_page_cargo={"used": 1021, "capacity": 1170},
                          last_verified_purchase={"added": 998, "cargo_load": {"used": 998, "capacity": 1170}})
        def frame(*quantities, total="797449", profit="336652", selected="全部取消"):
            items = [entry("卖出", 1075, 647), entry(selected, 1195, 102),
                     entry(profit, 1213, 548), entry(total, 1213, 581)]
            items.extend(entry(text, 1154 + i * 62, 395) for i, text in enumerate(quantities))
            return True, items, [i["text"] for i in items]

        cropped = frame("1021-1019", "911170")
        for followup, valid in (
            (frame("1021-1019 /1170"), True),
            (frame("1021-1018/1170"), False),
            (frame("1021-1019/1170", total="797448"), False),
            (frame("1021-1019/1170", profit="336651"), False),
            (frame("1021-1019/1170", selected="全部卖出"), False),
            (frame("1021-1019/1171"), False),
            (cropped, False),
        ):
            self.state.update(market_replan_failed=False)
            with self.subTest(followup=followup[2]), patch.object(
                trade, "_manual_two_city_ocr_entries", side_effect=[cropped, followup]
            ) as read, patch.object(trade, "_manual_two_city_click") as click:
                self.assertEqual(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="sell")), valid)
                self.assertEqual(read.call_count, 2)
                self.assertIsNone(read.call_args.kwargs["roi"])
                self.assertEqual(click.call_count, int(valid))

    def test_changed_cart_or_nonpositive_profit_prevents_commit_but_price_drift_does_not(self):
        validate = trade._manual_two_city_validate_retry
        load = {"initial": 2, "delta": 446, "capacity": 1170}
        buy = {"side": "buy", "total": 364524, "selected": True, "load": load}
        projection = {"total": 446, "cost": 341966, "profit": 75000}
        validate(buy, {**buy, "total": 359064}, projection)
        validate(buy, {**buy, "total": 364525}, projection)
        for change in ({"total": 416966}, {"load": {**load, "delta": 445}}, {"total": None}, {"selected": False}):
            with self.assertRaises(ValueError):
                validate(buy, {**buy, **change}, projection)
        with self.assertRaises(ValueError):
            validate(buy, buy, {**projection, "profit": 1})
        sale = {"side": "sell", "total": 525416, "profit": 203716, "selected": True,
                "load": {"initial": 468, "delta": 463, "capacity": 1170}}
        validate(sale, {**sale, "total": 525417}, None)
        validate(sale, {**sale, "profit": 203715, "total": 525415}, None)
        for change in ({"profit": -4}, {"profit": 0}, {"load": None}):
            with self.assertRaises(ValueError):
                validate(sale, {**sale, **change}, None)

    def test_same_period_prices_are_usable_and_missing_quote_is_not_proof_of_loss(self):
        previous = {"market_time": self.now - 300, "goods": self.state["selected_buy_goods_actual_load"]}
        quotes = self.state["result"]["market"], self.leg["purchase_candidates"]
        with patch.object(trade, "quote_trade_cart", return_value=quotes):
            self.assertEqual(trade._manual_two_city_reprice_cart(self.state, previous)["total"], 66)
            self.leg["purchase_candidates"].pop()
            self.assertIsNone(trade._manual_two_city_reprice_cart(self.state, previous))

    def test_real_price_increase_requires_complete_current_quotes_and_profit(self):
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1000000))
        load = dict(initial=1, delta=998, capacity=1170)
        previous = dict(side="buy", total=515993, selected=True, load=load,
                        market_time=self.now - 300, goods={"珍珠": 31, "其他货物": 967})
        current = dict(previous, total=516369, target=(1073, 647))
        offers = [dict(name="珍珠", buy_price=3000, single_profit=500),
                  dict(name="其他货物", buy_price=438, single_profit=170)]
        loss = [dict(item, single_profit=-1) for item in offers]
        market = self.state["result"]["market"]
        for quote, allowed in (
            ((market, offers), True), ((market, offers[:1]), False),
            ((dict(market, refresh_time=self.now - 900), loss), False),
            (trade.TradeMarketUnavailable("no feed"), False), (TimeoutError(), False),
            ((market, loss), False),
        ):
            with self.subTest(quote=quote), patch.object(trade, "quote_trade_cart") as refresh, \
                    patch.object(trade, "_manual_two_city_trade_preview", return_value=dict(current)), \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.reset_state()
                self.leg.update(buy_city="海角城", sell_city="汇流塔")
                self.state.update(current_city="海角城", selected_buy_goods=list(previous["goods"]),
                                  selected_buy_goods_actual_load=previous["goods"], trade_preview=previous,
                                  buy_selection_initial_cargo_load=dict(used=1, capacity=1170),
                                  buy_selection_verified_cargo_load=dict(used=999, capacity=1170))
                self.rejected(previous)
                if isinstance(quote, Exception):
                    refresh.side_effect = quote
                else:
                    refresh.return_value = quote
                action = trade.ManualTwoCityBusinessSubmitTradeAction()
                self.assertEqual(action.run(None, params(side="buy", retry=True)), allowed)
                self.assertEqual(click.call_count, int(allowed))
                self.assertFalse(action.run(None, params(side="buy", retry=True)))
                self.assertEqual(click.call_count, int(allowed))
                refresh.assert_called_once()

    def test_retry_with_lower_sale_total_and_profit_still_sells_when_profitable(self):
        self.enterContext(patch.object(trade, "_manual_two_city_refresh_sell_cart"))
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1000000))
        before = dict(side="sell", total=525416, profit=203716, selected=True,
                      load=dict(initial=468, delta=463, capacity=1170))
        for profit, allowed in ((203715, True), (0, False), (-1, False)):
            self.state.update(trade_phase="sell", current_city="淘金乐园",
                              market_replan_failed=False)
            self.rejected(before)
            after = dict(before, total=525415, profit=profit, target=(1073, 647))
            with self.subTest(profit=profit), patch.object(trade, "_manual_two_city_trade_preview", return_value=after), \
                    patch.object(trade, "_manual_two_city_click") as click:
                self.assertEqual(trade.ManualTwoCityBusinessSubmitTradeAction().run(
                    None, params(side="sell", retry=True)), allowed)
                self.assertEqual(click.call_count, int(allowed))

    def test_missing_sale_retry_profit_uses_reread_or_same_cart_price_difference(self):
        self.enterContext(patch.object(trade, "_manual_two_city_refresh_sell_cart"))
        self.enterContext(patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1000000))
        before = dict(side="sell", total=525416, profit=203716, selected=True, tax_rate_bp=0,
                      load=dict(initial=468, delta=463, capacity=1170))
        for total, change, allowed in (
            (321400, {}, False), (321700, {}, False), (321701, {}, True),
            (525416, {}, True), (525417, {}, True), (525417, {"profit": -3}, False),
            (321400, {"total": 520000, "profit": 198300}, True),
            (525416, {"selected": False}, False), (525416, {"load": None}, False),
            (525416, {"total": 321400}, False),
        ):
            self.state.update(trade_phase="sell", current_city="淘金乐园",
                              market_replan_failed=False)
            self.rejected(before)
            first = dict(before, total=total, profit=None, target=(1072, 647))
            fresh = dict(first, target=(1073, 647), **change)
            with self.subTest(total=total, change=change), patch.object(
                trade, "_manual_two_city_trade_preview", side_effect=[first, fresh]
            ) as preview, patch.object(trade, "_manual_two_city_click") as click:
                self.assertEqual(trade.ManualTwoCityBusinessSubmitTradeAction().run(
                    None, params(side="sell", retry=True)), allowed)
                self.assertEqual(preview.call_count, 2)
                self.assertTrue(preview.call_args.kwargs["full_frame"])
                if allowed:
                    click.assert_called_once_with(None, fresh["target"], 0)
                    self.assertEqual(self.state["trade_preview"]["profit"], fresh.get("profit"))
                else:
                    click.assert_not_called()
        with self.assertRaises(ValueError):
            trade._manual_two_city_validate_retry(dict(before, profit=None), first, None)

    def test_unreadable_retry_profit_recovers_cost_from_gross_profit_and_net_total(self):
        before = dict(side="sell", total=776773, profit=313787, selected=True, tax_rate_bp=500,
                      load=dict(initial=1009, delta=1006, capacity=1170))
        for total, margin in ((470000, -8675), (478675, 0), (478676, 1)):
            self.assertEqual(trade._manual_two_city_estimate_sale_margin(before, total), margin)
            current = dict(before, profit=None, total=total)
            if margin <= 0:
                with self.assertRaises(ValueError):
                    trade._manual_two_city_validate_retry(before, current, None)
            else:
                trade._manual_two_city_validate_retry(before, current, None)
        for rate in (None, -20, 10100):
            with self.assertRaises(ValueError):
                trade._manual_two_city_estimate_sale_margin(dict(before, tax_rate_bp=rate), 470000)

    def test_transfer_price_change_cannot_reprice_unknown_items(self):
        before = dict(side="buy", selected=True, total=6500, load=dict(initial=0, delta=50, capacity=1170))
        self.state.update(buy_on_transfer=True, initial_transfer_pending=True, initial_transfer_destination_city="塔图站",
                          current_city="曼德矿场", initial_transfer_source_city="曼德矿场", trade_preview=before)
        self.rejected(dict(before, transfer=True))
        after = dict(before, total=6510, target=(1074, 647))
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=after), \
                patch.object(trade, "_manual_two_city_click") as click:
            self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy", retry=True)))
            click.assert_not_called()

    def test_cart_pricing_preserves_negative_quotes_and_does_not_invent_missing_prices(self):
        from maa_resonance.logic import manual_trade, planner

        market = planner.MarketData(
            buy_goods={}, tired={}, refresh_time=self.now, interval=600,
            buy_prices={"海角城": {"珍珠": {"price": 3800}, "大龙虾": {"price": 1150}}},
            sell_prices={"汇流塔": {"珍珠": {"price": 2600}}},
        )
        with patch.object(manual_trade, "load_trade_market_data", return_value=market):
            info, offers = manual_trade.quote_trade_cart(
                uid="", buy_city="海角城", sell_city="汇流塔", bargain_percent=0, raise_percent=0,
            )
        self.assertEqual(info, market.quote_details())
        self.assertEqual([offer["name"] for offer in offers], ["珍珠"])
        self.assertLess(offers[0]["single_profit"], 0)
        self.assertEqual(offers[0]["single_cost"] + offers[0]["single_profit"], 2600)

    def test_sale_profit_requires_matching_first_report_and_preview_if_close_frame_is_corrupt(self):
        for mismatch in (None, "tax", "profit", "total"):
            self.state["trade_preview"] = dict(side="sell", total=689363, profit=276327)
            original = dict(total=689363, tax=11053, profit=276327)
            if mismatch:
                original[mismatch] += 1
            boxes = [(str(original["total"]), 601, 530), (str(original["tax"]), 620, 502),
                     (str(original["profit"]), 1018, 502)]
            detail = SimpleNamespace(all_results=[
                {"text": t, "box": [x, y, 110, 22], "score": 0.98} for t, x, y in boxes
            ])
            with self.subTest(mismatch=mismatch), patch.object(trade, "_manual_two_city_haggle_book_budget"), \
                    patch.object(trade, "_ocr_texts", return_value=[]):
                trade.ManualTwoCityBusinessSellReportReadyAction().run(None, SimpleNamespace(reco_detail=detail))
                trade._manual_two_city_record_settlement("sell", [
                    entry("689363(20.0%抬价)", 679, 541), entry("11053（4.0%税率）", 686, 511),
                    entry("276,32月", 1095, 525),
                ])
                self.assertEqual(self.state["last_sell_settlement"]["profit"], None if mismatch else 276327)
                self.assertNotIn("sell_report_first_read", self.state)

    def test_expired_cache_cooldown_does_not_block_planned_route(self):
        self.state["result"]["market"].update(source="cache", refresh_time=self.now - 700)
        self.state["market_retry_after"] = self.now + 30
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "塔图站"))

    def test_destination_unknown_in_recent_scan_and_locked_are_not_approved(self):
        check = trade._manual_two_city_check_destination
        self.assertTrue(check(self.state))
        self.state["result"]["unknown_cities"] = ["淘金乐园"]
        self.assertTrue(check(self.state))
        self.state["account_profile_warmup_started_at"] = self.now
        self.assertFalse(check(self.state))
        self.state["result"].update(unknown_cities=[], unavailable_cities=["淘金乐园"])
        self.assertFalse(check(self.state))

    def test_outside_route_prefers_nearest_open_endpoint_and_preserves_manual_no_snapshot(self):
        self.state["current_city"] = "曼德矿场"
        choose = trade._manual_two_city_choose_initial_transfer_destination
        with patch.object(trade, "_manual_two_city_route_required_fatigue",
                          side_effect=lambda _, city: (12 if city == "淘金乐园" else 29, False)):
            self.assertEqual(choose("曼德矿场")["city"], "淘金乐园")
            self.state.update(account_profile_warmup_started_at=self.now)
            self.state["result"].update(unknown_cities=["淘金乐园"], available_cities=["塔图站"])
            self.assertEqual(choose("曼德矿场")["city"], "塔图站")
            self.state["result"].update(unknown_cities=[], unavailable_cities=["淘金乐园"])
            self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "曼德矿场"))
            self.assertTrue(trade.ManualTwoCityBusinessInitialTransferNeededAction().run(None, None))
            self.assertEqual(self.state["initial_transfer_destination_city"], "塔图站")
            self.assertEqual(self.state["initial_transfer_base_required_fatigue"], 29)
            self.state["skip_buy_due_full_cargo"] = True
            self.assertTrue(trade.ManualTwoCityBusinessSkipBuyDueFullCargoAction().run(None, None))
            self.assertEqual(trade._manual_two_city_travel_target_city(), "塔图站")

    def test_outside_route_no_confirmed_endpoint_stops_before_select_all(self):
        self.state.update(account_profile_warmup_started_at=self.now, current_city="曼德矿场")
        self.state["result"].update(unknown_cities=["塔图站"], unavailable_cities=["淘金乐园"])
        self.assertFalse(trade._manual_two_city_refresh_market_before_buy(self.state, "曼德矿场"))
        self.assertTrue(self.state["market_replan_failed"])
        self.assertFalse(trade.ManualTwoCityBusinessInitialTransferNeededAction().run(None, None))
        self.assertFalse(self.state.get("initial_transfer_pending"))

    def test_initial_transfer_checks_actual_destination_immediately_before_payment(self):
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        preview = {"selected": True, "target": (1074, 647), "side": "buy", "total": 4500,
                   "load": {"initial": 2, "delta": 50, "capacity": 1170}}
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                patch.object(trade, "_manual_two_city_click") as click:
            self.state.update(buy_on_transfer=True, initial_transfer_pending=True, initial_transfer_destination_city="塔图站",
                              current_city="曼德矿场", initial_transfer_source_city="曼德矿场",
                              account_profile_warmup_started_at=self.now)
            # The active leg sells in 淘金乐园. Only the transfer to 塔图站 is being paid for.
            self.state["result"].update(available_cities=["塔图站"], unavailable_cities=["淘金乐园"])
            self.state["buy_selection_initial_cargo_load"]["used"] = 2
            self.assertTrue(action.run(None, params(side="buy")))
            click.assert_called_once()
            for destination, unavailable, unknown in (
                ("塔图站", ["塔图站"], []), ("塔图站", [], ["塔图站"]), ("", [], []), ("修格里城", [], []),
            ):
                with self.subTest(destination=destination, unavailable=unavailable, unknown=unknown):
                    self.state.update(initial_transfer_destination_city=destination, market_replan_failed=False)
                    self.state["result"].update(available_cities=["淘金乐园"], unavailable_cities=unavailable, unknown_cities=unknown)
                    self.assertFalse(action.run(None, params(side="buy")))
                    click.assert_called_once()

    def test_transfer_refuses_inconsistent_cargo_before_payment(self):
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        for initial, capacity in [(2, 1170), (0, 1016)]:
            with self.subTest(initial=initial, capacity=capacity):
                self.reset_state()
                self.state.update(buy_on_transfer=True, initial_transfer_pending=True, initial_transfer_destination_city="塔图站",
                                  current_city="曼德矿场", initial_transfer_source_city="曼德矿场")
                self.state["result"].update(available_cities=["塔图站"])
                preview = {"selected": True, "target": (1074, 647), "side": "buy", "total": 4500,
                           "load": {"initial": initial, "delta": 50, "capacity": capacity}}
                with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                        patch.object(trade, "_manual_two_city_click") as click:
                    self.assertFalse(action.run(None, params(side="buy")))
                    self.assertIn("货仓容量不一致", self.state["terminal_reason"])
                    click.assert_not_called()

    def test_clipped_tax_in_three_live_buy_reports_is_reconciled_against_the_four_subtotals(self):
        for total, rate, lines, tax_texts, expected in (
            (439009, "4.0%", [65142, 64800, 59096, 233086], ["5885", "006", "税率"], 16885),
            (543422, "5.0%", [108228, 81052, 78372, 249893], ["1587", "5.0%", "6税率"], 25877),
            (490933, "5.0%", [68670, 62900, 55440, 280545], ["78", "(5.0%税率)"], 23378),
            (384773, "5.0%", [80000, 30000, 40000, 216450], [], 18323),
        ):
            cart = [entry("买入", 1074, 647), entry("全部取消", 1190, 102), entry("0+733/1170", 1173, 395),
                    entry(str(total), 1215, 548), entry(rate, 1225, 515), entry("20%", 1225, 463)]
            with self.subTest(total=total):
                preview = trade._manual_two_city_trade_preview(None, "buy", frame=(True, cart, []))
                self.state["trade_preview"] = preview
                rows = [entry(f"{v:,}", 1010, 375 + i * 27) for i, v in enumerate(lines)]
                rows += [entry(t, 956 + i * 40, 514) for i, t in enumerate(tax_texts)]
                trade._manual_two_city_record_settlement("buy", rows + [entry(str(total), 990, 548)])
                report = self.state["last_buy_settlement"]
                self.assertEqual((report["tax"], report["tax_source"]), (expected, "subtotals"))
                self.assertEqual(report["mismatches"], [])

    def test_inconsistent_tax_evidence_never_turns_a_suffix_into_a_paid_amount(self):
        preview = {"total": 490933, "tax_rate_bp": 500}
        lines = [entry(str(v), 1010, 375 + i * 27) for i, v in enumerate((68670, 62900, 55440, 280545))]
        for data, actual in ((lines[:-1], preview), (lines, dict(preview, total=490937)),
                             (lines + [entry("4.0%", 1002, 516)], preview),
                             (lines + [entry("334", 1010, 455)], preview)):
            self.assertEqual(trade._settlement_tax(data, actual, True, 490933, None, 78),
                             (None, "unverified"))
        self.assertEqual(trade._settlement_tax([], preview, False, 490933, 277298, 13865), (13865, "read"))
        self.assertEqual(trade._settlement_tax([], preview, False, 490933, 277298, 865), (None, "unverified"))
        self.assertEqual(trade._settlement_tax([], preview, False, 490933, -2951, 0), (0, "read"))

    def test_partial_sale_profit_requires_matching_ranking_total_and_tax(self):
        lines = [entry(str(v), 936, y) for y, v in zip((376, 398, 420, 441), (63930, 33330, 30162, 149876))]
        for rows, tax, expected in ((lines, 13865, 277298), (lines[:-1], 13865, None), (lines, 13866, None)):
            self.state["trade_preview"] = dict(side="sell", total=730988, tax_rate_bp=500, profit=277298)
            trade._manual_two_city_record_settlement("sell", rows + [
                entry("730988(20.0%抬价)", 679, 541), entry(f"{tax}（5.0%税率）", 686, 511),
                entry("277.2", 1071, 526),
            ])
            self.assertEqual(self.state["last_sell_settlement"]["profit"], expected)

    def test_stable_report_records_sale_profit_and_actual_buy_unit_price(self):
        self.state["trade_preview"] = {"side": "buy", "total": 63731, "goods": {"石油": 43}}
        trade._manual_two_city_record_settlement("buy", [
            entry("石油", 828, 373), entry("1,366", 927, 373), entry("58,738", 1010, 373),
            entry("63,731", 1025, 548), entry("4993(8.5%税率）", 997, 516),
        ])
        report = self.state["last_buy_settlement"]
        self.assertEqual((report["total"], report["tax"], report["rows"][0]["quantity"]), (63731, 4993, 43))
        self.assertIn("1,366", report["reference_differences"][0])
        self.assertEqual(report["mismatches"], [])
        trade._manual_two_city_record_settlement("sell", [
            entry("525416 (20.0%抬价)", 680, 540), entry("10186(5.0%税率）", 690, 510), entry("203.716", 1060, 510),
        ])
        report = self.state["last_sell_settlement"]
        self.assertEqual((report["total"], report["tax"], report["profit"]), (525416, 10186, 203716))


class TradeCheckoutWiringTests(unittest.TestCase):
    def test_auto_route_downstream_log_does_not_leak_into_manual_directory(self):
        auto, manual = trade.AUTO_TWO_CITY_TASK_ENTRY, trade.MANUAL_TWO_CITY_TASK_ENTRY
        with tempfile.TemporaryDirectory() as folder, patch.object(trade, "PROJECT_ROOT", Path(folder)), \
                patch.object(trade, "_MANUAL_TWO_CITY_STATE", {"task_entry": auto, "run_id": "auto_run"}):
            trade._append_user_log(manual, "货仓复核")
            self.assertFalse(trade._task_dir(manual).exists())
            row = json.loads(trade._task_log_jsonl_path(auto).read_text(encoding="utf-8"))
            self.assertEqual((row["task_entry"], row["run_id"]), (auto, "auto_run"))
            trade._append_user_log(manual, "下一次手动启动", run_id="new_run")
            self.assertTrue(trade._task_log_jsonl_path(manual).exists())

    def test_retry_only_reachable_after_exchange_rejection(self):
        pipeline = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text(encoding="utf8"))
        prefix = "ManualTwoCityBusiness"
        for side, retry in (("Buy", "BuyConfirmRetry001"), ("Sell", "TapSellConfirmRetry001")):
            notice = prefix + side + "MarketChangeNotice"
            expected = pipeline[notice]["recognition"]["param"]["expected"]
            self.assertTrue(any(re.search(p, "交易所行情已经发生变动，请重新交易") for p in expected))
            self.assertEqual([name for name, node in pipeline.items() if prefix + retry in str(node)], [notice])
            self.assertEqual(pipeline[prefix + retry]["action"]["param"]["custom_action"], "manual_two_city_business_submit_trade")
            self.assertNotIn("触碰空白区域退出", pipeline[prefix + side + "ReportReady"]["recognition"]["param"]["expected"])
        self.assertEqual(pipeline[prefix + "RouteMapReady"]["next"], prefix + "VerifyCargoAfterBuy")
        self.assertEqual(pipeline[prefix + "VerifyCargoAfterBuy"]["next"], prefix + "RouteMapZoomOut001")
        self.assertEqual(pipeline[prefix + "RecoverAfterSellReportMissing"]["next"], "RunManualTwoCityBusinessDone")
        for node in ("InitialTransferNeeded", "SkipBuyDueFullCargo"):
            self.assertEqual(pipeline[prefix + node]["on_error"][0], prefix + "MarketReplanFailed")
