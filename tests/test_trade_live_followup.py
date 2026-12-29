"""Offline replays of the exchange, crew and settlement failures from the live run."""
from __future__ import annotations

import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from maa_resonance.logic import profile_parser as parser
from tests.test_trade_live_checkout import entry, params
from tests.test_trade_runtime_fix import ROOT, trade


def box(text, x, y, score=0.99):
    return {"text": text, "box": [x - 10, y - 8, 20, 16], "score": score}


def page(*rows):
    return SimpleNamespace(reco_detail=SimpleNamespace(hit=True, all_results=list(rows)))


class ExchangeRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.outbound = {"buy_city": "海角城", "sell_city": "汇流塔", "goods": ["珍珠"]}
        self.returning = {"buy_city": "汇流塔", "sell_city": "海角城", "goods": ["芳纶纤维"]}
        self.state = {
            "result": {
                "start_city": "海角城", "target_city": "汇流塔",
                "summary": {"legs": [self.outbound, self.returning]},
                "market": {"source": "live", "refresh_time": int(time.time()), "interval": 600},
            },
            "trade_phase": "sell", "current_city": "汇流塔", "run_mode": "one_round",
            "round_legs_completed": 0, "active_leg_index": 0,
        }
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def test_bento_recovery_ignores_other_city_dialogue_and_finishes_return_once(self):
        after = trade.ManualTwoCityBusinessAfterSellAction()
        self.assertTrue(after.run(None, None))
        self.state.update(strength_recovery_phase="buy", strength_recovery_last_resource="便当")
        self.assertTrue(trade.ManualTwoCityBusinessAfterStrengthRecoveryAction().run(None, None))
        for title in [box("0", 226, 608), box("汇流塔", 236, 610), box("海角城", 236, 610, 0.2)]:
            argv = page(box("欢迎欢迎。您一定已经知道修格里城发生的事", 208, 392),
                        box("海角城", 150, 411), box("芳纶纤维", 800, 524),
                        box("0/1170", 1210, 395), title)
            self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv))
            self.assertFalse(trade.ManualTwoCityBusinessInitialTransferNeededAction().run(None, argv))
            self.assertEqual(self.state["current_city"], "汇流塔")
            self.assertEqual(self.state["active_leg_index"], 1)
            self.assertFalse(self.state.get("initial_transfer_pending"))
        self.state["selected_buy_goods"] = ["芳纶纤维"]
        leg = trade._manual_two_city_set_active_leg_by_visible_goods([entry("珍珠", 790, 376)])
        self.assertIs(leg, self.returning)
        self.assertEqual(self.state["selected_buy_goods"], ["芳纶纤维"])
        self.state.update(trade_phase="sell", current_city="海角城")
        self.assertFalse(after.run(None, None))
        self.assertEqual(self.state["round_legs_completed"], 2)
        self.assertEqual(self.state["trade_phase"], "done")
        self.click.assert_not_called()

    def test_only_opening_transfer_can_use_third_city(self):
        self.state.update(trade_phase="buy", current_city="海角城")
        transfer = trade.ManualTwoCityBusinessInitialTransferNeededAction()
        self.assertFalse(transfer.run(None, None))
        self.assertTrue(self.state["initial_transfer_done"])
        self.state.update(current_city="修格里城")
        with patch.object(trade, "_manual_two_city_choose_initial_transfer_destination") as choose:
            for changes in ({}, {"initial_transfer_done": False, "round_legs_completed": 1},
                            {"round_legs_completed": 0, "completed_rounds": 1}):
                self.state.update(changes)
                self.assertFalse(transfer.run(None, None))
            choose.assert_not_called()
        self.assertEqual(trade._manual_two_city_detect_current_city(["修格里城发生的事"], []), "")
        self.assertEqual(trade._manual_two_city_detect_current_city(["海角城", "汇流塔"], []), "")

    @staticmethod
    def sale_frame(wallet=15182148347, load="1009-1006/1170", selected="全部取消", total=776773):
        rows = [entry("卖出", 1075, 647), entry(selected, 1195, 102), entry(load, 1180, 395),
                entry("313787", 1213, 548), entry(str(total), 1213, 581), entry("预计卖出", 920, 102)]
        if wallet is not None:
            rows.append(entry(str(wallet), 1196, 31))
        return True, rows, [v["text"] for v in rows]

    def submit(self):
        self.state.update(
            last_verified_purchase={"added": 996, "cargo_load": {"used": 998, "capacity": 1170}},
            sell_page_cargo={"used": 1009, "capacity": 1170},
        )
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=self.sale_frame()):
            self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(object(), params(side="sell")))
        self.click.assert_called_once()
        self.click.reset_mock()

    def test_no_effect_same_wallet_same_cart_two_fresh_checks_and_at_most_one_retry(self):
        self.submit()
        action = trade.ManualTwoCityBusinessRecheckSaleAction()
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          side_effect=[self.sale_frame(), self.sale_frame(), cleared, self.sale_frame(), self.sale_frame()]) as read:
            self.assertTrue(action.run(None, None))
            self.assertEqual(read.call_count, 4)
            self.assertFalse(action.run(None, None))
            self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102), (1075, 647)])
        self.assertEqual(self.state["round_legs_completed"], 0)

    def test_unapplied_sale_rechecks_disputed_profit_on_same_snapshot_only(self):
        self.submit()
        original = self.state["trade_preview"]
        original.update(total=1965043, profit=896218, tax_rate_bp=400)

        def quote(profit):
            hit, rows, _ = self.sale_frame(total=1965043)
            rows[3]["text"] = str(profit)
            rows.append(entry("4.0%", 1213, 511))
            return hit, rows, [r["text"] for r in rows]

        # PC: first and final full frames include an extra digit. The middle
        # frame, like the initial checkout crop, already has the right value.
        shots = [object() for _ in range(4)]
        frames = iter(zip(shots, [quote(1896218), quote(896218),
            self.sale_frame(load="1009/1170", selected="全部卖出"), quote(1896218)]))

        def full(*args, snapshots=None, **kwargs):
            image, frame = next(frames)
            if snapshots is not None:
                snapshots.append(image)
            return frame

        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=full), patch.object(
                trade, "_manual_two_city_ocr_entries_from_image", return_value=quote(896218)) as region:
            self.assertTrue(trade.ManualTwoCityBusinessRecheckSaleAction().run(None, None))
            self.assertEqual([c.args[3] for c in region.call_args_list], [shots[0], shots[3]])
            self.assertTrue(all(c.kwargs["roi"] == [850, 78, 420, 625] for c in region.call_args_list))
        self.assertEqual(self.state["trade_preview"]["profit"], 896218)
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102), (1075, 647)])

    def test_sale_profit_recheck_requires_same_order_and_preserves_real_price_changes(self):
        self.submit()
        old = self.state["trade_preview"]
        for original, full, total in ((266284, 1266284, 693998), (896218, 1896218, 1965043),
                                      (1284119, 284119, 2590000)):
            old.update(total=total, profit=original)
            def read(value, amount=total, **kwargs):
                hit, rows, _ = self.sale_frame(total=amount, **kwargs)
                rows[3]["text"] = str(value)
                return hit, rows, [r["text"] for r in rows]
            def parse(frame):
                return trade._manual_two_city_trade_preview(None, "sell", full_frame=True, frame=frame, snapshot=object())
            with patch.object(trade, "_manual_two_city_ocr_entries_from_image") as region:
                self.assertEqual(parse(read(full, total+1000))["profit"], full)
                self.assertEqual(parse(read(-original))["profit"], -original)
                self.assertEqual(parse(read(original))["profit"], original)
                region.assert_not_called()
                region.return_value = read(original)
                self.assertEqual(parse(read(full))["profit"], original)
                for mismatch in ((False, [], []), read(-original), read(full), read(original, total+1),
                                 read(original, load="1009-1005/1170"), read(original, selected="全部卖出")):
                    region.return_value = mismatch
                    with self.assertRaises(ValueError):
                        parse(read(full))
        self.click.assert_not_called()

    def test_split_cargo_in_profit_verification_never_recaptures_or_recurses(self):
        self.submit()
        frame = self.sale_frame()
        frame[1][3]["text"] = "1313787"
        local = self.sale_frame()
        local[1][2:3] = [entry("1009-1006", 1146, 395), entry("611170", 1220, 395)]
        with patch.object(trade, "_manual_two_city_ocr_entries_from_image", return_value=local) as crop, patch.object(
                trade, "_manual_two_city_screencap", side_effect=AssertionError("unexpected new frame")) as capture:
            with self.assertRaises(ValueError):
                trade._manual_two_city_trade_preview(None, "sell", full_frame=True, frame=frame, snapshot=object())
            crop.assert_called_once()
            capture.assert_not_called()
        self.click.assert_not_called()

    def test_pc_unapplied_then_real_rejection_rebuilds_one_quote(self):
        self.submit()
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          side_effect=[self.sale_frame(), self.sale_frame(), cleared, self.sale_frame()]):
            self.assertTrue(trade.ManualTwoCityBusinessRecheckSaleAction().run(None, None))
        self.click.reset_mock()
        row = {"text": "交易所行情已经发生变动，请重新交易", "box": [434, 346, 408, 27], "score": 0.999449}
        for bad in (dict(row, score=0.3), dict(row, text="再试一次"), dict(row, box=[1, 18, 410, 30])):
            self.assertFalse(trade._confirmed_market_rejection(page(bad)))
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        argv = page(row)
        argv.custom_action_param = {"side": "sell", "retry": True, "market_after_timeout": True}
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          side_effect=[self.sale_frame(), cleared, self.sale_frame(), self.sale_frame(total=784380)]):
            self.assertTrue(action.run(object(), argv))
            self.assertFalse(action.run(object(), argv))
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102), (1075, 647)])
        self.assertEqual(self.state["trade_preview"]["total"], 784380)
        self.assertEqual(self.state["trade_preview"]["retry_reason"], "market_rejected")

    def test_market_after_timeout_has_no_path_from_ambiguous_or_repriced_sale(self):
        pipeline = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        p = "ManualTwoCityBusiness"
        action = p + "SellRejectedAfterTimeout"
        self.assertEqual([n for n, cfg in pipeline.items() if action in str(cfg)], [p + "WaitSellReportAfterRetry"])
        self.assertEqual(pipeline[pipeline[action]["next"]]["next"], p + "SellReportReady")
        self.submit()
        self.state["trade_preview"].update(retried=True, retry_reason="not_applied")
        argv = params(side="sell", retry=True, market_after_timeout=True)
        self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(object(), argv))
        self.click.assert_not_called()

    def test_sell_first_capture_checks_receipt_and_notice_before_wait(self):
        pipeline = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        p = "ManualTwoCityBusiness"
        submit = pipeline[p + "TapSellConfirmButton"]
        self.assertEqual(submit["next"], [p + "SellReportReady", p + "SellMarketChangeNotice", p + "WaitSellReportAfterConfirm"])
        self.assertLessEqual(submit["post_delay"], 1000)
        self.assertEqual(pipeline[p + "WaitSellReportAfterConfirm"]["on_error"], p + "SellReportMissingAfterConfirm")
        event = pipeline[p + "RouteEventContinue"]
        self.assertLessEqual(event["timeout"], 1500)
        self.assertEqual(event["on_error"], p + "TravelMonitor")
        self.assertEqual(pipeline[event["next"]]["recognition"]["type"], "OCR")
        for node in pipeline.values():
            action = node.get("action")
            if isinstance(action, dict) and action.get("param", {}).get("custom_action") == "manual_two_city_business_config":
                self.assertEqual((node["pre_delay"], node["post_delay"]), (0, 0))

    def test_same_price_rejection_retries_once_only_with_unchanged_wallet(self):
        self.submit()
        self.state["trade_preview"]["market_rejected"] = True
        action = trade.ManualTwoCityBusinessSubmitTradeAction()
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          side_effect=[self.sale_frame(), cleared, self.sale_frame(), self.sale_frame()]):
            self.assertTrue(action.run(object(), params(side="sell", retry=True)))
            self.assertFalse(action.run(object(), params(side="sell", retry=True)))
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102), (1075, 647)])

    def test_detached_negative_and_conflicting_top_toggle_are_not_profitable_selected_sales(self):
        for sign in ("−", "-", "－", "—"):
            frame = self.sale_frame()
            frame[1].append(entry(sign, 1173, 548))
            preview = trade._manual_two_city_trade_preview(None, "sell", frame=frame)
            self.assertEqual(preview["profit"], -313787)
            self.assertEqual(preview["total"], 776773)
        for label, extra in (("是否全部取消", None), ("全部取消", entry("全部卖出", 1190, 102)),
                             ("全部卖出", entry("全部取消", 640, 359))):
            frame = self.sale_frame(selected=label)
            if extra:
                frame[1].append(extra)
            self.assertFalse(trade._manual_two_city_trade_preview(None, "sell", frame=frame)["selected"])

    def test_market_refresh_rebuilds_all_prices_and_checks_reselected_quantity_before_sale(self):
        for valid, new in [(True, self.sale_frame(total=784380)), (False, self.sale_frame(load="1009-1007/1170")),
                           (False, self.sale_frame(total=200000))]:
            self.state["market_replan_failed"] = False
            self.click.reset_mock()
            self.submit()
            self.state["trade_preview"]["market_rejected"] = True
            if new[1][4]["text"] == "200000":
                new[1][3]["text"] = "-10000"
            cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
            with patch.object(trade, "_manual_two_city_ocr_entries",
                              side_effect=[self.sale_frame(), cleared, self.sale_frame(), new]):
                result = trade.ManualTwoCityBusinessSubmitTradeAction().run(object(), params(side="sell", retry=True))
            self.assertEqual(result, valid)
            self.assertEqual([c.args[1] for c in self.click.call_args_list],
                             [(1195, 102), (1195, 102)] + ([(1075, 647)] if valid else []))
            if valid:
                self.assertEqual(self.state["trade_preview"]["total"], 784380)

    def test_market_message_and_wallet_increase_cannot_trigger_second_sale(self):
        self.submit()
        self.state["trade_preview"]["market_rejected"] = True
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=self.sale_frame(wallet=15182148347+776773)):
            self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(object(), params(side="sell", retry=True)))
        self.click.assert_not_called()

    def test_reselection_cannot_resubmit_on_conflicting_or_changed_balance(self):
        self.submit()
        action = trade.ManualTwoCityBusinessRecheckSaleAction()
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        conflicting = self.sale_frame(load="1009/1170", selected="全部卖出")
        conflicting[1].append(entry("15182148348", 1195, 31))
        for after, clicks in (([conflicting] * 3, 1), ([cleared, self.sale_frame(wallet=15182148348)], 2),
                              ([cleared, self.sale_frame(wallet=None)], 2)):
            self.click.reset_mock()
            with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=[self.sale_frame()] * 2 + after):
                self.assertFalse(action.run(None, None))
            self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102)] * clicks)

    def test_explicit_rejection_missing_profit_twice_never_sells_a_post_tax_loss(self):
        self.submit()
        self.state["trade_preview"]["market_rejected"] = True
        self.state["trade_preview"]["tax_rate_bp"] = 500
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        missing = self.sale_frame(total=470000)
        missing[1].pop(3)
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          side_effect=[self.sale_frame(), cleared, self.sale_frame(), missing, missing]):
            self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(object(), params(side="sell", retry=True)))
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102)])

    def test_missed_notice_changed_quote_must_stabilize_and_still_be_profitable(self):
        self.submit()
        action = trade.ManualTwoCityBusinessRecheckSaleAction()
        loss = self.sale_frame(total=400000)
        loss[1][3]["text"] = "-12345"
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=loss):
            self.assertFalse(action.run(None, None))
        self.click.assert_not_called()
        higher = self.sale_frame(total=777723)
        higher[1][3]["text"] = "314787"
        cleared = self.sale_frame(load="1009/1170", selected="全部卖出")
        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=[higher, higher, cleared, higher, higher]):
            self.assertTrue(action.run(None, None))
            self.assertFalse(action.run(None, None))
        self.assertEqual(self.state["trade_preview"]["total"], 777723)
        self.assertTrue(self.state["trade_preview"]["retried"])
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1195, 102), (1195, 102), (1075, 647)])

    def test_buy_report_and_wallet_are_separate_even_with_complete_itemized_prices(self):
        preview = {
            "wallet_before": 15181742700, "total": 493445, "tax_rate_bp": 500,
            "goods": dict(enumerate([20, 30, 66, 40, 47, 76, 66, 76, 142, 170])),
            "cart_unit_prices": dict(enumerate([3447, 2217, 869, 1277, 1058, 506, 550, 606, 233, 132])),
        }
        report = {"total": 493445, "tax": 23497, "preview": preview}
        node = SimpleNamespace(completed=True, recognition=page(box("15181249254", 298, 692), box("12345678", 160, 707)).reco_detail)
        context = SimpleNamespace(tasker=SimpleNamespace(get_latest_node=lambda name: node))
        after = trade._manual_two_city_departure_wallet(context)
        self.assertEqual(after, 15181249254)
        audit = trade._manual_two_city_buy_wallet_audit(report, after)
        self.assertEqual((audit["decrease"], audit["receipt"], audit["difference"]), (493446, 493445, 1))
        self.assertEqual(audit["itemized_estimate"], audit["decrease"])
        self.assertEqual(report["total"], 493445)
        preview["cart_unit_prices"].pop(0)
        self.assertNotIn("itemized_estimate", trade._manual_two_city_buy_wallet_audit(report, after))
        self.assertEqual(trade._manual_two_city_buy_wallet_audit(report, None), {})
        node.completed = False
        self.assertIsNone(trade._manual_two_city_departure_wallet(context))

    def test_fast_capture_does_not_record_counting_animation_as_a_buy_price(self):
        def report(amount, tax, title="买入结算报告"):
            return True, [entry(title, 285, 558), entry(str(amount), 981, 541), entry(str(tax), 981, 510)], [title]

        opening = report(441154, 21007)
        complete = report(513966, 24475)
        other = report(513966, 44, "卖出结算报告")
        for frames, expected in (([opening, complete], 513966), ([complete], 513966),
                                 ([opening, other, complete], 513966), ([opening, other, other], 441154)):
            self.state["trade_preview"] = {"side": "buy", "total": 513966}
            with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=frames) as read:
                self.assertTrue(trade._manual_two_city_settlement_report_visible(
                    None, "ManualTwoCityCloseBuyReportBefore")[0])
                self.assertEqual(read.call_count, len(frames))
            self.assertEqual(self.state["last_buy_settlement"]["total"], expected)
            self.assertNotEqual(self.state["last_buy_settlement"]["tax"], 44)
            self.assertNotIn("trade_preview", self.state)
        self.click.assert_not_called()

    def test_finished_drink_allowance_skips_return_trip_until_daily_reset(self):
        self.state.update(auto_drink=True, drink_info_observed={"remaining": 4}, drink_info_day="2026-12-16")
        with patch.object(trade, "_run_fatigue_drink_until_cost", return_value=4):
            self.assertTrue(trade.ManualTwoCityBusinessDrinkUntilCostAction().run(None, params(max_attempts=6)))
        check = trade.ManualTwoCityBusinessShouldDrinkAction()
        with patch.object(trade, "_manual_two_city_drink_city", return_value="海角城") as city:
            with patch.object(trade, "_manual_two_city_drink_day", return_value="2026-12-16"):
                self.assertFalse(check.run(None, params(phase="sell")))
                city.assert_not_called()
            with patch.object(trade, "_manual_two_city_drink_day", return_value="2026-12-17"):
                check.run(None, params(phase="sell"))
                city.assert_called_once()

    def test_changed_or_missing_evidence_never_resubmits(self):
        self.submit()
        action = trade.ManualTwoCityBusinessRecheckSaleAction()
        for changed in (self.sale_frame(wallet=None), self.sale_frame(wallet=15182148348),
                        self.sale_frame(load="1009-1005/1170"), self.sale_frame(total=776774),
                        self.sale_frame(selected="全部卖出"), (False, [], []),
                        (True, [], ["交易所行情已经发生变动，请重新交易"])):
            with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=[self.sale_frame(), changed]):
                self.assertFalse(action.run(None, None))
            self.assertFalse(self.state.get("sale_recovered_without_report"))
            self.click.assert_not_called()
        with patch.object(trade, "_manual_two_city_ocr_entries",
                          return_value=(True, [entry("卖出结算报告", 560, 334)], ["卖出结算报告"])):
            self.assertTrue(action.run(None, None))
            self.click.assert_not_called()

    def test_receipt_gone_only_exact_wallet_and_remaining_stock_allow_advancing(self):
        self.submit()
        action = trade.ManualTwoCityBusinessRecheckSaleAction()
        for remain, ok in ((4, False), (3, True)):
            frame = self.sale_frame(15182148347 + 776773, f"{remain}/1170", "全部卖出")
            with patch.object(trade, "_manual_two_city_ocr_entries", return_value=frame):
                self.assertEqual(action.run(None, None), ok)
        self.assertTrue(self.state["sale_recovered_without_report"])
        self.assertEqual(self.state["last_sell_settlement"]["total"], 776773)
        self.assertIsNone(self.state["last_sell_settlement"]["profit"])
        self.assertFalse(action.run(None, None))
        self.click.assert_not_called()

    def test_overflow_inventory_after_clearing_stale_sale_on_both_devices(self):
        for used, cap, added, delta, raw in (
            (1238, 1170, 1159, 1237, ["1238/1170"]),
            (1238, 1170, 1159, 1237, ["1238", "/", "1170"]),
            (1132, 1096, 1000, 1120, ["1132", "/1096"]),
            (1132, 1096, 1000, 1120, ["1132/", "1096"]),
        ):
            with self.subTest(raw=raw):
                self.state.update(last_verified_purchase={"added": added,
                                  "cargo_load": {"used": cap, "capacity": cap}})
                argv = page(box("全部取消", 1196, 103), box(f"{used}-1/{cap}", 1180, 395))
                empty = [entry("全部卖出", 1196, 103), entry("预计卖出", 921, 103)]
                empty.extend(entry(value, 1140 + 45 * i, 396) for i, value in enumerate(raw))
                verified = True, empty, [e["text"] for e in empty]
                with patch.object(trade, "_manual_two_city_clear_top_all_sell_selection",
                                  return_value=(True, ["全部取消", "全部卖出"])), patch.object(
                        trade, "_manual_two_city_exchange_frame",
                        side_effect=[self.sale_frame(load=f"{used}-1/{cap}"), verified]) as read:
                    self.assertTrue(trade.ManualTwoCityBusinessSellPageReadyAction().run(None, argv))
                self.assertEqual(read.call_count, 2)
                self.assertEqual(self.state["sell_page_cargo"], {"used": used, "capacity": cap})
                load = {"initial": used, "capacity": cap, "delta": delta}
                trade._manual_two_city_validate_sale_load(self.state, load)
                for invalid in (dict(load, initial=used+1), dict(load, capacity=cap-1),
                                dict(load, delta=added-1)):
                    with self.assertRaises(ValueError):
                        trade._manual_two_city_validate_sale_load(self.state, invalid)
                self.click.assert_not_called()

    def test_recover_only_fresh_unselected_hold_not_previous_or_conflicting_cart(self):
        self.state.update(last_verified_purchase={"added": 1159, "cargo_load": {"used": 1170, "capacity": 1170}})
        for raw, control in (("1238-1/1170", "全部卖出"), ("1238/1170", "全部取消"),
                             ("1238/1170", "全部买入"), ("", "全部卖出"), ("1+1238/1170", "全部卖出")):
            with self.subTest(raw=raw, control=control):
                self.state["sell_page_cargo"] = {"used": 1238, "capacity": 1170}
                argv = page(box("全部取消", 1196, 103), box("1238-1/1170", 1180, 395))
                with patch.object(trade, "_manual_two_city_clear_top_all_sell_selection",
                                  return_value=(True, ["全部取消", "全部卖出"])), patch.object(
                        trade, "_manual_two_city_exchange_frame",
                        return_value=self.sale_frame(load=raw, selected=control)) as read:
                    self.assertTrue(trade.ManualTwoCityBusinessSellPageReadyAction().run(None, argv))
                self.assertEqual(read.call_count, 2)
                self.assertNotIn("sell_page_cargo", self.state)
                with self.assertRaises(ValueError):
                    trade._manual_two_city_validate_sale_load(
                        self.state, {"initial": 1238, "capacity": 1170, "delta": 1237})
        self.click.assert_not_called()

    def test_arrival_may_exceed_nominal_capacity_when_inventory_agrees(self):
        self.state.update(last_verified_purchase={"added": 1170, "cargo_load": {"used": 1170, "capacity": 1170}})
        load = {"initial": 1187, "delta": 1183, "capacity": 1170}
        with self.assertRaises(ValueError):
            trade._manual_two_city_validate_sale_load(self.state, load)
        for raw in ("1187/1170", "118711170", "11871.1170"):
            inv = trade._manual_two_city_sell_inventory([entry(raw, 1200, 395)], 1170)
            self.assertEqual(inv, {"used": 1187, "capacity": 1170})
            self.state["sell_page_cargo"] = inv
            trade._manual_two_city_validate_sale_load(self.state, load)
        with self.assertRaises(ValueError):
            trade._manual_two_city_validate_sale_load(self.state, dict(load, initial=1188))
        with self.assertRaises(ValueError):
            trade._manual_two_city_validate_sale_load(self.state, dict(load, delta=1188))

    def test_sell_timeout_cannot_fall_back_to_selection_or_buy_submission(self):
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        p = "ManualTwoCityBusiness"
        node = nodes[p + "SellReportMissingAfterConfirm"]
        self.assertEqual(node["action"]["param"]["custom_action"], "manual_two_city_business_recheck_sale")
        self.assertEqual(node["on_error"], p + "RecoverAfterSellReportMissing")
        self.assertEqual(nodes[p + "SaleAlreadySettled"]["next"], p + "AfterSell")
        self.assertEqual(node["next"][-1], p + "WaitSellReportAfterRetry")

    def test_reconcile_actual_quantity_and_page_price_without_modifying_reference(self):
        self.returning.update(
            goods_detail=[{"name": "芳纶纤维", "num": 73}],
            purchase_candidates=[{"name": "芳纶纤维", "buy_price": 880,
                                  "single_profit": 170, "sell_price": 1050}],
        )
        self.state.update(
            trade_phase="buy", active_leg_index=1, selected_buy_goods=["芳纶纤维"],
            selected_buy_goods_actual_load={"芳纶纤维": 77},
            buy_selection_initial_cargo_load={"used": 1, "capacity": 1170},
            buy_selection_last_cargo_load={"used": 78, "capacity": 1170},
            buy_selection_market_stock={"initial_used": 1, "capacity": 1170, "expected_load": 73,
                                        "lots": {"芳纶纤维": 73}},
            buy_page_price_city="汇流塔", buy_page_prices={"芳纶纤维": 1009},
            buy_page_tax_rate=0.04, buy_page_final_bargain=20,
        )
        with patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                          return_value=(self.state["buy_selection_last_cargo_load"], [], [])):
            self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
        self.assertEqual(self.log.call_args.kwargs["data"]["stock_changes"]["芳纶纤维"], {"planned": 73, "selected": 77})
        self.assertEqual(self.state["buy_selection_market_stock"]["lots"], {"芳纶纤维": 77})
        self.assertEqual(self.state["buy_selection_market_stock"]["expected_load"], 77)
        checkout = dict(side="buy", selected=True, target=(1070, 647), total=64625,
                        load={"initial": 1, "delta": 77, "capacity": 1170})
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=checkout):
            self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy")))
        self.assertEqual(self.state["buy_selection_rechecked_plan"]["total"], 77)
        self.assertEqual(self.returning["goods_detail"][0]["num"], 73)
        trade._manual_two_city_record_settlement("buy", [
            entry("芳纶纤维", 825, 375), entry("807", 920, 375), entry("62139", 1010, 375),
            entry("64625", 1000, 548), entry("2486", 1000, 516),
        ])
        record = self.state["last_buy_settlement"]
        row = record["rows"][0]
        self.assertEqual((row["reference_price"], row["cart_price"], row["price"], row["quantity"]),
                         (880, 807, 807, 77))
        self.assertEqual(record["mismatches"], [])
        self.assertEqual(self.log.call_args.kwargs["level"], "info")
        self.assertIn("接口参考价", self.log.call_args.args[1])

    def test_unprofitable_line_kept_in_already_selected_cart_for_net_profit_check(self):
        self.outbound.update(purchase_candidates=[
            {"name": "珍珠", "buy_price": 4000, "sell_price": 3500, "single_profit": 20},
            {"name": "单晶硅", "buy_price": 1500, "sell_price": 3200, "single_profit": 1700},
        ], goods=["珍珠", "单晶硅"])
        self.state.update(selected_buy_goods=["珍珠"], buy_page_price_city="海角城",
                          buy_page_prices={"珍珠": 4120}, buy_page_final_bargain=0)
        leg = trade._manual_two_city_apply_offer_prices(self.state, self.outbound, checkout=False)
        self.assertIn("珍珠", leg["goods"])
        combined = trade._manual_two_city_price_selected_loads(leg, {"珍珠": 1, "单晶硅": 2}, include_losses=True)
        self.assertGreater(combined["profit"], 0)

    def bridge_return(self):
        # Three offers from the bridge return leg; the 130% carbon price and
        # reduced stock below exercise a change between the first and next scan.
        rows = [("碳纤维索", 58, 2101, 1714, 2285, 460),
                ("玄武岩纤维", 88, 1101, 740, 1247, 447),
                ("陨铁矿", 110, 560, 434, 768, 297)]
        self.returning.update(
            buy_city="远星大桥", sell_city="贡露城", goods=[row[0] for row in rows],
            goods_detail=[{"name": row[0], "num": row[1]} for row in rows],
            purchase_candidates=[
                dict(name=name, base_price=base, buy_price=buy, sell_price=sell,
                     single_profit=margin, buy_tax_rate=.05, sell_tax_rate=.045)
                for name, _, base, buy, sell, margin in rows
            ],
        )
        self.state["result"].update(start_city="贡露城", target_city="远星大桥", target_bargain_percent=20)
        self.state.update(trade_phase="buy", current_city="远星大桥", active_leg_index=1,
                          buy_page_price_city="远星大桥", buy_page_prices={})

    def test_expiry_between_pages_does_not_restore_skipped_row_until_new_selection(self):
        self.bridge_return()
        self.enterContext(patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]))
        self.enterContext(patch.object(trade, "_manual_two_city_product_locked_after_click", return_value=(False, [])))
        self.enterContext(patch.object(trade, "_manual_two_city_update_product_status"))
        self.enterContext(patch.object(trade, "_manual_two_city_product_scan_reset_top_if_needed"))
        self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load",
                                       side_effect=lambda *_: ({"used": self.click.call_count, "capacity": 1170}, [])))

        def scan(index, *rows):
            argv = page(*rows)
            argv.custom_action_param = {"page_index": index}
            with patch.object(trade, "_manual_two_city_ocr_detail", return_value=page(*rows).reco_detail):
                return trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(None, argv)

        self.assertFalse(scan(1, box("碳纤维索", 790, 170), box("130%", 755, 200),
                              box("2731", 810, 230), box("陨铁矿", 790, 360)))
        self.state["result"]["market"]["refresh_time"] = 1
        self.assertFalse(scan(2, box("玄武岩纤维", 790, 320)))
        self.assertFalse(scan(3))
        self.assertFalse(scan(4))
        self.assertTrue(trade.ManualTwoCityBusinessResumeBuyPriorityScanAction().run(None, None))
        first = [box("碳纤维索", 790, 170), box("119%", 755, 200),
                 box("2500", 810, 230), box("陨铁矿", 790, 360)]
        self.assertTrue(scan(1, *first))
        self.assertEqual(self.state["selected_buy_goods"], ["玄武岩纤维", "陨铁矿"])
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(trade._manual_two_city_apply_offer_prices(self.state, self.returning)["goods"],
                         ["玄武岩纤维", "陨铁矿"])
        other = dict(self.returning, sell_city="海角城")
        self.assertIn("碳纤维索", trade._manual_two_city_apply_offer_prices(self.state, other)["goods"])
        self.state["result"]["market"]["refresh_time"] = int(time.time())
        self.state["buy_page_prices"]["碳纤维索"] = 2731
        self.assertFalse(scan(1, first[0], first[-1]))
        self.assertNotIn("碳纤维索", self.state["buy_page_prices"])
        self.assertEqual(self.state["selected_buy_goods"], ["碳纤维索"])

    def confirm_reduced_bridge_cart(self, *, incomplete=False):
        self.bridge_return()
        self.state.update(
            buy_page_prices={"碳纤维索": 2731, "玄武岩纤维": 1145, "陨铁矿": 582},
            selected_buy_goods=list(self.returning["goods"]),
            selected_buy_goods_actual_load={"碳纤维索": 46, "玄武岩纤维": 70, "陨铁矿": 88},
            buy_selection_initial_cargo_load={"used": 0, "capacity": 1170},
            buy_selection_last_cargo_load={"used": 204, "capacity": 1170},
        )
        if incomplete:
            self.returning["purchase_candidates"].pop()
        with patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                          return_value=(self.state["buy_selection_last_cargo_load"], [], [])) as read:
            self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
        self.assertEqual(read.call_count, 2)

    def pay_bridge_cart(self, total):
        preview = dict(side="buy", selected=True, target=(1070, 647), total=total,
                       load={"initial": 0, "delta": 204, "capacity": 1170})
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview):
            return trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy"))

    def test_reduced_verified_stock_with_one_loss_uses_whole_cart_at_payment(self):
        self.confirm_reduced_bridge_cart()
        projection = self.state["buy_selection_rechecked_plan"]
        self.assertEqual(projection["profit"], -14 * 46 + 270 * 70 + 265 * 88)
        self.assertEqual(projection["cost"] + projection["profit"], 257496)
        self.assertTrue(self.pay_bridge_cart(257495))
        self.click.assert_called_once()

    def test_reduced_verified_stock_stops_if_actual_payment_eliminates_profit(self):
        self.confirm_reduced_bridge_cart()
        self.assertFalse(self.pay_bridge_cart(257496))
        self.assertIn("预计净收益 0", self.state["terminal_reason"])
        self.click.assert_not_called()

    def test_missing_quote_on_reduced_stock_and_refresh_is_not_a_loss(self):
        self.confirm_reduced_bridge_cart(incomplete=True)
        self.assertIsNone(self.state["buy_selection_rechecked_plan"])
        fresh = dict(self.state["result"]["market"])
        self.state["result"]["market"]["refresh_time"] = 1
        with patch.object(trade, "quote_trade_cart",
                          return_value=(fresh, self.returning["purchase_candidates"])) as quote:
            self.assertTrue(self.pay_bridge_cart(215920))
        quote.assert_called_once()
        self.click.assert_called_once()


class CrewCardRegistrationTests(unittest.TestCase):
    def test_registered_corner_outweighs_repeated_weak_readings_at_any_level(self):
        self.assertEqual(parser.resolve_resonance_votes([(0, 6), (5, 10), (0, 6)]), 5)
        self.assertEqual(parser.resolve_resonance_votes([(5, 6), (0, 10), (5, 6)]), 0)

    @unittest.skipIf(parser.np is None, "NumPy required by runtime image recognition")
    def test_all_six_levels_under_one_pixel_jitter_and_bright_art(self):
        np = parser.np
        icons = json.loads((ROOT / "resources/goods/CrewAwakeIconTemplates2026.json").read_text("utf8"))["icons"]
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        for name, col, y, level in (
            ("婕丝&西蒙", 4, 310, 5), ("爱弥儿", 0, 612, 5), ("莱卡吉亚", 4, 369, 5),
            ("真咲", 2, 588, 5), *[("爱弥儿", 0, 612, i) for i in range(5)],
        ):
            icon = parser._resize_nearest(parser._decode_png_pixels(icons[str(level)]), 46, 46)
            alpha = icon[:, :, 3:4] / 255.0
            x = parser.CREW_CARD_BASE_LEFTS[col] + 168 - 46 - 3
            top = y - 228
            for background in (30, 225):
                image.fill(background)
                image[top:top + 46, x:x + 46] = icon[:, :, :3] * alpha + (1 - alpha) * background
                for shift in (-2, -1, 0, 1, 3):
                    with self.subTest(name=name, level=level, shift=shift, background=background):
                        result = parser.parse_role_badges_from_image(
                            image, [entry(name, x + 10, y + shift)], (name,), weighted=True,
                        )
                        self.assertEqual(result[name], (level, 10))

    def test_weak_or_missing_vote_is_rechecked_using_names_in_fresh_frame(self):
        names = ("爱弥儿", "莱卡吉亚", "婕丝&西蒙")
        rows = [entry(name, x, 309) for x, name in zip((148, 330, 852), names)]
        fresh = page(*(box(r["text"], r["x"], r["y"] + 2) for r in rows)).reco_detail
        with patch.object(trade, "_manual_two_city_screencap", return_value="new"), \
             patch.object(trade, "_manual_two_city_ocr_detail_from_image", return_value=fresh), \
             patch.object(trade, "parse_role_badges_from_image", side_effect=[
                 {"爱弥儿": (0, 6), "婕丝&西蒙": (5, 10)},
                 {"爱弥儿": (5, 10), "莱卡吉亚": (5, 10), "婕丝&西蒙": (2, 6)},
             ]) as match, patch.object(trade, "_record_role_resonance_page") as record:
            trade._parse_role_resonance_page(page_index=1, role_names=names, entries=rows, texts=[],
                                             image="old", context=object())
        self.assertEqual(match.call_args.args[0], "new")
        self.assertEqual(match.call_args.args[1][0]["center_y"], 311)
        self.assertEqual(record.call_args.args[1], {name: (5, 10) for name in names})
