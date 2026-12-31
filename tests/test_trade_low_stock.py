"""Partial stock must not certify a normal trade lot on either controller."""
from datetime import date
import unittest
from unittest.mock import Mock, patch

from tests.test_trade_runtime_fix import trade


def selection(*values, expected=71):
    return trade._manual_two_city_select_product_lot_candidates(
        [{"value": value, "source": source} for source, value in values],
        expected, allow_single_expected=True,
    )


def frame(y, *values, good="香水", expected=71, **flags):
    result = selection(*values, expected=expected)
    return {"records": [{"good": good, "center_y": y, "buy_lot": result["buy_lot"],
                         "row_lot_ocr": {"candidate_selection": result}, **flags}]}


class LowStockEvidenceTests(unittest.TestCase):
    def test_mumu_86_low_lot_disproves_black_on_white_single(self):
        with patch.object(trade, "_manual_two_city_product_icon_lot_digit_rois",
                          return_value=[[572, 490, 74, 35]]), \
             patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 20}), \
             patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={
                 "variants": [{"variant": "scaled", "buy_lot": 20},
                              {"variant": "black_on_white", "buy_lot": 201}]}), \
             patch.object(trade, "_manual_two_city_ocr_entries_from_image", return_value=(False, [], [])):
            row = trade._manual_two_city_read_product_icon_lot_by_row(
                None, 2, 1, "香水", 454.5, image=object(), expected_lot=71,
            )
        self.assertIsNone(row["buy_lot"])
        result = row["candidate_selection"]
        self.assertEqual(result["reason"], "conflicting_low_stock")
        self.assertEqual(result["low_candidates"][0]["votes"], 2)
        self.assertEqual(result["low_candidates"][0]["value"], 20)

    def test_pc_position_assignment_cannot_resurrect_disputed_high_value(self):
        first = frame(250, ("direct:1", 12), ("scaled:1:a", 12), ("direct:2", 122),
                      good="坚果", expected=60)
        later = frame(403, ("scaled:1", 122), good="坚果", expected=60)
        for pages in ([first], [first, later], [later, first]):
            lots = {"坚果": 122, "鱼子酱": 20}
            trade._manual_two_city_reject_conflicting_lots(pages, lots, {"坚果": 60})
            self.assertEqual(lots, {"鱼子酱": 20})
            self.assertFalse(trade._manual_two_city_confirmed_partial_stock(pages, {"坚果": 60}))

    def test_variants_from_one_crop_cannot_overrule_direct_and_scaled_low_stock(self):
        low = (("direct:2", 20), ("scaled:1:plain", 20), ("scaled:2:contrast", 20))
        same_crop = (("scaled:2:gray", 201), ("scaled:2:white", 201))
        first = frame(454, *low, *same_crop)
        choice = first["records"][0]["row_lot_ocr"]["candidate_selection"]
        self.assertEqual(choice["reason"], "conflicting_low_stock")
        self.assertEqual(choice["candidates"][0]["independent_votes"], 1)
        self.assertIsNone(choice["buy_lot"])
        # A separate page can contain the same pair of correlated variants.
        later = frame(310, *same_crop)
        self.assertEqual(later["records"][0]["buy_lot"], 201)
        pages = [first, later, frame(232, *low)]
        lots = {"香水": 201}
        trade._manual_two_city_reject_conflicting_lots(pages, lots, {"香水": 71})
        self.assertFalse(lots)
        self.assertEqual(trade._manual_two_city_confirmed_partial_stock(pages, {"香水": 71}), {"香水": 20})
        confirmed = frame(198, *same_crop, ("direct:2", 201))
        self.assertFalse(trade._manual_two_city_confirmed_partial_stock(pages + [confirmed], {"香水": 71}))
        lots = {"香水": 201}
        trade._manual_two_city_reject_conflicting_lots(pages + [confirmed], lots, {"香水": 71})
        self.assertEqual(lots, {"香水": 201})

    def test_independent_large_lot_consensus_and_truncated_digits_still_work(self):
        for expected, value, cut in ((9, 11, 1), (4, 21, 2), (13, 40, 4), (71, 201, 20)):
            page = frame(253, ("direct:1", cut), ("direct:2", value), ("scaled:2", value), expected=expected)
            self.assertEqual(page["records"][0]["buy_lot"], value)
            lots = {"香水": value}
            trade._manual_two_city_reject_conflicting_lots([page], lots, {"香水": expected})
            self.assertEqual(lots["香水"], value)
        self.assertEqual(selection(("direct:1", 201))["buy_lot"], 201)
        self.assertEqual(selection(("direct:1", 2), ("scaled:1", 66))["buy_lot"], 66)

    def test_single_crop_repeated_or_disputed_remainders_do_not_prove_shortage(self):
        pair = (("direct:1", 20), ("scaled:1:contrast", 20))
        first = frame(455, *pair)
        for other in (
            frame(455, *pair), frame(456, *pair), frame(645, *pair), frame(200, *pair, locked=True),
            frame(200, *pair, out_of_stock=True), frame(200, ("direct:1", 20), ("direct:2", 20)),
            frame(200, ("scaled:1:plain", 20), ("scaled:1:contrast", 20)),
            frame(200, ("direct:1", 2), ("row_ocr", 2)), frame(200, ("direct:1", 0), ("row_ocr", 0)),
        ):
            self.assertFalse(trade._manual_two_city_confirmed_partial_stock([first, other], {"香水": 71}))
        other = frame(233, ("direct:2", 20), ("row_ocr", 20))
        self.assertEqual(trade._manual_two_city_confirmed_partial_stock([first, other], {"香水": 71}), {"香水": 20})
        normal = frame(320, ("direct:1", 66), ("row_ocr", 66))
        self.assertFalse(trade._manual_two_city_confirmed_partial_stock([first, other, normal], {"香水": 71}))


class LowStockCompletionTests(unittest.TestCase):
    def setUp(self):
        self.city = "贡露城"
        self.state = dict(
            product_scan_city=self.city, product_scan_targets=["香水", "火腿"],
            product_scan_statuses={"香水": "normal", "火腿": "normal"}, product_scan_tax_rate=.05,
            product_scan_buy_lots={"香水": 201, "火腿": 40}, product_scan_expected_buy_lots={"香水": 71, "火腿": 44},
            product_scan_city_trade_due=True, product_scan_active_seen_goods=["香水", "火腿"],
            product_scan_pages=[
                frame(454.5, ("direct:2", 20), ("scaled:2:scaled", 20), ("scaled:2:black_on_white", 201)),
                frame(232.5, ("direct:2", 20), ("scaled:2:contrast", 20), ("scaled:2:black_on_white", 2)),
            ],
        )
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.payload = self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}))
        self.observe = self.enterContext(patch.object(trade, "_manual_two_city_update_city_trade_observation"))
        self.recalculate = self.enterContext(patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=True))
        self.enterContext(patch.object(trade, "_manual_two_city_apply_offer_prices", return_value={"goods": ["香水"]}))
        self.enterContext(patch.object(trade, "_manual_two_city_active_leg", return_value={}))
        self.enterContext(patch.object(trade, "_manual_two_city_leg_run_marker", return_value=1))
        self.enterContext(patch.object(trade, "_manual_two_city_product_status_for_city",
                                       return_value=self.state["product_scan_statuses"]))
        self.account = {"uid": "12345678"}
        self.enterContext(patch.object(trade, "_manual_two_city_known_account_context",
                                       return_value=(Mock(), self.account, "12345678", True)))
        self.action = trade.ManualTwoCityBusinessProductScanCompleteAction()

    def cache(self, lot):
        statuses = {key: "locked" for key in trade._known_buy_goods_for_city(self.city)}
        statuses.update(self.state["product_scan_statuses"])
        self.account["trade"] = {
            "city_trade_read": {self.city: {"product_buy_lot_count": 2, "tax_rate_read": True,
                                           "last_read_date": date.today().isoformat()}},
            "product_status_by_city": {self.city: statuses},
            "product_buy_lot_by_city": {self.city: {"香水": lot, "火腿": 40}},
            "city_tax_rate_by_city": {self.city: .05},
        }

    def test_no_retry_and_no_permanent_lot_write_cold_verified_and_polluted(self):
        for cached, effective, invalidate in ((None, 71, ()), (66, 66, ()), (201, 71, ("香水",))):
            for auto in (False, True):
                self.state["auto_route_enabled"] = auto
                if cached:
                    self.cache(cached)
                self.assertTrue(self.action.run(None, None))
                self.assertFalse(self.state["product_scan_retry_missing_trade_fields"]["needed"])
                args = self.observe.call_args.kwargs
                self.assertFalse(args["mark_read"])
                self.assertFalse(args["product_buy_lots"])
                self.assertEqual(args["invalidate_lots"], invalidate)
                data = self.payload.call_args.args[1]["city_trade_completion"]
                self.assertFalse(data["observed_complete"])
                self.assertEqual(data["confirmed_partial_stock"], {"香水": 20})
                self.assertEqual(data["effective_product_buy_lots"]["香水"], effective)
                self.assertEqual(data["observed_product_buy_lots"]["火腿"], 40)
                self.assertEqual(data["effective_product_buy_lots"]["火腿"], 40 if cached == 66 else 44)
                self.recalculate.assert_called_with(self.city, reason="商品状态扫描")

    def test_cached_large_value_forces_smart_scan_without_overwriting_valid_lots(self):
        with patch.object(trade, "_manual_two_city_calculated_buy_lots_for_city",
                          return_value={"香水": 71, "火腿": 44}):
            for lot, due in ((66, False), (201, True)):
                self.cache(lot)
                status = trade._manual_two_city_city_trade_read_status(self.city)
                self.assertEqual(status["due"], due, status)
                self.assertEqual(self.account["trade"]["product_buy_lot_by_city"][self.city]["香水"], lot)

    def test_initial_sold_out_or_incomplete_card_coverage_never_falls_back(self):
        self.state["product_scan_stop_reason"] = "sold_out"
        stop = self.enterContext(patch.object(trade, "_manual_two_city_stop_sold_out", return_value=False))
        self.assertFalse(self.action.run(None, None))
        stop.assert_called_once()
        self.state.update(product_scan_stop_reason="", product_scan_active_seen_goods=["火腿"],
                          product_scan_buy_lots={"火腿": 40})
        self.assertFalse(self.action.run(None, None))
        self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["needed"])
        self.observe.assert_not_called()
        self.recalculate.assert_not_called()

    def test_other_missing_fields_still_require_a_scan(self):
        self.state["product_scan_tax_rate"] = None
        self.assertFalse(self.action.run(None, None))
        self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["missing_tax_rate"])
        self.state.update(product_scan_tax_rate=.05, product_scan_buy_lots={})
        self.assertFalse(self.action.run(None, None))
        self.assertEqual(self.state["product_scan_retry_missing_trade_fields"]["missing_buy_lot_goods"], ["火腿"])
        self.recalculate.assert_not_called()

    def test_one_disputed_frame_cannot_write_position_lot(self):
        self.state["product_scan_pages"].pop()
        self.assertFalse(self.action.run(None, None))
        self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["needed"])
        self.assertFalse(self.observe.call_args.kwargs["mark_read"])
        self.assertFalse(self.observe.call_args.kwargs["product_buy_lots"])

    def test_digit_dispute_survives_cached_lot_and_stale_position_until_rechecked(self):
        self.cache(66)
        dispute = {"digit_conflict": True, "reason": "stock_digit_conflict"}
        pages = [{"records": [{"good": "香水", "row_lot_ocr": {"candidate_selection": dispute}}]}]
        self.state.update(product_scan_pages=pages, product_scan_buy_lots={"香水": 66, "火腿": 40})
        self.assertFalse(self.action.run(None, None))
        self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["needed"])
        self.assertFalse(self.state.get("market_replan_failed"))
        self.assertFalse(self.observe.call_args.kwargs["product_buy_lots"])
        self.recalculate.assert_not_called()
        pages.append({"records": [{"good": "香水", "buy_lot": 66, "buy_lot_trusted": True,
                                   "row_lot_ocr": {"candidate_selection": {"verified_digits": "66"}}}]})
        self.assertTrue(self.action.run(None, None))
        self.recalculate.assert_called_once()

    def test_disputed_digits_stop_at_scan_limit_without_checkout_or_reentry(self):
        self.cache(66)
        self.state.update(
            product_scan_missing_trade_field_retry_count=2,
            product_scan_buy_lots={"火腿": 40},
            product_scan_pages=[{"records": [{"good": "香水", "row_lot_ocr": {
                "candidate_selection": {"digit_conflict": True},
            }}]}],
        )
        self.assertFalse(self.action.run(None, None))
        self.assertTrue(self.state["market_replan_failed"])
        self.assertIn("香水", self.state["terminal_reason"])
        self.assertFalse(self.state["product_scan_retry_missing_trade_fields"]["needed"])
        self.assertFalse(self.observe.call_args.kwargs["mark_read"])
        self.assertFalse(self.observe.call_args.kwargs["product_buy_lots"])
        self.recalculate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
