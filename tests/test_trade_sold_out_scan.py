"""Stop both trading modes on sold-out stock before consuming books."""
import json
import unittest
from unittest.mock import Mock, patch

from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import ROOT, trade


class SoldOutScanTests(unittest.TestCase):
    def setUp(self):
        self.context = Mock()
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=object()))
        self.refresh = self.enterContext(patch.object(trade, "_manual_two_city_refresh_market_before_buy",
                                                      return_value=True))
        self.cleanup = self.enterContext(patch.object(trade, "_manual_two_city_cleanup_switch"))
        self.cancel = self.enterContext(patch.object(trade, "_manual_two_city_clear_top_all_buy_selection",
                                                     return_value=(True, ["全部买入"])))
        self.status = self.enterContext(patch.object(trade, "_manual_two_city_update_city_product_statuses"))
        self.observe = self.enterContext(patch.object(trade, "_manual_two_city_update_city_trade_observation"))
        self.recalculate = self.enterContext(patch.object(trade, "_manual_two_city_recalculate_at_station"))
        self.open_city()

    def open_city(self, city="7号自由港", auto=True):
        self.state.clear()
        leg = {"buy_city": city, "sell_city": "澄明数据中心", "restock": 1,
               "goods": ["坚果" if city == "7号自由港" else "高端护肤品"]}
        self.state.update(current_city=city, trade_phase="buy", auto_route_enabled=auto,
                          active_leg_index=0, completed_rounds=0,
                          result={"start_city": city, "target_city": leg["sell_city"],
                                  "summary": {"legs": [leg]}})

    def buy_page(self, *rows, selected=False):
        return page(box(self.state["current_city"], 238, 612), box("预计买入", 924, 103),
                    box("全部取消" if selected else "全部买入", 1190, 102),
                    box("0/1096", 1196, 395), *rows)

    def assert_stopped(self):
        self.assertTrue(self.state["market_replan_failed"])
        self.assertIn("售罄", self.state["terminal_reason"])
        self.assertFalse(self.state.get("buy_book_usage_by_leg"))
        self.cleanup.assert_not_called()
        self.refresh.assert_not_called()
        self.assert_no_scan_writes()

    def assert_no_scan_writes(self):
        self.status.assert_not_called()
        self.observe.assert_not_called()
        self.recalculate.assert_not_called()

    def test_pc_and_mumu_one_unplanned_sold_out_row_stops_the_whole_run(self):
        # PC #72 and MuMu #51 card positions. Neighbouring stock remains positive.
        for city, auto, good, y, label_y in [("7号自由港", True, "桦石发财树", 167, 224),
                                             ("贡露城", False, "鱼子酱", 166, 222)]:
            for label in ("可补充", "已售完"):
                with self.subTest(city=city, label=label):
                    self.open_city(city, auto)
                    argv = self.buy_page(box(good, 795, y), box(label, 565, label_y),
                                         box("石墨烯" if auto else "高端护肤品", 805, 286),
                                         box("26", 600, 357))
                    self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
                    self.assert_stopped()

    def test_selected_cards_are_rechecked_only_after_cancelling(self):
        original = self.buy_page(box("桦石发财树", 787, 167), box("可补充", 565, 224), selected=True)
        for after, expected in [("23", True), ("可补充", False)]:
            with self.subTest(after=after):
                self.open_city()
                self.cancel.reset_mock()
                self.refresh.reset_mock()
                current = self.buy_page(box("桦石发财树", 787, 167),
                                        box(after, 600, 238) if expected else box(after, 565, 224))
                self.context.run_recognition.return_value = current.reco_detail
                self.assertEqual(trade.ManualTwoCityBusinessBuyPageReadyAction().run(
                    self.context, original), expected)
                self.cancel.assert_called_once()
                if not expected:
                    self.assert_stopped()

    def test_initial_stock_can_be_split_across_adjacent_overlapping_boxes(self):
        # MuMu #62 icon OCR, also exercise other split positions on PC.
        for city, auto, parts in (
            ("贡露城", False, [{"text": "充", "box": [570, 234, 19, 16], "score": .989693},
                              {"text": "可补", "box": [537, 231, 41, 19], "score": .998635}]),
            ("7号自由港", True, [box("已", 546, 222), box("售", 565, 224), box("完", 583, 221)]),
            ("7号自由港", False, [box("已售", 555, 222), box("罄", 581, 221)]),
            ("贡露城", True, [box("库存", 546, 222), box("不足", 577, 224)]),
        ):
            with self.subTest(city=city, parts=parts):
                self.open_city(city, auto)
                argv = self.buy_page(*parts)
                self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
                self.assert_stopped()

    def test_split_stock_does_not_join_weak_reversed_distant_or_neighboring_fragments(self):
        for tail in (box("充", 579, 240, .45), box("充", 579, 359),
                     box("充", 579, 253), box("充", 534, 240), box("充", 621, 240)):
            self.open_city()
            argv = self.buy_page(box("可补", 557, 240), tail)
            self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
            self.assertFalse(self.state.get("market_replan_failed"))

    def test_pending_cart_split_overlay_uses_only_post_cancel_frame(self):
        parts = [box("可补", 556, 224), box("充", 581, 222)]
        for remains in (True, False):
            self.open_city()
            self.context.run_recognition.return_value = self.buy_page(*(parts if remains else [])).reco_detail
            self.cancel.reset_mock()
            result = trade.ManualTwoCityBusinessBuyPageReadyAction().run(
                self.context, self.buy_page(*parts, selected=True))
            self.cancel.assert_called_once()
            self.assertEqual(result, not remains)
            self.assertEqual(bool(self.state.get("market_replan_failed")), remains)

    def test_reentry_with_pending_load_but_missing_cancel_label_checks_fresh_stock(self):
        original = page(box("7号自由港", 238, 612), box("预计买入", 924, 103),
                        box("0+120/1096", 1196, 395), box("桦石发财树", 787, 167),
                        box("可补充", 565, 224))
        for depleted in (False, True):
            with self.subTest(depleted=depleted):
                self.open_city()
                self.state["selected_buy_goods"] = ["桦石发财树"]
                self.cancel.reset_mock()
                self.refresh.reset_mock()
                fresh = self.buy_page(box("桦石发财树", 787, 167),
                                      box("可补充", 565, 224) if depleted else box("120", 600, 238))
                self.context.run_recognition.return_value = fresh.reco_detail
                self.assertEqual(trade.ManualTwoCityBusinessBuyPageReadyAction().run(
                    self.context, original), not depleted)
                self.cancel.assert_called_once()
                if depleted:
                    self.assert_stopped()
                else:
                    self.assertEqual(self.state["selected_buy_goods"], [])
                    self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 0)

    def test_missing_quantity_zero_price_and_locked_card_are_not_sold_out(self):
        for evidence in [[], [box("0", 810, 222)], [box("投资2100000解锁", 637, 214)],
                         [box("可补充", 565, 224, 0.2)],
                         [box("可补充", 202, 410)]]:
            with self.subTest(evidence=evidence):
                self.open_city()
                argv = self.buy_page(box("桦石发财树", 787, 167), *evidence)
                self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
                self.assertFalse(self.state.get("market_replan_failed"))

    def test_later_page_stops_before_saving_incomplete_product_statuses(self):
        for stock_only, split in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(stock_only=stock_only, split=split):
                self.open_city()
                self.state.update(product_scan_city="7号自由港", product_scan_stock_only=stock_only,
                                  product_scan_targets=trade._known_buy_goods_for_city("7号自由港"),
                                  product_scan_city_trade_due=not stock_only, product_scan_tax_rate=0.02)
                labels = [box("可", 549, 217), box("补充", 575, 217)] if split else [box("可补充", 565, 217)]
                argv = page(box("斑节虾", 804, 161.5), *labels,
                            box("纯棉T恤", 803, 281.5), box("110", 600, 352))
                argv.custom_action_param = {"page_index": 4}
                self.context.run_recognition.return_value = argv.reco_detail
                self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(self.context, argv))
                self.assertEqual(self.state["product_scan_stop_reason"], "sold_out")
                self.assertFalse(trade.ManualTwoCityBusinessProductScanShouldContinueAction().run(self.context, argv))
                self.assertFalse(trade.ManualTwoCityBusinessProductScanCompleteAction().run(self.context, None))
                self.assert_stopped()

    def test_warm_account_still_checks_stock_once_per_visit_without_changing_the_plan(self):
        city = "7号自由港"
        goods = ["桦石发财树", "石墨烯"]
        self.enterContext(patch.object(trade, "_known_buy_goods_for_city", return_value=goods))
        self.enterContext(patch.object(trade, "_manual_two_city_product_status_for_city",
                                       return_value=dict.fromkeys(goods, "normal")))
        freshness = self.enterContext(patch.object(trade, "_manual_two_city_city_trade_read_status"))
        needed = trade.ManualTwoCityBusinessProductScanNeededAction()
        for completed in ([], [city]):
            with self.subTest(completed=completed):
                self.open_city()
                self.state["product_scan_completed_cities"] = completed
                freshness.return_value = {"due": bool(completed)}
                self.assertTrue(needed.run(self.context, None))
                self.assertTrue(self.state["product_scan_stock_only"])
                argv = page(box(goods[0], 787, 167), box("23", 600, 238),
                            box(goods[1], 805, 286), box("26", 600, 357))
                argv.custom_action_param = {"page_index": 1}
                self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(self.context, argv))
                self.assertTrue(trade.ManualTwoCityBusinessProductScanCompleteAction().run(self.context, None))
                self.assertFalse(needed.run(self.context, None))
                self.state["completed_rounds"] += 1
                self.assertTrue(needed.run(self.context, None))
                self.assert_no_scan_writes()

    def test_pc_clipped_last_name_needs_a_full_card_before_stock_is_checked(self):
        # #72 page four exposes only 海盐's title. Its overlay is below the OCR region.
        self.state.update(product_scan_city="7号自由港", product_scan_stock_only=True,
                          product_scan_targets=["啤酒", "海盐"])
        scan = trade.ManualTwoCityBusinessProductScanPageAction()
        advance = trade.ManualTwoCityBusinessProductScanShouldContinueAction()
        first = page(box("啤酒", 805, 520), box("176", 600, 591), box("海盐", 805, 640))
        first.custom_action_param = {"page_index": 4}
        self.assertTrue(scan.run(self.context, first))
        self.assertTrue(advance.run(self.context, first))
        last = page(box("啤酒", 805, 405), box("176", 600, 476),
                    box("海盐", 805, 524), box("可补充", 565, 580))
        last.custom_action_param = {"page_index": 5}
        self.assertTrue(scan.run(self.context, last))
        self.assertFalse(advance.run(self.context, last))
        self.assertFalse(trade.ManualTwoCityBusinessProductScanCompleteAction().run(self.context, None))
        self.assert_stopped()

    def test_reentry_at_bottom_cannot_mark_four_of_ten_goods_checked(self):
        # MuMu #42 after returning to the exchange with the list still at the bottom.
        self.open_city("贡露城", auto=False)
        targets = trade._known_buy_goods_for_city("贡露城")
        self.assertEqual(len(targets), 10)
        self.state.update(product_scan_city="贡露城", product_scan_stock_only=True,
                          product_scan_targets=targets, product_scan_city_trade_due=False)
        bottom = page(box("白兰地", 803, 231), box("化妆品", 804, 352),
                      box("橄榄油", 805, 471), box("日化用品", 806, 592))
        scan = trade.ManualTwoCityBusinessProductScanPageAction()
        complete = trade.ManualTwoCityBusinessProductScanCompleteAction()
        retry = trade.ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction()
        for attempt in range(3):
            for index in (1, 2):
                bottom.custom_action_param = {"page_index": index}
                self.assertTrue(scan.run(self.context, bottom))
            seen = self.state["product_scan_active_seen_goods"]
            if attempt == 0:
                self.assertEqual(set(seen), {"白兰地", "化妆品", "橄榄油", "日化用品"})
            self.assertLess(len(seen), len(targets))
            self.assertFalse(complete.run(self.context, None))
            self.assertFalse(self.state.get("product_scan_stock_checked_leg"))
            self.assert_no_scan_writes()
            if attempt < 2:
                self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["needed"])
                self.assertTrue(retry.run(self.context, None))
                self.assertFalse(self.state["product_scan_city_trade_due"])
        self.assertEqual(self.state["product_scan_missing_trade_field_retry_count"], 2)
        self.assertTrue(self.state["market_replan_failed"])
        self.assertNotIn("售罄", self.state["terminal_reason"])

    def test_loaded_train_checks_lower_rows_before_selling_or_departing(self):
        self.enterContext(patch.object(trade, "_known_buy_goods_for_city", return_value=["桦石发财树", "坚果"]))
        swipe = self.enterContext(patch.object(trade, "_manual_two_city_swipe"))
        self.context.run_recognition.side_effect = [
            page(box("预计买入", 924, 103), box("桦石发财树", 790, 167), box("23", 600, 238)).reco_detail,
            page(box("预计买入", 924, 103), box("坚果", 804, 470), box("可补充", 565, 525)).reco_detail,
        ]
        argv = page(box("7号自由港", 238, 612), box("预计买入", 924, 103),
                    box("全部买入", 1190, 102), box("1096/1096", 1196, 395))
        self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
        self.assertIn("售罄", self.state["terminal_reason"])
        self.cleanup.assert_not_called()
        swipe.assert_called_once()
        self.assertFalse(self.state.get("skip_buy_due_full_cargo"))
        self.assert_no_scan_writes()

    def test_transfer_scans_the_source_then_resumes_transfer_instead_of_normal_buying(self):
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        checked = prefix + "TransferStockChecked"
        self.assertEqual(nodes[prefix + "InitialTransferNeeded"]["next"], prefix + "ProductScanNeeded")
        self.assertEqual(nodes[prefix + "ProductScanComplete"]["next"][0], checked)
        self.assertEqual(nodes[prefix + "ProductScanNeeded"]["on_error"][1], checked)
        self.assertEqual(nodes[checked]["next"], prefix + "InitialTransferStrengthCheck")
        self.state.update(current_city="贡露城", initial_transfer_pending=True,
                          initial_transfer_source_city="贡露城", initial_transfer_destination_city="7号自由港")
        self.enterContext(patch.object(trade, "_manual_two_city_product_status_for_city", return_value={}))
        self.enterContext(patch.object(trade, "_known_buy_goods_for_city", return_value=["鱼子酱"]))
        self.enterContext(patch.object(trade, "_manual_two_city_city_trade_read_status", return_value={"due": True}))
        needed = trade.ManualTwoCityBusinessProductScanNeededAction()
        self.assertTrue(needed.run(self.context, None))
        self.assertTrue(self.state["product_scan_stock_only"])
        self.assertEqual(self.state["product_scan_city"], "贡露城")
        argv = page(box("鱼子酱", 806, 166), box("20", 600, 237))
        argv.custom_action_param = {"page_index": 1}
        self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(self.context, argv))
        self.assertTrue(trade.ManualTwoCityBusinessProductScanCompleteAction().run(self.context, None))
        self.assertFalse(needed.run(self.context, None))
        route = trade.ManualTwoCityBusinessTransferStockCheckedRecognition()
        self.assertTrue(route.analyze(self.context, None).box)
        self.state["initial_transfer_pending"] = False
        self.assertFalse(route.analyze(self.context, None).box)
        self.assert_no_scan_writes()

    def test_transfer_after_buy_all_cannot_infer_initial_stock_from_selected_goods(self):
        self.state.update(initial_transfer_pending=True, initial_transfer_source_city="7号自由港",
                          initial_transfer_destination_city="修格里城")
        argv = self.buy_page(box("桦石发财树", 787, 167), box("可补充", 565, 224))
        self.assertFalse(trade.ManualTwoCityBusinessInitialTransferSkipSoldOutBuyAction().run(self.context, argv))
        self.assertTrue(self.state["market_replan_failed"])
        self.assertRegex(self.state["terminal_reason"], r"未(?:能)?确认")
        self.assertNotIn("售罄", self.state["terminal_reason"])
        self.assertNotIn("初始库存", self.state["terminal_reason"])
        self.assert_no_scan_writes()
        self.assertFalse(self.state.get("initial_transfer_in_progress"))
        self.assertNotIn(self.state["trade_phase"], ("travel", "transfer"))
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        pipeline = json.loads(path.read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        for node in ("BuyPageReady", "ProductScanComplete", "InitialTransferSoldOutSkip"):
            errors = pipeline[prefix + node]["on_error"]
            self.assertEqual(errors[0] if isinstance(errors, list) else errors, prefix + "MarketReplanFailed")
