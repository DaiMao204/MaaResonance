"""PC and MuMu empty stock after repeatedly trading the same route."""
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_live_checkout import entry, params
from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import trade


class EmptyStockTests(unittest.TestCase):
    # Grey channel of the disabled quantity, x=602..609 on the two
    # 1280x720 captures. The ordinary list OCR missed both digits.
    zeros = {
        "玄武岩纤维": (477, [
            [50,70,95,89,85,95,79,50], [55,87,88,53,51,80,93,61], [60,96,69,46,53,65,95,74],
            [64,100,62,52,56,63,94,79], [65,101,59,55,60,63,95,80], [64,100,61,55,61,64,94,79],
            [61,96,72,48,56,68,94,74], [58,88,86,46,46,77,93,64], [62,69,94,92,89,95,78,59],
        ]),
        "香水": (446, [
            [50,62,90,92,90,92,70,48], [53,85,90,59,56,83,92,60], [58,94,74,43,50,67,95,71],
            [63,100,62,51,56,64,95,79], [65,101,59,54,58,63,95,80], [65,101,61,56,62,63,94,79],
            [62,98,68,51,59,66,94,77], [59,89,84,47,49,76,93,66], [59,76,95,82,78,93,86,59],
        ]),
    }
    # #51 MuMu after cancelling the cart. Keep an extra scanline at both
    # ends so the same physical digit can be sampled between pixel rows.
    samples = {
        "鱼子酱": (238, [
            [58,46,59,70,71,61,45,56], [48,57,91,97,96,94,65,47], [53,82,90,61,58,84,89,57],
            [57,93,75,46,53,69,94,70], [63,100,62,51,58,63,95,78], [65,101,60,54,59,64,95,80],
            [65,101,61,56,62,64,95,80], [63,98,66,52,59,66,95,77], [58,90,82,50,56,75,94,67],
            [58,77,94,76,73,90,86,59], [69,58,83,94,94,86,62,64],
        ]),
        "火腿": (477, [
            [51,47,67,77,79,70,52,55], [47,70,95,89,85,95,79,50], [54,87,88,53,51,80,93,61],
            [59,96,69,46,53,65,95,74], [63,100,62,52,57,64,94,79], [65,101,60,55,60,63,95,80],
            [64,100,62,55,61,64,94,79], [61,96,72,49,56,68,94,74], [58,88,86,46,46,77,93,64],
            [61,68,94,92,89,95,78,59], [73,60,70,78,79,72,61,70],
        ]),
        "香水": (447, [
            [59,48,54,63,64,55,48,58], [49,62,92,93,90,94,70,48], [53,82,91,56,52,84,90,57],
            [59,95,73,44,51,67,94,72], [63,99,63,50,56,63,94,78], [65,101,59,55,59,63,94,80],
            [64,101,60,56,63,63,94,80], [62,97,69,51,58,67,95,76], [58,90,82,46,50,74,94,68],
            [59,75,96,88,83,95,85,58], [69,61,80,88,88,83,65,66],
        ]),
    }

    def setUp(self):
        self.context = Mock()
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.swipe = self.enterContext(patch.object(trade, "_manual_two_city_swipe"))
        self.read = self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry"))
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap"))
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.configure("香水")

    def configure(self, good):
        self.state.clear()
        y, pixels = self.zeros[good]
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.image[y-5:y+4, 602:610, :] = np.array(pixels)[:, :, None]
        self.capture.return_value = self.image
        self.rows = [box(good, 790, y-71), box("可补充", 565, y-15), box("全部取消", 1190, 100)]
        self.context.run_recognition.return_value = page(*self.rows).reco_detail
        self.leg = {
            "buy_city": "贡露城" if good == "香水" else "远星大桥", "sell_city": "修格里城", "restock": 0,
            "goods": [good, "火腿"], "goods_detail": [{"name": good, "num": 66}, {"name": "火腿", "num": 40}],
            "purchase_candidates": [{"name": "火腿", "buy_price": 600, "single_profit": 400}],
        }
        self.state.update(
            trade_phase="buy", current_city=self.leg["buy_city"], active_leg_index=0,
            result={"summary": {"legs": [self.leg]}, "market": {
                "source": "live", "refresh_time": int(time.time()) - 5, "interval": 600,
            }}, selected_buy_goods=["火腿"], selected_buy_goods_actual_load={"火腿": 40},
            buy_selection_no_delta_goods=[good], buy_selection_initial_cargo_load={"used": 0, "capacity": 1170},
            buy_selection_last_cargo_load={"used": 40, "capacity": 1170},
        )
        self.read.return_value = (self.state["buy_selection_last_cargo_load"], [], [])

    def select(self, visible="火腿"):
        argv = page(box(visible, 795, 300))
        argv.custom_action_param = {"page_index": 4}
        return trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(self.context, argv)

    def test_pc_zero_with_two_stroke_heights_and_fractional_scroll(self):
        # PC #54 after stock was exhausted in 7号自由港. Crops contain
        # x=590..614 and y=label centre..label centre + 28 on 720p frames.
        sample = Path(__file__).parent / "fixtures/numeric_ocr/empty_stock_pc.npz"
        with np.load(sample, allow_pickle=False) as shots:
            for key, good, y, label in (("shrimp", "斑节虾", 561, 617), ("shrimp_high", "斑节虾", 200, 257),
                                        ("graphite", "石墨烯", 285, 343),
                                        ("graphite_shift", "石墨烯", 285, 343), ("flower", "人工晶花", 405, 461)):
                image = np.zeros_like(self.image)
                image[label:label+29, 590:615] = shots[key]
                rows = [entry(good, 804, y), entry("可补充", 565, label)]
                self.assertTrue(trade._manual_two_city_empty_stock_row(image, rows, good), key)
                for x in (596, 605):
                    other = image.copy()
                    other[label+8:label+18, x] = 101
                    self.assertFalse(trade._manual_two_city_empty_stock_row(other, rows, good), key)
                self.assertFalse(trade._manual_two_city_empty_stock_row(
                    image, rows + [entry("20", 600, label+16)], good))

    def test_closed_zero_at_fractional_scroll_positions(self):
        image = np.zeros_like(self.image)
        for good, (y, pixels) in self.samples.items():
            source = np.array(pixels)
            for step in range(16):
                f = step / 16
                shifted = (source[1:] * (1 - f) + source[:-1] * f).round()
                image[y-5:y+5, 602:610, :] = shifted[:, :, None]
                for offset in (-1, 0, 1):
                    rows = [entry(good, 806, y-72), entry("可补充", 565, y-16+offset)]
                    with self.subTest(good=good, step=step, offset=offset):
                        self.assertTrue(trade._manual_two_city_empty_stock_row(image, rows, good))

    def test_end_strength_cannot_mask_gaps_conflicting_count_or_multiple_labels(self):
        y, pixels = self.samples["鱼子酱"]
        rows = [entry("鱼子酱", 806, 166), entry("可补充", 565, 222)]
        image = np.zeros_like(self.image)
        image[y-6:y+5, 602:610, :] = np.array(pixels)[:, :, None]
        self.assertTrue(trade._manual_two_city_empty_stock_row(image, rows, "鱼子酱"))
        for x, row, value in ((605, 233, 60), (606, 241, 60), (603, 237, 55), (608, 237, 55),
                              (605, 237, 94), (596, 237, 99)):
            damaged = image.copy()
            damaged[row, x] = value
            self.assertFalse(trade._manual_two_city_empty_stock_row(damaged, rows, "鱼子酱"), (x, row))
        for extra in ([entry("0", 606, y), entry("10", 602, y)], [rows[1]], [rows[0]]):
            self.assertFalse(trade._manual_two_city_empty_stock_row(image, rows + extra, "鱼子酱"))

    def test_three_empty_products_must_all_be_verified_across_pages(self):
        selected = {"高端护肤品": 30, "水晶工艺品": 66, "轻奢女装": 47, "白兰地": 76,
                    "化妆品": 72, "橄榄油": 142, "日化用品": 170}
        plan = {"鱼子酱": 20, "火腿": 40, "香水": 66, **selected}
        self.leg.update(goods=list(plan), goods_detail=[{"name": k, "num": n} for k, n in plan.items()])
        self.leg["purchase_candidates"] = [{"name": k, "buy_price": 600, "single_profit": 400} for k in plan]
        self.state.update(selected_buy_goods=list(selected), selected_buy_goods_actual_load=selected.copy(),
                          buy_selection_no_delta_goods=list(self.samples))
        self.state["buy_selection_last_cargo_load"]["used"] = 603
        bottom, mid, top = (np.zeros_like(self.image) for _ in range(3))
        for name, (y, pixels) in self.samples.items():
            # Move the middle capture to the actual scroll position in frame 14161.
            frame = top
            if name == "香水":
                frame, y = mid, 408
            frame[y-6:y+5, 602:610, :] = np.array(pixels)[:, :, None]
        cancel = box("全部取消", 1195, 102)
        first = page(cancel, box("日化用品", 808, 569)).reco_detail
        second = page(cancel, box("香水", 815, 338), box("可补充", 564, 392)).reco_detail
        third = page(cancel, box("鱼子酱", 806, 166), box("可补充", 564, 222),
                     box("火腿", 815, 405), box("可补充", 565, 461), box("香水", 814, 646)).reco_detail
        self.context.run_recognition.side_effect = [first, second, third]
        self.capture.side_effect = [bottom, mid, top]
        self.assertTrue(self.select("日化用品"))
        self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(self.context, None))
        self.assertEqual(self.state["buy_selection_rechecked_plan"]["goods"], selected)
        self.assertEqual(self.swipe.call_count, 2)
        self.assertFalse(self.state.get("buy_selection_locked_goods"))
        self.assertNotIn("transient_product_status_by_city", self.state)
        top[241, 606] = 50
        self.context.run_recognition.side_effect = [first, second, third, third, third]
        self.capture.side_effect = [bottom, mid, top, top, top]
        self.assertFalse(trade._manual_two_city_verify_zero_stock(self.context, set(self.samples)))
        self.click.assert_not_called()

    def test_empty_row_only_affects_this_cart_and_requires_reduced_stock_recheck(self):
        for good in self.zeros:
            self.configure(good)
            self.read.reset_mock()
            self.context.run_recognition.side_effect = [
                page(self.rows[-1], box(good, 810, 645)).reco_detail, page(*self.rows).reco_detail,
            ]
            self.assertTrue(self.select())
            self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(self.context, None))
            self.assertEqual(self.read.call_count, 3)
            self.assertEqual(self.state["buy_selection_rechecked_plan"]["goods"], {"火腿": 40})
            self.assertEqual(self.leg["goods"], [good, "火腿"])
            self.assertFalse(self.state.get("buy_selection_locked_goods"))
            self.assertNotIn("transient_product_status_by_city", self.state)
            self.assertNotIn("buy_selection_zero_stock", self.state)
        self.assertEqual(self.swipe.call_count, 2)
        self.click.assert_not_called()

    def test_unreadable_wrong_row_or_trailing_zero_cannot_excuse_a_missed_click(self):
        for case in ("missing", "weak", "different", "position", "positive", "eight", "ten", "blank"):
            self.configure("香水")
            if case == "missing":
                self.rows.pop(1)
            if case == "weak":
                self.rows[1]["score"] = .2
            if case == "different":
                self.rows[0]["text"] = "白兰地"
            if case == "position":
                self.rows[1] = box("可补充", 565, 550)
            if case == "positive":
                self.rows.append(box("20", 600, 446))
            if case == "eight":
                self.image[445, 605:607] = 94
            if case == "ten":
                self.image[442:449, 596:598] = 100
            if case == "blank":
                self.image.fill(0)
            self.context.run_recognition.return_value = page(*self.rows).reco_detail
            self.assertFalse(self.select(), case)
            self.assertNotIn("buy_selection_zero_stock", self.state)
        self.click.assert_not_called()

    def test_selected_zero_never_removed_and_unused_books_do_not_allow_skip(self):
        self.state.update(selected_buy_goods=["香水", "火腿"], selected_buy_goods_actual_load={"香水": 24, "火腿": 16})
        self.assertTrue(self.select())
        self.assertEqual(self.state["selected_buy_goods_actual_load"]["香水"], 24)
        self.assertNotIn("buy_selection_zero_stock", self.state)
        self.configure("香水")
        self.leg["restock"] = 2
        self.assertFalse(self.select())
        marker = trade._manual_two_city_leg_run_marker(self.state, self.leg)
        self.state["buy_book_usage_by_leg"] = {marker: {"attempted": True, "used": 1, "requested": 2}}
        self.assertFalse(self.select())
        self.capture.assert_not_called()
        self.click.assert_not_called()

    def test_never_bypass_quantity_or_profit_when_one_item_is_empty(self):
        self.assertTrue(self.select())
        self.read.side_effect = [self.read.return_value, ({"used": 41, "capacity": 1170}, [], [])]
        self.assertFalse(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(self.context, None))
        self.configure("香水")
        self.read.side_effect = None
        self.assertTrue(self.select())
        self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(self.context, None))
        self.context.run_recognition.return_value = page(
            box("买入", 1074, 647), box("0+40/1170", 1195, 395), box("全部取消", 1195, 102),
            box("40000", 1215, 547), box("5.0%", 1225, 515),
        ).reco_detail
        self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(self.context, params(side="buy")))
        self.assertIn("预计净收益 0", self.state["terminal_reason"])
        self.click.assert_not_called()
