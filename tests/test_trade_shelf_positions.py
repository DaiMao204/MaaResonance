"""PC v2.1.2, build 52624986098, 1280x720 normalized shelf OCR.

Only header / title / lock text, boxes and scores are retained. The top and
bottom came from the same station before / after restocking. Short swipes
were observed during the stock scan. Later frames and loads are replayed
in a fixed order, independently of inputs. No real controller or payment.
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.test_trade_goods_identity import replay
from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import trade


FRAMES = json.loads(Path(__file__).with_name("fixtures").joinpath("trade_shelf_locked.json").read_text("utf8"))
CITY = "远星大桥"
LOCKED = ("碳纤维索", "复合钢索", "玄武岩纤维")
LOTS = {"象拔蚌": 108, "索具": 152, "陨铁矿": 202, "玄武岩": 252, "扇贝": 322, "竹荚鱼": 214, "水泥": 352}


class ShelfPositionTest(unittest.TestCase):
    def setUp(self):
        self.state = dict(current_city=CITY, product_scan_city=CITY,
                          product_scan_statuses={**dict.fromkeys(LOTS, "normal"), **dict.fromkeys(LOCKED, "locked")})
        self.ctx = NS(tasker=NS(stopping=False, controller=NS(info={"type": "adb"})))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.swipe = self.enterContext(patch.object(trade, "_manual_two_city_swipe"))
        self.tap = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.action = trade.ManualTwoCityBusinessSwipeShelfAction()

    def move(self, frame, operation="top", scan=False):
        arg = replay(FRAMES[frame])
        arg.custom_action_param = dict(operation=operation, scan=scan)
        self.assertTrue(self.action.run(self.ctx, arg))

    def test_locked_first_catalogue_item_at_bottom_must_scroll_up(self):
        self.move("after_book")
        self.swipe.assert_called_once_with(self.ctx, (690, 210), (690, 560), duration=600, delay=0)
        self.tap.assert_not_called()

    def test_top_after_scan_does_not_scroll_again(self):
        self.move("top")
        self.move("top", scan=True)
        self.swipe.assert_not_called()
        self.tap.assert_not_called()

    def test_priority_return_reads_new_top_and_preserves_cart(self):
        loaded = dict(list(LOTS.items())[:5])
        self.state.update(selected_buy_goods=list(loaded), selected_buy_goods_actual_load=loaded.copy(),
                          buy_selection_market_stock={"lots": LOTS}, buy_selection_unread_goods=["竹荚鱼"])
        obs = [replay(FRAMES[k]).reco_detail for k in ("bottom_with_cart", "top")]
        with patch.object(trade, "_manual_two_city_active_leg", return_value={"buy_city": CITY}), \
                patch.object(trade, "_manual_two_city_ocr_detail", side_effect=obs) as read:
            self.assertTrue(trade.ManualTwoCityBusinessResumeBuyPriorityScanAction().run(self.ctx, None))
        self.assertEqual(read.call_count, 2)
        self.swipe.assert_called_once_with(self.ctx, (690, 210), (690, 560), duration=520, delay=.42)
        self.assertEqual(self.state["selected_buy_goods_actual_load"], loaded)
        self.assertTrue(self.state["buy_selection_resume_priority_scan"])
        self.tap.assert_not_called()

    def test_loaded_stock_scan_uses_its_own_locks_before_normal_scan(self):
        # The cleanup path runs before the regular status scan. Its observations
        # are local to that preflight, never persisted as account settings.
        self.state.clear()
        self.state["current_city"] = CITY
        frames = ["top", "short_settled", "bottom", "bottom", "top", "top"]
        with patch.object(trade, "_manual_two_city_ocr_detail",
                          side_effect=[replay(FRAMES[k]).reco_detail for k in frames]) as read:
            self.assertTrue(trade._manual_two_city_check_stock_before_cleanup(self.ctx, self.state, CITY))
        self.assertEqual(read.call_count, 5)
        self.assertEqual([c.args[1:] for c in self.swipe.call_args_list], [
            ((690, 560), (690, 430)), ((690, 560), (690, 430)), ((690, 210), (690, 560)),
        ])
        self.assertIn("product_scan_stock_checked_leg", self.state)
        self.assertFalse(self.state.get("product_scan_statuses"))
        self.tap.assert_not_called()

    def test_no_response_is_not_confirmation_and_does_not_repeat(self):
        obs = [replay(FRAMES["bottom"]).reco_detail for _ in range(2)]
        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=obs):
            with self.assertRaises(RuntimeError):
                trade._manual_two_city_product_scan_reset_top_if_needed(self.ctx, CITY)
        self.swipe.assert_called_once()
        self.tap.assert_not_called()

    def test_status_from_another_city_cannot_establish_top(self):
        self.state["product_scan_city"] = "海角城"
        self.move("top")
        self.swipe.assert_called_once()

    def test_only_complete_scan_can_exclude_absent_catalogue_rows(self):
        self.state["product_scan_statuses"] = dict.fromkeys(LOTS, "normal")
        self.move("top")
        self.swipe.assert_called_once()
        self.swipe.reset_mock()
        self.state["product_scan_stock_coverage_complete"] = True
        self.move("top")
        self.swipe.assert_not_called()

    def test_two_distinct_titles_on_first_row_do_not_establish_top(self):
        arg = page(box("预计买入", 928, 104), box("象拔蚌", 820, 167), box("索具", 820, 169))
        arg.custom_action_param = {"operation": "top"}
        self.assertFalse(self.action.run(self.ctx, arg))
        self.swipe.assert_not_called()
        self.tap.assert_not_called()

    def test_first_name_in_middle_does_not_prove_first_row(self):
        for name in ("碳纤维索", "象拔蚌"):
            with self.subTest(name=name):
                self.swipe.reset_mock()
                arg = page(box("预计买入", 928, 104), box(name, 820, 411))
                arg.custom_action_param = {"operation": "top"}
                self.assertTrue(self.action.run(self.ctx, arg))
                self.swipe.assert_called_once()

    def test_interrupted_or_hidden_page_has_no_input(self):
        self.ctx.tasker.stopping = True
        arg = replay(FRAMES["after_book"])
        arg.custom_action_param = {"operation": "top"}
        self.assertFalse(self.action.run(self.ctx, arg))
        self.ctx.tasker.stopping = False
        self.state.pop("market_replan_failed", None)
        arg.reco_detail.all_results.append(box("确定", 967, 507))
        self.assertFalse(self.action.run(self.ctx, arg))
        self.swipe.assert_not_called()
        self.tap.assert_not_called()

    def test_deferred_bottom_row_uses_overlapping_scan_step(self):
        self.state.update(selected_buy_goods=list(LOTS)[:4], buy_selection_deferred_goods=["竹荚鱼"])
        self.move("before_scroll", "selection")
        self.swipe.assert_called_once_with(self.ctx, (690, 560), (690, 430), duration=600, delay=0)
        self.tap.assert_not_called()

    def test_new_frame_after_partial_scroll_relocates_each_title_in_priority_order(self):
        # The scan and selection were separate parts of the recorded task.
        # Compose them here with a simulated final 55-unit fill and stable reads.
        leg = dict(buy_city=CITY, sell_city="海角城", goods=list(LOTS), restock=1,
                   purchase_candidates=[dict(name=name, base_lot=n // 2, single_profit=2)
                                        for name, n in LOTS.items()])
        self.state.update(result={"market": {"source": "live"}}, buy_selection_had_cargo=True)
        for name, result in (
            ("_manual_two_city_active_leg", leg),
            ("_manual_two_city_set_active_leg_by_visible_goods", leg),
            ("_manual_two_city_configured_locked_goods", list(LOCKED)),
            ("_manual_two_city_buy_book_usage", {"used": 1}),
            ("_manual_two_city_clear_top_all_buy_selection", (True, [])),
            ("_manual_two_city_product_locked_after_click", (False, [])),
        ):
            self.enterContext(patch.object(trade, name, return_value=result))
        loads = [5, 113, 265, 467, 719, 719, 1041, 1096]
        cargo = self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                                             side_effect=[({"used": n, "capacity": 1096}, [], []) for n in loads]))
        select = trade.ManualTwoCityBusinessSelectBuyGoodsAction()
        self.assertFalse(select.run(self.ctx, replay(FRAMES["first_selection"])))
        self.assertIn("竹荚鱼", self.state["buy_selection_deferred_goods"])
        self.move("before_scroll", "selection")
        self.swipe.assert_called_once_with(self.ctx, (690, 560), (690, 430), duration=600, delay=0)
        self.assertNotIn("竹荚鱼", {r[0] for r in FRAMES["long_scroll"]})
        settled = [replay(FRAMES["short_settled"], 2).reco_detail for _ in range(4)]
        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=settled):
            self.assertTrue(select.run(self.ctx, replay(FRAMES["short_scroll"], 2)))
        self.assertEqual(cargo.call_count, len(loads))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list],
                         [(805, 167), (813, 286), (804, 405), (804, 525), (813, 550), (804, 431)])
        self.assertEqual(self.state["selected_buy_goods_actual_load"], {**dict(list(LOTS.items())[:5]), "竹荚鱼": 55})
        self.assertEqual(self.state["selected_buy_goods"], list(LOTS)[:6])
        self.assertTrue(trade._manual_two_city_market_load_verified(self.state, {"used": 1096, "capacity": 1096}))
        self.assertFalse(trade._manual_two_city_market_load_verified(self.state, {"used": 1041, "capacity": 1096}))

    def test_existing_stride_for_selected_or_unrelated_rows(self):
        self.state.update(selected_buy_goods=["竹荚鱼"], buy_selection_deferred_goods=["竹荚鱼"])
        self.move("before_scroll", "selection")
        self.swipe.assert_called_once_with(self.ctx, (690, 560), (690, 210), duration=600, delay=0)
        self.swipe.reset_mock()
        self.state.update(selected_buy_goods=[], buy_selection_deferred_goods=["扇贝"])
        self.move("before_scroll", "selection")
        self.swipe.assert_called_once_with(self.ctx, (690, 560), (690, 210), duration=600, delay=0)
