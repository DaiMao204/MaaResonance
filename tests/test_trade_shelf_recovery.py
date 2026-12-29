"""Reproduce shelf drift, noisy titles and missing rows with PC and MuMu OCR from build 114."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from tests.test_trade_goods_identity import replay
from tests.test_trade_runtime_fix import trade


# Keys give the controller and raw log line. No account data or live prices.
SHELF = json.loads(Path(__file__).with_name("fixtures").joinpath("trade_shelf114.json").read_text("utf8"))
BRIDGE = {"象拔蚌": 54, "索具": 76, "水泥": 176, "竹荚鱼": 107, "陨铁矿": 101, "扇贝": 161}


class ShelfRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_manual_two_city_update_product_status"))
        self.enterContext(patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]))
        self.enterContext(patch.object(trade, "_manual_two_city_product_locked_after_click", return_value=(False, [])))
        self.clear = self.enterContext(patch.object(trade, "_manual_two_city_clear_top_all_buy_selection",
                                                   return_value=(True, [])))
        self.reread = Mock(return_value=None)
        self.swipe = self.enterContext(patch.object(trade, "_manual_two_city_swipe"))
        self.return_frames = self.enterContext(patch.object(trade, "_manual_two_city_product_scan_visible_snapshot"))
        self.enterContext(patch.object(trade, "_manual_two_city_click", side_effect=self.tap))
        self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                                       side_effect=lambda *_a, **_kw: (dict(self.cargo), [], [])))
        self.select = trade.ManualTwoCityBusinessSelectBuyGoodsAction()
        self.resume = trade.ManualTwoCityBusinessResumeBuyPriorityScanAction()

    def configure(self, lots=BRIDGE, city="远星大桥", capacity=1096, mode="live"):
        self.state.clear()
        self.state.update(result={"market": {"source": mode}}, buy_selection_had_cargo=True,
                          auto_route_enabled=mode == "live")
        self.leg = dict(buy_city=city, sell_city="维蒂林场", goods=list(lots), restock=0,
                        goods_detail=[dict(name=k, num=v) for k, v in lots.items()],
                        purchase_candidates=[dict(name=k, base_lot=v, single_profit=2) for k, v in lots.items()])
        self.enterContext(patch.object(trade, "_manual_two_city_active_leg", return_value=self.leg))
        self.enterContext(patch.object(trade, "_manual_two_city_set_active_leg_by_visible_goods", return_value=self.leg))
        # The recorded titles omit the return trip. Play simulated observations in time order.
        indices = trade._known_buy_goods_for_city(city)[3::-1]
        self.return_frames.side_effect = [
            {"signature": [name], "visible_goods": [name], "top_title": name} for name in indices
        ] * 2
        self.lots = lots
        self.taps = []
        self.cargo = {"used": 1, "capacity": capacity}

    def tap(self, _ctx, point, *_args):
        self.taps.append(point)
        self.cargo["used"] = min(self.cargo["capacity"], self.cargo["used"] + list(self.lots.values())[len(self.taps)-1])

    def scan(self, index, rows, settled=None):
        initial = SHELF[rows] if isinstance(rows, str) else rows

        def read(ctx, node, *args, **kwargs):
            if not node.startswith("ManualTwoCityBusinessSelectBuyGoodsPageStable"):
                return self.reread(ctx, node, *args, **kwargs)
            # Unless a later frame is specified, the shelf stays still.
            detail = replay(SHELF[settled] if settled else initial, index).reco_detail
            detail.reco_id = 988
            return detail

        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=read):
            return self.select.run(None, replay(initial, index))

    def test_pc_drift_while_higher_margin_goods_wait_and_cart_is_not_full(self):
        self.configure()
        self.reread.return_value = replay(SHELF["pc7723"]).reco_detail
        self.reread.return_value.reco_id = 987
        for index, key in enumerate(("pc6829", "pc7404", "pc7754", "pc7922"), 1):
            self.assertFalse(self.scan(index, key, settled="pc7723" if index == 2 else None))
        self.assertTrue(self.resume.run(None, None))
        self.assertFalse(self.scan(1, "pc8137"))
        self.assertTrue(self.scan(2, "pc7723"))
        self.assertEqual(self.cargo["used"], 676)
        self.assertEqual(self.state["selected_buy_goods_actual_load"], BRIDGE)
        self.assertEqual(self.state["selected_buy_goods"], list(BRIDGE))
        self.assertEqual(self.taps, [(805, 167), (813, 286), (813, 316), (804, 645), (804, 405), (813, 196)])
        self.clear.assert_called_once()
        self.reread.assert_called_once()
        rows = [c.kwargs["data"] for c in self.log.call_args_list if c.kwargs.get("event") == "manual_two_city_buy_good_click"]
        self.assertEqual([r["good"] for r in rows], list(BRIDGE))
        self.assertEqual(rows[2]["reco_id"], 988)
        self.assertTrue(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))

    def test_missing_whole_row_is_not_resolved_by_clicks_on_the_first_return_page(self):
        self.configure()
        for index, key in enumerate(("pc6829", "pc7404", "pc7754", "pc7922"), 1):
            self.assertFalse(self.scan(index, [r for r in SHELF[key] if r[0] != ".扇贝"]))
        self.assertTrue(self.resume.run(None, None))
        self.assertFalse(self.scan(1, "pc8137"))
        self.assertEqual(self.cargo["used"], 515)
        self.assertFalse(trade._manual_two_city_market_load_verified(self.state, self.cargo))
        self.assertTrue(self.scan(2, "pc7723"))
        self.assertTrue(trade._manual_two_city_market_load_verified(self.state, self.cargo))
        self.reread.assert_not_called()

    def test_mumu_silent_high_priority_row_and_weak_dotted_lower_row_with_cached_market(self):
        self.configure({"火腿": 160, "香水": 264, "白兰地": 304}, "贡露城", 1170, "cache")
        broken = deepcopy([r for r in SHELF["adb7328"] if r[0] != "火腿"])
        perfume = next(r for r in broken if r[0] == "香水")
        perfume[0], perfume[2] = "香水·", .51
        self.reread.return_value = replay(broken).reco_detail
        for index, frame in enumerate((broken, "adb8218", [], []), 1):
            self.assertFalse(self.scan(index, frame))
        self.assertEqual(self.taps, [])
        self.assertTrue(self.resume.run(None, None))
        self.assertFalse(self.scan(1, "adb7328"))
        self.assertTrue(self.scan(2, "adb8218"))
        self.assertEqual(self.taps, [(814, 406), (814, 645), (806, 357)])
        self.assertEqual(self.cargo["used"], 729)
        self.clear.assert_called_once()

    def test_failed_refresh_does_not_click_old_positions_and_retries_are_bounded(self):
        self.configure({"水泥": 176, "扇贝": 161})
        for attempt in range(2):
            for index, frame in enumerate(([], "pc7404", [], []), 1):
                self.assertFalse(self.scan(index, frame))
            self.assertEqual(self.resume.run(None, None), attempt == 0)
        self.assertFalse(self.taps)
        self.assertEqual(self.swipe.call_count, 3)
        self.assertEqual(self.reread.call_count, 2)
        self.assertFalse(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))

    def test_unread_target_is_neither_an_exclusion_nor_a_purchase(self):
        self.configure({"象拔蚌": 54, "扇贝": 161})
        for attempt in range(2):
            for index, frame in enumerate(("pc6829", [], [], []), 1):
                self.assertFalse(self.scan(index, frame))
            self.assertEqual(self.resume.run(None, None), attempt == 0)
        self.assertEqual(self.state["selected_buy_goods"], ["象拔蚌"])
        self.assertFalse(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))
        self.assertEqual(self.taps, [(805, 167)])
        self.clear.assert_called_once()

    def test_full_cart_and_explicit_locks_still_do_not_trigger_extra_scans(self):
        self.configure(capacity=55)
        self.assertTrue(self.scan(1, "pc6829"))
        self.assertTrue(trade._manual_two_city_market_load_verified(self.state, self.cargo))
        self.assertEqual(self.taps, [(805, 167)])
        self.configure({"象拔蚌": 54, "陨铁矿": 101})
        with patch.object(trade, "trade_good_row_locked", side_effect=[False, True]):
            self.assertTrue(self.scan(1, "pc6829"))
        self.assertTrue(trade._manual_two_city_market_load_verified(self.state, self.cargo))
        self.assertEqual(self.taps, [(805, 167)])
        self.reread.assert_not_called()
        self.swipe.assert_not_called()

    def test_two_different_missing_pages_keep_priority_and_allow_further_progress(self):
        self.configure({"水泥": 176, "象拔蚌": 54, "扇贝": 161, "竹荚鱼": 107})
        for _ in range(2):
            for index, frame in enumerate(("pc6829", "pc7723", "pc7754", "pc7922"), 1):
                self.assertFalse(self.scan(index, frame))
            self.assertTrue(self.resume.run(None, None))
        self.assertTrue(self.scan(1, "pc8137"))
        self.assertEqual(self.taps, [(813, 316), (805, 167), (813, 196), (804, 645)])
        self.assertEqual(self.swipe.call_count, 6)
        self.clear.assert_called_once()

    def test_refresh_cannot_authorize_short_fragments_or_duplicate_rows(self):
        self.configure({"胡桃木": 50}, "维蒂林场")
        weak = [["·胡桃木", [780, 210, 51, 20], .65]]
        walnut = ["胡桃木", [746, 186, 51, 22], .999]
        for conflict in ([["黑", [729, 186, 17, 22], .63], walnut, ["座钟", [797, 186, 34, 22], .68]],
                         [walnut, ["胡桃木", [780, 410, 51, 22], .97]], weak):
            self.reread.return_value = replay(conflict).reco_detail
            self.assertFalse(self.scan(1, weak))
            self.assertFalse(self.taps)
        self.assertEqual(self.reread.call_count, 3)

    def test_retry_budget_does_not_leak_between_carts_or_bypass_failed_cargo_check(self):
        self.configure({"火腿": 160}, "贡露城", 1170, "cache")
        for _ in range(2):
            for index in range(1, 5):
                self.assertFalse(self.scan(index, []))
            self.assertTrue(self.resume.run(None, None))
            self.assertTrue(self.scan(1, "adb7328"))
            self.cargo["used"] = 1
        self.assertEqual(self.clear.call_count, 2)
        self.assertEqual(self.taps, [(814, 406)] * 2)
        self.assertFalse(trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None))

    def test_plain_cart_whole_row_miss_reuses_book_and_existing_clicks(self):
        self.configure({"象拔蚌": 54, "扇贝": 161})
        self.state["buy_selection_had_cargo"] = False
        self.leg["restock"] = 1
        key = trade._manual_two_city_leg_run_marker(self.state, self.leg)
        usage = {key: {"used": 1, "requested": 1, "attempted": True}}
        self.state["buy_book_usage_by_leg"] = deepcopy(usage)
        plan = deepcopy(self.leg)
        for index, frame in enumerate(("pc6829", [], [], []), 1):
            self.assertFalse(self.scan(index, frame))
        self.assertTrue(self.resume.run(None, None))
        self.assertFalse(self.scan(1, "pc8137"))
        self.assertTrue(self.scan(2, "pc7723"))
        self.assertEqual(self.taps, [(805, 167), (813, 196)])
        self.assertEqual(self.state["buy_book_usage_by_leg"], usage)
        self.assertEqual(self.leg, plan)
        self.clear.assert_not_called()
        self.reread.assert_not_called()

    def test_refreshed_title_still_requires_confirmation_after_click(self):
        self.configure({"扇贝": 161})
        self.reread.return_value = replay(SHELF["pc7723"]).reco_detail
        with patch.object(trade, "_manual_two_city_product_locked_after_click", return_value=(None, ["水泥"])):
            self.assertFalse(self.scan(1, "pc7404"))
        self.assertEqual(self.taps, [(813, 196)])
        self.assertTrue(self.state["market_replan_failed"])
        self.assertFalse(self.state["selected_buy_goods"])
        self.assertFalse(trade.ManualTwoCityBusinessBuyGoodsMissingAction().run(None, None))
