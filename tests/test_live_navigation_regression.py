from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from maa_resonance.logic import planner, profile_parser, trade_parser
from tests.test_trade_runtime_fix import trade
from tools.generate_city_unlock_pipeline import CITY_ORDER, PIPELINE_PATH, generate_pipeline


ROOT = Path(__file__).resolve().parents[1]
probe = sys.modules[trade.destination_map_vicinity_probe.__module__]


class LiveNavigationRegressionTest(unittest.TestCase):
    def test_selected_buy_cart_cannot_be_classified_as_a_sale(self):
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        buy = ["我要买", "我要卖", "预计买入", "买入总价（含税）", "砍价幅度", "全部取消"]
        sell = ["我要买", "我要卖", "预计卖出", "卖出总价（税后）", "抬价幅度", "全部取消"]
        for side, indicators, positive, negative in [
            ("Buy", trade.BUY_PAGE_READY_TEXTS, buy, sell),
            ("Sell", trade.SELL_PAGE_READY_TEXTS, sell, buy),
        ]:
            node = nodes[f"ManualTwoCityBusiness{side}PageReady"]
            self.assertEqual(node["recognition"]["param"]["expected"], indicators)
            self.assertTrue(trade._manual_two_city_texts_contain(positive, indicators))
            self.assertFalse(trade._manual_two_city_texts_contain(negative, indicators))
        with (
            patch.object(trade, "_ocr_texts", return_value=buy),
            patch.object(trade, "_manual_two_city_clear_top_all_sell_selection") as clear,
        ):
            self.assertFalse(trade.ManualTwoCityBusinessSellPageReadyAction().run(Mock(), Mock()))
            clear.assert_not_called()

    def test_empty_hold_stops_before_select_all_or_repeated_sell_recovery(self):
        state = {"trade_phase": "sell"}
        with (
            patch.object(trade, "_ocr_texts", return_value=["当前货舱中没有交易品", "预计卖出", "全部卖出"]),
            patch.object(trade, "_manual_two_city_state", return_value=state),
            patch.object(trade, "_append_user_log"),
            patch.object(trade, "_manual_two_city_clear_top_all_sell_selection") as clear,
        ):
            self.assertFalse(trade.ManualTwoCityBusinessSellPageReadyAction().run(Mock(), Mock()))
            clear.assert_not_called()
            self.assertTrue(state["market_replan_failed"])
            self.assertEqual(state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)

    def test_bridge_mackerel_ocr_alias_is_catalogue_scoped(self):
        match = trade_parser.match_trade_good
        self.assertEqual(match("竹英鱼", ["玄武岩", "竹荚鱼", "扇贝"]), "竹荚鱼")
        self.assertIsNone(match("竹英鱼", ["玄武岩", "扇贝"]))
        self.assertIsNone(match("竹英鱼干", ["竹荚鱼"]))
        self.assertEqual(match("竹英鱼", ["竹英鱼", "竹荚鱼"]), "竹英鱼")

    def test_prestige_threshold_rows_are_one_based_but_display_levels_start_at_zero(self):
        for value, level in [(0, 0), (499, 0), (500, 1), (950, 1), (1000, 2),
                             (23000, 19), (25000, 20), (60000, 20)]:
            with self.subTest(value=value):
                self.assertEqual(profile_parser.prestige_value_to_level(value, "塔图站"), level)
        self.assertEqual(profile_parser.prestige_values_to_levels({"淘金乐园": 950}), {"淘金乐园": 1})

    def test_level_zero_and_tatu_quotations(self):
        data = json.loads((ROOT / "resources/goods/ColumbaTradeData2026.json").read_text(encoding="utf8"))
        options = planner.RoutePlanOptions(prestige_by_city={"曼德矿场": 0})
        level = planner.get_prestige_config(data, "淘金乐园", options)
        self.assertEqual((level["level"], level["extraBuy"]), (0, 0))
        goods = {item["name"]: item for item in data["products"]}
        for name, price, quantity in [("全合成基础油", 5188, 5), ("石油", 1518, 20)]:
            self.assertEqual(goods[name]["buyPrices"]["塔图站"], price)
            self.assertEqual(goods[name]["buyLot"]["塔图站"], quantity)
        self.assertEqual(goods["全合成基础油"]["type"], "Special")
        self.assertEqual(goods["石油"]["sellPrices"]["淘金乐园"], 1791)

    def test_legacy_scan_needs_refresh_before_reusing_prestige(self):
        account = {"completed_parts": ["read_prestige"], "trade": {"prestige_by_city": {"塔图站": 2}}}
        state = {"account_identity_uid": "12345678", "account_identity_confirmed": True}
        with (
            patch.object(trade, "CITY_UNLOCK_TARGETS", []),
            patch.object(trade, "_manual_two_city_known_account_context",
                         return_value=(Path("unused"), account, "12345678", True)),
        ):
            status = trade._manual_two_city_smart_scan_status(state, "weekly")
        self.assertTrue(status["due"])
        self.assertEqual(status["reason"], "missing_prestige_values")

    def test_dispatch_hint_cannot_trigger_travel_recovery(self):
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        param = nodes["ManualTwoCityBusinessFightFormationReady"]["recognition"]["param"]
        text, region = param["all_of"]
        self.assertLess(sum(region["custom_recognition_param"]["region"][1::2]), 346)
        self.assertEqual(region["custom_recognition"], "travel_region_ocr")
        patterns = text["expected"]
        self.assertFalse(any(re.search(p, "委派队伍空闲") for p in patterns))
        self.assertTrue(any(re.search(p, "快速编队") for p in patterns))
        self.assertEqual(nodes["ManualTwoCityBusinessDestinationCityReadyByOcr"]["on_error"],
                         "ManualTwoCityBusinessTravelFailed")

    def test_every_manual_destination_has_a_scanner_and_uses_title_only_on_city_page(self):
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        node = nodes["ManualTwoCityBusinessReadCurrentCityOnCityPage"]
        param = node["recognition"]["param"]
        self.assertEqual(param["roi"], [142, 490, 490, 82])
        self.assertEqual(node["on_error"], "ManualTwoCityBusinessTradeEntryFailed")
        self.assertEqual({planner.normalize_city_name(city) for city in param["expected"]},
                         set(trade.CITY_UNLOCK_TARGETS))
        self.assertEqual([item["city"] for item in CITY_ORDER], list(trade.CITY_UNLOCK_TARGETS))
        self.assertEqual(json.loads(PIPELINE_PATH.read_text(encoding="utf8")), generate_pipeline())
        self.assertEqual(trade._verified_city_title(self.title(("七号自由港", .97))), "7号自由港")
        self.assertEqual(trade._verified_city_title(self.title(("淘金乐园", .98), ("隶属于曼德矿场", .96))),
                         "淘金乐园")

    def test_travel_to_existing_endpoint_costs_zero(self):
        with patch.object(trade, "_manual_two_city_endpoint_cities", return_value=("塔图站", "淘金乐园")):
            choice = trade._manual_two_city_choose_startup_travel_direction("曼德矿场", "塔图站")
            self.assertEqual((choice["direction"], choice["fatigue"]), ("return", 0))
            both = trade._manual_two_city_choose_startup_travel_direction("淘金乐园", "塔图站")
            self.assertEqual((both["direction"], both["fatigue"]), ("continue", 0))
            self.assertEqual(trade._manual_two_city_choose_initial_transfer_destination("塔图站")["fatigue"], 0)

    @staticmethod
    def title(*items):
        return SimpleNamespace(hit=True, all_results=[
            {"text": text, "score": score, "box": [190, 500, 160, 45]} for text, score in items
        ])

    def test_ambiguous_or_rejected_title_is_not_arrival(self):
        with (
            patch.object(trade, "_manual_two_city_screencap", return_value=object()),
            patch.object(trade, "_manual_two_city_ocr_detail_from_image") as read,
        ):
            read.return_value = self.title(("塔图站", .98), ("淘金乐园", .97))
            self.assertEqual(trade._arrival_city_from_title(Mock()), "")
            read.return_value = self.title(("ONEDERLAND", .98), ("淘金乐园", .47))
            self.assertEqual(trade._arrival_city_from_title(Mock()), "")

    def test_city_title_required_before_selling_after_journey(self):
        leg = {"buy_city": "塔图站", "sell_city": "淘金乐园"}
        for city, started, ok, phase in [("", True, False, "travel"), ("塔图站", True, False, "travel"),
                                         ("塔图站", False, True, "buy"), ("淘金乐园", True, True, "sell")]:
            state = {"trade_phase": "travel"}
            if started:
                state["travel_started_at"] = 1
            with (
                self.subTest(city=city, started=started),
                patch.object(trade, "_manual_two_city_state", return_value=state),
                patch.object(trade, "_manual_two_city_active_leg", return_value=leg),
                patch.object(trade, "_manual_two_city_legs", return_value=[leg]),
                patch.object(trade, "_manual_two_city_screencap", return_value=object()),
                patch.object(trade, "_manual_two_city_ocr_detail_from_image",
                             return_value=self.title((city, .98))) as read,
                patch.object(trade, "_ocr_texts", return_value=["访问地区", "淘金乐园"]),
                patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload"),
            ):
                self.assertEqual(trade.ManualTwoCityBusinessTravelArrivedAction().run(Mock(), Mock()), ok)
                self.assertEqual(state["trade_phase"], phase)
                self.assertEqual(read.call_args.kwargs["roi"], [142, 490, 490, 82])
                self.assertEqual("travel_started_at" in state, started and not ok)

    def test_both_probes_reacquire_frames_after_bounded_edge_pans(self):
        sparse = dict(location=None, candidates=[(166, 121), (24, 229)], candidate_types={},
                      fallback_candidates=[], source="local_numpy", local_candidate_count=2,
                      maa_candidate_count=2, maa_color_stats={})
        for locate in [probe.destination_map_coordinate_probe, probe.destination_map_vicinity_probe]:
            ctx = Mock()
            ctx.tasker.stopping = False
            ctx.run_recognition.return_value.filtered_results = [
                dict(text="图示", box=[340, 23, 82, 36], score=.998707),
            ]
            controller = ctx.tasker.controller
            controller.post_swipe.return_value.wait.return_value.succeeded = True
            with (
                self.subTest(probe=locate.__name__),
                patch.object(probe, "controller_screencap_image", return_value=np.zeros((4, 4, 3))) as capture,
                patch.object(probe, "close_daily_checkin_popup", return_value={}),
                patch.object(probe, "destination_panel_title_hit", return_value=False),
                patch.object(probe, "close_destination_detail_panel", return_value=False),
                patch.object(probe, "destination_detail_panel_hit", return_value=False),
                patch.object(probe, "destination_visible_text_probe", return_value={}),
                patch.object(probe, "map_station_candidates", return_value=sparse),
                patch.object(probe.time, "sleep"),
            ):
                result = locate(ctx, {"destination_city": "淘金乐园", "max_steps": 9})
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "locate_map_failed", result)
                self.assertEqual(capture.call_count, 3)
                self.assertEqual(controller.post_swipe.call_count, 2)
                self.assertEqual(result["attempts"][0]["edge_pan"], [510, 330])
                controller.post_click.assert_not_called()

    def test_sparse_recovery_rejects_unknown_screen_dialog_stop_and_reverse(self):
        ctx = Mock()
        for stop, panel, legend, previous in [(False, True, True, []), (True, False, True, []),
                                               (False, False, False, []), (False, False, True, [[-510, -330]])]:
            ctx.tasker.stopping = stop
            rows = [dict(text="图示", box=[340, 23, 82, 36], score=.998707)] if legend else []
            if panel:
                rows.append(dict(text="前往目的地", box=[1013, 623, 124, 32], score=.99))
            ctx.run_recognition.return_value.filtered_results = rows
            attempts = [{"step": 1, "edge_pan": p} for p in previous] + [{"step": 2}]
            with self.subTest(stop=stop, panel=panel, legend=legend, previous=previous):
                self.assertFalse(probe._recover_sparse_view(ctx, object(), [(290, 231), (706, 248)], attempts, 4))
        ctx.tasker.controller.post_swipe.assert_not_called()
