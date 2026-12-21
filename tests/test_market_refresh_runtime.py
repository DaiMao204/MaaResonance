from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


class MarketRefreshRuntimeTest(unittest.TestCase):
    @staticmethod
    def plan(origin, destination, stamp=1200, source="live"):
        return {
            "mode": "auto", "start_city": origin, "target_city": destination,
            "start_book": 2, "target_book": 4,
            "start_bargain_percent": 20, "start_raise_percent": 20,
            "target_bargain_percent": 0, "target_raise_percent": 0,
            "market": {"source": source, "refresh_time": stamp, "interval": 600},
            "summary": {"legs": [
                {"buy_city": origin, "sell_city": destination, "goods": ["丝"]},
                {"buy_city": destination, "sell_city": origin, "goods": ["茶"]},
            ]},
        }

    def setUp(self):
        self.state = trade._manual_two_city_defaults()
        self.state.update(result=self.plan("甲", "乙"), auto_route_enabled=True, active_leg_index=0,
                          auto_route_params={"uid": "123", "priority_cities": ["甲"]}, current_city="甲")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.now = stack.enter_context(patch.object(trade.time, "time", return_value=1800))
        self.auto = stack.enter_context(patch.object(trade, "calculate_auto_two_city_trade"))
        self.manual = stack.enter_context(patch.object(trade, "calculate_manual_two_city_trade"))
        self.save = stack.enter_context(patch.object(trade, "save_manual_two_city_result"))
        self.log = stack.enter_context(patch.object(trade, "_append_user_log"))
        stack.enter_context(patch.object(trade, "_json_payload"))

    def test_stale_market_never_waits_or_overwrites_a_working_route(self):
        self.auto.return_value = self.plan("甲", "乙", source="cache")
        previous = self.state["result"]
        for step in range(3):
            self.now.return_value = 1800 + 60 * step
            self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
            self.assertIs(self.state["result"], previous)
            self.assertFalse(self.state.get("market_replan_failed"))
        self.assertEqual(self.auto.call_count, 3)
        path = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        prefix = "ManualTwoCityBusiness"
        fail = nodes[prefix + "BuyPageReady"]["on_error"]
        wait = prefix + "MarketWait"
        self.assertNotIn(wait, fail)
        self.assertNotIn(wait, nodes)

    def test_unavailable_feed_keeps_existing_leg_in_manual_and_auto(self):
        for auto in (True, False):
            with self.subTest(auto=auto):
                self.state["auto_route_enabled"] = auto
                self.state.pop("market_retry_after", None)
                fetch = self.auto if auto else self.manual
                fetch.side_effect = trade.TradeMarketUnavailable("offline")
                self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
                self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "乙")
                fetch.assert_called_once()
                self.save.assert_not_called()

    def test_empty_route_from_expired_feed_is_not_a_new_profit_verdict(self):
        from maa_resonance.logic import manual_trade, planner

        empty = planner.MarketData(buy_goods={}, sell_prices={}, tired={}, refresh_time=1200, interval=600)
        for plan, params in (
            (manual_trade.calculate_auto_two_city_trade, dict(departure_city="海角城")),
            (manual_trade.calculate_manual_two_city_trade, dict(start_city="海角城", target_city="汇流塔")),
        ):
            with self.subTest(plan=plan.__name__), patch.object(manual_trade, "load_trade_market_data", return_value=empty), \
                    patch.object(manual_trade, "plan_two_city_routes", return_value=[]):
                self.now.return_value = 1800
                with self.assertRaises(trade.TradeMarketUnavailable):
                    plan(**params, require_uid=True, allow_default_account=True)
                self.now.return_value = 1799
                with self.assertRaises(RuntimeError) as failure:
                    plan(**params, require_uid=True, allow_default_account=True)
                self.assertNotIsInstance(failure.exception, trade.TradeMarketUnavailable)

    def test_expiry_boundary_and_stale_cache_retry(self):
        self.now.return_value = 1799
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.auto.assert_not_called()
        self.now.return_value = 1800
        self.auto.return_value = self.plan("甲", "丙", source="cache")
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.assertEqual(self.auto.call_args.kwargs["departure_city"], "甲")
        self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "乙")
        self.now.return_value = 1859
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.auto.assert_called_once()
        self.now.return_value = 1860
        self.auto.return_value = self.plan("甲", "乙", stamp=1800)
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.assertEqual(self.auto.call_count, 2)
        self.assertNotIn("market_retry_after", self.state)

    def test_return_refresh_and_goods_rescan_preserve_route_and_books(self):
        self.state.update(active_leg_index=1, current_city="乙")
        self.manual.return_value = self.plan("甲", "乙", stamp=1800)
        self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "乙"))
        self.assertEqual(self.manual.call_args.kwargs["target_book"], 4)
        self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "甲")
        self.state.update(active_leg_index=0, current_city="甲")
        marker = trade._manual_two_city_leg_run_marker()
        self.state["buy_book_usage_by_leg"] = {marker: {"attempted": True, "used": 2}}
        self.assertTrue(trade._manual_two_city_recalculate_at_station("甲", reason="商品状态扫描"))
        self.assertEqual(self.manual.call_args.kwargs["start_book"], 2)
        self.assertEqual(trade._manual_two_city_buy_book_usage()["used"], 2)
        self.auto.assert_not_called()

    def test_auto_one_round_ends_after_return_sale(self):
        self.state.update(task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY, run_mode="one_round", current_city="乙")
        after_sell = trade.ManualTwoCityBusinessAfterSellAction()

        self.assertTrue(after_sell.run(None, None))
        self.assertEqual(self.state["active_leg_index"], 1)
        self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "甲")
        self.assertEqual(self.log.call_args.args[0], trade.AUTO_TWO_CITY_TASK_ENTRY)

        self.state["current_city"] = "甲"
        # After the last sale the pipeline follows on_error to the terminal action.
        self.assertFalse(after_sell.run(None, None))
        self.assertEqual(self.state["trade_phase"], "done")
        self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE)
        self.assertEqual(self.log.call_args.args[0], trade.AUTO_TWO_CITY_TASK_ENTRY)
        with patch.object(trade, "_fatigue_read_option_config_values", return_value={}):
            self.assertTrue(trade.ManualTwoCityBusinessDoneAction().run(None, None))
        self.auto.assert_not_called()
        self.manual.assert_not_called()

    def test_reverse_start_keeps_city_budgets_and_requires_both_sales(self):
        for auto in (False, True):
            with self.subTest(auto=auto):
                self.state.clear()
                self.state.update(trade._manual_two_city_defaults(), result=self.plan("甲", "乙"),
                                  auto_route_enabled=auto, run_mode="one_round", current_city="乙",
                                  task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY if auto else trade.MANUAL_TWO_CITY_TASK_ENTRY)
                transfer = trade.ManualTwoCityBusinessInitialTransferNeededAction()
                with patch.object(trade, "_ocr_texts", return_value=["乙"]):
                    self.assertFalse(transfer.run(None, None))
                self.assertEqual(self.state["active_leg_index"], 1)
                self.assertEqual(trade._manual_two_city_buy_bargain_percent({}), 0)
                self.state.update(trade_phase="sell", current_city="甲")
                after_sell = trade.ManualTwoCityBusinessAfterSellAction()
                self.assertTrue(after_sell.run(None, None))
                self.assertEqual(self.state["completed_rounds"], 0)
                self.assertEqual(self.state["active_leg_index"], 0)
                # A market tick at the other endpoint must not change the return destination.
                self.manual.return_value = self.plan("甲", "乙", stamp=1800)
                self.assertTrue(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
                self.auto.assert_not_called()
                self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "乙")
                self.assertEqual(trade._manual_two_city_buy_bargain_percent({}), 20)
                self.assertEqual(self.manual.call_args.kwargs["start_book"], 2)
                self.state.update(trade_phase="sell", current_city="乙")
                self.assertFalse(after_sell.run(None, None))
                self.assertTrue(trade.ManualTwoCityBusinessDoneAction().run(None, None))

    def test_continuous_reverse_start_counts_only_a_full_round(self):
        self.state.update(current_city="乙", round_legs_completed=0, active_leg_index=1,
                          run_mode="until_fatigue_exhausted")
        self.auto.return_value = self.plan("乙", "丙", stamp=1800)
        after_sell = trade.ManualTwoCityBusinessAfterSellAction()
        for city, rounds in (("甲", 0), ("乙", 1), ("丙", 1)):
            self.state.update(trade_phase="sell", current_city=city)
            self.assertTrue(after_sell.run(None, None))
            self.assertEqual(self.state["completed_rounds"], rounds)
            self.assertEqual(self.auto.call_count, rounds)
        self.assertEqual(self.auto.call_args.kwargs["departure_city"], "乙")

    def test_continuous_round_starts_new_route_at_last_sale_city(self):
        self.state.update(active_leg_index=1, current_city="甲", run_mode="until_fatigue_exhausted")
        self.auto.return_value = self.plan("甲", "丙", stamp=1800)
        self.assertTrue(trade.ManualTwoCityBusinessAfterSellAction().run(None, None))
        self.assertEqual(self.auto.call_args.kwargs["departure_city"], "甲")
        self.assertEqual(self.auto.call_args.kwargs["priority_cities"], ["甲"])
        self.assertEqual(self.state["completed_rounds"], 1)
        self.assertEqual(self.state["active_leg_index"], 0)
        self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "丙")

    def test_individually_added_trade_tasks_keep_the_legacy_one_round_default(self):
        resources = Path(__file__).resolve().parents[1] / "assets" / "resource"
        mode = "ManualTwoCityRunMode"
        node = "ManualTwoCityBusinessSetRunMode"
        manual = json.loads((resources / "tasks/ManualTwoCityBusiness.json").read_text(encoding="utf-8"))
        auto = json.loads((resources / "tasks/AutoTwoCityBusiness.json").read_text(encoding="utf-8"))
        for task in (manual["task"][0], auto["task"][0]):
            with self.subTest(task=task["name"]):
                self.assertIn(mode, task["option"])
        option = manual["option"][mode]
        self.assertEqual(option["default_case"], "one_round")
        for case in option["cases"]:
            self.assertEqual(case["pipeline_override"][node]["custom_action_param"]["run_mode"], case["name"])
        self.assertEqual({case["name"] for case in option["cases"]}, {"one_round", "until_fatigue_exhausted"})
        pipeline = resources / "base/pipeline/business/trade/manual_two_city_business.json"
        params = json.loads(pipeline.read_text(encoding="utf-8"))[node]["action"]["param"]
        self.assertEqual(params["custom_action_param"]["run_mode"], option["default_case"])

    def test_manual_continuous_repeats_the_planned_pair_and_stops_at_fatigue(self):
        self.state.update(auto_route_enabled=False, active_leg_index=1, current_city="甲",
                          run_mode="until_fatigue_exhausted")
        self.manual.return_value = self.plan("甲", "乙", stamp=1800)
        self.assertTrue(trade.ManualTwoCityBusinessAfterSellAction().run(None, None))
        self.manual.assert_called_once()
        self.auto.assert_not_called()
        self.assertEqual(self.state["completed_rounds"], 1)
        self.assertEqual(trade._manual_two_city_active_leg()["sell_city"], "乙")
        trade.ManualTwoCityBusinessDepartFatiguePopupAction().run(None, None)
        self.assertEqual(self.state["trade_phase"], "done")
        self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED)

    def test_missing_execution_mode_and_saved_one_round(self):
        self.assertEqual(trade._manual_two_city_defaults()["run_mode"], "one_round")
        for missing in (None, "", "  ", "unrecognized", False, 0):
            with self.subTest(missing=missing):
                self.assertEqual(trade._manual_two_city_run_mode(missing), "one_round")
        self.state["run_mode"] = "one_round"
        self.assertFalse(trade._manual_two_city_until_fatigue_exhausted({}))
        self.assertFalse(trade._manual_two_city_until_fatigue_exhausted(self.state))
        for mode in ("until_fatigue_exhausted", "continuous", "跑到疲劳耗尽"):
            self.assertTrue(trade._manual_two_city_until_fatigue_exhausted({"run_mode": mode}))

    def test_missing_run_mode_stops_after_two_sales_without_planning_another_purchase(self):
        for auto in (False, True):
            with self.subTest(auto=auto):
                self.state.clear()
                self.state.update(trade._manual_two_city_defaults(), result=self.plan("甲", "乙"),
                                  auto_route_enabled=auto, active_leg_index=0, current_city="乙",
                                  task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY if auto else trade.MANUAL_TWO_CITY_TASK_ENTRY)
                self.state.pop("run_mode")
                after_sell = trade.ManualTwoCityBusinessAfterSellAction()
                self.assertTrue(after_sell.run(None, None))
                self.state.update(current_city="甲", trade_phase="sell")
                self.assertFalse(after_sell.run(None, None))
                self.assertEqual(self.state["round_legs_completed"], 2)
                self.assertEqual(self.state["trade_phase"], "done")
                self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE)
                self.auto.assert_not_called()
                self.manual.assert_not_called()

    def test_invalid_route_stops_before_applying_or_retrying(self):
        previous = self.state["result"]
        self.auto.return_value = self.plan("乙", "丙", stamp=1800)
        self.assertFalse(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.assertIs(self.state["result"], previous)
        self.save.assert_not_called()
        self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
        self.assertFalse(trade._manual_two_city_refresh_market_before_buy(self.state, "甲"))
        self.auto.assert_called_once()
