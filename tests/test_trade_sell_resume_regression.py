from __future__ import annotations

import ast
import json
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from maa_resonance.logic.numeric_ocr import normalize_number, parse_amount, unique_value
from maa_resonance.logic.trade_cart import cleanup_cargo_signature
from maa_resonance.logic.trade_parser import exchange_tax_rate, trade_amount, verified_exchange_entries


SOURCE = Path(__file__).resolve().parents[1] / "agent" / "profile_prestige_action.py"


def _load_trade_actions(state: dict) -> dict:
    """Run the production state transitions without importing Maa or opening a game."""
    names = {
        "_manual_two_city_active_leg",
        "_manual_two_city_legs",
        "_manual_two_city_detect_current_city",
        "_manual_two_city_exchange_city",
        "_manual_two_city_trade_amount",
        "_manual_two_city_sell_wallet",
        "_manual_two_city_set_active_leg_by_city",
        "_manual_two_city_next_leg_index",
        "_int_param",
        "_manual_two_city_next_leg_after_current",
        "_manual_two_city_run_mode",
        "_manual_two_city_until_fatigue_exhausted",
        "_manual_two_city_leg_run_marker",
        "_manual_two_city_buy_book_usage",
        "_manual_two_city_clear_existing_cargo_limit",
        "_manual_two_city_clear_buy_selection_state",
        "_manual_two_city_texts_contain",
        "_manual_two_city_refresh_market_before_buy",
        "_manual_two_city_opening_transfer_allowed",
        "_manual_two_city_market_current",
        "_manual_two_city_check_destination",
        "_manual_two_city_trade_side",
        "_manual_two_city_destination_status",
        "_manual_two_city_destination_profile",
        "_manual_two_city_recalculate_at_station",
        "_manual_two_city_calculate_params_from_state",
        "_manual_two_city_current_task_entry",
        "_manual_two_city_log_label",
        "_manual_two_city_endpoint_cities",
        "ManualTwoCityBusinessAfterDrinkReturnCityAction",
        "ManualTwoCityBusinessCurrentCityReadyAction",
        "ManualTwoCityBusinessAfterSellAction",
        "ManualTwoCityBusinessBuyPageReadyAction",
    }
    constants = {
        "MANUAL_TWO_CITY_TASK_ENTRY",
        "AUTO_TWO_CITY_TASK_ENTRY",
        "MANUAL_TWO_CITY_TERMINAL_FAILED",
        "MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND",
        "MANUAL_TWO_CITY_RUN_MODE_UNTIL_FATIGUE_EXHAUSTED",
        "MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE",
        "TRADE_SWITCH_TO_BUY_ROI",
        "TRADE_SWITCH_TO_BUY_TARGET",
        "BUY_BOOK_MENU_TEXTS",
        "BUY_BOOK_POPUP_TEXTS",
        "PRE_BUY_CLEANUP_WARN_RATIO",
    }
    tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"), filename=str(SOURCE))
    namespace = {
        "CustomAction": object,
        "parse_amount": parse_amount,
        "normalize_number": normalize_number,
        "unique_value": unique_value,
        "verified_exchange_entries": verified_exchange_entries,
        "cleanup_cargo_signature": cleanup_cargo_signature,
        "trade_amount": trade_amount,
        "exchange_tax_rate": exchange_tax_rate,
        "_manual_two_city_state": lambda: state,
        "time": time,
        "traceback": traceback,
        "_trade_wulinyuan_enabled": lambda state: True,
        "calculate_manual_two_city_trade": lambda **params: state["result"],
        "save_manual_two_city_result": Mock(),
        "_trade_market_log_suffix": lambda result: "",
        "_argv_param": lambda argv: argv.params,
        "_ocr_texts": lambda argv: argv.texts,
        "_verified_city_title": lambda detail: detail,
        "_ocr_entries": lambda argv: [],
        "_ocr_entries_from_detail": lambda *args, **kw: [],
        "clean_text": lambda text: str(text).strip(),
        "normalize_city_name": lambda city: str(city).strip(),
        "load_city_names": lambda: ["岚心城", "海角城"],
        "_all_buy_goods_by_city": lambda: {},
        "_append_user_log": Mock(),
        "_json_payload": Mock(),
        "_manual_two_city_click_ocr_text": Mock(return_value=(True, ["我要买"])),
        "_manual_two_city_read_buy_page_cargo_load": Mock(
            return_value=({"used": 29, "capacity": 1300, "ratio": 29 / 1300}, [], False)
        ),
    }
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in constants:
                    namespace[target.id] = ast.literal_eval(node.value)
                    found.add(target.id)
    missing = (names | constants) - found
    if missing:
        raise AssertionError(f"Production trade definitions missing: {sorted(missing)}")
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


class TradeSellResumeRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.legs = [
            {"buy_city": "岚心城", "sell_city": "海角城", "restock": 3, "goods": ["岚心锦服"]},
            {"buy_city": "海角城", "sell_city": "岚心城", "restock": 3, "goods": ["珍珠"]},
        ]
        self.old_marker = "1|0|岚心城|海角城"
        self.old_usage = {"marker": self.old_marker, "attempted": True, "requested": 3, "used": 3}
        self.state = {
            "result": {
                "start_city": "岚心城", "target_city": "海角城", "summary": {"legs": self.legs},
                "market": {"source": "live", "refresh_time": int(time.time()), "interval": 600},
            },
            "run_mode": "until_fatigue_exhausted",
            "completed_rounds": 1,
            "active_leg_index": 1,
            "trade_phase": "sell",
            "drink_resume_phase": "sell",
            "current_city": "岚心城",
            "buy_book_usage_by_leg": {self.old_marker: dict(self.old_usage)},
        }
        self.trade = _load_trade_actions(self.state)

    def _action(self, name: str, city: str = "", source: str = "main_map") -> bool:
        argv = SimpleNamespace(params={"source": source}, texts=["访问城市", city] if city else [], reco_detail=city)
        return self.trade[name]().run(None, argv)

    def _resume_sell(self, city: str, source: str = "main_map") -> None:
        self.assertTrue(self._action("ManualTwoCityBusinessAfterDrinkReturnCityAction"))
        self.assertTrue(self._action("ManualTwoCityBusinessCurrentCityReadyAction", city, source))

    def _open_buy_page(self, city: str) -> None:
        self.assertTrue(self._action("ManualTwoCityBusinessBuyPageReadyAction", city))

    def _cleanup_receipt(self) -> None:
        preview = {"side": "sell", "dispatched": True, "total": 650000}
        self.state.update(
            pre_buy_cleanup_city="岚心城", pre_buy_cleanup_preview=preview,
            last_sell_settlement={"side": "sell", "preview": preview, "total": 650000},
        )

    def test_sell_resume_keeps_unsold_leg_at_destination(self) -> None:
        for leg_index in (0, 1):
            for source in ("main_map", "city_page"):
                with self.subTest(leg_index=leg_index, source=source):
                    self.state.update(active_leg_index=leg_index, trade_phase="sell")
                    destination = self.legs[leg_index]["sell_city"]
                    self._resume_sell(destination, source)
                    self.assertEqual(self.state["active_leg_index"], leg_index)
                    self.assertEqual(self.state["trade_phase"], "sell")
                    self.assertEqual(self.state["current_city"], destination)
                    self.assertEqual(self.state["completed_rounds"], 1)

    def test_last_sell_advances_round_and_does_not_reuse_previous_buy_books(self) -> None:
        self._resume_sell("岚心城")
        self.assertTrue(self._action("ManualTwoCityBusinessAfterSellAction"))
        self._open_buy_page("岚心城")

        self.assertEqual(self.state["completed_rounds"], 2)
        self.assertEqual(self.state["active_leg_index"], 0)
        self.assertEqual(self.state["trade_phase"], "buy")
        self.assertEqual(self.trade["_manual_two_city_leg_run_marker"](), "2|0|岚心城|海角城")
        self.assertEqual(self.trade["_manual_two_city_buy_book_usage"](), {})
        self.assertEqual(self.state["buy_book_usage_by_leg"][self.old_marker], self.old_usage)

    def test_first_sell_advances_to_return_leg_without_advancing_round(self) -> None:
        self.state["active_leg_index"] = 0
        self._resume_sell("海角城")
        self.assertTrue(self._action("ManualTwoCityBusinessAfterSellAction"))
        self._open_buy_page("海角城")

        self.assertEqual(self.state["completed_rounds"], 1)
        self.assertEqual(self.state["active_leg_index"], 1)
        self.assertEqual(self.state["trade_phase"], "buy")
        self.assertEqual(self.trade["_manual_two_city_leg_run_marker"](), "1|1|海角城|岚心城")

    def test_pre_buy_cleanup_keeps_current_buy_leg_and_book_usage(self) -> None:
        self.state.update(active_leg_index=0, pre_buy_cleanup=True)
        self._resume_sell("岚心城")
        self.assertEqual(self.state["active_leg_index"], 0)
        self._cleanup_receipt()
        self.assertTrue(self._action("ManualTwoCityBusinessAfterSellAction"))
        self._open_buy_page("岚心城")

        self.assertEqual(self.state["completed_rounds"], 1)
        self.assertEqual(self.state["active_leg_index"], 0)
        self.assertEqual(self.state["trade_phase"], "buy")
        self.assertNotIn("pre_buy_cleanup", self.state)
        self.assertEqual(self.trade["_manual_two_city_leg_run_marker"](), self.old_marker)
        self.assertEqual(self.trade["_manual_two_city_buy_book_usage"](), self.old_usage)
        self.trade["_manual_two_city_click_ocr_text"].assert_not_called()

    def test_exchange_menu_uses_stable_press_then_checks_tab_and_bounds_the_retry(self) -> None:
        path = SOURCE.parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        prefix = "ManualTwoCityBusiness"
        for tab, label in (("BuyPage", "我要买"), ("SellPage", "我要卖")):
            first = prefix + "Open" + tab
            retry = first + "Retry"
            ready = prefix + tab + "Ready"
            self.assertEqual(nodes[first]["next"], [ready, retry])
            self.assertEqual(nodes[retry]["next"], ready)
            for name in (first, retry):
                node = nodes[name]
                self.assertEqual(node["recognition"]["param"]["expected"], label)
                self.assertEqual(node["action"]["param"]["custom_action"], "guarded_click")
                self.assertLessEqual(node["timeout"], 4000)
                self.assertEqual(node["on_error"], prefix + "RecoverTo" + tab)

    def test_pc_sell_all_press_waits_for_cancel_label_before_dispatch(self) -> None:
        path = SOURCE.parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        prefix = "ManualTwoCityBusiness"
        for tap, fallback in (("TapSellAllButton", "TapSellAllRetry001"), ("TapSellAllRetry001", "SellGoodsMissing")):
            node = nodes[prefix + tap]
            self.assertEqual(node["action"]["param"]["custom_action"], "guarded_click")
            self.assertIn("全部卖出", node["recognition"]["param"]["expected"])
            self.assertEqual(node["next"], [prefix + "SellSelectionReady", prefix + fallback])
        self.assertIn(prefix + "RecoverToSellPage", nodes[prefix + "SellGoodsMissing"]["on_error"])

    def test_cleanup_settlement_exits_to_exchange_menu_without_tapping_sell_tab(self) -> None:
        self.state.update(pre_buy_cleanup=True, active_leg_index=0, current_city="岚心城")
        self._cleanup_receipt()
        self.trade["_manual_two_city_click_ocr_text"].side_effect = AssertionError("not on sell tab")
        self.assertTrue(self._action("ManualTwoCityBusinessAfterSellAction"))
        path = SOURCE.parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        nodes = json.loads(path.read_text(encoding="utf8"))
        dispatch = nodes["ManualTwoCityBusinessAfterSell"]["next"]
        self.assertEqual(dispatch[:3], ["ManualTwoCityBusinessBuyPageReady",
                                       "ManualTwoCityBusinessCloseSellPageForNextLeg",
                                       "ManualTwoCityBusinessOpenBuyPage"])
        param = nodes[dispatch[2]]["recognition"]["param"]
        self.assertEqual(param["expected"], "我要买")
        x, y, w, h = param["roi"]
        self.assertTrue(x <= 810 < x + w and y <= 324 < y + h)
        self.assertEqual((self.state["active_leg_index"], self.state["trade_phase"]), (0, "buy"))

    def test_buy_and_startup_select_the_leg_that_buys_in_current_city(self) -> None:
        for phase in ("buy", ""):
            for expected_index in (0, 1):
                with self.subTest(phase=phase, expected_index=expected_index):
                    self.state.update(active_leg_index=1 - expected_index, trade_phase=phase)
                    self.state.pop("drink_resume_phase", None)
                    city = self.legs[expected_index]["buy_city"]
                    self.assertTrue(self._action("ManualTwoCityBusinessCurrentCityReadyAction", city))
                    self.assertEqual(self.state["active_leg_index"], expected_index)
                    self.assertEqual(self.state["current_city"], city)
                    self.assertEqual(self.state["completed_rounds"], 1)


if __name__ == "__main__":
    unittest.main()
