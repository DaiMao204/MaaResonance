import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from maa.resource import Resource
from tests.test_trade_runtime_fix import trade


RESOURCES = Path(__file__).resolve().parents[1] / "assets" / "resource"


class AutoTradeOptionsTest(unittest.TestCase):
    def test_selected_options_reach_planner_together(self):
        options = json.loads((RESOURCES / "tasks/AutoTwoCityBusiness.json").read_text(encoding="utf-8"))["option"]
        shared = json.loads((RESOURCES / "tasks/ManualTwoCityBusiness.json").read_text(encoding="utf-8"))["option"]
        options.update(shared)
        priority_node = "AutoTwoCityBusinessSetPriorityCities"
        exclude_node = "AutoTwoCityBusinessSetExcludeCities"
        planner_node = "AutoTwoCityBusinessSetPlannerParams"
        transfer_node = "ManualTwoCityBusinessSetBuyOnTransfer"
        wulinyuan_node = "ManualTwoCityBusinessSetWulinyuanEnabled"
        excluded = ["7号自由港", "修格里城"]
        for enabled, books, preference in ((False, 0, "total"), (True, 2, "jiaozi")):
            with self.subTest(enabled=enabled, books=books, preference=preference):
                resource = Resource()
                self.assertTrue(resource.post_bundle(RESOURCES / "base").wait().succeeded)

                def select(key, name):
                    case = next(c for c in options[key]["cases"] if c["name"] == name)
                    self.assertTrue(resource.override_pipeline(case["pipeline_override"]))

                select("AutoTwoCityPriorityCity2", "黑月游乐城")
                select("AutoTwoCityPriorityCity1", "贡露城")
                for city in excluded:
                    select("AutoTwoCityExcludeCities", city)
                book_option = options["AutoTwoCityPlannerParams"]
                self.assertEqual(book_option["inputs"][0]["pipeline_type"], "int")
                raw = json.dumps(book_option["pipeline_override"]).replace('"{max_restock}"', str(books))
                self.assertTrue(resource.override_pipeline(json.loads(raw)))
                select("ManualTwoCityBuyOnTransfer", "Yes" if enabled else "No")
                select("ManualTwoCityWulinyuanEnabled", "Yes" if enabled else "No")
                select("AutoTwoCityWulinyuanPriority", preference)

                state = trade._manual_two_city_defaults()
                with (
                    patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                    patch.object(trade, "calculate_auto_two_city_trade", return_value={}) as planner,
                    patch.object(trade, "save_manual_two_city_result"),
                    patch.object(trade, "_append_user_log"),
                    patch.object(trade, "_json_payload"),
                ):
                    for node in (priority_node, exclude_node, planner_node, transfer_node, wulinyuan_node):
                        params = resource.get_node_data(node)["action"]["param"]["custom_action_param"]
                        argv = SimpleNamespace(node_name=node, custom_action_param=json.dumps(params))
                        self.assertTrue(trade.ManualTwoCityBusinessConfigAction().run(resource, argv))
                    self.assertTrue(trade.AutoTwoCityBusinessCalculateAction().run(resource, SimpleNamespace()))
                    planner.assert_called_once()
                    self.assertIs(state["buy_on_transfer"], enabled)
                    self.assertIs(trade._manual_two_city_transfer_purchase_allowed(state, "汇流塔"), enabled)
                    for city in excluded:
                        self.assertFalse(trade._manual_two_city_transfer_purchase_allowed(state, city))
                    actual = planner.call_args.kwargs
                    expected = {
                        "priority_cities": ["贡露城", "黑月游乐城"],
                        "exclude_cities": excluded + ([] if enabled else ["武林源"]),
                        "max_restock": books,
                        "wulinyuan_enabled": enabled,
                        "wulinyuan_priority": preference,
                    }
                    for key, value in expected.items():
                        self.assertEqual(actual[key], value, key)
                        self.assertEqual(state["auto_route_params"][key], value, key)

    def test_legacy_explicit_action_params_still_work_without_attached_values(self):
        state = trade._manual_two_city_defaults()
        legacy = {"priority_cities": ["贡露城"], "max_restock": 0, "wulinyuan_priority": "tiemeng"}
        with patch.object(trade, "_MANUAL_TWO_CITY_STATE", state), patch.object(trade, "_json_payload"):
            self.assertTrue(trade.ManualTwoCityBusinessConfigAction().run(
                None, SimpleNamespace(custom_action_param=json.dumps(legacy))
            ))
        self.assertEqual({key: state[key] for key in legacy}, legacy)

    def test_missing_or_partial_planner_options_stop_before_using_default_books(self):
        node = "AutoTwoCityBusinessSetPlannerParams"
        pipeline = RESOURCES / "base/pipeline/business/trade/manual_two_city_business.json"
        params = json.loads(pipeline.read_text(encoding="utf-8"))[node]["action"]["param"]["custom_action_param"]
        argv = SimpleNamespace(node_name=node, custom_action_param=params)
        for result in (RuntimeError("node lookup failed"), None, {}, {"attach": {"wulinyuan_priority": "total"}}):
            ctx = SimpleNamespace(get_node_data=Mock(side_effect=[result]))
            with self.subTest(result=result), patch.object(trade, "_append_user_log"), patch.object(trade, "_manual_two_city_state") as state:
                self.assertFalse(trade.ManualTwoCityBusinessConfigAction().run(ctx, argv))
                state.assert_not_called()
