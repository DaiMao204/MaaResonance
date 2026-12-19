"""An itemized buy must not require more cargo than its entire order."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


PC_CART = {
    "白蜡木": 126, "精钢伐木斧": 110, "烟熏橡木": 100, "树脂复合木板": 6,
    "精密木构件": 152, "优质松木": 176, "树脂": 152, "松香": 226,
}


def order(planned, actual, capacity, initial=0):
    leg = {
        "buy_city": "维蒂林场", "sell_city": "云岫桥基地", "goods": list(planned),
        "goods_detail": [{"name": k, "num": v} for k, v in planned.items()],
        "purchase_candidates": [
            {"name": k, "buy_price": 80, "single_profit": 5, "buy_tax_rate": .05}
            for k in planned
        ],
    }
    return {
        "trade_phase": "buy", "current_city": leg["buy_city"],
        "result": {"summary": {"legs": [leg]}},
        "selected_buy_goods": list(actual),
        "selected_buy_goods_actual_load": dict(actual),
        "buy_selection_initial_cargo_load": {"capacity": capacity, "used": initial},
        "buy_selection_last_cargo_load": {"capacity": capacity, "used": initial + sum(actual.values())},
    }


class CompleteCartTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade.time, "sleep"))

    def confirm(self, state, *reads):
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", state))
        with patch.object(
            trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
            side_effect=[(r, [], []) for r in reads],
        ) as probe:
            result = trade.ManualTwoCityBusinessConfirmBuySelectionAction().run(None, None)
            self.assertEqual(probe.call_count, len(reads))
            return result

    def test_itemized_exact_target_below_full_train(self):
        for capacity, initial, target in (
            (1096, 0, 1048), (1170, 0, 1112), (1170, 50, 1080),
            (1000, 0, 949), (1000, 0, 950), (1000, 0, 979), (1000, 0, 980),
        ):
            with self.subTest(capacity=capacity, initial=initial, target=target):
                planned = dict(PC_CART, 松香=target - 822)
                state = order(planned, planned, capacity, initial)
                cart = state["buy_selection_last_cargo_load"]
                self.assertTrue(self.confirm(state, cart))
                self.assertEqual(state["buy_selection_verified_cargo_load"], cart)
                self.assertEqual(state["buy_selection_rechecked_plan"]["goods"], planned)

    def test_changed_stock_needs_a_second_cart_read_and_preserves_plan(self):
        for capacity, target in ((1096, 1048), (1170, 1128)):
            for change in (-20, -1, 1, 8):
                for after in ("same", "different", "missing", "capacity"):
                    with self.subTest(capacity=capacity, change=change, after=after):
                        planned = dict(PC_CART, 松香=target - 822)
                        actual = dict(planned, 松香=planned["松香"] + change)
                        state = order(planned, actual, capacity)
                        fixed = deepcopy(state["result"])
                        cart = state["buy_selection_last_cargo_load"]
                        again = {
                            "same": cart, "different": dict(cart, used=target),
                            "missing": None, "capacity": dict(cart, capacity=capacity + 1),
                        }[after]
                        self.assertEqual(self.confirm(state, cart, again), after == "same")
                        self.assertEqual(state["result"], fixed)
                        if after == "same":
                            self.assertEqual(state["buy_selection_rechecked_plan"]["goods"], actual)
                            self.assertEqual(state["buy_selection_rechecked_plan"]["total"], target + change)
                        else:
                            self.assertNotIn("buy_selection_verified_cargo_load", state)

    def test_unverified_or_substituted_items_do_not_bypass_the_check(self):
        for bad in ("missing", "unknown", "swapped", "duplicate", "changed_order",
                    "empty", "no_initial", "no_last", "bulk", "last_read", "capacity",
                    "over_capacity", "duplicate_plan", "empty_plan", "total_only"):
            with self.subTest(bad=bad):
                state = order(PC_CART, PC_CART, 1096)
                leg = state["result"]["summary"]["legs"][0]
                actual = state["selected_buy_goods_actual_load"]
                cart = dict(state["buy_selection_last_cargo_load"])
                if bad in ("unknown", "missing"):
                    value = actual.pop("松香")
                    if bad == "unknown":
                        actual["胡桃木"] = value
                    else:
                        actual["树脂"] += value
                    state["selected_buy_goods"] = list(actual)
                elif bad == "swapped":
                    actual["白蜡木"] -= 1
                    actual["松香"] += 1
                elif bad == "duplicate":
                    state["selected_buy_goods"].append("树脂")
                elif bad == "changed_order":
                    state["selected_buy_goods"].reverse()
                elif bad == "empty":
                    actual["白蜡木"] += actual["树脂"]
                    actual["树脂"] = 0
                elif bad in ("no_initial", "no_last"):
                    state.pop("buy_selection_" + bad[3:] + "_cargo_load")
                elif bad == "bulk":
                    state["buy_selection_quick_all_buy"] = {"ok": True}
                elif bad == "last_read":
                    state["buy_selection_last_cargo_load"]["used"] -= 1
                elif bad == "capacity":
                    cart["capacity"] += 1
                elif bad == "over_capacity":
                    cart["used"] = 1100
                elif bad == "duplicate_plan":
                    leg["goods_detail"].append({"name": "松香", "num": 1})
                elif bad == "empty_plan":
                    leg["goods_detail"][0]["name"] = ""
                else:
                    actual.clear()
                self.assertFalse(self.confirm(state, cart))
                self.assertNotIn("buy_selection_verified_cargo_load", state)

    def test_departure_requires_the_exact_verified_cart_on_both_paths(self):
        for capacity, initial, target in ((1096, 0, 1048), (1170, 16, 1100)):
            for mode in ("map", "exchange"):
                for change in ("same", "more", "less", "capacity", "unreadable"):
                    with self.subTest(capacity=capacity, mode=mode, change=change):
                        planned = dict(PC_CART, 松香=target - 822)
                        state = order(planned, planned, capacity, initial)
                        cart = state["buy_selection_last_cargo_load"]
                        self.assertTrue(self.confirm(state, cart))
                        self.assertTrue(trade.ManualTwoCityBusinessBuyReportReadyAction().run(None, None))
                        after = {"same": cart, "more": dict(cart, used=cart["used"] + 1),
                                 "less": dict(cart, used=cart["used"] - 1),
                                 "capacity": dict(cart, capacity=capacity + 1), "unreadable": None}[change]
                        with (
                            patch.object(trade, "_manual_two_city_map_cargo", return_value=(after, [])),
                            patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                                         return_value=(after, [], [])),
                        ):
                            result = trade.ManualTwoCityBusinessVerifyCargoAfterBuyAction().run(
                                None, SimpleNamespace(custom_action_param={"on_map": mode == "map"}))
                        self.assertEqual(result, change == "same")
                        self.assertEqual("last_verified_purchase" in state, change == "same")
