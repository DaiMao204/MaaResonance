from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maa_resonance.logic import manual_trade, planner
from tests.offline_agent import offline_agent_import


ROOT = Path(__file__).resolve().parents[1]
with offline_agent_import(), patch.object(sys, "path", [str(ROOT / "agent"), *sys.path]):
    import profile_prestige_action as trade


# 第 24 包 02:44:42 买入页十行和 02:44:51 已议价的候选单价。
CITY = "贡露城"
DEST = "远星大桥"
LOTS = {
    "化妆品": 76, "日化用品": 170, "橄榄油": 142, "水晶工艺品": 66, "火腿": 40,
    "白兰地": 76, "轻奢女装": 47, "香水": 66, "高端护肤品": 30, "鱼子酱": 20,
}
THEORY = {**LOTS, "水晶工艺品": 72, "火腿": 44, "香水": 71, "高端护肤品": 33, "鱼子酱": 22}
PRICES = {
    "鱼子酱": (2510, 5606), "高端护肤品": (2217, 3535), "香水": (982, 1735),
    "轻奢女装": (994, 1540), "火腿": (1559, 2052), "化妆品": (597, 929),
    "水晶工艺品": (666, 931), "橄榄油": (202, 332), "白兰地": (686, 823),
    "日化用品": (134, 193),
}
MARKET = planner.MarketData(
    buy_goods={CITY: {name: {"num": 1} for name in PRICES}},
    buy_prices={CITY: {name: {"price": buy} for name, (buy, _) in PRICES.items()}},
    sell_prices={DEST: {name: {"price": sell} for name, (_, sell) in PRICES.items()}},
    tired={f"{CITY}-{DEST}": 23},
)


def account():
    return {"trade": {
        "cargo_capacity": 1170,
        "prestige_by_city": {CITY: 20, DEST: 20},
        "role_resonance": {"伊卡菈": 5, "婕丝&西蒙": 5, "爱弥儿": 5, "卡莲": 4, "塞西尔": 5},
        "city_tax_rate_by_city": {CITY: 0.05, DEST: 0.05},
        "product_buy_lot_by_city": {CITY: dict(LOTS)},
        "city_trade_read": {CITY: {
            "tax_rate_read": True, "product_buy_lot_count": len(LOTS),
            "last_read_date": date.today().isoformat(), "last_smart_scan_date": date.today().isoformat(),
        }},
        "product_status_by_city": {CITY: dict.fromkeys(LOTS, "normal")},
    }}


def combinations(options):
    return planner.calculate_columba_combinations(
        MARKET, planner.load_columba_trade_data(), CITY, DEST, options,
        planner.make_bargain_profile(options, disabled=True), 1,
    )


class TradeObservedLotsTest(unittest.TestCase):
    def test_live_gronru_complete_scan_replaces_estimate_in_manual_and_auto(self):
        profile = account()
        manual = manual_trade._planner_options_from_account(
            profile, start_city=CITY, target_city=DEST, start_book=1, target_book=0,
            start_bargain_percent=20, start_raise_percent=20, target_bargain_percent=20, target_raise_percent=20,
        )
        auto = manual_trade._auto_planner_options_from_account(profile, max_restock=1)
        for mode, options in (("manual", manual), ("auto", auto)):
            with self.subTest(mode=mode):
                stats = combinations(options)
                candidates = stats[0]["candidates"]
                self.assertEqual({c.name: c.calculated_buy_lot for c in candidates}, THEORY)
                self.assertEqual({c.name: c.observed_buy_lot for c in candidates}, LOTS)
                self.assertEqual({c.name: c.base_lot for c in candidates}, LOTS)
                self.assertEqual((stats[0]["usedLot"], stats[0]["profit"]), (733, 239945))
                self.assertEqual(stats[1]["usedLot"], 1170)
                # The same 10 rows in an unverified in-memory override are estimates only.
                unverified = combinations(replace(options, verified_buy_lot_cities=frozenset()))[0]
                self.assertEqual((unverified["usedLot"], unverified["profit"]), (753, 255198))

    def test_market_stock_uses_verified_quantities_with_books_actually_used(self):
        options = manual_trade._auto_planner_options_from_account(account(), max_restock=1)
        candidates = combinations(options)[0]["candidates"]
        leg = {"buy_city": CITY, "restock": 1, "purchase_candidates": [vars(c) for c in candidates]}
        for used, load in ((0, 733), (1, 1166)):
            with self.subTest(used=used), patch.object(
                trade, "_manual_two_city_buy_book_usage", return_value={"used": used, "requested": 1},
            ):
                plan = trade._manual_two_city_market_stock_plan({}, leg, {"used": 4, "capacity": 1170})
                self.assertEqual(plan["expected_load"], load)
                self.assertEqual(plan["lots"], {g: n * (used + 1) for g, n in LOTS.items()})

    def test_smart_and_no_read_quick_buy_agree_with_verified_lots(self):
        profile = account()
        ordered = trade._known_buy_goods_for_city(CITY)
        for mode in ("smart", "none"):
            state = {"account_profile_read_mode": mode, "result": {"product_buy_lot_by_city": {CITY: THEORY}}}
            with (
                self.subTest(mode=mode),
                patch.object(trade, "_manual_two_city_state", return_value=state),
                patch.object(trade, "_manual_two_city_load_account_config_for_result", return_value=(None, profile)),
                patch.object(trade, "_manual_two_city_known_account_context", return_value=(Path(), profile, "", True)),
                patch.object(trade, "_manual_two_city_product_status_for_city", return_value=dict.fromkeys(LOTS, "normal")),
            ):
                status = trade._manual_two_city_city_trade_read_status(CITY)
                self.assertFalse(status["due"])
                self.assertEqual(status["reason"], "mode_none" if mode == "none" else "interval_not_elapsed")
                for books in (0, 1):
                    expected = {g: n * (books + 1) for g, n in LOTS.items()}
                    leg = {
                        "goods": ordered, "buy_city": CITY, "restock": books,
                        "goods_detail": [{"name": g, "num": expected[g]} for g in ordered],
                    }
                    quick = trade._manual_two_city_quick_buy_selection_plan(
                        leg, {"used": 0, "capacity": sum(expected.values())},
                    )
                    self.assertTrue(quick["ok"], quick)
                    self.assertEqual(quick["available_lots"], expected)
                    self.assertEqual(quick["partial_goods"], [])
                    row = quick["available_detail"]["per_good"]["鱼子酱"]
                    self.assertEqual((row["calculated_buy_lot"], row["base_buy_lot"]), (22, 20))

    def test_credible_smaller_equal_and_larger_lots_and_implausible_outliers(self):
        for observed, expected in ((1, 22), (11, 22), (12, 12), (20, 20), (22, 22), (25, 25), (66, 66), (67, 22)):
            with self.subTest(observed=observed):
                profile = account()
                profile["trade"]["product_buy_lot_by_city"][CITY]["鱼子酱"] = observed
                options = manual_trade._auto_planner_options_from_account(profile)
                items = combinations(options)[0]["candidates"]
                self.assertEqual(next(c.base_lot for c in items if c.name == "鱼子酱"), expected)
                self.assertEqual(trade._manual_two_city_product_scan_buy_lot_trusted(observed, 22), observed == expected)
                self.assertEqual(planner.effective_product_buy_lot(options, DEST, 22, observed), 22)

    def test_old_unlock_threshold_is_not_used_as_stock_without_a_model_quantity(self):
        options = manual_trade._auto_planner_options_from_account(account())
        self.assertIn(CITY, options.verified_buy_lot_cities)
        for expected in (None, 0, 72):
            self.assertEqual(planner.effective_product_buy_lot(options, CITY, expected, 4500), expected)

    def test_incomplete_or_unverified_scan_keeps_theory_for_entire_city(self):
        for case in ("tax", "tax_flag", "count", "no_meta", "no_row", "no_status", "unknown", 0, True, 1.2, "12?"):
            profile = account()
            data = profile["trade"]
            lots = data["product_buy_lot_by_city"][CITY]
            meta = data["city_trade_read"][CITY]
            if case == "tax":
                del data["city_tax_rate_by_city"][CITY]
            elif case == "tax_flag":
                meta["tax_rate_read"] = False
            elif case == "count":
                meta["product_buy_lot_count"] -= 1
            elif case == "no_meta":
                del data["city_trade_read"]
            elif case == "no_row":
                del lots["香水"]
            elif case == "no_status":
                del data["product_status_by_city"][CITY]["香水"]
            elif case == "unknown":
                data["product_status_by_city"][CITY]["香水"] = "never_scanned"
            else:
                lots["香水"] = case
            with (
                self.subTest(case=case),
                patch.object(trade, "_manual_two_city_load_account_config_for_result", return_value=(None, profile)),
                patch.object(trade, "_manual_two_city_state", return_value={
                    "account_profile_read_mode": "none", "result": {"product_buy_lot_by_city": {CITY: LOTS}},
                }),
            ):
                options = manual_trade._auto_planner_options_from_account(profile)
                self.assertNotIn(CITY, options.verified_buy_lot_cities)
                qty, detail = trade._manual_two_city_available_lots_for_leg({"buy_city": CITY, "goods": list(LOTS)})
                self.assertEqual(qty, THEORY)
                self.assertEqual(detail["observed_source"], "none")

    def test_locked_or_missing_rows_do_not_require_a_quantity(self):
        for state in ("locked", "missing"):
            with self.subTest(state=state):
                data = account()
                data["trade"]["product_status_by_city"][CITY]["香水"] = state
                data["trade"]["city_trade_read"][CITY]["product_buy_lot_count"] -= 1
                options = manual_trade._auto_planner_options_from_account(data)
                self.assertIn(CITY, options.verified_buy_lot_cities)
                self.assertNotIn("香水", options.product_buy_lot_by_city[CITY])

    def test_partial_saved_fallback_cannot_reuse_an_earlier_scan_count(self):
        profile = account()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "account.json"
            with (
                patch.object(trade, "_manual_two_city_load_account_config_for_result", return_value=(path, profile)),
                patch.object(trade, "_manual_two_city_state", return_value={"result": {}}),
                patch.object(trade, "_append_user_log"),
            ):
                trade._manual_two_city_update_city_trade_observation(
                    CITY, product_buy_lots={"鱼子酱": 21}, mark_read=False, reason="test",
                )
                stale = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(manual_trade._complete_product_buy_lot_by_city(stale), {})
                trade._manual_two_city_update_city_trade_observation(
                    CITY, product_buy_lots=LOTS, city_tax_rate=0.05, mark_read=True, reason="test",
                )
                fresh = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(manual_trade._complete_product_buy_lot_by_city(fresh), {CITY: LOTS})
