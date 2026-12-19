"""Package 100 buy tax rows and mixed evidence from PC and MuMu."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade
from tests.test_trade_sell_report_rows import detail


def box(text, x, y, w, h=18, score=.99):
    return text, (x, y, w, h), score


# Same card quantities and final unit prices as the two outbound orders.
ADB = {
    "精钢伐木斧": (150, 1349), "精密木构件": (228, 811), "高山云杉": (114, 1618),
    "胡桃木": (150, 1121), "白蜡木": (189, 886), "烟熏橡木": (150, 1112), "优质松木": (185, 534),
}
PC = {
    "法兰绒": (134, 1020), "亚麻": (188, 680), "缝纫工具包": (214, 594),
    "尼龙": (226, 490), "绣线": (252, 318), "涤纶": (77, 143),
}


def order(goods, rate=500):
    amounts = [n * price for n, price in goods.values()]
    tax = (sum(amounts) * rate + 5000) // 10000
    total = sum(amounts) + tax
    rows = [box("买入结算报告", 254, 493, 274, 55), box("其他", 824, 444, 30, 21),
            box(str(tax), 934, 511, 47, 14, .998645),
            box("15.0%", 986, 511, 42, 14, .867097), box("6税率", 1022, 509, 38, 18, .935331),
            box(f"{total}（20.0%砍价）", 905, 537, 163, 19, .964011),
            box(f"{sum(amounts[3:]):,}", 988, 448, 46, 14)]
    for i, (name, (n, price)) in enumerate(list(goods.items())[:3]):
        y = 366 + 27 * i
        rows.extend([box(name, 810, y, 58), box(str(price), 904, y, 31), box(f"{price * n:,}", 986, y, 50)])
    preview = dict(
        side="buy", buy_leg=trade._manual_two_city_leg_run_marker(), dispatched=True, selected=True,
        total=total, tax_rate_bp=rate, goods={k: n for k, (n, p) in goods.items()},
        cart_unit_prices={k: p for k, (n, p) in goods.items()},
        load={"delta": sum(n for n, p in goods.values())},
    )
    return preview, rows, tax


class OverlappingBuyTaxTest(unittest.TestCase):
    def setUp(self):
        self.state = {"active_leg_index": 0, "result": {"summary": {"legs": [
            {"buy_city": "维蒂林场", "sell_city": "云岫桥基地"},
        ]}}}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def tearDown(self):
        self.click.assert_not_called()

    def settle(self, preview, rows):
        original = deepcopy(preview)
        self.state["trade_preview"] = preview
        entries = trade._ocr_entries_from_detail(detail(rows), verified=True)
        trade._manual_two_city_record_settlement("buy", entries)
        result = self.state["last_buy_settlement"]
        self.assertEqual(result["preview"], original)
        return result["tax"], result["tax_source"]

    def test_original_adb_and_pc_combination_use_exact_observed_amount(self):
        for goods, expected in ((ADB, 58645), (PC, 29676)):
            preview, rows, tax = order(goods)
            self.assertEqual(tax, expected)
            self.assertEqual(self.settle(preview, rows), (tax, "subtotals"))

    def test_true_fifteen_percent_is_never_rewritten(self):
        for goods in (PC, ADB):
            preview, rows, tax = order(goods, 1500)
            self.assertEqual(self.settle(preview, rows), (tax, "read"))
            joined = rows[:2] + [box(f"{tax}(15.0%税率)", 922, 507, 150)] + rows[5:]
            self.assertEqual(self.settle(preview, joined), (tax, "read"))
            self.assertEqual(self.settle(dict(preview, tax_rate_bp=500), rows), (None, "unverified"))
            preview, rows, tax = order(goods)
            for label in (rows[3:4], [box("15.0%税率", 985, 511, 81)], rows[3:4] + [box("税率", 1022, 509, 38)],
                          rows[3:4] + [box("6税率", 1035, 509, 38)], rows[3:4] + [box("6税率", 1022, 500, 38)]):
                self.assertEqual(self.settle(preview, rows[:3] + label + rows[5:]), (None, "unverified"))

    def test_missing_weak_duplicate_and_contradictory_cells(self):
        for goods in (PC, ADB):
            preview, rows, tax = order(goods)
            for i in (0, 1, 2, 4, *range(5, len(rows))):
                text, xywh, _ = rows[i]
                for change in ([], [(text, xywh, .25)]):
                    with self.subTest(index=i, change=change):
                        self.assertEqual(self.settle(preview, rows[:i] + change + rows[i+1:]), (None, "unverified"))
            for extra in (box("6.0%", 1040, 510, 40), box("6税率", 1024, 509, 38),
                          box("123", 990, 446, 43), box("1", 904, 394, 10),
                          box("卖出结算报告", 230, 489, 225)):
                self.assertEqual(self.settle(preview, rows + [extra]), (None, "unverified"))
            for i, text in ((2, str(tax - 1)), (6, "12,345"), (7, "白蜡木"), (8, "77"), (9, "110,000")):
                changed = rows[:i] + [(text, *rows[i][1:])] + rows[i+1:]
                self.assertEqual(self.settle(preview, changed), (None, "unverified"))

    def test_stale_or_incomplete_checkout_cannot_resolve_conflicting_rates(self):
        for goods in (PC, ADB):
            preview, rows, tax = order(goods)
            for change in ({"dispatched": False}, {"selected": False}, {"transfer": True}, {"retried": True},
                           {"buy_leg": "0|1|维蒂林场|云岫桥基地"}, {"load": {}}, {"load": {"delta": 1}},
                           {"tax_rate_bp": 400}, {"tax_rate_bp": None}, {"total": preview["total"] + 1},
                           {"goods": {}}, {"cart_unit_prices": {}},
                           {"goods": {**preview["goods"], list(goods)[-1]: 1}},
                           {"cart_unit_prices": dict(preview["cart_unit_prices"], **{list(goods)[-1]: 555})}):
                with self.subTest(change=change):
                    self.assertEqual(self.settle(dict(preview, **change), rows), (None, "unverified"))
