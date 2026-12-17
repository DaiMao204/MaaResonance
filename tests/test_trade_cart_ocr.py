"""Checkout OCR from the same 998-item cart before and after a price update."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


def box(text, rect, score=0.99):
    return {"text": text, "box": rect, "score": score}


class TradeCartOcrTest(TestCase):
    def setUp(self):
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", {
            "buy_selection_initial_cargo_load": {"used": 1, "capacity": 1170},
            "buy_selection_verified_cargo_load": {"used": 999, "capacity": 1170},
        }))

    def read(self, *results):
        detail = SimpleNamespace(hit=True, all_results=[
            box("预计买入", [879, 91, 86, 25]),
            box("买入总价（含税）", [868, 537, 124, 21]),
            box("全部取消", [1161, 92, 68, 22]),
            *results,
        ])
        with patch.object(trade, "_manual_two_city_ocr_detail", return_value=detail):
            return trade._manual_two_city_trade_preview(None, "buy")

    def test_reprice_reads_the_new_total_and_same_load_on_a_fresh_frame(self):
        before = self.read(
            box("兴买入", [996, 624, 108, 48], 0.73),
            box("1+998/1170", [1143, 385, 103, 21], 0.98),
            box("515993", [1184, 537, 62, 21]),
        )
        after = self.read(
            box("兴", [998, 626, 66, 44], 0.39),
            box("买入", [1048, 632, 51, 30]),
            box("1+998/1170", [1143, 385, 103, 21], 0.98),
            box("516369", [1183, 537, 61, 21]),
        )
        self.assertTrue(before["selected"] and after["selected"])
        self.assertEqual(before["load"], {"initial": 1, "delta": 998, "capacity": 1170})
        self.assertEqual(after["load"], before["load"])
        self.assertEqual((before["total"], after["total"]), (515993, 516369))
        self.assertEqual(after["target"], (1073, 647))

    def test_notice_and_weak_capacity_cannot_stand_in_for_checkout(self):
        fields = [
            box("买入", [1050, 632, 50, 31]),
            box("1+998", [1146, 390, 48, 13]),
            box("11/U", [1208, 391, 34, 10], 0.69),
            box("516369", [1182, 538, 62, 19]),
        ]
        with self.assertRaises(ValueError):
            self.read(*fields, box("交易所行情已经发生变动，请重新交易", [440, 346, 397, 27]))
        self.assertIsNone(self.read(*fields)["load"])
