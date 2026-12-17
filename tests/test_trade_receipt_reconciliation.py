"""第 37 包交易回执与同价、串帧、税率冲突的反例。"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_live_checkout import entry
from tests.test_trade_runtime_fix import trade
from tests.test_trade_sell_report_rows import FIRST, LAST, changed, detail


class ReceiptReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.state = {"trade_phase": "sell"}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_manual_two_city_haggle_book_budget"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.logs = self.enterContext(patch.object(trade, "_append_user_log"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def tearDown(self):
        self.click.assert_not_called()

    def check_receipt(self, side, frames):
        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=frames) as read:
            visible, _ = trade._manual_two_city_settlement_report_visible(
                None, f"ManualTwoCityClose{side.title()}ReportBefore"
            )
            self.assertTrue(visible)
            self.assertEqual(read.call_count, len(frames))

    def test_first_frame_must_identify_one_matching_side_before_booking(self):
        for side, titles in (
            ("buy", ["卖出结算报告"]), ("sell", ["买入结算报告"]),
            ("buy", ["买入结算报告", "出售结算报告"]),
            ("sell", ["卖出结算报告", "买入总价"]),
            ("buy", ["触碰空白区域退出", "SETTLEMENT REPORT"]),
        ):
            with self.subTest(side=side, titles=titles):
                preview = {"side": side, "total": 498746, "tax_rate_bp": 500}
                self.state["trade_preview"] = preview
                boxes = [entry(t, 460, 500) for t in titles]
                boxes.append(entry("498746", 990 if side == "buy" else 679, 541))
                self.check_receipt(side, [(True, boxes, titles)])
                self.assertNotIn(f"last_{side}_settlement", self.state)
                self.assertIs(self.state["trade_preview"], preview)
                self.assertEqual(self.logs.call_args.kwargs["event"], "manual_two_city_settlement_side_unverified")

    def test_warm_buy_same_frame_recovers_missing_first_tax_digit(self):
        self.state["trade_preview"] = {"side": "buy", "total": 498746, "tax_rate_bp": 500}
        boxes = [entry("买入结算报告", 315, 548), entry("498746(20.0%砍价)", 990, 541),
                 entry("3750(5.0%税率)", 990, 514)]
        boxes.extend(entry(x, 1010, 375 + 27 * i)
                     for i, x in enumerate(("281,432", "76,530", "59,680", "57,354")))
        self.check_receipt("buy", [(True, boxes, ["买入结算报告"])])
        report = self.state["last_buy_settlement"]
        self.assertEqual((report["tax_ocr"], report["tax"], report["tax_source"]), (3750, 23750, "subtotals"))

    def test_repeated_animation_frames_do_not_mix_sides(self):
        self.state["trade_preview"] = {"side": "buy", "total": 449705, "tax_rate_bp": 500}
        def frame(title, total, tax):
            return True, [entry(title, 300, 550), entry(total, 990, 541), entry(tax, 990, 514)], [title]
        self.check_receipt("buy", [
            frame("买入结算报告", "415977", "19808"),
            frame("买入结算报告 卖出总价", "449705", "21414"),
            frame("买入结算报告", "449705", "21415"),
        ])
        report = self.state["last_buy_settlement"]
        self.assertEqual((report["total"], report["tax"], report["tax_source"]), (449705, 21415, "read"))

    def test_exact_half_coin_rounds_up_for_buy_and_sell(self):
        # 第 37 包复跑买入未税 428290，第 34 包首轮卖出毛利 296370。
        for buying, base, tax in ((True, 428290, 21415), (False, 296370, 14819)):
            for observed in (tax, tax - 1):
                total = base + observed if buying else 767340
                result = trade._settlement_tax(
                    [], {"total": total, "tax_rate_bp": 500}, buying,
                    total, None if buying else base, observed,
                )
                self.assertEqual(result, (tax, "read") if observed == tax else (None, "unverified"))

    def test_four_complete_rows_cannot_override_conflicting_sale_tax_rates(self):
        # 第 37 包自动回程，结算动画大字只读到 277。
        for rate, expected in (("5.0%", 320545), ("4.0%", 277)):
            self.state["trade_preview"] = {"side": "sell", "total": 761000, "tax_rate_bp": 500, "profit": 320545}
            boxes = [entry("出售结算报告", 452, 300), entry("761000", 679, 541),
                     entry(f"16027（{rate}税率）", 686, 511), entry("277", 1095, 525)]
            boxes.extend(entry(x, 936, y) for x, y in zip(
                ("136,315", "63,204", "84,622", "36,404"), (376, 398, 420, 441)))
            trade._manual_two_city_record_settlement("sell", boxes)
            report = self.state["last_sell_settlement"]
            self.assertEqual(report["profit"], expected)
            self.assertEqual(report["tax"], 16027 if rate == "5.0%" else None)
            self.assertEqual(bool(report["mismatches"]), rate != "5.0%")

    def test_first_headline_cannot_fill_a_later_gap_across_conflicting_evidence(self):
        first = changed(FIRST, 7, "265,259")
        for opening, closing, expected in (
            (first, LAST, 265259),
            (changed(first, 1, "13263(4.0%税率)"), LAST, None),
            (first, changed(LAST, 1, "13263(4.0%税率)"), None),
            (first + (("4.0%税率", FIRST[1][1], .99),), LAST, None),
            (first + (("买入结算报告", (301, 300, 135, 21), .99),), LAST, None),
            (changed(first, 1, "13262(5.0%税率)"), changed(LAST, 1, "13262(5.0%税率)"), None),
        ):
            self.state["trade_preview"] = {
                "side": "sell", "total": 745373, "profit": 265259, "tax_rate_bp": 500,
                "selected": True, "dispatched": True,
            }
            argv = SimpleNamespace(reco_detail=detail(opening))
            trade.ManualTwoCityBusinessSellReportReadyAction().run(None, argv)
            entries = trade._ocr_entries_from_detail(detail(closing), verified=True)
            trade._manual_two_city_record_settlement("sell", entries)
            self.assertEqual(self.state["last_sell_settlement"]["profit"], expected)


if __name__ == "__main__":
    unittest.main()
