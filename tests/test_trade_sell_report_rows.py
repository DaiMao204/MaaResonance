"""第 32 包贡露城回程卖出结算样本，15:40:48 和 15:40:51。"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


# Raw text, bounding boxes and confidence from the two recognizer results.
# The headline is still counting up on the first frame. On the second frame
# OCR loses both the headline and the second ranking row.
FIRST = (
    ("745373(20.0%抬价）", (602, 529, 152, 24), .971),
    ("13263 (5.0%税率）", (621, 502, 135, 19), .951),
    ("265259 ", (849, 182, 97, 19), .951),
    ("51,910", (906, 367, 60, 19), .988),
    ("48,392", (905, 387, 60, 21), .976),
    ("31,768", (905, 408, 60, 22), .994),
    ("133,189", (900, 430, 65, 21), .994),
    ("232,101", (1030, 501, 138, 48), .981),
)
LAST = (
    ("745373 (20.0% 抬价)", (604, 532, 152, 19), .958),
    ("13263（5.0%税率）", (618, 503, 136, 17), .961),
    ("265259 ", (849, 182, 96, 19), .948),
    ("51,910", (906, 366, 60, 21), .985),
    ("融48,392", (905, 387, 60, 22), .898),
    ("31,768", (908, 413, 56, 15), .991),
    ("133,189", (901, 433, 64, 19), .995),
    ("Z60.259", (1028, 504, 140, 47), .897),
)


def changed(frame, index, text, score=None):
    _, box, current = frame[index]
    return frame[:index] + ((text, box, current if score is None else score),) + frame[index + 1:]


def detail(frame):
    return SimpleNamespace(all_results=[
        {"text": text, "box": list(box), "score": score} for text, box, score in frame
    ])


class SellReportRowTests(unittest.TestCase):
    def setUp(self):
        self.state = {"active_leg_index": 1, "trade_phase": "sell"}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_manual_two_city_haggle_book_budget"))
        self.enterContext(patch.object(trade, "_ocr_texts", return_value=[]))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.logs = self.enterContext(patch.object(trade, "_append_user_log"))

    def opened(self, first=FIRST, **preview):
        self.state["trade_preview"] = {
            "side": "sell", "total": 745373, "profit": 265259, "tax_rate_bp": 500,
            "selected": True, "retried": True, "dispatched": True,
            "load": {"initial": 1027, "delta": 1027, "capacity": 1170}, **preview,
        }
        argv = SimpleNamespace(reco_detail=detail(first))
        self.assertTrue(trade.ManualTwoCityBusinessSellReportReadyAction().run(None, argv))

    def closed(self, last=LAST):
        entries = trade._ocr_entries_from_detail(detail(last), verified=True)
        trade._manual_two_city_record_settlement("sell", entries)
        self.assertNotIn("sell_report_first_read", self.state)
        self.assertNotIn("trade_preview", self.state)
        return self.state["last_sell_settlement"]

    def test_repriced_return_sale_uses_one_complete_frame(self):
        self.opened()
        result = self.closed()
        self.assertEqual((result["total"], result["tax"], result["profit"]), (745373, 13263, 265259))
        self.assertEqual(result["profit_source"], "first_report_rows")
        self.assertEqual(result["profit_rows"], [51910, 48392, 31768, 133189])
        self.assertEqual(result["mismatches"], [])
        self.assertIn("首帧四项利润", self.logs.call_args.args[1])

    def test_first_frame_does_not_override_valid_closing_profit(self):
        self.opened()
        result = self.closed(changed(LAST, 7, "265,259"))
        self.assertEqual(result["profit"], 265259)
        self.assertNotIn("profit_source", result)
        self.opened()
        result = self.closed(changed(LAST, 7, "265,258"))
        self.assertEqual(result["profit"], 265258)
        self.assertTrue(result["mismatches"])
        self.assertNotIn("profit_source", result)

    def test_never_rebuild_one_order_from_adjacent_reports_or_retries(self):
        for change in ("new_submission", "new_round", "other_leg", "used"):
            with self.subTest(change=change):
                self.opened()
                if change == "new_submission":
                    self.state["trade_preview"] = self.state["trade_preview"].copy()
                elif change == "new_round":
                    self.state["completed_rounds"] = self.state.get("completed_rounds", 0) + 1
                elif change == "other_leg":
                    self.state["active_leg_index"] += 1
                else:
                    saved = self.state["trade_preview"]
                    self.closed()
                    self.state["trade_preview"] = saved
                self.assertIsNone(self.closed()["profit"])

    def test_missing_conflicting_or_low_confidence_fields_stay_unverified(self):
        for label, early, late in (
            ("two partial frames", FIRST[:3] + FIRST[4:], LAST),
            ("low score", changed(FIRST, 3, "51,910", .3), LAST),
            ("duplicate conflict", FIRST + (("21,910", FIRST[3][1], .99),), LAST),
            ("different ranking", FIRST, changed(LAST, 5, "31,769")),
            ("different total", changed(FIRST, 0, "745374"), LAST),
            ("different tax", changed(FIRST, 1, "13262(5.0%税率)"), LAST),
            ("tax does not reconcile", changed(FIRST, 1, "13262(5.0%税率)"),
             changed(LAST, 1, "13262(5.0%税率)")),
            ("first rate", changed(FIRST, 1, "13263(4.5%税率)"), LAST),
            ("last rate", FIRST, changed(LAST, 1, "13263(4.5%税率)")),
            ("missing rate", FIRST, changed(LAST, 1, "13263")),
            ("first experience", changed(FIRST, 2, "265250"), LAST),
            ("last experience", FIRST, changed(LAST, 2, "265250")),
            ("detached minus", FIRST + (("-", (897, 388, 5, 15), .98),), LAST),
        ):
            with self.subTest(label=label):
                self.opened(early)
                self.assertIsNone(self.closed(late)["profit"])

    def test_requires_confirmed_matching_preview(self):
        for key, value in (("side", "buy"), ("profit", None), ("profit", 265260),
                           ("total", 745372), ("tax_rate_bp", None), ("tax_rate_bp", 450),
                           ("dispatched", False), ("selected", False)):
            with self.subTest(key=key, value=value):
                self.opened(**{key: value})
                self.assertIsNone(self.closed()["profit"])


if __name__ == "__main__":
    unittest.main()
