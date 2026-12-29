"""Adversarial variations of the same local numbers on trade screens."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from maa_resonance.logic.trade_cart import explicit_cart
from tests.test_trade_runtime_fix import trade


def row(value, score=.98, x=1200, y=26):
    return dict(text=value, center_x=x, center_y=y, score=score)


def frame(*rows):
    return SimpleNamespace(hit=True, all_results=[
        dict(text=r["text"], score=r["score"], box=[r["center_x"] - 21, r["center_y"] - 9, 42, 18])
        for r in rows
    ])


class TradeNumberEvidenceTests(unittest.TestCase):
    def test_money_fields_never_keep_a_suffix_after_filtering_out_a_prefix(self):
        base = row("１２３，４５６")
        self.assertEqual(trade._manual_two_city_sell_wallet([base]), 123456)
        self.assertEqual(trade._manual_two_city_sell_wallet([base, row("金币")]), 123456)
        read = trade._manual_two_city_sell_wallet
        self.assertEqual(read([row("0")]), 0)
        for fields in ([dict(base, score=.3)], [base, row("2", 0.2)], [base, row("−", .34)],
                       [base, row("2?")], [base, row("456", None)], [base, row("+"), row("-")],
                       [base, row("0")], [row("-12"), row("+")]):
            with self.subTest(fields=fields):
                self.assertIsNone(read(fields))
        self.assertEqual(trade._manual_two_city_trade_amount(
            [row("123"), row("−")], 1100, 10, 170, 36), -123)

    def test_native_wallet_capture_retains_low_confidence_conflicts(self):
        ctx = Mock()
        for extra in ("1", "-", "12?"):
            ctx.run_recognition.return_value = frame(row("123456"), row(extra, .22, x=1140))
            with self.subTest(extra=extra), patch.object(trade, "_manual_two_city_screencap", return_value=object()):
                self.assertIsNone(trade._manual_two_city_read_sell_wallet(ctx))

    def test_repeated_identical_numeric_fragments_are_not_one_wallet(self):
        fields = [row("123", x=1158), row("123", x=1210)]
        self.assertIsNone(trade._manual_two_city_sell_wallet(fields))
        # The identical native box returned in all_results and best_result
        # is still one reading after normalization.
        detail = frame(row("123", x=1210))
        detail.best_result = detail.all_results[0]
        entries = trade._ocr_entries_from_detail(detail, include_score=True)
        self.assertEqual(trade._manual_two_city_sell_wallet(entries), 123)

    def test_two_detached_or_repeated_signs_are_ambiguous(self):
        for value in ("-22", "+22", "－22"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                trade.checkout_amount([row(value, y=543), row("-", x=1143, y=543)], 532, profit=True)

    def test_only_a_clean_complete_receipt_can_clear_a_weak_price_prefix(self):
        title = row("买入结算报告", x=349, y=517)
        price = row("124456", x=971, y=546)
        bad = frame(title, price, row("2", .23, x=928, y=546))
        for extra, expected in (([bad, bad], None), ([frame(title, price)], 124456)):
            ctx = Mock()
            ctx.run_recognition.side_effect = [bad, *extra]
            state = dict(trade_preview=dict(side="buy", total=124456, dispatched=True))
            with self.subTest(expected=expected), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state), \
                    patch.object(trade, "_manual_two_city_screencap", return_value=object()), \
                    patch.object(trade, "_append_user_log"), patch.object(trade.time, "sleep"):
                trade._manual_two_city_settlement_report_visible(ctx, "ManualTwoCityCloseBuyReportBefore")
                self.assertEqual(state["last_buy_settlement"]["total"], expected)
                self.assertEqual(ctx.run_recognition.call_count, 1 + len(extra))

    def test_buy_tax_reread_only_uses_the_same_field_as_checkout(self):
        ctx = Mock()
        for entries, expected in (
            ([row("税率", x=935, y=516), row("4%", y=516)], .04),
            ([row("砍价幅度4%", x=930, y=516), row("10%", y=516)], .10),
            ([row("5%", x=919, y=516)], None),
            ([row("税率4", y=516)], None),
            ([row("4%", y=516), row("1", .1, x=1161, y=516)], None),
        ):
            ctx.run_recognition.return_value = frame(*entries)
            with self.subTest(entries=entries), patch.object(trade, "_manual_two_city_screencap", return_value=object()):
                rate, _ = trade._manual_two_city_read_buy_page_tax_rate(ctx, "Tax")
                self.assertEqual(rate, expected)

    def test_tax_and_haggle_cannot_hide_conflicts_or_fill_each_other_in(self):
        fixed = [row("买入", x=1074, y=646), row("全部取消", y=102), row("1+99/1016", y=394),
                 row("砍价幅度 20.0%", x=974, y=463), row("123456", y=546)]
        for labels, expected in (([row("５．０％", y=516)], 500), ([row("0%", y=516)], 0),
                                 ([row("5%", y=516), row("1", .26, x=1164, y=516)], None),
                                 ([row("5%", y=516), row("6%", .3, y=516)], None),
                                 ([row("5%", y=516), row("6%", y=516)], None),
                                 ([row("5.0", y=516)], None), ([row("砍价幅度5%", y=516)], None)):
            with self.subTest(labels=labels):
                preview = trade._manual_two_city_trade_preview(None, "buy", frame=(True, fixed + labels, []))
                self.assertEqual(preview["tax_rate_bp"], expected)
        self.assertIsNone(trade._manual_two_city_read_percent_from_texts(["2", "0%"]))
        self.assertIsNone(trade._manual_two_city_read_percent_from_texts(["5%", "−"]))
        self.assertEqual(trade._manual_two_city_read_percent_from_texts(["＋０．０％"]), 0)

    def test_selection_does_not_choose_larger_of_two_competing_signed_loads(self):
        entries = [dict(row(text, x=x, y=395), x=x, y=386, w=50, h=17)
                   for text, x in (("1+41", 1101), ("1+42", 1141), ("/1217", 1203))]
        for fields in (entries, entries[::-1]):
            self.assertIsNone(trade._manual_two_city_parse_buy_page_cargo_load(fields, expected_capacity=1217))

    def test_same_totals_do_not_hide_conflicting_loads_or_capacities(self):
        for texts in (("1+42/1217", "2+41/1217"), ("1+42", "/1218", "/1217"),
                      ("1+42", "7/1217"), ("1+42", "1+42/1218", "/1217")):
            fields = [dict(row(text, x=1110 + 40*i, y=395), x=1100 + 40*i, y=386, w=50, h=17)
                      for i, text in enumerate(texts)]
            with self.subTest(texts=texts):
                self.assertIsNone(trade._manual_two_city_parse_buy_page_cargo_load(fields, expected_capacity=1217))

    def test_never_extend_a_capacity_or_quantity_with_a_stray_digit(self):
        for fields in (["1+2/", "4", "100"], ["1+2", "4", "/100"], ["1+2/100", "1"]):
            with self.subTest(fields=fields):
                self.assertIsNone(explicit_cart(fields, buying=True))
        for fields in (["1+2", "/", "100"], ["1+2", "I", "100"], ["1+2/", "100"], ["1+2", "/100"]):
            self.assertEqual(explicit_cart(fields, buying=True), (1, 2, 100))
