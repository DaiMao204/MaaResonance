"""FramePool and ADB buy receipts from package 67. No OCR boxes borrowed across frames."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade
from tests.test_trade_sell_report_rows import changed, detail


# PC checkout 09:03:57, first animation frame 09:03:59 and final frame 09:04:00.
PC_CART = (
    ("全部取消", (1161, 91, 68, 22), .99972),
    ("1+1095/1096", (1134, 385, 112, 20), .979928),
    ("5.0%", (1203, 504, 46, 22), .999311),
    ("813011", (1183, 537, 60, 21), .999582),
    ("买入", (1048, 631, 50, 31), .999455),
)
PC_FIRST = (
    ("211,968", (986, 366, 51, 19), .996743),
    ("128,160", (988, 394, 49, 18), .996864),
    ("122,120", (986, 420, 51, 19), .994373),
    ("312,048", (988, 447, 49, 18), .984451),
    ("其他", (824, 444, 32, 21), .999801),
    ("买入结算报告", (249, 489, 283, 65), .997423),
    ("18389(5.0%税率)", (932, 504, 136, 26), .958154),
    ("386180(20.0%砍价)", (909, 536, 160, 22), .962252),
)
PC_LAST = (
    ("211,968", (986, 366, 50, 19), .99562),
    ("128,160", (988, 394, 49, 19), .997761),
    ("122,120", (989, 422, 47, 15), .998456),
    ("312,048", (986, 446, 51, 19), .997621),
    ("其他", (824, 445, 32, 20), .999957),
    ("买入结算报告", (253, 493, 275, 55), .999162),
    ("38715", (930, 508, 55, 19), .998382),
    ("813011(20.0%砍价）", (909, 532, 161, 27), .968437),
    ("0%税率", (1002, 507, 62, 20), .996917),
)
# MuMu return leg, including the split but correct rate during the animation.
ADB_CART = (
    ("全部取消", (1161, 92, 68, 22), .999902),
    ("0+1170/1170", (1134, 385, 112, 21), .975731),
    ("5.0%", (1203, 504, 45, 22), .999016),
    ("1116007", (1179, 537, 66, 21), .99971),
    ("买入", (1050, 632, 49, 30), .999901),
)
ADB_FIRST = (
    ("289,536", (986, 366, 51, 19), .992896),
    ("252,816", (986, 393, 51, 18), .996762),
    ("189,378", (986, 420, 51, 18), .995725),
    ("331,134", (988, 448, 48, 14), .990546),
    ("其他", (824, 444, 30, 21), .999291),
    ("买入结算报告", (257, 492, 271, 55), .998295),
    ("49157", (936, 511, 48, 14), .999018),
    ("1032306(20.0%砍价）", (905, 537, 163, 19), .955378),
    ("(5.0%税率)", (980, 503, 89, 28), .950111),
)
ADB_LAST = (
    ("289,536", (986, 366, 51, 19), .992896),
    ("252,816", (986, 393, 51, 18), .996762),
    ("189,378", (986, 420, 51, 18), .995725),
    ("331,134", (988, 448, 48, 14), .990546),
    ("其他", (824, 444, 32, 21), .999304),
    ("买入结算报告", (257, 492, 271, 55), .998306),
    ("53143(5.0%税率）", (930, 503, 138, 26), .965809),
    ("1116007(20.0%砍价）", (904, 535, 166, 22), .951931),
)


def boxes(frame):
    return trade._ocr_entries_from_detail(detail(frame), verified=True)


class DetachedTaxTests(unittest.TestCase):
    def setUp(self):
        self.state = {"active_leg_index": 1}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_manual_two_city_haggle_book_budget"))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.enterContext(patch.object(trade.time, "sleep"))

    def tearDown(self):
        self.click.assert_not_called()

    def order(self, cart=PC_CART, **overrides):
        start, end = ("远星大桥", "贡露城") if cart == ADB_CART else ("澄明数据中心", "7号自由港")
        self.state["result"] = {"summary": {"legs": [{}, {"buy_city": start, "sell_city": end}]}}
        preview = trade._manual_two_city_trade_preview(None, "buy", frame=(True, boxes(cart), []))
        preview.update(buy_leg=trade._manual_two_city_leg_run_marker(), dispatched=True)
        preview.update(overrides)
        self.state["trade_preview"] = preview
        return deepcopy(preview)

    def test_pc_and_adb_animation_confirm_only_the_final_frame(self):
        for cart, first, last, tax, source in (
            (PC_CART, PC_FIRST, PC_LAST, 38715, "subtotals"),
            (ADB_CART, ADB_FIRST, ADB_LAST, 53143, "read"),
        ):
            original = self.order(cart)
            frames = [(True, boxes(f), ["买入结算报告"]) for f in (first, last)]
            with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=frames) as read:
                trade._manual_two_city_settlement_report_visible(None, "ManualTwoCityCloseBuyReportBefore")
                self.assertEqual(read.call_count, 2)
            report = self.state["last_buy_settlement"]
            self.assertEqual((report["tax"], report["tax_ocr"], report["tax_source"]), (tax, tax, source))
            self.assertEqual(report["preview"], original)
            self.assertEqual(report["total"], original["total"])
            self.assertEqual("按四行小计" in self.log.call_args.args[1], source == "subtotals")

    def test_no_estimate_or_mixed_frames_with_a_conflicting_label(self):
        for frame in (
            *[PC_LAST[:i] + PC_LAST[i + 1:] for i in range(7)],
            changed(PC_LAST, 1, "128,161"), changed(PC_LAST, 2, "122,120", .3),
            changed(PC_LAST, 6, "38714"), changed(PC_LAST, 7, "813010"),
            changed(PC_LAST, 8, "4.0%税率"), changed(PC_LAST, 8, "0.0%税率"),
            changed(PC_LAST[:-1], 6, "38715(0%税率)"),
            PC_LAST + (("38714", (930, 504, 55, 18), .98),),
            PC_LAST + (("4.0%税率", (983, 504, 66, 18), .98),),
            PC_LAST + (("211,968", (987, 368, 52, 19), .98),),
            PC_LAST[:-1] + (("0%税率", (952, 504, 55, 18), .98),),
        ):
            with self.subTest(frame=frame):
                self.order()
                trade._manual_two_city_record_settlement("buy", boxes(frame))
                self.assertEqual(self.state["last_buy_settlement"]["tax_source"], "unverified")

    def test_missing_or_conflicting_headline_cannot_use_subtotals_or_wallet_audit(self):
        # Older versions can still report the standalone raw tax here. Never
        # treat it as independently reconciled or use it to confirm payment.
        for frame in (PC_LAST[:7] + PC_LAST[8:], PC_LAST + (("815011", (910, 536, 161, 22), .98),)):
            self.order(wallet_before=643049023)
            trade._manual_two_city_record_settlement("buy", boxes(frame))
            report = self.state["last_buy_settlement"]
            self.assertIsNone(report["total"])
            self.assertNotEqual(report["tax_source"], "subtotals")
            self.assertEqual(trade._manual_two_city_buy_wallet_audit(report, 642236013), {})

    def test_another_order_or_untrusted_checkout_cannot_override_the_rate(self):
        for change in ({"dispatched": False}, {"selected": False}, {"transfer": True},
                       {"buy_leg": "0|0|7号自由港|澄明数据中心"}, {"tax_rate_bp": 400},
                       {"total": 813010}, {"side": "sell"}):
            with self.subTest(change=change):
                self.order(**change)
                trade._manual_two_city_record_settlement("buy", boxes(PC_LAST))
                self.assertIsNone(self.state["last_buy_settlement"]["tax"])
        self.order(changed(PC_CART, 2, "5.0%", .2))
        trade._manual_two_city_record_settlement("buy", boxes(PC_LAST))
        self.assertIsNone(self.state["last_buy_settlement"]["tax"])
