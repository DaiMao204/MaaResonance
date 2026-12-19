"""PC and MuMu sale receipts from build 85, plus conflicting evidence."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade
from tests.test_trade_sell_report_rows import changed, detail


TITLE = ("卖出结算报告", (138, 509, 279, 55), .998)
# PC 20:02:48.387. The third row is split from the name on this frame only.
PC = (
    ("2635399(20.0%抬价)", (589, 531, 167, 17), .97776),
    ("47810(4.0%税率）", (616, 500, 138, 20), .972287),
    ("1195245", (820, 182, 122, 19), .998141),
    ("：258,300", (901, 369, 65, 18), .9221),
    ("233,211", (900, 387, 65, 22), .994023),
    ("阿：161,112", (890, 413, 74, 15), .946171),
    ("542,622", (900, 430, 65, 22), .995373),
    ("195,245", (1030, 500, 131, 49), .978031),
    TITLE,
)
FIRST = PC[:5] + (("妮塔202军用无人楼：161，112", (800, 414, 164, 13), .937614), PC[6], TITLE)
LAST = PC[:5] + (("12军用无人机阿媚：161,112", (798, 411, 167, 18), .927464), PC[6],
                 ("1,195.24", (1001, 500, 164, 52), .892163), TITLE)
# MuMu 19:56:58.349. The animated headline becomes a complete grouped number.
ADB = (
    ("1879182(20.0%抬价)", (592, 532, 164, 19), .972855),
    ("31407（5.0%税率）", (618, 503, 136, 17), .97194),
    ("628149 ", (849, 182, 93, 19), .932491),
    ("145,380", (900, 366, 66, 21), .979958),
    ("132,240", (900, 387, 65, 22), .991138),
    ("92,466", (908, 413, 56, 15), .995341),
    ("258,063", (902, 434, 62, 15), .983623),
    ("628.149", (1025, 501, 136, 48), .937132),
    TITLE,
)


class SaleProfitFrameTests(unittest.TestCase):
    def setUp(self):
        self.state = {"trade_phase": "sell", "active_leg_index": 1}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        for name in ("_manual_two_city_haggle_book_budget", "_append_user_log", "_json_payload"):
            self.enterContext(patch.object(trade, name))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))

    def tearDown(self):
        self.click.assert_not_called()

    def replay(self, middle=PC, last=LAST, first=FIRST, *, swap=None, **changes):
        order = {"side": "sell", "profit": 1195245, "total": 2635399, "tax_rate_bp": 400,
                 "dispatched": True, "selected": True, **changes}
        self.state["trade_preview"] = order
        argv = SimpleNamespace(reco_detail=detail(first))
        trade.ManualTwoCityBusinessSellReportReadyAction().run(None, argv)
        if swap == "order":
            self.state["trade_preview"] = order.copy()
        elif swap == "leg":
            self.state["active_leg_index"] += 1
        frames = [(True, trade._ocr_entries_from_detail(detail(row), verified=True), [TITLE[0]])
                  for row in (changed(first, 5, "塔202军用无人机161,112"), middle, last)]
        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=frames) as read:
            trade._manual_two_city_settlement_report_visible(None, "ManualTwoCityCloseSellReportBefore")
        self.assertNotIn("sell_report_first_read", self.state)
        self.assertNotIn("trade_preview", self.state)
        self.assertLessEqual(read.call_count, 3)
        return self.state["last_sell_settlement"]

    def test_pc_intermediate_frame_has_all_four_rows(self):
        result = self.replay()
        self.assertEqual((result["profit"], result["total"], result["tax"]), (1195245, 2635399, 47810))
        self.assertEqual(result["profit_rows"], [258300, 233211, 161112, 542622])
        self.assertEqual(result["profit_source"], "verified_report_rows")
        self.assertEqual(result["mismatches"], [])

    def test_mumu_normal_headline_and_missing_headline(self):
        quote = dict(profit=628149, total=1879182, tax_rate_bp=500)
        first = changed(changed(ADB, 7, "481.580"), 3, "：145,380")
        result = self.replay(ADB, ADB, first, **quote)
        self.assertEqual(result["profit"], 628149)
        self.assertNotIn("profit_source", result)
        sample = changed(ADB, 5, "余:92,466")
        result = self.replay(changed(sample, 7, "481.580"), changed(first, 7, "6,28"), first, **quote)
        self.assertEqual(result["profit"], 628149)
        self.assertEqual(result["profit_source"], "verified_report_rows")

    def test_no_combining_partial_frames_or_stripping_minus(self):
        for row in (changed(PC, 5, "阿161,112"), changed(PC, 5, "阿：-161,112"),
                    changed(PC, 5, "阿：161,112", .6), changed(PC, 5, "阿：161,11"),
                    changed(PC, 5, "阿：161,112:000"), changed(PC, 5, "阿2：161,112"),
                    PC + (("−", (881, 413, 6, 12), .9),),
                    PC + (("231,211", PC[4][1], .99),),
                    PC[:4] + PC[5:], changed(PC, 8, "买入结算报告")):
            with self.subTest(row=row):
                self.assertIsNone(self.replay(row)["profit"])
        self.assertEqual(trade._sell_ranking_fields(trade._ocr_entries_from_detail(
            detail(changed(PC, 5, "阿：−161,112")), verified=True))[2], -161112)

    def test_same_leg_preview_tax_experience_and_amount_must_agree(self):
        for swap in ("order", "leg"):
            self.assertIsNone(self.replay(swap=swap)["profit"])
        for k,v in (("selected", False), ("dispatched", False), ("profit", 1195244),
                    ("total", 2635398), ("tax_rate_bp", 500)):
            with self.subTest(key=k):
                self.assertIsNone(self.replay(**{k:v})["profit"])
        for index, text in ((0, "2635398"), (1, "47810"), (1, "47810(5.0%税率)"),
                            (1, "47811(4.0%税率)"), (2, "1195244"), (4, "233,212")):
            for field,frame in (("middle", PC), ("last", LAST), ("first", FIRST)):
                with self.subTest(index=index, text=text, field=field):
                    self.assertIsNone(self.replay(**{field: changed(frame,index,text)})["profit"])
        self.assertEqual(self.replay(last=changed(LAST,7,"1,195,244"))["profit"], 1195244)


if __name__ == "__main__":
    unittest.main()
