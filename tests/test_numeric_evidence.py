"""Local OCR fields replayed from #53 PC and MuMu. No account names or identifiers."""
from itertools import permutations
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from maa_resonance.logic.fatigue import strength_status_from_texts
from maa_resonance.logic.numeric_ocr import (
    entry_score, normalize_ratio, parse_amount, parse_compact_amount, parse_fraction, read_fraction, trusted_entry,
)
from maa_resonance.logic.planning.ocr_amounts import entry_score as planning_score, parse_quoted_pair
from maa_resonance.logic.planning.prison_auto_guards import (
    parse_predeposit_modal_qty, parse_warehouse_modal_qty, warehouse_coin_unit_price, warehouse_receipt_coins,
)
from maa_resonance.logic.profile_parser import parse_cargo_capacity
from maa_resonance.logic.trade_parser import parse_trade_good_buy_lot
from tests.test_trade_runtime_fix import trade


def field(text, box=(617, 351, 47, 27), score=.99):
    return {"text": text, "box": list(box), "score": score}


class NumericEvidence(TestCase):
    def test_backup_lot_readers_keep_low_scores_and_competing_rows(self):
        # PC #41 DigitLot005_04_02Direct and MuMu #42 DigitLot002_02_02Direct.
        weak = field("225", (584, 653, 23, 7), .304987)
        another = field("4", (572, 372, 74, 35), .53347)
        good = field("35", (588, 221, 30, 22))
        for rows, result in (([good], 35), ([weak], None), ([another], None),
                             ([good, dict(good, text="119")], None),
                             ([good, dict(good, score=None, text="119")], None)):
            detail = SimpleNamespace(hit=True, all_results=rows)
            with patch.object(trade, "_manual_two_city_ocr_detail_from_image", return_value=detail):
                read = trade._manual_two_city_direct_digit_lot_ocr(None, "Lot", object(), [570, 220, 78, 33])
                self.assertEqual(read["buy_lot"], result)
            entries = trade._ocr_entries_from_detail(detail, include_score=True)
            self.assertEqual([c["value"] for c in trade._manual_two_city_icon_lot_candidates(entries)],
                             [] if result is None else [result])
        votes = [dict(value=v, source=str(i)) for i, v in enumerate([35, 35, 119, 119])]
        self.assertIsNone(trade._manual_two_city_select_product_lot_candidates(votes, 35)["buy_lot"])

    def test_score_policies_agree_and_legacy_missing_is_opt_in(self):
        row = {"text": "1/4"}
        self.assertTrue(trusted_entry(row))
        self.assertEqual(read_fraction([row]).status, "weak")
        self.assertEqual(read_fraction([row], require_score=False).value, (1, 4))
        for invalid in (None, True, False, float("nan"), float("inf"), -.1, 1.01, "bad"):
            row["score"] = invalid
            self.assertIsNone(entry_score(row))
            self.assertEqual(planning_score(row), 0)
            self.assertFalse(trusted_entry(row, min_score=0))
            self.assertEqual(read_fraction([row], require_score=False, min_score=0).status, "weak")
        self.assertEqual(read_fraction([]).status, "missing")
        self.assertEqual(read_fraction([field("114", score=.858338)]).status, "invalid")

    def test_normalization_is_idempotent_and_local_to_fractions(self):
        for separator in "/／|｜丨∣Il⁄∕":
            raw = f"１，１８７ {separator} １，１７０"
            self.assertEqual(normalize_ratio(normalize_ratio(raw)), "1,187/1,170")
            self.assertEqual(read_fraction([field(raw)]).value, (1187, 1170))
            self.assertIsNone(parse_amount(raw))
            self.assertIsNone(parse_compact_amount(raw))
        self.assertIsNone(parse_fraction("1/0"))
        self.assertIsNone(read_fraction([field("1/0")]).value)
        self.assertIsNone(read_fraction([field("1/1234")], max_digits=3).value)
        self.assertEqual(read_fraction([field("0/4")]).value, (0, 4))

    def test_split_needs_geometry_separator_and_every_score(self):
        pieces = (field("1", (617, 352, 11, 24)), field("/", (629, 351, 10, 27)),
                  dict(text="4", x=641, y=352, w=12, h=24, score=.95))
        for rows in permutations(pieces):
            self.assertEqual(read_fraction(rows, allow_split=True).value, (1, 4))
            self.assertIsNone(read_fraction(rows).value)
        first, slash, last = pieces
        for rhs in ("/4", "／4", "|4"):
            self.assertEqual(read_fraction([first, field(rhs, (628, 351, 27, 24))],
                                           allow_split=True).value, (1, 4))
        for rows in ([first, last], [first, dict(slash, score=.15), last],
                     [first, slash, dict(last, x=695)], [first, slash, dict(last, y=375)],
                     [first, slash, dict(last, x=625)], [first, dict(slash, text="1"), last],
                     [field("1"), field("/4")], [first, dict(slash, text="1/"), last]):
            self.assertIsNone(read_fraction(rows, allow_split=True).value, rows)

    def test_equal_boxes_do_not_outvote_conflicts(self):
        left, right = field("1/4"), field("2/4")
        self.assertEqual(read_fraction([left, left]).value, (1, 4))
        for rows in permutations((left, left, right)):
            self.assertEqual(read_fraction(rows).status, "conflict")
        detail = SimpleNamespace(all_results=[dict(left, score=None)], filtered_results=[left], best_result=left)
        raw = trade._ocr_entries_from_detail(detail, include_score=True)
        self.assertEqual(len(raw), 1)
        self.assertEqual(read_fraction(raw).value, (1, 4))
        detail.all_results.append(dict(right, score=.15))
        self.assertEqual(read_fraction(trade._ocr_entries_from_detail(detail, include_score=True)).status, "conflict")
        self.assertIsNone(read_fraction([left, field("3", score=.2)]).value)

    def test_compact_amounts_keep_rounded_balances_separate_from_debits(self):
        self.assertEqual(parse_compact_amount("12.3k"), 12300)
        self.assertEqual(parse_compact_amount("12.3k", balance_floor=True), 12250)
        self.assertEqual(parse_compact_amount("１２，２５１", balance_floor=True), 12251)
        self.assertEqual(parse_compact_amount("1 200 000"), 1200000)
        self.assertEqual(parse_compact_amount("3.25亿"), 325000000)
        self.assertIsNone(parse_compact_amount("3.25亿", allow_yi=False))
        self.assertEqual(parse_compact_amount("15.2b", allow_billions=True), 15200000000)
        for raw in ("1|4", "4I5", "15.2b", "1.2345k", "1,23", "1,2,345", "1 00", "-20", "1/3", "12.3"):
            self.assertIsNone(parse_compact_amount(raw), raw)

        def quote(raw):
            e = field(raw)
            return parse_quoted_pair(e, [e], lambda _: (10, 10), billion_balance_side="left")

        self.assertEqual(quote("15.2b / 180k"), (15200000000, 180000))
        self.assertIsNone(quote("180k / 15.2b"))


class NumericCrossDevice(TestCase):
    def test_selection_uses_stable_cart_evidence_not_an_overlapping_suffix(self):
        for capacity, used, first, second in (
            (1170, 180, [field("0+180", (1144, 388, 50, 15), .998185),
                         field("0/1170", (1189, 385, 56, 20), .889555)],
             field("0+180/1170", (1144, 385, 101, 20), .976269)),
            (1096, 253, [field("0+253", (1144, 388, 51, 15), .998487),
                         field("311096", (1189, 384, 55, 19), .85723)],
             field("0+253/1096", (1144, 388, 100, 15), .987265)),
        ):
            frames = [SimpleNamespace(hit=True, all_results=rows) for rows in (first, [second])]
            with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=frames):
                cargo, _ = trade._manual_two_city_probe_buy_page_cargo_load(None, "Cart", capacity)
                self.assertEqual((cargo["used"], cargo["capacity"]), (used, capacity))
            for invalid in (dict(second, text="0+254/1096"), dict(second, score=.12)):
                conflict = SimpleNamespace(hit=True, all_results=[second, invalid] if "254" in invalid["text"] else [invalid])
                with patch.object(trade, "_manual_two_city_ocr_detail", return_value=conflict):
                    self.assertIsNone(trade._manual_two_city_probe_buy_page_cargo_load(None, "Cart", capacity)[0])

    def test_pc_card_icon_and_adjacent_book_count_are_not_stock(self):
        # PC #53 SelectBuyGoodsPage: an icon at the title height OCRed as "4".
        card = [field("4", (515, 512, 22, 21), .705755), field("游戏卡带", (759, 513, 73, 23), .998842),
                field("693", (792, 576, 38, 20), .999764)]
        entries = trade._ocr_entries_from_detail(SimpleNamespace(all_results=card), include_score=True)
        self.assertIsNone(parse_trade_good_buy_lot(entries, 524.5))
        # MuMu book menu contains another counted item on the next row.
        menu = [field("进货采买书", (680, 155, 105, 24)), field("1056", (633, 178, 40, 24), .995935),
                field("179", (637, 260, 38, 24), .992255)]
        entries = trade._ocr_entries_from_detail(SimpleNamespace(all_results=menu), include_score=True)
        self.assertEqual(trade._manual_two_city_book_inventory_from_entries(entries), 1056)
        self.assertIsNone(trade._manual_two_city_book_inventory_from_entries(entries + [dict(entries[1], text="105")]))
        self.assertIsNone(trade._manual_two_city_book_inventory_from_entries([entries[0], dict(entries[1], score=.15)]))

    def test_map_cargo_requires_one_complete_field_from_a_single_frame(self):
        # launchtrade ManualTwoCityMapCargo001 on each manual and automatic leg.
        for raw, box, score, expected in (
            ("1023/1096", (956, 23, 82, 18), .999807, (1023, 1096)),
            ("748/1096", (965, 23, 74, 18), .999736, (748, 1096)),
            ("1028/1096", (957, 23, 81, 18), .999886, (1028, 1096)),
            ("746/1096", (965, 23, 72, 17), .999776, (746, 1096)),
            ("842/1170", (964, 21, 75, 21), .999695, (842, 1170)),
            ("914/1170", (965, 23, 72, 17), .999659, (914, 1170)),
            ("842/1170", (963, 19, 76, 23), .999266, (842, 1170)),
            ("914/1170", (965, 23, 72, 17), .999735, (914, 1170)),
        ):
            detail = SimpleNamespace(hit=True, all_results=[field(raw, box, score)])
            with self.subTest(raw=raw), patch.object(trade, "_manual_two_city_ocr_detail", return_value=detail) as ocr:
                result, _ = trade._manual_two_city_map_cargo(None)
                self.assertEqual(result, dict(used=expected[0], capacity=expected[1]))
                ocr.assert_called_once()
        original = field("748/1096", (965, 23, 74, 18))
        for extra in (dict(original, text="743/1096"), dict(original, text="748/1097"),
                      dict(original, text="748/1096", score=None), dict(original, text="8", score=.15)):
            rows = [original, extra] if extra["text"] != original["text"] else [extra]
            with patch.object(trade.time, "sleep"), patch.object(
                    trade, "_manual_two_city_ocr_detail", return_value=SimpleNamespace(hit=True, all_results=rows)):
                self.assertIsNone(trade._manual_two_city_map_cargo(None)[0])

    def test_prison_receipt_uses_coin_column_not_gem_count_or_icon(self):
        # PC windowExtra / ADB wakeother, PrisonPlanWhTop. The right pill has a '+'.
        for gold, icon, gems in (
            (field("622371466", (947, 26, 104, 18), .999853), field("0", (1075, 11, 51, 46), .151279),
             field("6950+", (1191, 25, 70, 21), .967905)),
            (field("15199446443", (930, 25, 122, 20), .999780), field("0", (1076, 10, 46, 48), .063862),
             field("691483 +", (1170, 25, 91, 21), .962819)),
        ):
            self.assertEqual(warehouse_receipt_coins([gold, icon, gems]), int(gold["text"]))
            self.assertIsNone(warehouse_receipt_coins([icon, dict(gems, text="691483")]))
            self.assertIsNone(warehouse_receipt_coins([gold, dict(gold, text="673548")]))
            self.assertIsNone(warehouse_receipt_coins([dict(gold, score=.4)]))
            self.assertIsNone(warehouse_receipt_coins([dict(gold, text="15.2B")]))

    def test_slider_and_warehouse_do_not_accept_the_first_plausible_quantity(self):
        self.assertEqual(parse_warehouse_modal_qty([field("1/0")]), (1, 0))
        self.assertIsNone(parse_predeposit_modal_qty([field("1/0")]))
        for rows in ([field("1/5"), field("5/5")], [field("10/2")], [field("2/4", score=.05)],
                     [field("2/4"), field("3")], [field("10/2/20")], [field("1/5", score=None)]):
            for parser in (parse_warehouse_modal_qty, parse_predeposit_modal_qty):
                self.assertIsNone(parser(rows))
                self.assertIsNone(parser(rows[::-1]))
        price = field("10,000", (484, 432, 67, 30))
        self.assertEqual(warehouse_coin_unit_price([price]), 10000)
        for extra in (dict(price, score=.15), dict(price, text="10,00"), dict(price, text="1,000")):
            self.assertIsNone(warehouse_coin_unit_price([price, extra]))

    def test_profile_does_not_split_standalone_capacity_or_take_highest(self):
        self.assertEqual(parse_cargo_capacity(["1217"]), 1217)
        self.assertEqual(parse_cargo_capacity(["011096"]), 1096)
        self.assertEqual(parse_cargo_capacity(["载货量", "１３｜５４５"]), 545)
        self.assertIsNone(parse_cargo_capacity(["1/1217", "1/1199"]))
        self.assertIsNone(parse_cargo_capacity(["0/1170", "0/0"]))
        for node, rect in (("AccountProfilePrestigeCargoOcr", (520, 251, 68, 21)),
                           ("AccountProfileCargoCapacityOcrFallback", (1180, 384, 65, 21))):
            rows = [field("2/1096", rect), field("100", (1170, 24, 80, 21))]
            argv = SimpleNamespace(node_name=node, reco_detail=SimpleNamespace(all_results=rows))
            with patch.object(trade, "_record_cargo_capacity", return_value={"ok": True}) as record, \
                    patch.object(trade, "_json_payload"):
                self.assertTrue(trade.ProfileCargoReadAction().run(None, argv))
                record.assert_called_once_with(["2/1096"])

    def test_fatigue_and_lot_never_pick_largest_conflicting_value(self):
        self.assertIsNone(strength_status_from_texts(["110", "/904", "/920"]))
        self.assertIsNone(strength_status_from_texts(["110", "710", "/904"]))
        self.assertEqual(strength_status_from_texts(["923|920+"])["remaining"], 0)
        self.assertEqual(trade._manual_two_city_read_percent_from_texts(["＋１２．５％"]), 12.5)
        self.assertIsNone(trade._manual_two_city_read_percent_from_texts(["12.5%", "20%"]))
        stock = dict(text="35", center_x=603, center_y=238, score=.97)
        price = dict(stock, text="947", center_x=810)
        self.assertEqual(parse_trade_good_buy_lot([price, stock], 166), 35)
        for row in (dict(stock, text="19"), dict(stock, text="1|4"), dict(stock, score=.15)):
            self.assertIsNone(parse_trade_good_buy_lot([stock, row], 166, expected_lot=35))
