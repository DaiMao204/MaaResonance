"""Stock icons on the buy page. Only the icon is real, the OCR events are scripted."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_runtime_fix import trade


# 1280x720 BGR crops x=560..651, y=round(title_y+54)-30..+51.
# MuMu 2026-12-30: 9 unread on nine passes, 108 read as "8"/"08", 19 next row.
# PC and MuMu 2026-12-19: normal stock and a second lot of the same product.
ROWS = {
    "adb9_1": ("岚心锦服", 167.5, 9),
    "adb108": ("岚心锦服", 167.5, 9),
    "adb19": ("黑毛牛排", 285.5, 19),
    "pc3": ("树脂复合木板", 481.5, 3),
    "adb3": ("树脂复合木板", 471.5, 3),
    "pc6": ("树脂复合木板", 493.5, 3),
}


def frame(key):
    image = np.zeros((720, 1280, 3), np.uint8)
    top = round(ROWS[key][1] + 54)
    with np.load(Path(__file__).parent / "fixtures/numeric_ocr/shelf_lot.npz", allow_pickle=False) as crops:
        image[top-30:top+52, 560:652] = crops[key]
    return image


def entry(text, box, score=.98):
    return {"text": text, "box": list(box), "score": score}


class ShelfLotTests(unittest.TestCase):
    def scan(self, key="adb9_1", *, image="fixture", lines=(("9", .936), ("9", .962)),
             direct=(), scaled=(), title=None, offset=0, extra=(), stop=0, expected=None,
             extra_row=(), page_has_digits=False):
        good, y, normal = ROWS[key]
        if isinstance(image, str):
            image = frame(key)
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=stop == -1))
        self.lines = []
        reads = iter(lines)

        def recognize(name, src, nodes):
            self.assertIs(src, image)
            node = nodes[name]
            self.assertEqual(node["action"], "DoNothing")
            rows = []
            if node.get("only_rec"):
                self.lines.append(node["roi"])
                value, score = next(reads)
                if value is not None:
                    rows = [entry(value, node["roi"], score)]
                if len(self.lines) == stop:
                    ctx.tasker.stopping = True
            elif node["roi"] == trade.PRODUCT_SCAN_LIST_ROI:
                rows = [entry(title or good, [729, int(y)-10+offset, 101, 21]), *extra]
            else:
                rows = list(extra_row)
            return SimpleNamespace(hit=bool(rows), all_results=rows)

        ctx.run_recognition = Mock(side_effect=recognize)
        taps = Mock()
        grab = Mock(return_value=None)
        with patch.object(trade, "_manual_two_city_screencap", grab), \
             patch.object(trade, "_manual_two_city_click", taps), \
             patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", side_effect=[
                 *(v.copy() for v in direct), *({} for _ in range(6))]), \
             patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", side_effect=[
                 *(v.copy() for v in scaled), *({} for _ in range(3))]):
            row = trade._manual_two_city_read_product_icon_lot_by_row(
                ctx, 1, 1, good, y, image=image, expected_lot=normal if expected is None else expected,
                page_has_digits=page_has_digits,
            )
        taps.assert_not_called()
        if image is not None:
            grab.assert_not_called()
        return row

    def test_missing_digit_needs_complete_same_frame_line_and_title(self):
        row = self.scan()
        self.assertEqual(row["buy_lot"], 9)
        self.assertTrue(row["trusted"])
        self.assertEqual(self.lines, [[560, 231, 55, 13], [569, 231, 46, 13]])
        self.assertEqual(row["candidate_selection"]["selected"]["independent_votes"], 1)
        self.assertEqual(row["candidate_selection"]["selected"]["sources"], ["icon_line"])

    def test_suffix_boxes_must_not_hide_the_first_two_digits(self):
        partial = ({"buy_lot": 8, "entries": [entry("8", [599, 232, 11, 13])]}, {},
                   {"buy_lot": 8, "entries": [entry("08", [596, 233, 14, 8])]})
        whole = {"variants": [{"variant": "scaled", "buy_lot": 108}]}
        row = self.scan("adb108", direct=partial, scaled=(whole, {}, whole.copy()))
        self.assertEqual(row["buy_lot"], 108)
        self.assertEqual(row["candidate_selection"]["selected"]["sources"], ["scaled:1:scaled", "scaled:3:scaled"])
        self.assertFalse(self.lines)
        self.assertIsNone(self.scan("adb108", direct=partial)["buy_lot"])
        # Keep both raw suffixes. Normalizing "08" to an integer would let
        # a different tens digit pass despite the contradiction.
        self.assertIsNone(self.scan("adb108", direct=partial, scaled=({"buy_lot": 128}, {"buy_lot": 128}))["buy_lot"])

    def test_normal_pc_and_mumu_lots_still_use_direct_consensus(self):
        for key, n in (("pc3", 3), ("adb3", 3), ("pc6", 6), ("adb19", 19)):
            with self.subTest(key=key):
                row = self.scan(key, direct=({"buy_lot": n}, {"buy_lot": n}))
                self.assertEqual(row["buy_lot"], n)
                self.assertFalse(self.lines)

    def test_mixed_digits_weak_text_and_low_stock_block_the_new_path(self):
        for direct in (({"buy_lot": 1},), ({"buy_lot": 8}, {"buy_lot": 9}),
                       ({"texts": ["1"], "entries": [entry("1", [603, 232, 7, 10], .23)]},)):
            with self.subTest(direct=direct):
                self.assertIsNone(self.scan(direct=direct)["buy_lot"])
                self.assertFalse(self.lines)
        self.assertIsNone(self.scan(scaled=({"variants": [{"buy_lot": 1, "variant": "scaled"}]},))["buy_lot"])
        self.assertFalse(self.lines)

    def test_partial_lines_missing_scores_and_signed_values_never_fill_a_missing_lot(self):
        for bad in ((None, None), ("9", None), ("9", .89), ("9", float("nan")), ("9", 1.01),
                    ("8", .99), ("09", .99), ("19", .99), ("-9", .99), ("9%", .99), ("9 9", .99)):
            with self.subTest(bad=bad):
                self.assertIsNone(self.scan(lines=(("9", .96), bad))["buy_lot"])

    def test_wrong_title_shift_stock_contradiction_and_stop(self):
        for kw in (dict(title="黑毛牛排"), dict(offset=12), dict(expected=0), dict(expected=19),
                   dict(extra=[entry("1", [600, 232, 9, 11], .15)]), dict(stop=-1), dict(stop=1), dict(stop=2)):
            with self.subTest(kw=kw):
                self.assertIsNone(self.scan(**kw)["buy_lot"])
                if "stop" in kw:
                    self.assertLessEqual(len(self.lines), max(kw["stop"], 0))

    def test_never_read_just_the_last_digit_or_guess_from_the_expected_lot(self):
        for key in ("adb19", "adb108", "pc3", "adb3", "pc6"):
            with self.subTest(key=key):
                self.assertIsNone(self.scan(key, expected=9)["buy_lot"])
        a = frame("adb9_1")
        sign, no_footer, flat = a.copy(), a.copy(), a.copy()
        sign[237:239, 594:599] = 255
        no_footer[244:251, 560:613] = 0
        flat[231:244, 602:610] = 255
        for bad in (sign, no_footer, flat, a[:240], np.zeros_like(a), a.astype(float), None):
            self.assertIsNone(self.scan(image=bad)["buy_lot"])

    def test_scaled_echo_or_wide_row_cannot_reinstate_a_proven_suffix(self):
        partial = ({"buy_lot": 8, "entries": [entry("8", [599, 232, 11, 13])]},)
        echo = {"variants": [{"variant": "scaled", "buy_lot": 8}]}
        row = self.scan("adb108", direct=partial, scaled=(echo, echo.copy()))
        self.assertIsNone(row["buy_lot"])
        records = [{"good": "岚心锦服", "status": "normal", "center_y": 167.5, "row_lot_ocr": row}]
        icon = dict(text="8", center_x=605, center_y=238, x=599, y=232, w=11, h=13, score=.99)
        self.assertFalse(trade._manual_two_city_named_icon_lots(
            [icon], {"岚心锦服": 9}, records, ["岚心锦服"], {},
        ))
        self.assertIsNone(self.scan("adb108", direct=partial, extra_row=[entry("8", [599, 232, 11, 13])])["buy_lot"])

    def test_new_digit_scan_rejects_prior_weak_text_and_mismatched_same_frame_evidence(self):
        for options in (dict(page_has_digits=True), dict(scaled=({"unresolved_digits": True},)),
                        dict(extra_row=[entry("3", [600, 230, 12, 12], .3)]),
                        dict(extra=[entry("可补充", [539, 214, 52, 20])])):
            with self.subTest(options=options):
                self.assertIsNone(self.scan(**options)["buy_lot"])
                self.assertFalse(self.lines)

    def test_single_read_uses_observed_digit_and_never_upgrades_a_partial_lot(self):
        self.assertIsNone(self.scan(expected=8)["buy_lot"])
        self.assertIsNone(self.scan(expected=8, lines=(("8", .99), ("8", .99)))["buy_lot"])
        self.assertIsNone(self.scan(expected=7, lines=(("7", .99), ("7", .99)))["buy_lot"])

    def test_a_clipped_box_does_not_authorize_a_larger_or_unrelated_value(self):
        partial = ({"buy_lot": 8, "entries": [entry("8", [599, 232, 11, 13])]},)
        same_crop = {"variants": [{"variant": v, "buy_lot": 108} for v in ("scaled", "contrast")]}
        self.assertIsNone(self.scan("adb108", direct=partial, scaled=(same_crop,))["buy_lot"])
        for n in (9, 18, 109, 1008):
            scaled = ({"buy_lot": n}, {"buy_lot": n})
            self.assertIsNone(self.scan("adb108", direct=partial, scaled=scaled)["buy_lot"])
        low = ({"buy_lot": 1, "entries": [entry("1", [599, 232, 11, 13])]},)
        row = self.scan("adb108", direct=low, scaled=(same_crop,))
        self.assertIsNone(row["buy_lot"])
        self.assertEqual(row["candidate_selection"]["low_candidates"][0]["value"], 1)
