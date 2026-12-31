"""Real stock pixels, deterministic OCR results. Never send input."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_runtime_fix import trade

FIXTURES = Path(__file__).parent / "fixtures/numeric_ocr"


def shelf():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    with np.load(FIXTURES / "shelf_11.npz", allow_pickle=False) as crops:
        for i, n in enumerate((11, 23, 62, 85)):
            image[134 + 120*i:254 + 120*i, 500:930] = crops[f"lot{n}"]
    return image


def box(text, roi, score):
    return dict(text=text, box=roi, score=score)


class ShelfDigitTest(unittest.TestCase):
    def run_scan(self, values=(("11", .977), ("11", .988)), *, title="岚心锦服",
                 earlier=(), extra=(), stop_after=0, direct=None, image=None, recheck=False, box_override=None,
                 wide=()):
        source = shelf() if image is None else image
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        reads = iter(values)
        self.line_rois = []

        def recognize(node, frame, override):
            self.assertIs(frame, source)
            data = override[node]
            self.assertEqual(data["action"], "DoNothing")
            rows = []
            if data.get("only_rec"):
                self.line_rois.append(data["roi"])
                text, score = next(reads)
                if text is not None:
                    rows = [box(text, box_override or data["roi"], score)]
                if len(self.line_rois) == stop_after:
                    ctx.tasker.stopping = True
            elif data["roi"] == trade.PRODUCT_SCAN_LIST_ROI:
                rows = [box(title, [762, 157, 71, 21], .999), *extra]
            else:
                rows = list(wide)
            return SimpleNamespace(hit=bool(rows), all_results=rows)

        ctx.run_recognition = Mock(side_effect=recognize)
        direct = direct or [{"texts": ["1"], "buy_lot": None}, {}, {}, {}, {}, {"texts": ["*11"]}]
        with (patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", side_effect=direct),
              patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
              patch.object(trade, "_manual_two_city_screencap") as grab,
              patch.object(trade, "_manual_two_city_click") as tap):
            kwargs = {"prior_entries": earlier} if earlier else {}
            if recheck:
                kwargs["recheck"] = True
            row = trade._manual_two_city_read_product_icon_lot_by_row(
                ctx, 1, 1, "岚心锦服", 167.5, image=source, expected_lot=9,
                page_has_digits=True, **kwargs,
            )
        tap.assert_not_called()
        grab.assert_not_called()
        return row

    def test_full_line_recovers_two_thin_digits(self):
        row = self.run_scan()
        self.assertEqual(row["buy_lot"], 11)
        self.assertTrue(row["trusted"])
        self.assertEqual(self.line_rois, [[560, 231, 55, 13], [569, 231, 46, 13]])
        self.assertEqual(row["candidate_selection"]["selected"]["independent_votes"], 1)

    def test_only_a_confirmed_fresh_named_line_clears_a_dispute(self):
        def read(**kwargs):
            return self.run_scan(recheck=True, direct=[{"buy_lot": 11}, {"buy_lot": 11}], **kwargs)

        row = read()
        self.assertEqual(row["buy_lot"], 11)
        self.assertEqual(row["candidate_selection"]["verified_digits"], "11")
        self.assertEqual(len(self.line_rois), 2)
        for kwargs in (dict(title="黑毛牛排"), dict(values=(("11", .99), ("1", .999))),
                       dict(image=np.zeros_like(shelf())), dict(stop_after=1)):
            with self.subTest(options=tuple(kwargs)):
                row = read(**kwargs)
                self.assertIsNone(row["buy_lot"])
                self.assertTrue(row["candidate_selection"]["digit_conflict"])
                self.assertNotIn("verified_digits", row["candidate_selection"])

    def test_template_labels_cover_each_decimal_digit_and_reject_bad_sets(self):
        from maa_resonance.logic.shelf_lot import _shelf_templates
        from maa_resonance.logic.numeric_glyphs import DigitTemplates
        from tempfile import TemporaryDirectory
        templates = _shelf_templates()
        self.assertEqual(set(templates.labels.tolist()), set(range(10)))
        self.assertTrue(np.isfinite(templates.features).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "incomplete.npz"
            np.savez(path, labels=np.arange(9, dtype=np.uint8),
                     glyphs=np.zeros((9, 13, 9), dtype=np.uint8))
            with self.assertRaises(ValueError):
                DigitTemplates.load(path, (13, 9))

    def test_rebuild_templates_from_anonymous_strips(self):
        from tempfile import TemporaryDirectory
        from tools.extract_shelf_digits import extract

        reference = Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz"
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "digits.npz"
            source = FIXTURES / "shelf_fields.npz"
            extract(source, target)
            with np.load(target, allow_pickle=False) as actual, np.load(reference, allow_pickle=False) as expected:
                self.assertEqual(set(actual.files), {"glyphs", "labels"})
                for key in actual.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
            with np.load(source, allow_pickle=False) as archive:
                rows = dict(archive)
            rows["numbers"][0] += 1
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, **rows)
            with self.assertRaises(ValueError):
                extract(bad, target)

    def scan_page(self, number="12", title="岚心锦服"):
        state = dict(product_scan_city="岚心城", product_scan_targets=["岚心锦服"],
                     product_scan_expected_buy_lots={"岚心锦服": 9},
                     product_scan_city_trade_due=True, product_scan_tax_rate=.05)
        argv = SimpleNamespace(custom_action_param={"page_index": 1}, reco_detail=SimpleNamespace(
            all_results=[box("岚心锦服", [762, 157, 71, 21], .99), box(number, [593, 231, 16, 11], .99)],
        ))
        entry = dict(text=title, x=762, y=157, w=71, h=21, center_x=797.5, center_y=167.5, score=.99)
        with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
              patch.object(trade, "_manual_two_city_screencap", return_value=shelf()),
              patch.object(trade, "_stock_frame_entries", return_value=[entry]),
              patch.object(trade, "_manual_two_city_ocr_entries", return_value=(False, [], [])),
              patch.object(trade, "_manual_two_city_update_city_product_statuses"),
              patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
            self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(None, argv))
        return state

    def test_previously_plausible_page_number_cannot_bypass_different_pixels(self):
        state = self.scan_page()
        self.assertFalse(state["product_scan_buy_lots"])
        self.assertEqual(state["product_scan_pages"][0]["focus_missing_buy_lot"], ["岚心锦服"])
        self.assertNotEqual(state["product_scan_stop_reason"], "all_targets_observed")
        self.assertEqual(self.scan_page("11")["product_scan_buy_lots"], {"岚心锦服": 11})
        self.assertFalse(self.scan_page("11", "黑毛牛排")["product_scan_buy_lots"])

    def test_icon_and_title_share_a_frame_and_only_identical_pixels_allow_title_reuse(self):
        for mode in ("same", "moved", "no_original", "stopped"):
            state = dict(product_scan_city="岚心城", product_scan_targets=["岚心锦服"],
                         product_scan_expected_buy_lots={"岚心锦服": 9},
                         product_scan_city_trade_due=True, product_scan_tax_rate=.05)
            frame = shelf()
            source = None if mode == "no_original" else frame.copy()
            if mode == "moved":
                source[155:174, 761:830] = 0
            page = SimpleNamespace(all_results=[box("岚心锦服", [762, 157, 71, 21], .99),
                                                box("11", [593, 231, 16, 11], .99)], raw_image=source)
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=mode == "stopped"),
                                  run_recognition=Mock(return_value=None))
            argv = SimpleNamespace(custom_action_param={"page_index": 1}, reco_detail=page)
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=frame) as grab,
                  patch.object(trade, "_stock_frame_entries", return_value=[]) as read_title,
                  patch.object(trade, "_manual_two_city_update_city_product_statuses") as write,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertEqual(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv), mode != "stopped")
                if mode == "stopped":
                    write.assert_not_called()
                    grab.assert_not_called()
                    ctx.run_recognition.assert_not_called()
                else:
                    grab.assert_called_once()
                    self.assertEqual(read_title.call_count, int(mode != "same"))
                    self.assertEqual(state["product_scan_buy_lots"], {"岚心锦服": 11} if mode == "same" else {})

    def test_ambiguous_direct_candidates_cannot_reuse_the_cached_lot(self):
        for values in ((11, 12), (12, 11, 11)):
            with self.subTest(values=values):
                row = self.run_scan(direct=[{"buy_lot": v} for v in values] + [{}] * 6)
                self.assertIsNone(row["buy_lot"])
                self.assertTrue(row["candidate_selection"].get("digit_conflict"))

    def test_conflicting_crops_need_the_wide_detector_and_complete_recognizer(self):
        def read(wide, first=("11", .997)):
            return self.run_scan(values=(first,), direct=[{"buy_lot": n} for n in (12, 11, 11)] + [{}]*3,
                                 wide=wide)
        correct = box("11", [592, 231, 18, 13], .993)
        self.assertEqual(read([correct])["buy_lot"], 11)
        for second, expected in ((("11", .99), 11), (("1", .999), None)):
            row = self.run_scan(values=(("11", .99), second),
                                direct=[{"buy_lot": n} for n in (12, 11, 11)] + [{}]*3,
                                wide=[dict(correct, score=.826362)])
            self.assertEqual(row["buy_lot"], expected)
        for bad in ([], [dict(correct, text="12")], [dict(correct, score=.6)],
                    [dict(correct, box=[601, 231, 9, 13])], [correct, dict(correct, text="1")]):
            self.assertIsNone(read(bad)["buy_lot"])
        self.assertIsNone(read([correct], ("12", .995))["buy_lot"])

    def test_native_short_boxes_are_not_full_quantity_votes(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        cases = (
            (14, 471, "7", [593,536,14,8], .933681),
            (55, 441, "07", [589,506,18,7], .800809),
            (59, 474.5, "76", [587,534,23,17], .977045),
            (62, 233, "76", [587,295,22,14], .995821),
            (73, 194, "5", [593,259,13,9], .998874),
        )
        with np.load(FIXTURES / "shelf_fields.npz", allow_pickle=False) as data:
            for index, center, text, xywh, score in cases:
                with self.subTest(number=data["numbers"][index]):
                    image = np.zeros((720, 1280, 3), np.uint8)
                    bottom = int(data["bottoms"][index])
                    image[bottom-22:bottom+6,560:615] = data["strips"][index]
                    line = verified_stock_line(image, bottom-22)
                    entries = trade._ocr_entries_from_detail(
                        SimpleNamespace(all_results=[box(text, xywh, score)]), include_score=True,
                    )
                    self.assertFalse(line.conflicts(entries, center))
                    self.assertIsNone(line.check(entries, line.rois()[0]).value)

        # A detector can cover a narrow 1 only partially, or pad a single
        # rounded glyph. A short detection still cannot prove a whole field.
        from maa_resonance.logic.shelf_lot import StockLine
        item = dict(text="3", x=588, y=656, w=17, h=8, center_x=596.5, center_y=660, score=.982974)
        self.assertFalse(StockLine(668, "230").conflicts([item], 591))
        self.assertTrue(StockLine(668, "230").conflicts([dict(item, w=27)], 591))

    def test_historical_fields_never_predict_another_quantity(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        with np.load(FIXTURES / "shelf_fields.npz", allow_pickle=False) as data:
            rows = list(zip(data["strips"], data["numbers"], data["bottoms"], data["frames"], strict=True))
        self.assertEqual(len(rows), 95)
        for i, (strip, quantity, bottom, frame) in enumerate(rows):
            with self.subTest(frame=frame, quantity=quantity):
                image.fill(0)
                top = int(bottom) - 22
                image[top:top+28,560:615] = strip
                line = verified_stock_line(image, top)
                if line is None:
                    self.assertIn(i, {6, 8, 27, 29, 42, 44})
                else:
                    self.assertEqual(line.digits, str(quantity))

    def test_missing_or_inconsistent_line_cannot_be_overridden_by_named_icon(self):
        row = self.run_scan((("11", .99), ("1", .998)))
        records = [dict(good="岚心锦服", center_y=167.5, status=trade.PRODUCT_STATUS_NORMAL,
                        row_lot_ocr=row)]
        icon = dict(text="12", center_x=601, center_y=236, score=.99, x=593, y=231, w=16, h=11)
        self.assertFalse(trade._manual_two_city_named_icon_lots(
            [icon], {"岚心锦服": 9}, records, ["岚心锦服"], {},
        ))

    def test_never_promote_partial_different_weak_or_malformed_lines(self):
        for value in (("1", .998), ("12", .999), ("111", .999), ("011", .999),
                      ("+11", .99), ("11%", .99), ("11", .71), ("11", None), (None, None)):
            with self.subTest(value=value):
                self.assertIsNone(self.run_scan((("11", .98), value))["buy_lot"])
        self.assertIsNone(self.run_scan((("1", .998), ("1", .998)))["buy_lot"])
        self.assertIsNone(self.run_scan(box_override=[600, 231, 15, 13])["buy_lot"])

    def test_wrong_row_depleted_interrupted_and_disputed_numbers(self):
        for options in (dict(title="黑毛牛排"), dict(stop_after=1), dict(stop_after=2),
                        dict(title="黑毛牛排", direct=[{"buy_lot": 11}, {}, {}, {}, {}, {}]),
                        dict(title="黑毛牛排", direct=[{"buy_lot": 11}, {"buy_lot": 11}]),
                        dict(extra=[box("可补充", [539, 214, 52, 20], .99)]),
                        dict(extra=[box("12", [592, 231, 16, 11], .98)]),
                        dict(earlier=[dict(text="12", center_x=601, center_y=236, score=.99)]),
                        dict(direct=[{"buy_lot": 12}, {}, {}, {}, {}, {}])):
            with self.subTest(options=options):
                self.assertIsNone(self.run_scan(**options)["buy_lot"])
                if options.get("stop_after"):
                    self.assertEqual(len(self.line_rois), options["stop_after"])

    def test_stem_count_leading_digit_and_background(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = shelf()
        for n, top in ((11, 222), (23, 340), (62, 460), (85, 580)):
            with self.subTest(n=n):
                field = verified_stock_line(image, top)
                self.assertIsNotNone(field)
                self.assertEqual(field.digits, str(n))
        for key, expected, top in (("adb108", "108", 222), ("adb19", "19", 340)):
            with np.load(FIXTURES / "shelf_lot.npz", allow_pickle=False) as crops:
                other = np.zeros_like(image)
                other[top-30:top+52, 560:652] = crops[key]
            self.assertEqual(verified_stock_line(other, top).digits, expected)
        blank, footer, sign = image.copy(), image.copy(), image.copy()
        blank[231:244, 592:601] = 140
        footer[244:252, 560:615] = 0
        sign[236:238, 584:590] = 255
        for bad in (None, image[:245], np.zeros_like(image), blank, footer, sign):
            self.assertIsNone(verified_stock_line(bad, 222))

    def test_mumu_partial_box_only_explains_the_glyph_under_it(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = np.zeros_like(shelf())
        with np.load(FIXTURES / "shelf_mumu.npz", allow_pickle=False) as crops:
            for first, values in ((134, (11, 23, 62, 85)), (200, (116, 137, 192, 259))):
                for i, n in enumerate(values):
                    y = first + 120*i
                    image[y:y+120, 500:930] = crops[f"lot{n}"]
                    self.assertEqual(verified_stock_line(image, y+87).digits, str(n))
        line = verified_stock_line(image, 525)
        # Raw page result over the middle of 192, same model as the log.
        fragment = dict(text="9", x=591, y=536, w=13, h=9, center_x=597.5, center_y=540.5, score=.969612)
        self.assertFalse(line.conflicts([fragment], 471))
        self.assertIsNone(line.check([fragment], line.rois()[0]).value)
        for bad in (dict(fragment, text="8"), dict(fragment, x=600, center_x=606.5),
                    dict(fragment, x=583, w=27), dict(fragment, score=None),
                    dict(fragment, text="1920"), dict(fragment, y=520, center_y=524.5)):
            self.assertTrue(line.conflicts([fragment, bad], 471), bad)
