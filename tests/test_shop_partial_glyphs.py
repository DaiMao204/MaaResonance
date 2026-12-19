"""Full OCR and rejection traces from the same MuMu headquarters frames."""
from unittest.mock import patch
import unittest

from tests.test_shop_quantity_fragments import dialog, frame, logic, row, shop


RIGHT = row("2", 646, 360, 12, 8, .141230)
BOTH = [row("7", 620, 358, 13, 11, .049214), row("2", 648, 360, 9, 8, .221182)]


def attempt(qty=3, *, key=None, wide=None, full=None, fault=None, price=None):
    sample = frame(key or f"adb_film{qty}")
    raw = full if full is not None else [row(f"{qty}14", score=.922875)]
    wide = wide if wide is not None else ([RIGHT] if qty == 3 else BOTH)
    price = price if price is not None else (1000000 if qty == 3 else 1800000)
    replies = dict(fault or {})
    reads = []

    def read(_ctx, img, name, roi):
        if roi == shop.SHOP_POPUP_ROI:
            return dialog(raw, price=price)
        if roi == shop.SHOP_QUANTITY_ROI:
            return wide
        if roi == shop.SHOP_SHORT_QUANTITY_ROI:
            return []
        assert roi in (shop.SHOP_QUANTITY_PROBE_ROI, shop.SHOP_QUANTITY_GRAY_ROI)
        kind = name.split("Qty")[-1]
        reads.append(kind)
        return replies.get(kind, [row(f"{qty}/4")])

    before = logic.parse_shop_confirm_popup(dialog([row("1/4")]), frame("adb_1"))
    with patch.multiple(shop, safe_screencap=lambda _: sample, sleep_with_stop=lambda *_: True,
                        tap_point=lambda *_: True, ocr_roi=read):
        offer = shop._adjust_popup_quantity(None, "Offline", before, qty, shop_kind="hq", hq_unit_cost=200000)
    valid = (shop._verified_popup_quantity(offer, "自观测胶卷", "gold") == qty
             and offer.get("price") == price)
    return valid, reads


class PartialSliderGlyphTest(unittest.TestCase):
    def test_same_client_crops_require_third_read_after_failed_raw_recognition(self):
        for qty in (3, 4):
            self.assertEqual(attempt(qty), (True, ["Contrast", "Threshold", "Gray"]))
            for kind in ("Contrast", "Threshold", "Gray"):
                for bad in ([], [row("2/4")], [row(f"{qty}/4", score=.89)], [row(f"{qty}14")],
                            [row(f"{qty}/4"), row("1/4", score=.05)]):
                    with self.subTest(qty=qty, kind=kind, bad=bad):
                        self.assertFalse(attempt(qty, fault={kind: bad})[0])

    def test_never_override_full_digits_conflicts_competing_boxes_or_missing_scores(self):
        for marks in (
            [dict(RIGHT, score=.25)], [dict(RIGHT, score=None)], [dict(RIGHT, text="2/4")],
            [dict(RIGHT, box=[646, 357, 14, 15])], [dict(RIGHT, box=[632, 361, 12, 8])],
            [dict(RIGHT, box=[620, 360, 12, 8])], [dict(RIGHT, box=[646, 358, 6, 5])],
            [RIGHT, RIGHT], [RIGHT, row("3/4")], [*BOTH, RIGHT], [BOTH[0], dict(BOTH[1], score=.9)],
        ):
            with self.subTest(marks=marks):
                self.assertFalse(attempt(wide=marks)[0])
        for marks in ([row("214")], [row("314", score=.899)], [row("314", score=None)],
                      [row("314"), row("214")], [row("2/4")], [row("314"), RIGHT]):
            with self.subTest(marks=marks):
                self.assertFalse(attempt(full=marks)[0])
        self.assertFalse(attempt(key="adb_film4")[0])
        self.assertFalse(attempt(price=599999)[0])
        self.assertFalse(attempt(qty=4, price=799999)[0])

    def test_missing_strokes_and_invalid_geometry_are_not_partial_glyphs(self):
        img = frame("adb_film3")
        self.assertTrue(logic.shop_quantity_clipped_digits(img, [RIGHT]))
        for y in (357, 364, 371):
            damaged = img.copy()
            damaged[y, 645:665] = 0
            self.assertFalse(logic.shop_quantity_clipped_digits(damaged, [RIGHT]))
        for invalid in (None, img[::2], img.transpose(1, 0, 2)):
            self.assertFalse(logic.shop_quantity_clipped_digits(invalid, [RIGHT]))
