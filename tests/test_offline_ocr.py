"""Regression for the rejected candidates previously lost in offline shop tests."""
from pathlib import Path
import unittest

from tests.offline_ocr import OfflineOCR
from tests.test_shop_quantity_fragments import frame, shop


class OfflineOCRTest(unittest.TestCase):
    def test_real_slider_misses_retain_rejected_boxes_in_position(self):
        context = OfflineOCR(Path(__file__).resolve().parents[1])
        cases = {
            "adb_film3": [("2", 646, 360, 12, 8, .141230)],
            "adb_film4": [("7", 620, 358, 13, 11, .049214), ("2", 648, 360, 9, 8, .221182)],
        }
        for key, expected in cases.items():
            with self.subTest(key=key):
                entries = shop.ocr_roi(context, frame(key), "RejectedQuantity", shop.SHOP_QUANTITY_ROI)
                self.assertEqual(len(entries), len(expected))
                for entry, row in zip(sorted(entries, key=lambda e: e["x"]), expected):
                    self.assertEqual(tuple(entry[k] for k in ("text", "x", "y", "w", "h")), row[:5])
                    self.assertAlmostEqual(entry["score"], row[5], delta=.01)
        blank = frame("adb_film3")
        blank.fill(0)
        self.assertEqual(shop.ocr_roi(context, blank, "RejectedQuantity", shop.SHOP_QUANTITY_ROI), [])
