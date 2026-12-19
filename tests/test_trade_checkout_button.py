"""Checkout OCR may join the upload glyph to 卖出 while misreading the cargo separator."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from tests.test_trade_runtime_fix import trade


def box(text, x, y, w, h=28, score=.99):
    return dict(text=text, x=x, y=y, w=w, h=h, center_x=x+w/2, center_y=y+h/2, score=score)


class SellButtonTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.label = box("卖出", 1053, 630, 47, 32)
        self.button = box("企卖出", 1007, 631, 93, 31, .743)
        self.headings = [box("预计卖出", 879, 91, 86), box("卖出总价（税后）", 868, 572, 124, 19)]
        self.cart = [box("全部取消", 1143, 90, 103), box("1480075", 1179, 572, 65),
                     box("755623", 1187, 536, 56), box("5.0%", 1201, 504, 42)]
        self.check = self.enterContext(patch.object(trade, "_manual_two_city_ocr_entries_from_image"))
        self.check.return_value = (True, [self.label], ["卖出"])
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))

    def read(self, entries, image=True):
        return trade._manual_two_city_trade_preview(
            None, "sell", frame=(True, entries, [b["text"] for b in entries]),
            snapshot=self.image if image else None,
        )

    def test_pc_and_mumu_merge_plus_cargo_and_overload(self):
        for cap, before, delta, fields in (
            (1096, 1130, 1125, ["1130-112511096"]),
            (1170, 1235, 1233, ["1235-1233 / 1170"]),
            (1170, 220, 211, ["220-211", "11170"]),
        ):
            with self.subTest(fields=fields):
                self.state["sell_page_cargo"] = dict(used=before, capacity=cap)
                rows = [box(s, 1114+70*i, 386, 60) for i, s in enumerate(fields)]
                self.check.reset_mock()
                v = self.read([self.button, *self.headings, *self.cart, *rows])
                self.assertEqual(v, dict(side="sell", target=(1076, 646), selected=True,
                                         load=dict(initial=before, delta=delta, capacity=cap),
                                         profit=755623, total=1480075, tax_rate_bp=500))
                self.check.assert_called_once()
                self.assertIs(self.check.call_args.args[3], self.image)
                self.assertEqual(self.check.call_args.kwargs["roi"], [1046, 627, 61, 42])

    def test_unrelated_or_conflicting_controls_never_use_a_suffix(self):
        for b in (dict(text="不卖出"), dict(text="取消卖出"), dict(score=.69),
                  dict(x=900), dict(w=60), dict(score=None)):
            with self.subTest(b=b), self.assertRaisesRegex(ValueError, "交易按钮"):
                self.read([dict(self.button, **b), *self.headings, *self.cart])
        for headings in (self.headings[1:], self.headings[:1], [*self.headings, self.button],
                         [*self.headings, box("取消", 1060, 635, 60, score=.12)],
                         [*self.headings, box("预计买入", 879, 91, 87, score=.4)],
                         [*self.headings, box("是否确认", 600, 320, 90)]):
            with self.assertRaisesRegex(ValueError, "交易按钮"):
                self.read([self.button, *headings, *self.cart])
        with self.assertRaisesRegex(ValueError, "交易按钮"):
            self.read([self.button, *self.headings, *self.cart], image=False)
        self.assertEqual(self.read([self.label, *self.headings, *self.cart])["target"], (1076, 646))
        self.check.assert_not_called()

    def test_local_label_must_be_unique_strong_and_in_place(self):
        for labels in ([], [self.label, self.label], [dict(self.label, text="买入")],
                       [dict(self.label, score=.89)], [dict(self.label, center_x=1010)]):
            self.check.return_value = (True, labels, [])
            with self.assertRaisesRegex(ValueError, "交易按钮"):
                self.read([self.button, *self.headings, *self.cart])

    def test_combined_weak_cargo_and_amount_are_still_missing(self):
        rows = [self.button, *self.headings, self.cart[0], self.cart[2],
                box("1", 1102, 384, 11, score=.49), box("235-233/1170", 1114, 384, 120),
                box("1480075", 1179, 572, 65, score=.39)]
        v = self.read(rows)
        self.assertIsNone(v["load"])
        self.assertIsNone(v["total"])
        self.assertTrue(v["selected"])
