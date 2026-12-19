"""Isolated 1280x720 HQ slider crops from PC and MuMu with injected OCR faults."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic import auto_shop as logic
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


FIXTURE = Path(__file__).parent / "fixtures/shop_quantity/hq105.npz"


def frame(key):
    img = np.zeros((720, 1280, 3), np.uint8)
    with np.load(FIXTURE, allow_pickle=False) as crops:
        img[350:380, 560:720] = crops[key]
    img[430:472, 610:642] = (45, 175, 230)
    return img


def row(text, x=617, y=351, w=47, h=27, score=.99):
    return dict(text=str(text), box=[x, y, w, h], score=score)


LEFT = row("4", 620, 360, 14, 10, .995)
FAINT_A = row("A", 647, 362, 11, 7, .157)
SLASH = row("/", 627, 357, 19, 10, .232)
RIGHT = row("4", 645, 356, 14, 13, .993)


def dialog(entries, *, name="自观测胶卷", price=200000):
    return [row("取消", 322, 518), row("确定", 956, 519), row("最少", 365, 365),
            row("售价", 535, 440), row(name, 588, 302), row(price, 648, 440), *entries]


def check_initial(rows=(SLASH, RIGHT), *, local=None, enlarged=None, mismatch="", stock=4):
    img = frame("adb_1")
    card = dict(name="自观测胶卷", remaining=stock, unit_cost=200000, currency="gold")
    if mismatch == "currency":
        img[430:472, 610:642] = (210, 90, 155)
    modal = dialog(rows, name="进货采买书" if mismatch == "name" else "自观测胶卷",
                   price=200001 if mismatch == "price" else 200000)
    if mismatch == "extra_price":
        modal.append(row(20000, 748, 440))
    if mismatch == "no_slash":
        img[353:376, 634:646] = 0
    parsed = logic.parse_shop_confirm_popup(modal, img)
    with (
        patch.object(shop, "tap_point", side_effect=AssertionError("No blind correction")),
        patch.object(shop, "ocr_roi", side_effect=[local or [row("1/4", score=.897)],
                                                  enlarged or [row("1/4", score=.997)],
                                                  [row("1/4", score=.993)]]),
    ):
        result = shop._recheck_shop_minimum(None, "HQ", parsed, card, "hq", image=img)
        return shop._verified_popup_quantity(result, card["name"], "gold")


def check_adjusted(*, rows=None, bare="414", whole="414", enlarged=None, second=None, price=60000,
                   key="pc_4", amount=4, name="进货采买书", currency="gold"):
    img = frame(key)
    if currency != "gold":
        img[430:472, 610:642] = (210, 90, 155)
    item, unit = ("自观测胶卷", 200000) if "film" in key else ("进货采买书", 15000)
    initial = logic.parse_shop_confirm_popup(dialog([row("1/4")], name=item, price=unit), frame("pc_1"))

    def read(_ctx, image, _name, roi):
        if roi == logic.SHOP_POPUP_ROI:
            return dialog([row(whole)], name=name, price=price)
        if roi == logic.SHOP_QUANTITY_ROI:
            return list(rows) if rows else [row(bare)]
        if roi == logic.SHOP_SHORT_QUANTITY_ROI:
            return [LEFT, FAINT_A]
        if roi == logic.SHOP_QUANTITY_PROBE_ROI:
            if second and "Threshold" in _name:
                return second
            return enlarged or [row("4/4", score=.980)]
        raise AssertionError(roi)

    with patch.multiple(shop, ocr_roi=read, safe_screencap=lambda _: img, tap_point=lambda *_: True,
                        sleep_with_stop=lambda *_: True):
        offer = shop._adjust_popup_quantity(None, "HQ", initial, amount, shop_kind="hq", hq_unit_cost=unit)
        return bool(offer and offer.get("cur_qty") == amount and offer.get("price"))


class ShopQuantityFragmentsTest(unittest.TestCase):
    def test_real_pc_and_mumu_layouts(self):
        self.assertTrue(check_adjusted())
        self.assertEqual(check_initial(), 1)
        self.assertEqual(check_initial(rows=(RIGHT, SLASH)), 1)
        self.assertTrue(check_adjusted(rows=[dict(LEFT, score=.506)]))
        self.assertFalse(check_adjusted(rows=[dict(LEFT, text="3", score=.506)]))
        self.assertFalse(check_adjusted(rows=[RIGHT]))

    def test_missing_or_contradictory_marks_never_recover(self):
        for rows in (
            (SLASH, RIGHT, LEFT), (SLASH, RIGHT, FAINT_A), (LEFT, RIGHT),
            (dict(SLASH, text="1"), RIGHT), (dict(SLASH, text="2/4"), RIGHT),
            (dict(SLASH, score=.85), RIGHT), (SLASH, dict(RIGHT, score=None)),
            (SLASH, dict(RIGHT, text="5")), (SLASH, dict(RIGHT, score=.5)),
            (dict(SLASH, box=[600, 354, 140, 21]), RIGHT),
            (SLASH, dict(RIGHT, box=[633, 352, 12, 16])),
        ):
            with self.subTest(rows=rows):
                self.assertIsNone(check_initial(rows=rows))
        for rows in (
            (LEFT, FAINT_A), (LEFT, FAINT_A, RIGHT), (LEFT, RIGHT), (LEFT, dict(FAINT_A, text="7")),
            (LEFT, dict(FAINT_A, score=None)), (LEFT, dict(FAINT_A, score=.7)),
            (dict(LEFT, text="3"), FAINT_A), (dict(LEFT, score=.67), FAINT_A),
            (dict(LEFT, box=[610, 366, 8, 10]), FAINT_A),
        ):
            with self.subTest(rows=rows):
                self.assertFalse(check_adjusted(rows=rows))

    def test_no_preference_for_expected_count_or_cost(self):
        for key in ("price", "currency", "name", "no_slash", "extra_price"):
            with self.subTest(key=key):
                self.assertIsNone(check_initial(mismatch=key))
        for kw in (dict(local=[row("2/4")]), dict(local=[row("1/4", score=.6)]),
                   dict(enlarged=[row("1/4", score=.89)]), dict(enlarged=[row("1/4"), row("1/4")]),
                   dict(enlarged=[row("114")]), dict(stock=3), dict(stock=5)):
            with self.subTest(kw=kw):
                self.assertIsNone(check_initial(**kw))
        for kw in (dict(key="pc_1"), dict(bare="314"), dict(whole="214"), dict(name="自观测胶卷"),
                   dict(price=6000), dict(price=59999), dict(currency="ticket"), dict(amount=3),
                   dict(second=[row("4/4", score=.89)]), dict(second=[row("3/4")]),
                   dict(second=[row("4/4"), row("4/4")]), dict(second=[row("414")]),
                   dict(enlarged=[row("4/4", score=.8999)]), dict(enlarged=[row("414")]),
                   dict(enlarged=[row("4/4"), row("3/4")]), dict(enlarged=[row("4/5")])):
            with self.subTest(kw=kw):
                self.assertFalse(check_adjusted(**kw))

    def test_both_clients_require_two_full_reads_and_allow_tiered_totals(self):
        for device in ("pc", "adb"):
            for quantity, cost in ((2, 500000), (3, 1000000), (4, 1800000)):
                with self.subTest(device=device, quantity=quantity):
                    kw = dict(key=f"{device}_film{quantity}", amount=quantity, price=cost,
                              name="自观测胶卷", whole=f"{quantity}14", bare=f"{quantity}14",
                              enlarged=[row(f"{quantity}/4")])
                    self.assertTrue(check_adjusted(**kw))
                    self.assertFalse(check_adjusted(**kw, second=[row("1/4")]))
                    self.assertFalse(check_adjusted(**dict(kw, price=quantity * 200000 - 1)))

    def test_cancel_waits_for_shelf_without_tapping_hint_or_resubmitting(self):
        for frames, expected in ((["modal", "hint", "blank", "shelf"], True),
                                 (["modal"] * 4, False), (["hint"] * 4, False),
                                 (["blank"] * 4, False), ([None], False)):
            def read(_, state, _tag, roi):
                if roi == shop.SHOP_POPUP_ROI and state == "modal":
                    return dialog([SLASH, RIGHT])
                if roi == shop.REWARD_POPUP_HINT_ROI and state == "hint":
                    return [row("触碰空白区域退出")]
                if roi == shop.SHOP_POPUP_ROI and state == "shelf":
                    return [row("空白录像带")]
                return []

            with (
                self.subTest(frames=frames),
                patch.object(shop, "safe_screencap", side_effect=frames),
                patch.object(shop, "ocr_roi", side_effect=read),
                patch.object(shop, "parse_hq_shop_cards", side_effect=lambda _, f: [] if f == "blank" else [f]),
                patch.object(shop, "tap_point", side_effect=AssertionError("No cancellation retry")),
                patch.object(shop, "sleep_with_stop", return_value=True),
            ):
                self.assertEqual(shop._hq_quote_closed(None, "HQ"), expected)
