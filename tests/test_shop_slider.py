"""#94 headquarters slider strips and offline transaction fault injection.

Only x=560:720, y=350:380 from the original 1280x720 BGR images is retained.
The purchase examples simulate control taps, balances and prices.
"""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic import auto_shop as logic
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


FIXTURE = Path(__file__).resolve().parent / "fixtures/shop_quantity/hq94.npz"


def frame(key):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    with np.load(FIXTURE, allow_pickle=False) as strips:
        image[350:380, 560:720] = strips[key]
    return image


def row(text, x=617, y=352, score=.98):
    return dict(text=str(text), box=[x, y, 44, 25], score=score)


def native_replay():
    from tests.offline_ocr import OfflineOCR

    ocr = OfflineOCR(Path(__file__).resolve().parents[1])
    reads = []

    def recognize(name, image, override):
        result = ocr.run_recognition(name, image, override)
        reads.append([name, [r.text for r in result.all_results] if result else []])
        return result

    ctx = SimpleNamespace(run_recognition=recognize)
    results = {}
    for key in ("adb_1", "adb_6", "adb_7", "pc_1", "pc_6", "pc_7"):
        image = frame(key)
        before = image.copy()
        reads.clear()
        pair = shop._local_quantity(ctx, image, "OfflineSlider", maximum=7)
        if pair != (int(key[-1]), 7) or not np.array_equal(image, before):
            raise AssertionError((key, pair, reads))
        results[key] = dict(pair=pair, reads=reads.copy())
    return results


class ShopSliderTests(unittest.TestCase):
    def test_native_fraction_read(self):
        self.assertEqual(len(native_replay()), 6)

    def test_slash_required_and_other_marks_rejected(self):
        for key in ("pc_7", "adb_7", "pc_6", "adb_6"):
            image = frame(key)
            slash = image[353:376, 634:646]
            for fault in ("blank", "vertical", "reverse", "broken", "extra_digit", "no_digit", "rotated"):
                damaged = image.copy()
                if fault == "blank":
                    damaged[353:376, 634:646] = 0
                elif fault == "vertical":
                    damaged[353:376, 634:646] = 0
                    damaged[358:372, 639:641] = 255
                elif fault == "reverse":
                    damaged[353:376, 634:646] = slash[:, ::-1]
                elif fault == "broken":
                    damaged[363:365, 634:646] = 0
                elif fault == "extra_digit":
                    damaged[358:372, 601:608] = 255
                elif fault == "no_digit":
                    damaged[353:376, 646:665] = 0
                else:
                    damaged = damaged.transpose(1, 0, 2)
                with self.subTest(key=key, fault=fault), patch.object(shop, "ocr_roi", return_value=[row("717")]) as ocr:
                    self.assertIsNone(shop._local_quantity(None, damaged, "Test", maximum=7))
                    self.assertEqual(ocr.call_count, 2)

    def test_conflicts_weak_fraction_and_untrusted_enlargement_never_authorize(self):
        for key, first, last in (
            ("pc_7", [row("717")], [row("7/7", score=.6)]),
            ("adb_7", [row("717")], [row("7/7", score=None)]),
            ("pc_7", [row("717")], [row("717")]),
            ("adb_7", [row("717")], [row("7I7")]),
            ("adb_7", [row("717")], [row("7/8")]),
            ("pc_7", [row("717")], [row("7/7"), row("6/7")]),
            ("adb_6", [row("717")], [row("7/7")]),
            ("adb_7", [row("617")], [row("6/7")]),
            ("adb_7", [row("617")], [row("7/7")]),
            ("pc_7", [row("7/7", score=.4)], [row("7/7")]),
            ("adb_7", [row("7/7"), row("6/7")], [row("7/7")]),
        ):
            with self.subTest(key=key, first=first, last=last), patch.object(
                shop, "ocr_roi", side_effect=[first, [row("717")], last],
            ):
                self.assertIsNone(shop._local_quantity(None, frame(key), "Test", maximum=7))

    def test_quantity_recovery_preserves_item_currency_price_and_actual_target(self):
        for key, target, price, fault, expected in (
            ("pc_7", 7, 530000, "", True),
            ("adb_7", 7, 530000, "", True),
            ("adb_6", 6, 320000, "", True),
            ("adb_6", 7, 530000, "", False),
            ("pc_7", 6, 530000, "", False),
            ("pc_7", 7, 53000, "", False),
            ("adb_7", 7, 530000, "currency", False),
            ("pc_7", 7, 530000, "name", False),
        ):
            image = frame(key)
            image[430:471, 608:640] = (210, 90, 155) if fault == "currency" else (45, 175, 230)
            item = "提神棒棒糖"
            raw = key[-1] + "17"

            def ocr(_, img, tag, roi):
                if roi == shop.SHOP_POPUP_ROI:
                    return [row("取消", 321, 517), row("确定", 956, 518), row("售价", 533, 438),
                            row("自观测胶卷" if fault == "name" else item, 586, 302),
                            row(raw), row(price, 644, 442)]
                return [row(key[-1] + "/7" if roi == logic.SHOP_QUANTITY_PROBE_ROI else raw)]

            initial = dict(item_name=item, cur_qty=1, max_qty=7, currency="gold", price=10000,
                           min_pt=(386, 377), max_pt=(892, 377), inc_pt=(826, 377), dec_pt=(447, 377))
            with self.subTest(key=key, target=target, price=price, fault=fault), patch.multiple(
                shop, safe_screencap=lambda *_: image, ocr_roi=ocr, tap_point=lambda *_: True,
                is_stopping=lambda *_: False, sleep_with_stop=lambda *_: True,
            ):
                result = shop._adjust_popup_quantity(None, "HQ", initial, target, shop_kind="hq", hq_unit_cost=10000)
                self.assertEqual(bool(result and result.get("cur_qty") == target and result.get("price")), expected)

    def test_headquarters_preserves_reserve_after_slider_recovery(self):
        # A single additional coin of reserve must demote the 530,000 tier.
        for key in ("pc_7", "adb_7"):
            for budget, expected in ((530000, [(7, 530000)]), (529999, [(6, 320000)])):
                selected = 1
                paid = []
                image = frame(key)
                image[430:471, 608:640] = image[621:651, 808:829] = (45, 175, 230)

                def tap(_, name, point):
                    nonlocal selected
                    if "Jump" in name:
                        selected = 7
                    elif "EscDec" in name:
                        selected -= 1
                        image[350:380, 560:720] = frame(key[:-1] + "6")[350:380, 560:720]
                    return True

                def ocr(_, img, tag, roi):
                    if roi == shop.HQ_GRID_ROI:
                        return [row("提神棒棒糖", 804, 582), row("每周限购7/8", 815, 560), row(10000, 832, 620)]
                    if roi == shop.HQ_BALANCE_ROI:
                        return [row(3000000 + budget, 1032, 104)]
                    raw = "1/7" if selected == 1 else f"{selected}17"
                    if roi == shop.SHOP_POPUP_ROI:
                        return [row("取消", 321, 517), row("确定", 956, 518), row("售价", 533, 438),
                                row("提神棒棒糖", 586, 302), row(raw),
                                row({1: 10000, 6: 320000, 7: 530000}[selected], 644, 442)]
                    return [row(f"{selected}/7" if roi == logic.SHOP_QUANTITY_PROBE_ROI else raw)]

                def receipt(_, tag, card, quantity, kind, **kwargs):
                    paid.append((quantity, kwargs["total_price"]))
                    return True

                with self.subTest(key=key, budget=budget), patch.multiple(
                    shop, safe_screencap=lambda *_: image, ocr_roi=ocr, tap_point=tap,
                    is_stopping=lambda *_: False, sleep_with_stop=lambda *_: True, _confirm_shop_receipt=receipt,
                ):
                    rules = logic.parse_shop_buy_rules("提神棒棒糖:周*8", default_currency="gold")
                    ok, *_ = shop._run_black_moon_hq(None, "HQ", rules, 3000000, False, [], 0)
                    self.assertTrue(ok)
                    self.assertEqual(paid, expected)
