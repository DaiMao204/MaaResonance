"""Replay cargo boxes and cropped 720p numeric fields from the ADB runs."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.numeric_glyphs import matches_numeric_strip
from maa_resonance.logic.numeric_ocr import (
    parse_amount, parse_cart, parse_fraction, parse_percentage, selection_count, unique_value,
)
from maa_resonance.logic.trade_parser import parse_trade_tax_rate
from tests.test_trade_runtime_fix import trade

FIXTURES = Path(__file__).parent / "fixtures" / "numeric_ocr"


def detail(boxes):
    return SimpleNamespace(all_results=boxes, hit=True)


def ocr(text, x, y):
    return {"text": text, "box": [x, y, 25, 15], "score": 0.96}


class NumericOcrRegression(TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.strips = self.enterContext(np.load(FIXTURES / "trade_720p.npz", allow_pickle=False))

    def test_original_pair_sequence_including_before_and_after_selection(self):
        pairs = json.loads((FIXTURES / "cargo_pairs.json").read_text(encoding="utf-8"))
        expected = {
            "handfull": [2, 33, 62, 116, 208, 325, 325, 426, 527, 688, 849, 849, 1000, 1000,
                         0, 31, 60, 114, 206, 206],
            "steady": [0, 31, 60, 114, 206, 206],
            "loaded": [2, 33, 62, 116, 208, 323, 323, 424, 525, 686, 847, 847, 998, 998],
        }
        for run, samples in pairs.items():
            self.assertEqual(len(samples), len(expected[run]))
            for frames, wanted in zip(samples, expected[run]):
                with self.subTest(run=run, wanted=wanted), patch.object(
                        trade, "_manual_two_city_ocr_detail", side_effect=[detail(boxes) for boxes in frames]):
                    result, _ = trade._manual_two_city_probe_buy_page_cargo_load(None, "Probe", 1170)
                    self.assertIsNotNone(result)
                    self.assertEqual((result["used"], result["capacity"]), (wanted, 1170))

    def test_ambiguous_values_do_not_turn_into_purchases(self):
        for left, right in (("0+2061/1170", "0+2061/1170"), ("0+206/1170", "0+201/1170")):
            with patch.object(trade, "_manual_two_city_ocr_detail",
                              side_effect=[detail([ocr(t, 1140, 386)]) for t in (left, right)]):
                self.assertIsNone(trade._manual_two_city_probe_buy_page_cargo_load(None, "Probe", 1170)[0])
        for base in (0, 2, 84):
            for added in range(1, 1171 - base):
                self.assertEqual(parse_cart(f"{base}＋{added}／1170", buying=True), (base, added, 1170))
            self.assertIsNone(parse_cart(f"{base}+{1171-base}/1170", buying=True))
        for invalid in ("1187-16/1170", "0-1/1170", "800-801/1170", "800+120/1170", "800-798311170"):
            self.assertIsNone(parse_cart(invalid, buying=False))

    def test_cropped_pixel_evidence_distinguishes_the_missing_slash(self):
        for key, text in {"steady": "0+206/", "handbook": "1187-1183/", "auto": "21+998/",
                          "tower": "800-798/", "unit1": "0+117/", "unit4": "0+2/", "loaded": "1009-1006/",
                          "reverse2": "1/4", "manualcandy": "3/4", "sell23": "1027-1027/"}.items():
            strip = self.strips[key][:, :111]
            with self.subTest(key=key):
                self.assertTrue(matches_numeric_strip(strip, text))
                self.assertFalse(matches_numeric_strip(strip, text.replace("/", "1")))
                self.assertFalse(matches_numeric_strip(strip, text.replace("/", "1/")))
                self.assertFalse(matches_numeric_strip(np.zeros_like(strip), text))

    def test_preview_uses_arrival_inventory_and_independent_quantity(self):
        for key, initial, change, raw, buying in (
                ("handbook", 1187, 1183, ["1187−1183/1170"], False),
                ("tower", 800, 798, ["800-798", "311170"], False),
                ("sell23", 1027, 1027, ["1027-1027 | 1170"], False),
                ("handfull", 0, 206, ["0+2061/ 1170"], True),
                ("steady", 0, 206, ["0+206", "11170"], True)):
            self.state.update(sell_page_cargo={"used": initial, "capacity": 1170},
                              buy_selection_initial_cargo_load={"used": initial, "capacity": 1170},
                              buy_selection_verified_cargo_load={"used": initial + change, "capacity": 1170})
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            img[382:410, 1095:1251] = self.strips[key]
            # A concurrent capture may have changed the controller cache.
            ctx = SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(cached_image=np.zeros_like(img))))
            fields = [ocr("买入" if buying else "卖出", 1050, 641), ocr("全部取消", 1150, 90),
                      ocr("448753", 1186, 540), ocr("851142", 1186, 573)]
            fields.extend(ocr(t, 1130 + i * 58, 386) for i, t in enumerate(raw))
            with self.subTest(key=key), patch.object(trade, "_manual_two_city_screencap", return_value=img) as capture, \
                    patch.object(trade, "_manual_two_city_ocr_detail_from_image", return_value=detail(fields)):
                result = trade._manual_two_city_trade_preview(ctx, "buy" if buying else "sell")
                self.assertEqual(result["load"], {"initial": initial, "delta": change, "capacity": 1170})
                capture.assert_called_once()
                if not buying:
                    trade._manual_two_city_validate_sale_load(self.state, result["load"])

    def test_all_quantity_readers_handle_vertical_separators_without_changing_amounts(self):
        for sep in ("/", "／", "|", "｜", "丨", "∣", "I", "l", "⁄", "∕"):
            with self.subTest(separator=sep):
                self.assertEqual(parse_cart(f"1027-1027 {sep} 1170", buying=False), (1027, 1027, 1170))
                self.assertEqual(parse_cart(f"0+1027 {sep} 1170", buying=True), (0, 1027, 1170))
                self.assertEqual(trade._manual_two_city_sell_inventory(
                    [{"center_x": 1180, "center_y": 395, "text": f"1027 {sep} 1170"}]),
                    {"used": 1027, "capacity": 1170})
                self.assertEqual(selection_count(f"1{sep}4", 4), 1)
                self.assertIsNone(parse_amount(f"1027{sep}1170"))

    def test_single_line_retry_requires_verified_inventory_and_consistent_cart(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[382:410, 1095:1251] = self.strips["sell23"]
        ctx = SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(cached_image=np.zeros_like(img))))
        self.state["sell_page_cargo"] = {"used": 1027, "capacity": 1170}
        fields = [ocr("卖出", 1050, 641), ocr("全部取消", 1150, 90), ocr("199556", 1186, 540),
                  ocr("716507", 1186, 573), ocr("1027-1027 ? 1170", 1112, 386)]
        for raw, ok in (("1027-1027/1170", True), ("1027-1026/1170", False),
                        ("1027-1027/1070", False), ("1028-1027/1170", False)):
            with patch.object(trade, "_manual_two_city_screencap", return_value=img) as capture, \
                    patch.object(trade, "_manual_two_city_ocr_detail_from_image",
                                 side_effect=[detail(fields), detail([]), detail([ocr(raw, 1112, 386)])]) as reread:
                self.assertEqual(bool(trade._manual_two_city_trade_preview(ctx, "sell")["load"]), ok)
                capture.assert_called_once()
                self.assertEqual([c.args[1] for c in reread.call_args_list], [
                    "ManualTwoCityCheckoutSell", "ManualTwoCityCheckoutSellLocation", "ManualTwoCityCheckoutSellLoad",
                ])
                for call in reread.call_args_list:
                    self.assertIs(call.args[3], img)

    def test_medicine_slider_against_inventory_and_predicted_fatigue(self):
        for raw, key, after, wanted in (("114", "reverse2", 776, 1), ("314", "manualcandy", 656, 3),
                                        ("1/4", "reverse2", 716, None), ("114", "reverse2", 656, None)):
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            img[452:477, 594:688] = self.strips[key]
            fields = [ocr("持有数量：4", 777, 233), ocr("使用后消除60点疲劳值", 510, 275),
                      ocr("836", 464, 372), ocr(str(after), 751, 371), ocr(raw, 619, 454)]
            with patch.object(trade, "_manual_two_city_screencap", return_value=img) as capture, \
                    patch.object(trade, "_manual_two_city_ocr_detail_from_image",
                                 side_effect=[detail(fields), detail([])]):
                self.assertEqual(trade._manual_two_city_medicine_popup(None, "popup")[-1], wanted)
                capture.assert_called_once()
        self.assertIsNone(selection_count("114", 4))
        self.assertIsNone(selection_count("114", 4, corroborated="2/4"))
        self.assertIsNone(selection_count("2/5", 4))
        self.assertEqual(selection_count("114", 4, before=836, after=776, unit=60), 1)
        self.assertEqual(selection_count("１／４", 4), 1)

    def test_localized_prices_percentages_and_invalid_compounds(self):
        self.assertEqual(parse_fraction("１，１８７ ／ １，１７０"), (1187, 1170))
        self.assertEqual(parse_amount("−1.254.770（税4%）"), -1254770)
        self.assertEqual(parse_amount("＋１５，１８３，３１７，９５７"), 15183317957)
        self.assertEqual(parse_percentage("０４．０％"), 0.04)
        self.assertEqual(parse_trade_tax_rate(["税率4%", "20%"]), 0.04)
        self.assertIsNone(parse_trade_tax_rate(["税率104%"]))
        self.assertIsNone(parse_trade_tax_rate(["税率4%", "税率5%"]))
        for text in ("3,40", "12.3", "1/4", "904/0", "1/2/3", "1-2", "2万", "5%"):
            self.assertIsNone(parse_amount(text))
        self.assertIsNone(unique_value([114, 114, None, 14]))
