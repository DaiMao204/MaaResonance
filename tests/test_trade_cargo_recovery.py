"""Replay native OCR boxes and anonymized 720p cargo strips from both clients."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_live_followup import page
from tests.test_trade_runtime_fix import ROOT, trade


def row(text, box, score=.99):
    return dict(text=text, box=box, score=score)


class CargoRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        with np.load(ROOT / "tests/fixtures/numeric_ocr/cargo_recovery.npz") as source:
            self.strips = dict(source)
        self.image[360:432, 1070:1280] = self.strips["adb"]
        self.image[8:56, 935:1055] = self.strips["map"]
        self.adb = row("411170", [1180, 385, 65, 20], .966906)
        self.pc = row("108511096", [1154, 383, 91, 22], .95744)
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=self.image))
        self.context = Mock()

    def replay(self, source, used="4", capacity="1170", *, score=.99, initial=(), extra=()):
        self.context.run_recognition.reset_mock()
        self.context.run_recognition.side_effect = [
            page(source, *extra).reco_detail,
            page(row(used, [1181, 387, 15, 19], score)).reco_detail,
            page(row(capacity, [1207, 387, 39, 19])).reco_detail,
        ]
        return trade._manual_two_city_read_buy_page_cargo_load(self.context, list(initial))

    def test_native_merged_boxes_reread_same_frame_without_plan(self):
        # MuMu #64 and PC, observed with the in-memory Maa controller.
        for name, source, used, capacity, crops in (
            ("adb", self.adb, 4, 1170, [[1181, 387, 15, 19], [1207, 387, 39, 19]]),
            ("pc", self.pc, 1085, 1096, [[1153, 387, 42, 19], [1205, 387, 41, 19]]),
        ):
            with self.subTest(client=name):
                self.image[360:432, 1070:1280] = self.strips[name]
                self.capture.reset_mock()
                load, texts, probed = self.replay(source, str(used), str(capacity))
                self.assertTrue(probed)
                self.assertEqual((load["used"], load["capacity"]), (used, capacity))
                self.assertEqual(texts, [source["text"], f"{used}/{capacity}"])
                self.capture.assert_called_once()
                calls = self.context.run_recognition.call_args_list
                self.assertEqual(len(calls), 3)
                for call, roi in zip(calls[1:], crops):
                    node, image, override = call.args
                    self.assertIs(image, self.image)
                    self.assertTrue(override[node]["only_rec"])
                    self.assertEqual(override[node]["roi"], roi)

    def test_no_extra_ocr_when_clear_or_conflicting(self):
        field = dict(text="4/1170", center_x=1212, center_y=395, score=.97)
        self.assertFalse(self.replay(self.adb, initial=[field])[2])
        self.capture.assert_not_called()
        self.assertIsNone(self.replay(self.adb, initial=[field, dict(field, text="0/1170")])[0])
        self.context.run_recognition.assert_called_once()
        for other in (dict(self.adb, text="411171"), dict(self.adb, text="+", score=.32)):
            self.assertIsNone(self.replay(self.adb, extra=[other])[0])
            self.context.run_recognition.assert_called_once()

    def test_missing_slash_false_one_and_selected_cart_cannot_authorize_cleanup(self):
        for kind in ("missing", "vertical", "broken", "cart"):
            with self.subTest(kind=kind):
                self.image[360:432, 1070:1280] = self.strips["cart" if kind == "cart" else "adb"]
                if kind == "broken":
                    self.image[396, 1198:1203] = 0
                elif kind != "cart":
                    self.image[385:406, 1198:1203] = 0
                    if kind == "vertical":
                        self.image[390:403, 1199:1201] = 255
                self.assertIsNone(self.replay(self.pc if kind == "cart" else self.adb)[0])
                self.context.run_recognition.assert_called_once()

    def test_narrow_ocr_losing_the_yellow_prefix_is_still_a_selected_cart(self):
        for name, suffix in (("pc", "1085/1096"), ("adb", "4/1170"), ("cart", "941/1096")):
            with self.subTest(strip=name):
                self.image[360:432, 1070:1280] = self.strips[name]
                load, _, probed = self.replay(
                    row(suffix, [1154, 383, 91, 22]),
                    initial=[dict(text="1+", center_x=1140, center_y=395, score=.65),
                             dict(text=suffix, center_x=1205, center_y=395, score=.99)],
                )
                self.assertTrue(probed)
                self.context.run_recognition.assert_called_once()
                if name == "cart":
                    self.assertIsNone(load)
                else:
                    self.assertEqual(load["used"], int(suffix.split("/")[0]))

    def test_scattered_yellow_artifacts_are_not_pending_cart_digits(self):
        for name, source, used, capacity in (("pc", self.pc, "1085", "1096"), ("adb", self.adb, "4", "1170")):
            with self.subTest(client=name):
                self.image[360:432, 1070:1280] = self.strips[name]
                self.image[388, 1101] = (0, 204, 255)
                self.image[390:393, 1112:1116] = (0, 204, 255)
                self.image[404, 1120:1137] = (0, 204, 255)
                self.assertFalse(trade._manual_two_city_pending_cart_strip(self.image))
                self.assertEqual(self.replay(source, used, capacity)[0]["used"], int(used))
        # Even if only the plus sign survives, the suffix is not a baseline.
        self.image[385:406, 1165:1173] = self.strips["cart"][25:46, 95:103]
        self.assertTrue(trade._manual_two_city_pending_cart_strip(self.image))

    def test_weak_digits_wrong_capacity_and_unsupported_merges_fail_closed(self):
        for source, args in (
            (dict(self.adb, score=None), {}), (dict(self.adb, score=.65), {}),
            (self.adb, {"score": .4}), (self.adb, {"used": "41"}),
            (self.adb, {"capacity": "1171"}), (dict(self.adb, text="421170"), {}),
            (dict(self.adb, text="4+1170"), {}), (dict(self.adb, box=[1210, 385, 35, 20]), {}),
        ):
            with self.subTest(source=source, args=args):
                self.assertIsNone(self.replay(source, **args)[0])
        self.assertEqual(self.replay(dict(self.adb, text="41170"))[0]["used"], 4)

    def test_route_map_reuses_real_slash_and_normal_read_needs_no_retry(self):
        for text, count in (("747/1096", 1), ("74711096", 3)):
            self.context.run_recognition.reset_mock()
            self.context.run_recognition.side_effect = [
                page(row(text, [965, 23, 72, 17])).reco_detail,
                page(row("747", [964, 23, 31, 19])).reco_detail,
                page(row("1096", [999, 23, 40, 19])).reco_detail,
            ]
            load, _ = trade._manual_two_city_map_cargo(self.context)
            self.assertEqual(load, {"used": 747, "capacity": 1096})
            self.assertEqual(self.context.run_recognition.call_count, count)
