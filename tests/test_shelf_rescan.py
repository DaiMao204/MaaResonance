"""Scrolling stock cards. The OCR inputs follow fixed observed and simulated frames."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_shelf_digits import FIXTURES, box, stock_frame
from tests.test_trade_runtime_fix import trade


class ShelfRescanTest(unittest.TestCase):
    def test_old_fragment_needs_a_full_read_even_with_prior_consensus(self):
        # MuMu pair 19. The old 6 and new title height are observed. The
        # full readings at x=583/589 are from pair 14. Simulate both possible
        # new list results, the other boxes, and pixels using in-game glyphs.
        good, focus = "象拔蚌", "玄武岩纤维"
        for mode in ("list", "direct", "empty_raw", "no_raw", "wrong_list", "wrong_icon", "wrong_field",
                     "weak_field", "no_field", "weak_line", "right", "duplicate", "old_6", "old_62",
                     "wrong_shape", "no_footer", "no_title", "stop", "pending"):
            state = dict(product_scan_city="远星大桥", product_scan_targets=[focus, good],
                         product_scan_focus_targets=[focus], product_scan_active_seen_goods=[focus],
                         product_scan_missing_trade_field_retry_count=2, product_scan_tax_rate=.05,
                         product_scan_expected_buy_lots={good: 54, focus: 83},
                         product_scan_buy_lots={good: 61, focus: 86}, product_scan_city_trade_due=True,
                         product_scan_stock_only=True, product_scan_statuses={good: "normal", focus: "normal"})
            old = [box(good, [777, 199, 56, 20], .999), box("陨铁矿", [778, 318, 55, 20], .999),
                   box("6", [600 if mode == "right" else 593, 274, 11, 10], .98825)]
            if mode == "duplicate":
                old.append(box("6", [592, 273, 10, 12], .99))
            new = [box("陨铁矿", [778, 299, 55, 20], .999)]
            if mode != "no_title":
                new.append(box(good, [777, 180, 56, 20], .999))
            if mode != "direct":
                new.append(box("62" if mode == "wrong_list" else "61", [591, 253, 20, 13], .998))
            old_image = stock_frame({"old_6": 6, "old_62": 62}.get(mode, 61), 286)
            if mode == "no_raw":
                old_image = None
            elif mode == "empty_raw":
                old_image = np.empty((0, 0, 3), np.uint8)
            elif mode == "wrong_shape":
                old_image = old_image[:590]
            image = stock_frame(61, 267)
            if mode == "no_footer":
                image[267:269] = 0
            argv = SimpleNamespace(custom_action_param={"page_index": 2},
                                   reco_detail=SimpleNamespace(all_results=old, raw_image=old_image))
            calls = []

            def recognize(node, frame, override):
                self.assertIs(frame, image)
                roi = override[node]["roi"]
                self.assertEqual(override[node]["action"], "DoNothing")
                rows = []
                if node.endswith("Title"):
                    rows = new
                elif node.startswith("ManualTwoCityProductScanIconLots"):
                    if mode != "direct":
                        rows = [box("62" if mode == "wrong_icon" else "61", [591, 253, 20, 13], .997)]
                elif node.endswith("Field"):
                    if mode != "no_field":
                        rows = [box("62" if mode == "wrong_field" else "61", [591, 253, 20, 13],
                                    .899 if mode == "weak_field" else .995)]
                elif override[node].get("only_rec"):
                    calls.append(roi)
                    score = {583: .997626, 589: .997602}.get(roi[0], .998)
                    rows = [box("61", roi, .899 if mode == "weak_line" and len(calls) == 2 else score)]
                    if mode == "stop":
                        ctx.tasker.stopping = True
                    if mode == "pending":
                        state["transaction_verification_required"] = True
                return SimpleNamespace(hit=bool(rows), all_results=rows)

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", side_effect=[image]) as capture,
                  patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 61}),
                  patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                  patch.object(trade, "_manual_two_city_click") as tap,
                  patch.object(trade, "_manual_two_city_update_city_product_statuses") as save,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                result = trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv)
                capture.assert_called_once()
                tap.assert_not_called()
                save.assert_not_called()
                if mode in ("stop", "pending"):
                    self.assertFalse(result)
                    self.assertNotIn("product_scan_pages", state)
                    continue
                self.assertTrue(result)
                page = state["product_scan_pages"][-1]
                ok = mode in ("list", "direct", "empty_raw", "no_raw")
                self.assertEqual(state["product_scan_buy_lots"].get(good), 61 if ok else None)
                self.assertEqual(page["stop_reason"] == "all_targets_observed", ok)
                self.assertEqual(page["focus_missing_buy_lot"], [] if ok else [good])
                if ok:
                    self.assertEqual(calls, [[583, 254, 32, 13], [589, 254, 26, 13]])
                    row = page["row_lot_ocr"][0]
                    self.assertEqual(row["earlier_prefix"], 6)
                    self.assertEqual(row["candidate_selection"]["verified_digits"], "61")

    def test_half_pixel_bank_includes_both_axes_and_all_four_diagonals(self):
        from maa_resonance.logic.shelf_lot import _shelf_templates

        with np.load(Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz",
                     allow_pickle=False) as data:
            glyph = data["glyphs"][0].astype(np.float32)
            digit = int(data["labels"][0])
            count = len(data["labels"])
        base = _shelf_templates()
        expanded = _shelf_templates(half_pixel=True)
        self.assertEqual((len(base.labels), len(expanded.labels)), (count, 9 * count))
        padded = np.pad(glyph, 1, mode="edge")
        for y in range(3):
            for x in range(3):
                tile = (glyph + padded[y:y+13, 1:10] + padded[1:14, x:x+9] + padded[y:y+13, x:x+9]) / 4
                self.assertAlmostEqual(float(expanded.similarities(tile[None])[0, digit]), 1, places=5)

    def test_half_pixel_recheck_of_historical_misses_and_missing_footers(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line

        image = np.zeros((720, 1280, 3), np.uint8)
        with np.load(FIXTURES / "shelf_fields.npz", allow_pickle=False) as rows:
            for strip, amount, bottom in zip(rows["strips"], rows["numbers"], rows["bottoms"], strict=True):
                image.fill(0)
                top = int(bottom) - 22
                image[top:top+28, 560:615] = strip
                line = verified_stock_line(image, top)
                if line is None:
                    line = verified_stock_line(image, top, half_pixel=True)
                if line:
                    self.assertEqual(line.digits, str(amount))
                image[top+20:top+28, 560:615] = 0
                self.assertIsNone(verified_stock_line(image, top, half_pixel=True))

    def test_disputed_stock_recheck_needs_the_same_winner_and_full_ocr(self):
        from maa_resonance.logic import shelf_lot

        # MuMu independent measurements at rest, after the failed return
        # trip. Replay peak/runner-up scores and Field/Line readings. Use
        # synthetic glyphs, labels, direct crops and unspecified scores.
        cases = (
            ("玄武岩纤维", 86, 83, 286.5, 364, [590, 349, 22, 15], .998398, (.997256, .998257)),
            ("象拔蚌", 61, 54, 406, 483, [591, 469, 18, 13], .998457, (.997702, .998286)),
        )
        for name, amount, expected, y, bottom, area, detector, scores in cases:
            image = stock_frame(amount, bottom)
            for mode in ("ok", "ordinary", "different_winner", "weak_shape", "margin", "extra_stroke",
                         "no_field", "weak_field", "wrong_field", "partial_field", "wrong_title",
                         "wrong_row", "wrong_line", "low_line", "stop", "negative"):
                calls = []
                banks = []
                raw = np.zeros((5, 10), np.float32)
                raw[3, 6], raw[4, 1] = .92, .689966
                if amount == 86:
                    raw[3, 8], raw[3, 3], raw[3, 6] = .838578, .752670, 0
                    raw[4, 6], raw[4, 4], raw[4, 1] = .863546, .584921, 0
                expanded = raw.copy()
                if amount == 86:
                    expanded[3, 8], expanded[4, 6] = .867224, .889520
                else:
                    expanded[3, 6], expanded[4, 1], expanded[4, 4] = .971375, .733715, .297544
                k = 3 if amount == 86 else 4
                label = 8 if amount == 86 else 1
                if mode == "different_winner":
                    raw[k, label] = .53
                    raw[k, 2] = expanded[k, 2] = .58
                if mode == "weak_shape":
                    raw[k, label] = .68
                    expanded[k, label] = .719181
                if mode == "margin":
                    expanded[k, 2] = expanded[k, label] - .099
                if mode == "extra_stroke":
                    expanded[2, 2] = .49

                def bank(*, half_pixel=False):
                    banks.append(half_pixel)
                    return SimpleNamespace(similarities=lambda cells: expanded if half_pixel else raw)

                def recognize(node, frame, overrides):
                    self.assertIs(frame, image)
                    roi = overrides[node]["roi"]
                    rows = []
                    if node.endswith("Title"):
                        title = "扇贝" if mode == "wrong_title" else name
                        value = "-%d" % amount if mode == "negative" else str(amount)
                        rows = [box(title, [742, int(y)-10, 88, 21 if amount == 86 else 20], .999),
                                box(value, area, .996)]
                    elif node.endswith("Field"):
                        if mode != "no_field":
                            text = {"wrong_field": "75", "partial_field": str(amount)[1:]}.get(mode, str(amount))
                            rect = [area[0], area[1]-20, *area[2:]] if mode == "wrong_row" else area
                            rows = [box(text, rect, .899 if mode == "weak_field" else detector)]
                    elif overrides[node].get("only_rec"):
                        calls.append(roi)
                        score = .899 if mode == "low_line" and len(calls) == 2 else scores[len(calls)-1]
                        rows = [box("75" if mode == "wrong_line" else str(amount), roi, score)]
                        if mode == "stop":
                            ctx.tasker.stopping = True
                    return SimpleNamespace(hit=bool(rows), all_results=rows)

                ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)
                with (self.subTest(amount=amount, mode=mode), patch.object(shelf_lot, "_shelf_templates", bank),
                      patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": amount}),
                      patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                      patch.object(trade, "_manual_two_city_screencap") as capture,
                      patch.object(trade, "_manual_two_city_click") as tap):
                    row = trade._manual_two_city_read_product_icon_lot_by_row(
                        ctx, 1, 1, name, y, image=image, expected_lot=expected, recheck=mode != "ordinary",
                    )
                    capture.assert_not_called()
                    tap.assert_not_called()
                    choice = row["candidate_selection"]
                    if mode == "ordinary":
                        self.assertNotIn(True, banks)
                        self.assertNotIn("verified_digits", choice)
                    elif mode == "ok":
                        self.assertEqual(row["buy_lot"], amount)
                        self.assertEqual(choice["verified_digits"], str(amount))
                        self.assertTrue(choice["half_pixel_alignment"])
                        self.assertEqual(calls, [[583, bottom-13, 32, 13], [589, bottom-13, 26, 13]])
                    else:
                        self.assertIsNone(row["buy_lot"])
                        self.assertNotIn("verified_digits", choice)
                        self.assertTrue(choice["digit_conflict"])
                        if mode == "stop":
                            self.assertEqual(len(calls), 1)
