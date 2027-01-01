"""Scrolling stock cards. The OCR inputs follow fixed observed and simulated frames."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_shelf_digits import box, stock_frame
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
