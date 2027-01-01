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

    def test_disputed_prefix_cannot_commit_a_lot_against_the_old_bitmap(self):
        # Reproduce a complete retry from an empty scan. Only the last
        # glyph is resampled. No template scores or stock decisions are mocked.
        from maa_resonance.logic.shelf_lot import verified_stock_line

        def shifted(amount, bottom, index):
            frame = stock_frame(amount, bottom)
            with np.load(Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz",
                         allow_pickle=False) as data:
                tile = data["glyphs"][data["labels"] == amount % 10][index].astype(np.float32)
            pad = np.pad(tile, ((1, 0), (1, 0)), mode="edge")
            soft = np.rint((tile + pad[:-1, 1:] + pad[1:, :-1] + pad[:-1, :-1]) / 4)
            frame[bottom-13:bottom, 601:610] = soft[..., None]
            return frame

        def page(i, rows, frame):
            return SimpleNamespace(custom_action_param={"page_index": i},
                                   reco_detail=SimpleNamespace(hit=True, all_results=rows, raw_image=frame))

        good = "象拔蚌"
        initial = stock_frame(61, 267)
        old_soft, new_soft = shifted(62, 286, 0), shifted(61, 267, 2)
        for img, top, value in ((old_soft, 263, "62"), (new_soft, 244, "61")):
            self.assertIsNone(verified_stock_line(img, top))
            self.assertEqual(verified_stock_line(img, top, half_pixel=True).digits, value)
        first = page(8, [box(good, [777, 180, 56, 20], .999), box("62", [591, 254, 20, 13], .99)], initial)
        before = [box(good, [777, 199, 56, 20], .999), box("水泥", [797, 318, 36, 20], .999),
                  box("6", [593, 274, 11, 10], .98825)]
        after = [box(good, [777, 180, 56, 20], .999), box("水泥", [797, 299, 36, 20], .999)]
        # Cross the same old OCR outcomes with each conflicting bitmap.
        # A single visible digit is real counter-evidence even with no box.
        cases = [
            (kind, frame, reading)
            for kind, frame in (("single", stock_frame(6, 286)), ("different", stock_frame(62, 286)),
                                ("soft", old_soft))
            for reading in ("prefix", "no_number", "weak", "negative", "misread")
        ]
        cases.extend([("matching", stock_frame(61, 286), "prefix"), ("missing", None, "prefix")])
        for phase, current in ((False, initial), (True, new_soft)):
            for kind, previous, reading in cases:
                earlier = list(before)
                if reading == "no_number":
                    earlier.pop()
                elif reading != "prefix":
                    text = {"weak": "62", "negative": "-62", "misread": "61"}[reading]
                    earlier[-1] = box(text, [591, 273, 20, 13], .699 if reading == "weak" else .99)
                state = dict(product_scan_city="远星大桥", product_scan_targets=[good],
                             product_scan_expected_buy_lots={good: 54}, product_scan_tax_rate=.05,
                             product_scan_city_trade_due=True)
                lines = []

                def recognize(node, image, override):
                    rows = []
                    if node.endswith("Title"):
                        rows = after
                    elif node.endswith("Field"):
                        rows = [box("61", [591, 254, 20, 13], .998)]
                    elif override[node].get("only_rec"):
                        lines.append(override[node]["roi"])
                        rows = [box("61", lines[-1], .998)]
                    return SimpleNamespace(hit=bool(rows), all_results=rows)

                ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)
                scan = trade.ManualTwoCityBusinessProductScanPageAction()
                complete = trade.ManualTwoCityBusinessProductScanCompleteAction()
                retry = trade.ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction()
                with (self.subTest(phase=phase, kind=kind, reading=reading),
                      patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                      patch.object(trade, "_manual_two_city_screencap", side_effect=[initial, current]) as grab,
                      patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 61}),
                      patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                      patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}),
                      patch.object(trade, "_manual_two_city_update_city_trade_observation", return_value={}) as save,
                      patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=True) as recalc,
                      patch.object(trade, "_manual_two_city_apply_offer_prices", return_value={"goods": [good]}),
                      patch.object(trade, "_manual_two_city_capture_offer_prices"),
                      patch.object(trade, "_manual_two_city_active_leg", return_value={}),
                      patch.object(trade, "_manual_two_city_leg_run_marker", return_value=1),
                      patch.object(trade, "_manual_two_city_known_account_context", return_value=(None, {}, "", False)),
                      patch.object(trade, "_manual_two_city_click") as tap,
                      patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                    self.assertTrue(scan.run(ctx, first))
                    self.assertFalse(complete.run(ctx, None))
                    self.assertFalse(save.call_args.kwargs["mark_read"])
                    self.assertEqual(save.call_args.kwargs["product_buy_lots"], {})
                    recalc.assert_not_called()
                    self.assertTrue(retry.run(ctx, None))
                    self.assertTrue(scan.run(ctx, page(2, earlier, previous)))
                    ok = kind in ("matching", "missing")
                    self.assertEqual(complete.run(ctx, None), ok)
                    self.assertEqual(lines, [[583, 254, 32, 13], [589, 254, 26, 13]])
                    self.assertEqual(grab.call_count, 2)
                    self.assertEqual(save.call_count, 2)
                    self.assertEqual(save.call_args.kwargs["mark_read"], ok)
                    self.assertEqual(save.call_args.kwargs["product_buy_lots"], {good: 61} if ok else {})
                    self.assertEqual(recalc.call_count, int(ok))
                    if reading != "prefix":
                        record = next(row for row in state["product_scan_pages"][-1]["records"]
                                      if row["good"] == good)
                        self.assertTrue(record["prior_digit_conflict"])
                        self.assertFalse(record["buy_lot_trusted"])
                        self.assertNotIn(good, state["product_scan_buy_lots"])
                    tap.assert_not_called()

    def test_single_prior_digit_can_only_veto(self):
        from maa_resonance.logic.shelf_lot import prior_stock_conflict, verified_stock_line

        frame = np.zeros((720, 1280, 3), np.uint8)
        with np.load(Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz",
                     allow_pickle=False) as data:
            labels, glyphs = data["labels"], data["glyphs"]
        self.assertEqual(set(labels.tolist()), set(range(10)))
        for index, (digit, glyph) in enumerate(zip(labels.tolist(), glyphs, strict=True)):
            with self.subTest(index=index, digit=digit):
                frame[286:288, 560:613] = 255
                frame[273:286, 601:610] = glyph[..., None]
                self.assertIsNone(verified_stock_line(frame, 263))
                self.assertIsNone(verified_stock_line(frame, 263, half_pixel=True))
                self.assertTrue(prior_stock_conflict(frame, 263, 61))
                self.assertFalse(prior_stock_conflict(frame, 263, digit))
                frame[286:288] = 0
                self.assertFalse(prior_stock_conflict(frame, 263, 61))

    def test_old_prefix_with_an_ambiguous_middle_digit_needs_a_regular_new_detection(self):
        from maa_resonance.logic import shelf_lot

        # MuMu trade02, pair 3. Old title Y=348, footer 425, box and
        # middle-cell scores from the original replay. Other cells, pixels
        # and negative controls are simulated. The regular new frame gave
        # 137 on Field (.998007) and both Lines (.993539 and .996134).
        frame = stock_frame(137, 425)
        for mode in ("ok", "no_field", "both_aligned", "low", "touch_next", "right", "interior",
                     "single", "two_missing", "changed_winner", "weak_gap", "different", "leading_ink"):
            raw = np.zeros((5, 10), np.float32)
            raw[2, 1], raw[3, 3], raw[3, 8], raw[4, 7] = .94041, .81803, .74897, .90708
            aligned = raw.copy()
            aligned[3, 3] = .87584
            if mode == "changed_winner":
                raw[3, 8] = aligned[3, 8] = .825
                aligned[3, 3] = .935
            if mode == "weak_gap":
                aligned[3, 3] = .848
            if mode == "different":
                raw[4, 7] = aligned[4, 7] = 0
                raw[4, 8] = aligned[4, 8] = .92
            if mode == "leading_ink":
                raw[1, 4] = aligned[1, 4] = .5
            if mode == "two_missing":
                raw[1:4], aligned[1:4] = raw[2:5].copy(), aligned[2:5].copy()
            value = {"single": 1, "interior": 3, "right": 37}.get(mode, 13)
            x = {"single": 583, "interior": 592, "right": 592,
                 "two_missing": 574, "touch_next": 586}.get(mode, 587)
            w = 20 if mode == "touch_next" else 9 * len(str(value))
            entry = dict(text=str(value), x=x, y=412, w=w, h=9, center_x=x+w/2, center_y=416.5,
                         score=.899 if mode == "low" else .980511)

            def bank(*, half_pixel=False):
                return SimpleNamespace(similarities=lambda cells: aligned if half_pixel else raw)

            with self.subTest(mode=mode), patch.object(shelf_lot, "_shelf_templates", bank):
                self.assertIsNone(shelf_lot.verified_stock_line(frame, 402))
                offset = shelf_lot.stock_fragment_offset(
                    [entry], 348, frame, 402, value, "1377" if mode == "two_missing" else "137",
                    full_detection=mode != "no_field", current_half_pixel=mode == "both_aligned",
                )
                self.assertEqual(offset, 0 if mode == "ok" else None)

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
