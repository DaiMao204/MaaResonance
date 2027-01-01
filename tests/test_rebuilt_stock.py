"""MuMu candidate 53182420237. Replayed frame order, no controller.

The title positions on pair 13 and the old 61 and weak line on pair 8
are observed. The location of 6 relative to the icon on pair 13 is unknown.
All missing boxes, pixels, independent reads and counterexamples are simulated.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.shelf_lot import verified_stock_line
from tests.test_shelf_digits import box, stock_frame
from tests.test_trade_runtime_fix import trade


def softened_61(bottom):
    # Reuse the 1 from the existing rescan test. Do not mock the matcher.
    frame = stock_frame(61, bottom)
    with np.load(Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz",
                 allow_pickle=False) as data:
        tile = data["glyphs"][data["labels"] == 1][2].astype(np.float32)
    pad = np.pad(tile, ((1, 0), (1, 0)), mode="edge")
    soft = np.rint((tile + pad[:-1, 1:] + pad[1:, :-1] + pad[:-1, :-1]) / 4)
    frame[bottom-13:bottom, 601:610] = soft[..., None]
    return frame


class RebuiltCardTest(unittest.TestCase):
    def replay(self, mode, *, quiet=False, old_extra=None, original="image", adjacent=False, single=0):
        good = "象拔蚌"
        earlier = {"good": good, "buy_lot": 61, "buy_lot_trusted": True, "center_y": 406,
                   "row_lot_ocr": {"candidate_selection": {"verified_digits": "61",
                       "verified_detection_roi": [560, 460, 92, 32], "half_pixel_alignment": True}}}
        if quiet or mode == "unconfirmed":
            earlier["row_lot_ocr"]["candidate_selection"] = {"reason": "candidate_consensus"}
        state = dict(product_scan_city="远星大桥", product_scan_targets=[good],
                     product_scan_expected_buy_lots={good: 58}, product_scan_tax_rate=.05,
                     product_scan_statuses={good: "normal"}, product_scan_buy_lots={good: 61},
                     product_scan_pages=[{"records": [earlier]}], product_scan_stock_only=True,
                     product_scan_missing_trade_field_retry_count=2, product_scan_city_trade_due=True)
        other = {}
        if adjacent:
            focus = "玄武岩纤维"
            other[focus] = 86
            state.update(product_scan_targets=[good, focus], product_scan_focus_targets=[focus],
                         product_scan_active_seen_goods=[focus])
            state["product_scan_statuses"][focus] = "normal"
            state["product_scan_expected_buy_lots"][focus] = 83
            state["product_scan_buy_lots"].update(other)
        before = [box(good, [779, 199, 54, 22], .973119),
                  box("索具", [791, 320, 38, 21], .99),
                  box("陨铁矿", [779, 439, 54, 22], .99),
                  box("玄武岩", [779, 558, 54, 21], .99)]
        after = [box(good, [779, 180, 54, 22], .99),
                 box("索具", [791, 299, 38, 22], .99),
                 box("陨铁矿", [779, 419, 54, 21], .99),
                 box("玄武岩", [779, 538, 54, 21], .99),
                 box("竹荚鱼", [779, 657, 54, 22], .99)]
        old = stock_frame({"old_6": 6, "old_62": 62}.get(mode, 61), 287)
        if mode == "missing_raw":
            old = None
        if mode in ("old_full", "old_different"):
            before.append(box("62" if mode == "old_different" else "61", [591, 274, 19, 13], .99))
        bottom = 268
        icons = []
        if quiet:
            # Pair 7 confirmed by direct crops only. Pair 8 moved up.
            before = [box(good, [779, 208, 54, 22], .99), box("索具", [791, 328, 38, 20], .99),
                      box("61", [591, 282, 17, 14], .998079)]
            after = [box(good, [779, 190, 54, 22], .99), box("索具", [791, 310, 38, 20], .99)]
            old = stock_frame(61, 296)
            bottom = 278
        else:
            part = box("7" if mode == "wrong_digit" else "6",
                       [601 if mode == "right" else 592, 256, 16 if mode == "overlap" else 10, 11],
                       .899 if mode == "weak_part" else .991)
            after.append(part)
            if mode == "two_parts":
                after.append(box("6", [593, 256, 10, 11], .994))
            icons = [box("62" if mode == "wrong_icon" else "61",
                         [591, 374 if mode == "neighbour" else 255, 19, 13],
                         .899 if mode == "weak_icon" else .993)]
            if mode == "no_icon":
                icons = []
        if old_extra:
            before.append(old_extra)
        if original == "missing":
            old = None
        elif original == "empty":
            old = np.empty((0, 0, 3), np.uint8)
        if mode == "locked":
            before.append(box("未解锁", [543, 250, 70, 21], .99))
        if mode in ("sold", "locked"):
            after.append(box("已售罄" if mode == "sold" else "未解锁", [543, 230, 70, 21], .99))
        image = stock_frame(61, bottom) if quiet or mode == "ordinary" else softened_61(bottom)
        if mode.startswith("current_"):
            after.pop()  # Replace the simulated prefix with this frame's own observations.
            image = stock_frame(single, bottom) if single else np.zeros_like(image)
            value = "61" if mode == "current_wrong_full" else str(single)
            rect = [591, 255, 19, 13] if mode == "current_wrong_full" else [601, 255, 9, 13]
            if mode != "current_missing":
                after.append(box(value, rect, .699 if mode == "current_weak" else .99))
            icons = ([box("61", [591, 374, 19, 13], .99)] if mode in ("current_missing", "current_weak")
                     else [box(value, rect, .99)])
        elif not quiet and mode != "ordinary":
            self.assertIsNone(verified_stock_line(image, bottom - 23))
            self.assertEqual(verified_stock_line(image, bottom - 23, half_pixel=True).digits, "61")
        arg = NS(custom_action_param={"page_index": 2}, reco_detail=NS(hit=True, all_results=before, raw_image=old))
        calls = []

        def recognize(node, frame, override):
            self.assertIs(frame, image)
            self.assertEqual(override[node]["action"], "DoNothing")
            roi = override[node]["roi"]
            rows = []
            if node.endswith("Title"):
                rows = after
            elif node.startswith("ManualTwoCityProductScanIconLots"):
                rows = icons
            elif node.endswith("Field"):
                calls.append(roi)
                if mode != "no_field":
                    rows = [box("62" if mode == "wrong_field" else "61", [591, bottom-13, 19, 13],
                                .899 if mode == "weak_field" else .998)]
            elif override[node].get("only_rec"):
                calls.append(roi)
                score = .891828 if roi[0] == 560 or (mode == "weak_line" and roi[0] == 589) else .997
                text = "62" if mode == "wrong_line" and roi[0] == 589 else "61"
                rows = [box(text, roi, score)]
                ctx.tasker.stopping = mode == "stop"
                state["transaction_verification_required"] = mode == "pending"
            return NS(hit=bool(rows), all_results=rows)

        ctx = NS(tasker=NS(stopping=False), run_recognition=recognize)
        with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
              patch.object(trade, "_manual_two_city_screencap", side_effect=[image]) as grab,
              patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={}),
              patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
              patch.object(trade, "_manual_two_city_click") as tap,
              patch.object(trade, "_manual_two_city_update_city_product_statuses") as save,
              patch.object(trade, "_manual_two_city_recalculate_at_station") as recalc,
              patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
            ok = trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, arg)
            grab.assert_called_once()
            tap.assert_not_called()
            save.assert_not_called()
            recalc.assert_not_called()
        if mode in ("stop", "pending"):
            self.assertFalse(ok)
            self.assertEqual(len(state["product_scan_pages"]), 1)
            self.assertEqual(len(calls), 2)
            return
        self.assertTrue(ok)
        if mode == "sold":
            self.assertEqual(state["product_scan_stop_reason"], "sold_out")
            self.assertEqual(len(state["product_scan_pages"]), 1)
            return
        page = state["product_scan_pages"][-1]
        positive = mode in ("ok", "old_full", "missing_raw", "ordinary") and not old_extra
        self.assertEqual(state["product_scan_buy_lots"], {**other, good: 61} if positive else other)
        if mode == "locked":
            self.assertEqual(state["product_scan_statuses"][good], "locked")
            return
        self.assertTrue(page["rebuilt_on_icon_frame"])
        self.assertEqual(page["focus_missing_buy_lot"], [] if positive else [good])
        if positive:
            self.assertEqual(calls, [[560, bottom-23, 92, 32], [583, bottom-13, 32, 13],
                                     [589, bottom-13, 26, 13]])
            detail = page["records"][0]["row_lot_ocr"]
            if not quiet:
                self.assertEqual(detail["rebuilt_prefix"], 6)
            selection = detail["candidate_selection"]
            self.assertEqual(selection["verified_digits"], "61")
            self.assertEqual(selection["verified_detection_roi"], calls[0])
            self.assertEqual(page["stop_reason"], "all_targets_observed")
        else:
            self.assertFalse(page["stop_reason"])
            self.assertFalse(page["records"][0]["buy_lot_trusted"])
            if mode == "current_wrong_full":
                self.assertTrue(page["records"][0]["current_digit_conflict"])
            if mode == "right":
                evidence = page["records"][0]["row_lot_ocr"]["stock_boxes"]
                self.assertEqual(evidence["before"], [])
                self.assertEqual(evidence["list"], [{"text": "6", "box": [601, 256, 10, 11], "score": .991}])
                self.assertEqual(evidence["icon"][0]["text"], "61")

    def test_rejected_card_keeps_only_local_quantity_boxes(self):
        from maa_resonance.logic.shelf_lot import stock_box_evidence

        entries = trade._ocr_entries_from_detail(NS(all_results=[
            box("61", [591, 255, 19, 13], .994),
            box("62", [591, 375, 19, 13], .99),
            box("1690", [812, 255, 60, 19], .998),
            box("12345678", [563, 255, 64, 12], .991),
            box("note6", [571, 255, 40, 12], .99),
        ]), include_score=True)
        self.assertEqual(stock_box_evidence(entries, 191), [
            {"text": "61", "box": [591, 255, 19, 13], "score": .994}])

    def test_rebuilt_list_prefix_needs_independent_complete_reads(self):
        for mode in ("ok", "ordinary", "old_full", "missing_raw", "old_different", "old_6", "old_62",
                     "wrong_digit", "right", "overlap", "two_parts", "no_icon", "neighbour",
                     "wrong_icon", "weak_part", "weak_icon", "unconfirmed", "no_field", "weak_field",
                     "wrong_field", "wrong_line", "weak_line", "stop", "pending", "sold", "locked"):
            with self.subTest(mode=mode):
                self.replay(mode)

    def test_rebuilt_empty_list_checks_the_field_before_choosing_margins(self):
        for mode in ("ok", "no_field", "wrong_field", "weak_field", "weak_line", "wrong_line", "stop", "pending"):
            with self.subTest(mode=mode):
                self.replay(mode, quiet=True)

    def test_full_old_box_does_not_hide_a_conflict_below_the_parser_row(self):
        # The list parser ends 78 px below the title. A second box at
        # +80 is still part of the 40..84 px stock evidence region.
        for quiet in (False, True):
            for original in ("image", "missing", "empty"):
                for value, x, width in (("6", 601, 9), ("62", 591, 19)):
                    with self.subTest(quiet=quiet, original=original, value=value):
                        extra = box(value, [x, (219 if quiet else 210) + 74, width, 12], .99)
                        self.replay("old_full", quiet=quiet, old_extra=extra, original=original)

    def test_rebuilt_neighbour_also_needs_a_full_read(self):
        for quiet in (False, True):
            for mode in ("ok", "wrong_line"):
                with self.subTest(quiet=quiet, mode=mode):
                    self.replay(mode, quiet=quiet, adjacent=True)

    def test_single_or_empty_current_field_cannot_keep_last_page_quantity(self):
        for digit in (1, 6, 7):
            for mode in ("current_single", "current_weak", "current_missing", "current_wrong_full"):
                for original in ("image", "missing", "empty"):
                    with self.subTest(mode=mode, original=original, digit=digit):
                        self.replay(mode, original=original, single=digit)
        self.replay("current_missing", original="missing", adjacent=True)
