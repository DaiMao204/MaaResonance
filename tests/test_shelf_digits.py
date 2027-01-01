"""Real stock pixels, deterministic OCR results. Never send input."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_runtime_fix import trade

FIXTURES = Path(__file__).parent / "fixtures/numeric_ocr"


def shelf():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    with np.load(FIXTURES / "shelf_11.npz", allow_pickle=False) as crops:
        for i, n in enumerate((11, 23, 62, 85)):
            image[134 + 120*i:254 + 120*i, 500:930] = crops[f"lot{n}"]
    return image


def box(text, roi, score):
    return dict(text=text, box=roi, score=score)


def stock_frame(amount, bottom):
    """Build a synthetic field from public game glyphs at the observed footer."""
    source = np.zeros((720, 1280, 3), dtype=np.uint8)
    source[bottom:bottom+2, 560:613] = 255
    templates = Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz"
    with np.load(templates, allow_pickle=False) as glyphs:
        for offset, digit in enumerate(reversed(str(amount))):
            right = 610 - 9 * offset
            tile = glyphs["glyphs"][glyphs["labels"] == int(digit)][0]
            source[bottom-13:bottom, right-9:right] = tile[..., None]
    return source


class ShelfDigitTest(unittest.TestCase):
    def run_scan(self, values=(("11", .977), ("11", .988)), *, title="岚心锦服",
                 earlier=(), extra=(), stop_after=0, direct=None, image=None, recheck=False, box_override=None,
                 wide=()):
        source = shelf() if image is None else image
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        reads = iter(values)
        self.line_rois = []

        def recognize(node, frame, override):
            self.assertIs(frame, source)
            data = override[node]
            self.assertEqual(data["action"], "DoNothing")
            rows = []
            if data.get("only_rec"):
                self.line_rois.append(data["roi"])
                text, score = next(reads)
                if text is not None:
                    rows = [box(text, box_override or data["roi"], score)]
                if len(self.line_rois) == stop_after:
                    ctx.tasker.stopping = True
            elif data["roi"] == trade.PRODUCT_SCAN_LIST_ROI:
                rows = [box(title, [762, 157, 71, 21], .999), *extra]
            else:
                rows = list(wide)
            return SimpleNamespace(hit=bool(rows), all_results=rows)

        ctx.run_recognition = Mock(side_effect=recognize)
        direct = direct or [{"texts": ["1"], "buy_lot": None}, {}, {}, {}, {}, {"texts": ["*11"]}]
        with (patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", side_effect=direct),
              patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
              patch.object(trade, "_manual_two_city_screencap") as grab,
              patch.object(trade, "_manual_two_city_click") as tap):
            kwargs = {"prior_entries": earlier} if earlier else {}
            if recheck:
                kwargs["recheck"] = True
            row = trade._manual_two_city_read_product_icon_lot_by_row(
                ctx, 1, 1, "岚心锦服", 167.5, image=source, expected_lot=9,
                page_has_digits=True, **kwargs,
            )
        tap.assert_not_called()
        grab.assert_not_called()
        return row

    def test_full_line_recovers_two_thin_digits(self):
        row = self.run_scan()
        self.assertEqual(row["buy_lot"], 11)
        self.assertTrue(row["trusted"])
        self.assertEqual(self.line_rois, [[560, 231, 55, 13], [569, 231, 46, 13]])
        self.assertEqual(row["candidate_selection"]["selected"]["independent_votes"], 1)

    def test_only_a_confirmed_fresh_named_line_clears_a_dispute(self):
        def read(**kwargs):
            return self.run_scan(recheck=True, direct=[{"buy_lot": 11}, {"buy_lot": 11}], **kwargs)

        row = read()
        self.assertEqual(row["buy_lot"], 11)
        self.assertEqual(row["candidate_selection"]["verified_digits"], "11")
        self.assertEqual(len(self.line_rois), 2)
        for kwargs in (dict(title="黑毛牛排"), dict(values=(("11", .99), ("1", .999))),
                       dict(image=np.zeros_like(shelf())), dict(stop_after=1)):
            with self.subTest(options=tuple(kwargs)):
                row = read(**kwargs)
                self.assertIsNone(row["buy_lot"])
                self.assertTrue(row["candidate_selection"]["digit_conflict"])
                self.assertNotIn("verified_digits", row["candidate_selection"])

    def test_template_labels_cover_each_decimal_digit_and_reject_bad_sets(self):
        from maa_resonance.logic.shelf_lot import _shelf_templates
        from maa_resonance.logic.numeric_glyphs import DigitTemplates
        from tempfile import TemporaryDirectory
        templates = _shelf_templates()
        self.assertEqual(set(templates.labels.tolist()), set(range(10)))
        self.assertTrue(np.isfinite(templates.features).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "incomplete.npz"
            np.savez(path, labels=np.arange(9, dtype=np.uint8),
                     glyphs=np.zeros((9, 13, 9), dtype=np.uint8))
            with self.assertRaises(ValueError):
                DigitTemplates.load(path, (13, 9))

    def test_rebuild_templates_from_anonymous_strips(self):
        from tempfile import TemporaryDirectory
        from tools.extract_shelf_digits import extract

        reference = Path(__file__).resolve().parents[1] / "maa_resonance/logic/shelf_digits.npz"
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "digits.npz"
            source = FIXTURES / "shelf_fields.npz"
            extract(source, target)
            with np.load(target, allow_pickle=False) as actual, np.load(reference, allow_pickle=False) as expected:
                self.assertEqual(set(actual.files), {"glyphs", "labels"})
                for key in actual.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
            with np.load(source, allow_pickle=False) as archive:
                rows = dict(archive)
            rows["numbers"][0] += 1
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, **rows)
            with self.assertRaises(ValueError):
                extract(bad, target)

    def scan_page(self, number="12", title="岚心锦服"):
        state = dict(product_scan_city="岚心城", product_scan_targets=["岚心锦服"],
                     product_scan_expected_buy_lots={"岚心锦服": 9},
                     product_scan_city_trade_due=True, product_scan_tax_rate=.05)
        argv = SimpleNamespace(custom_action_param={"page_index": 1}, reco_detail=SimpleNamespace(
            all_results=[box("岚心锦服", [762, 157, 71, 21], .99), box(number, [593, 231, 16, 11], .99)],
        ))
        entry = dict(text=title, x=762, y=157, w=71, h=21, center_x=797.5, center_y=167.5, score=.99)
        with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
              patch.object(trade, "_manual_two_city_screencap", return_value=shelf()),
              patch.object(trade, "_stock_frame_entries", return_value=[entry]),
              patch.object(trade, "_manual_two_city_ocr_entries", return_value=(False, [], [])),
              patch.object(trade, "_manual_two_city_update_city_product_statuses"),
              patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
            self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(None, argv))
        return state

    def test_previously_plausible_page_number_cannot_bypass_different_pixels(self):
        state = self.scan_page()
        self.assertFalse(state["product_scan_buy_lots"])
        self.assertEqual(state["product_scan_pages"][0]["focus_missing_buy_lot"], ["岚心锦服"])
        self.assertNotEqual(state["product_scan_stop_reason"], "all_targets_observed")
        self.assertEqual(self.scan_page("11")["product_scan_buy_lots"], {"岚心锦服": 11})
        self.assertFalse(self.scan_page("11", "黑毛牛排")["product_scan_buy_lots"])

    def test_icon_and_title_share_a_frame_and_only_identical_pixels_allow_title_reuse(self):
        for mode in ("same", "moved", "no_original", "stopped"):
            state = dict(product_scan_city="岚心城", product_scan_targets=["岚心锦服"],
                         product_scan_expected_buy_lots={"岚心锦服": 9},
                         product_scan_city_trade_due=True, product_scan_tax_rate=.05)
            frame = shelf()
            source = None if mode == "no_original" else frame.copy()
            if mode == "moved":
                source[155:174, 761:830] = 0
            page = SimpleNamespace(all_results=[box("岚心锦服", [762, 157, 71, 21], .99),
                                                box("11", [593, 231, 16, 11], .99)], raw_image=source)
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=mode == "stopped"),
                                  run_recognition=Mock(return_value=None))
            argv = SimpleNamespace(custom_action_param={"page_index": 1}, reco_detail=page)
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=frame) as grab,
                  patch.object(trade, "_stock_frame_entries", return_value=[]) as read_title,
                  patch.object(trade, "_manual_two_city_update_city_product_statuses") as write,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertEqual(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv), mode != "stopped")
                if mode == "stopped":
                    write.assert_not_called()
                    grab.assert_not_called()
                    ctx.run_recognition.assert_not_called()
                else:
                    grab.assert_called_once()
                    self.assertEqual(read_title.call_count, int(mode != "same"))
                    self.assertEqual(state["product_scan_buy_lots"], {"岚心锦服": 11} if mode == "same" else {})

    def test_moving_card_cannot_promote_an_old_page_lot_or_a_new_position(self):
        # MuMu, Mande 2027-01-01. The page OCR returned 112 for 114. By
        # the time the icon was read, the list had moved up 21 pixels.
        # Make this the final required good to expose a premature completion.
        before, after = stock_frame(114, 544), stock_frame(114, 523)
        icon = dict(text="114", x=581, y=509, w=29, h=14,
                    center_x=595.5, center_y=516, score=.996819)
        title = dict(text="建材", x=765, y=436, w=40, h=20, center_x=785, center_y=446, score=.999)
        for raw, page_lot in ((before, True), (None, True), (before, False)):
            state = dict(product_scan_city="曼德矿场", product_scan_targets=["建材"],
                         product_scan_expected_buy_lots={"建材": 95}, product_scan_buy_lots={"建材": 112},
                         product_scan_city_trade_due=True, product_scan_tax_rate=.05)
            rows = [box("建材", [765, 457, 40, 20], .999)]
            if page_lot:
                rows.append(box("112", [583, 532, 26, 9], .758041))
            argv = SimpleNamespace(custom_action_param={"page_index": 3},
                                   reco_detail=SimpleNamespace(all_results=rows, raw_image=raw))

            def icons(*args, snapshots, **kwargs):
                snapshots.append(after)
                return True, [icon], ["114"]

            with (self.subTest(raw=raw is not None, page_lot=page_lot),
                  patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_ocr_entries", side_effect=icons),
                  patch.object(trade, "_stock_frame_entries", return_value=[title, icon]) as fresh,
                  patch.object(trade, "_manual_two_city_read_product_icon_lot_by_row", return_value={}) as read,
                  patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(None, argv))
                self.assertFalse(state["product_scan_buy_lots"])
                page = state["product_scan_pages"][-1]
                self.assertEqual(page["focus_missing_buy_lot"], ["建材"])
                self.assertNotEqual(page["stop_reason"], "all_targets_observed")
                self.assertFalse(page["positional_lot_assignments"])
                self.assertTrue(page["row_lot_ocr"][0]["candidate_selection"]["digit_conflict"])
                fresh.assert_called_once()
                read.assert_not_called()
                click.assert_not_called()

    def test_scroll_rebuilds_the_list_on_the_icon_frame_without_reusing_a_disputed_lot(self):
        # MuMu Mande page 3, two of the four rows. Simulated titles and
        # full readings on the later frame, native 112 and 114 boxes.
        before = [box("建材", [796, 457, 36, 20], .999375), box("112", [583, 532, 26, 9], .758041),
                  box("铁矿石", [779, 576, 54, 22], .999301), box("137", [582, 649, 29, 15], .998066)]
        image = np.maximum(stock_frame(114, 523), stock_frame(137, 642))
        for mode in ("scroll", "agree", "inconsistent", "missing", "locked", "sold_out", "stop"):
            state = dict(product_scan_city="曼德矿场", product_scan_targets=["建材", "铁矿石"],
                         product_scan_expected_buy_lots={"建材": 95, "铁矿石": 114},
                         product_scan_buy_lots={"建材": 112}, product_scan_city_trade_due=True,
                         product_scan_tax_rate=.05, product_scan_stock_only=True)
            page = list(before)
            if mode == "agree":
                page[1] = dict(page[1], text="114")
                state["product_scan_buy_lots"].clear()
            argv = SimpleNamespace(custom_action_param={"page_index": 3},
                                   reco_detail=SimpleNamespace(all_results=page))
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            fresh = [box("建材", [796, 436, 36, 20], .99), box("114", [581, 509, 29, 14], .996819),
                     box("铁矿石", [779, 545 if mode == "inconsistent" else 554, 54, 22], .99),
                     box("137", [587, 627, 22, 15], .998402)]
            if mode == "missing":
                fresh.pop(0)
            if mode == "locked":
                fresh.append(box("未解锁", [702, 475, 60, 22], .99))
            if mode == "sold_out":
                fresh.append(box("已售罄", [534, 475, 60, 22], .99))
            observed = trade._ocr_entries_from_detail(SimpleNamespace(all_results=fresh), include_score=True)

            def icons(*args, snapshots, **kwargs):
                snapshots.append(image)
                return True, [e for e in observed if e["text"].isdigit()], ["114", "137"]

            def titles(context, name, source):
                self.assertIs(source, image)
                context.tasker.stopping = mode == "stop"
                return observed

            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_ocr_entries", side_effect=icons),
                  patch.object(trade, "_stock_frame_entries", side_effect=titles) as read,
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_manual_two_city_screencap") as capture,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertEqual(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv), mode != "stop")
                click.assert_not_called()
                capture.assert_not_called()
                read.assert_called_once()
                if mode in ("sold_out", "stop"):
                    self.assertNotIn("product_scan_pages", state)
                    self.assertEqual(state.get("product_scan_stop_reason"), "sold_out" if mode == "sold_out" else None)
                    continue
                expected = {"铁矿石": 137} if mode in ("scroll", "agree") else {}
                if mode == "agree":
                    expected["建材"] = 114
                self.assertEqual(state["product_scan_buy_lots"], expected)
                report = state["product_scan_pages"][-1]
                self.assertEqual(report["stop_reason"] == "all_targets_observed", mode == "agree")
                if mode in ("scroll", "agree"):
                    self.assertEqual([r["center_y"] for r in report["records"]], [446, 565])
                    self.assertFalse(report["positional_lot_assignments"])

    def test_shifted_page_can_reveal_one_clipped_title_below_the_same_rows(self):
        from maa_resonance.logic.shelf_lot import shifted_stock_page

        def rows(positions):
            return {name: dict(center_y=y, unlocked=True) for name, y in zip(
                ("铁轨用特种钢材", "曼德工具箱", "黄铜", "钢筋混凝土轨枕", "建材"), positions,
            )}

        before = rows([210, 331, 450, 568.5])
        after = rows([189, 308, 427.5, 547, 666.5])
        self.assertTrue(shifted_stock_page(before, after))
        for y in (138, 400, 599, 634):
            self.assertFalse(shifted_stock_page(before, dict(after, 建材=dict(center_y=y, unlocked=True))))
        self.assertFalse(shifted_stock_page(before, dict(after, 建材=dict(center_y=666.5, unlocked=False))))
        self.assertFalse(shifted_stock_page(before, dict(after, 铁矿石=dict(center_y=667, unlocked=True))))
        self.assertFalse(shifted_stock_page(before, rows([273, 394, 513, 631.5])))

    def test_scroll_exposes_a_bottom_lock_without_revoking_the_two_full_rows(self):
        # PC, Yuanxing Bridge, 2027-01-01 page 4. Measured title centres.
        # The lock text and quantities are simulated at those positions.
        names = ["扇贝", "水泥", "复合钢索", "玄武岩纤维", "碳纤维索"]

        def page(centres, bottom_lock):
            rows = []
            for index, (name, y) in enumerate(zip(names, centres)):
                rows.append(box(name, [730, int(y - 10), 100, 20 if y == int(y) else 21], .999))
                if index < 2:
                    rows.append(box(str((161, 176)[index]), [583, int(y + 64), 27, 13], .998))
                elif index < 4 or bottom_lock:
                    rows.extend([box("投资", [581, int(y + 37), 40, 20], .999),
                                 box("1000000解锁", [642, int(y + 37), 108, 20], .999)])
                else:
                    rows.append(box("市政厅", [638, int(y + 15), 57, 20], .999))
            return SimpleNamespace(hit=True, all_results=rows)

        old = page([166.5, 285.5, 405, 524.5, 643.5], False)
        fresh = page([148.5, 267.5, 386.5, 506.5, 625], True)
        image = np.maximum(stock_frame(161, 225), stock_frame(176, 344))
        # Only the last title used to be clipped. Its cached lot must be
        # removed when the actual investment requirement becomes visible.
        lots = {"扇贝": 161, "水泥": 176}
        state = dict(product_scan_city="远星大桥", product_scan_targets=names,
                     product_scan_expected_buy_lots=lots, product_scan_buy_lots={**lots, "碳纤维索": 99},
                     product_scan_city_trade_due=True, product_scan_tax_rate=.05, product_scan_stock_only=True)
        argv = SimpleNamespace(custom_action_param={"page_index": 4}, reco_detail=old)
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                              run_recognition=Mock(side_effect=[SimpleNamespace(hit=False, all_results=[]), fresh]))
        with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
              patch.object(trade, "_manual_two_city_screencap", return_value=image) as grab,
              patch.object(trade, "_manual_two_city_click") as click,
              patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
            self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv))
            self.assertEqual(state["product_scan_buy_lots"], lots)
            self.assertEqual(state["product_scan_statuses"], {**dict.fromkeys(names[:2], "normal"),
                                                              **dict.fromkeys(names[2:], "locked")})
            report = state["product_scan_pages"][-1]
            self.assertTrue(report["rebuilt_on_icon_frame"])
            self.assertEqual(report["stop_reason"], "all_targets_observed")
            self.assertFalse(report["positional_lot_assignments"])
            self.assertEqual(ctx.run_recognition.call_count, 2)
            grab.assert_called_once()
            click.assert_not_called()

    def test_focused_rescan_keeps_a_new_lock_out_of_saved_lots(self):
        # Synthetic PC sequence. First the lock is missed, then a genuine
        # retry focuses on the other two goods. No pre-filled scan state.
        other = "碳纤维索"
        lots = {"扇贝": 161, "水泥": 176, other: 54}

        def page(positions, *, missing=False, locked=False):
            rows = []
            for (name, lot), y in zip(lots.items(), positions):
                rows.append(box(name, [733, y-10, 97, 20], .999))
                if name == other and locked:
                    rows.extend([box("投资", [581, y+37, 40, 20], .999),
                                 box("1000000解锁", [642, y+37, 108, 20], .999)])
                elif name == other and y > 600:
                    rows.append(box("市政厅", [638, y+15, 57, 20], .999))
                elif not missing or name == other:
                    rows.append(box(str(lot), [583, y+64, 27, 13], .999))
            return SimpleNamespace(hit=True, all_results=rows)

        for mode in ("revealed", "page_only", "still_available", "already_locked"):
            state = dict(product_scan_city="远星大桥", product_scan_targets=list(lots),
                         product_scan_expected_buy_lots=lots.copy(), product_scan_tax_rate=.05,
                         product_scan_city_trade_due=True)
            first = page([200, 319, 557], missing=True, locked=mode == "already_locked")
            before = page([166, 285, 644] if mode == "revealed" else [200, 319, 557],
                          locked=mode == "page_only")
            final = page([148, 267, 625] if mode == "revealed" else [200, 319, 557],
                         locked=mode == "revealed")
            empty = SimpleNamespace(hit=False, all_results=[])
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                                  run_recognition=Mock(side_effect=[empty, first, empty, final]))
            scan = trade.ManualTwoCityBusinessProductScanPageAction()
            complete = trade.ManualTwoCityBusinessProductScanCompleteAction()
            retry = trade.ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction()
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=np.zeros((720, 1280, 3), np.uint8)),
                  patch.object(trade, "_manual_two_city_read_product_icon_lot_by_row", return_value={}),
                  patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}) as statuses,
                  patch.object(trade, "_manual_two_city_update_city_trade_observation", return_value={}) as save,
                  patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=True) as replan,
                  patch.object(trade, "_manual_two_city_apply_offer_prices", return_value={"goods": ["扇贝"]}),
                  patch.object(trade, "_manual_two_city_capture_offer_prices"),
                  patch.object(trade, "_manual_two_city_active_leg", return_value={}),
                  patch.object(trade, "_manual_two_city_leg_run_marker", return_value=1),
                  patch.object(trade, "_manual_two_city_known_account_context", return_value=(None, {}, "", False)),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(scan.run(ctx, SimpleNamespace(custom_action_param={"page_index": 5}, reco_detail=first)))
                self.assertEqual(state["product_scan_buy_lots"], {} if mode == "already_locked" else {other: 54})
                self.assertFalse(complete.run(ctx, None))
                self.assertFalse(save.call_args.kwargs["mark_read"])
                self.assertFalse(save.call_args.kwargs["product_buy_lots"])
                replan.assert_not_called()
                self.assertTrue(retry.run(ctx, None))
                self.assertNotIn(other, state["product_scan_active_targets"])
                self.assertTrue(scan.run(ctx, SimpleNamespace(custom_action_param={"page_index": 4}, reco_detail=before)))
                self.assertTrue(complete.run(ctx, None))
                expected = lots.copy()
                available = mode == "still_available"
                if not available:
                    expected.pop(other)
                self.assertEqual(save.call_args.kwargs["product_buy_lots"], expected)
                self.assertTrue(save.call_args.kwargs["mark_read"])
                self.assertEqual(state["product_scan_buy_lots"], expected)
                self.assertEqual(statuses.call_args.args[1][other], "normal" if available else "locked")
                self.assertNotIn(other, state["product_scan_active_seen_goods"])
                replan.assert_called_once()
                click.assert_not_called()

    def test_focused_rescan_does_not_finish_with_a_new_neighbour_conflict(self):
        # PC, Yuanxing Bridge, last retry page 3. Real title and 76/176
        # boxes, simulated stock reads. The following page is a control.
        names = ["竹荚鱼", "扇贝", "水泥"]
        lots = {"象拔蚌": 54, "陨铁矿": 101, "玄武岩": 126, "索具": 76, "竹荚鱼": 107, "扇贝": 161, "水泥": 176}
        old = [box(n, b, .999) for n, b in zip(names, ([775, 242, 57, 24], [793, 361, 39, 24], [793, 481, 40, 24]))]
        new = [box(n, b, .999) for n, b in zip(names, ([778, 226, 54, 23], [794, 346, 37, 21], [793, 464, 41, 23]))]
        new.extend([box("107", [583, 301, 27, 13], .999), box("161", [583, 420, 27, 13], .999),
                    box("176", [588, 539, 21, 12], .926796)])
        source = np.zeros((720, 1280, 3), np.uint8)
        empty = SimpleNamespace(hit=False, all_results=[])
        scan = trade.ManualTwoCityBusinessProductScanPageAction()
        more = trade.ManualTwoCityBusinessProductScanShouldContinueAction()
        for mode in ("confirm", "weak", "absent", "locked", "last", "stationary", "agree"):
            index = 8 if mode == "last" else 3
            first = old + [box("176" if mode == "agree" else "76", [588, 553, 22, 18], .996191)]
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=Mock(
                side_effect=[empty, SimpleNamespace(hit=True, all_results=new), empty]))
            state = dict(product_scan_city="远星大桥", product_scan_targets=list(lots),
                         product_scan_focus_targets=["扇贝"], product_scan_active_targets=names,
                         product_scan_active_seen_goods=[], product_scan_missing_trade_field_retry_count=2,
                         product_scan_expected_buy_lots=lots.copy(), product_scan_tax_rate=.05,
                         product_scan_stock_coverage_complete=True, product_scan_city_trade_due=True,
                         product_scan_statuses=dict.fromkeys(lots, "normal"),
                         product_scan_buy_lots={k: v for k, v in lots.items() if k != "扇贝"},
                         product_scan_pages=[{"records": [dict(good="扇贝", row_lot_ocr={
                             "candidate_selection": {"digit_conflict": True}})]}])

            def read(context, page_index, row_index, good, y, **kwargs):
                self.assertTrue(kwargs["recheck"])
                weak = mode in ("weak", "stationary") and good == "水泥"
                selection = {} if weak else {"verified_digits": str(lots[good])}
                return dict(good=good, buy_lot=lots[good], candidate_selection=selection)

            def page(i, rows, raw=None):
                return SimpleNamespace(custom_action_param={"page_index": i},
                                       reco_detail=SimpleNamespace(hit=True, all_results=rows, raw_image=raw))

            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=source),
                  patch.object(trade, "_manual_two_city_read_product_icon_lot_by_row", side_effect=read),
                  patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}),
                  patch.object(trade, "_manual_two_city_capture_offer_prices"),
                  patch.object(trade, "_manual_two_city_active_leg", return_value={}),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                arg = page(index, first)
                self.assertTrue(scan.run(ctx, arg))
                report = state["product_scan_pages"][-1]
                self.assertTrue(report["rebuilt_on_icon_frame"])
                self.assertEqual(state["product_scan_buy_lots"]["扇贝"], 161)
                if mode == "agree":
                    self.assertEqual(report["stop_reason"], "all_targets_observed")
                    self.assertEqual(state["product_scan_buy_lots"], lots)
                    continue
                self.assertNotIn("水泥", state["product_scan_buy_lots"])
                self.assertEqual(report["focus_missing_buy_lot"], ["水泥"])
                self.assertEqual(report["stop_reason"], "max_pages" if mode == "last" else "")
                self.assertEqual(more.run(ctx, arg), mode != "last")
                if mode == "last":
                    continue
                rows = [box("水泥", [793, 257, 41, 21], .999), box("176", [583, 331, 27, 13], .999)]
                if mode == "absent":
                    rows = [new[0], new[3]]
                if mode == "locked":
                    rows[1] = box("未解锁", [620, 305, 60, 20], .999)
                if mode == "stationary":
                    rows = new
                self.assertTrue(scan.run(ctx, page(4, rows, source)))
                expected = "same_goods_after_scroll" if mode == "stationary" else (
                    "" if mode in ("weak", "absent") else "all_targets_observed")
                self.assertEqual(state["product_scan_stop_reason"], expected)
                self.assertEqual(state["product_scan_buy_lots"].get("水泥"), 176 if mode == "confirm" else None)
                self.assertEqual(state["product_scan_statuses"]["水泥"], "locked" if mode == "locked" else "normal")
                self.assertEqual(state["product_scan_missing_trade_field_retry_count"], 2)
                click.assert_not_called()

    def test_scrolled_suffix_requires_a_separate_named_full_line(self):
        # PC frames 40, 41 and 42. Rebuild the stock strips from game
        # glyphs. Replay the old suffix, icon, detector and later tall box.
        names = ["竹荚鱼", "扇贝", "水泥"]
        lots = dict(zip(names, (107, 161, 176)))
        before = [box(n, b, .999) for n, b in zip(names, ([775, 242, 57, 24], [793, 361, 39, 24], [793, 481, 40, 24]))]
        during = [box(n, b, .999) for n, b in zip(names, ([778, 226, 54, 23], [794, 346, 37, 21], [793, 464, 41, 23]))]
        during.extend([box("107", [583, 301, 27, 13], .999), box("161", [583, 420, 27, 13], .999),
                       box("/", [597, 542, 11, 8], .335966)])
        after = [box(n, b, .999) for n, b in zip(names, ([777, 221, 54, 22], [793, 340, 39, 23], [793, 459, 41, 23]))]
        source = stock_frame(176, 552)
        for mode in ("full", "none", "empty", "duplicate", "price", "real_76", "wrong_suffix", "misplaced",
                     "bad_raw", "two_boxes", "two_values", "full_conflict", "offset_conflict", "overlap", "obscured",
                     "weak_icon", "weak_first", "weak_later", "minus", "later_76", "missing", "stale",
                     "wrong_card", "locked", "sold_out", "stop", "pending"):
            state = dict(product_scan_city="远星大桥", product_scan_targets=names, product_scan_active_targets=names,
                         product_scan_focus_targets=["扇贝"], product_scan_missing_trade_field_retry_count=2,
                         product_scan_expected_buy_lots=lots, product_scan_tax_rate=.05, product_scan_city_trade_due=True,
                         product_scan_statuses=dict.fromkeys(names, "normal"), product_scan_buy_lots={"水泥": 176})
            old = before + [box("75" if mode == "wrong_suffix" else "76",
                                [576 if mode == "misplaced" else 588, 553, 22, 18], .996191)]
            if mode == "duplicate":
                # The framework can expose the exact same box in multiple lists.
                old.append(old[-1])
            if mode == "two_boxes":
                old.append(box("76", [592, 554, 18, 15], .996))
            if mode in ("two_values", "full_conflict", "overlap"):
                old.append(box({"two_values": "75", "full_conflict": "175", "overlap": "176"}[mode],
                               [588, 553, 22, 18], .996))
            if mode == "offset_conflict":
                old.append(box("75", [592, 554, 18, 15], .996))
            if mode == "price":
                old.append(box("75", [862, 553, 22, 18], .996))
            action_frame = source
            if mode == "obscured":
                # The digits still say 176. Only the simulated white footer
                # is missing, so the later OCR error cannot be vetoed by shape.
                old.append(box("75", [588, 553, 22, 18], .996))
                action_frame = source.copy()
                action_frame[552:554] = 0
            raw = stock_frame(76 if mode == "real_76" else 176, 569)
            if mode in ("none", "empty", "bad_raw"):
                raw = {"none": None, "empty": np.empty((0, 0, 3), np.uint8), "bad_raw": raw[:569]}[mode]
            later = stock_frame(76 if mode == "later_76" else 176, 548)
            if mode == "stale":
                later = source.copy()
            reads = []
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

            def recognize(node, frame, override):
                last = frame is later
                roi = override[node]["roi"]
                if node.endswith("Title"):
                    rows = list(after if last and mode != "stale" else during)
                    if mode == "obscured":
                        rows[-1] = box("175", [586, 537, 25, 15], .998)
                    if last:
                        if mode == "wrong_card":
                            rows.pop()
                        if mode in ("locked", "sold_out"):
                            rows.append(box("未解锁" if mode == "locked" else "已售罄", [534, 509, 60, 20], .999))
                        ctx.tasker.stopping = mode == "stop"
                        state["transaction_verification_required"] = mode == "pending"
                elif node.endswith("Field"):
                    rows = [box("176", [580, 528, 34, 24] if last else [586, 537, 25, 15], .998638)]
                elif override[node].get("only_rec"):
                    reads.append((last, roi[0]))
                    weak = mode == ("weak_later" if last else "weak_first")
                    rows = [box("-176" if last and mode == "minus" else "176", roi, .8 if weak else .998)]
                elif mode == "obscured":
                    return SimpleNamespace(hit=False, all_results=[])
                else:
                    rows = [box("176", [588, 539, 21, 12], .8 if mode == "weak_icon" else .926796)]
                return SimpleNamespace(hit=True, all_results=rows)

            ctx.run_recognition = Mock(side_effect=recognize)
            arg = SimpleNamespace(custom_action_param={"page_index": 3},
                                  reco_detail=SimpleNamespace(all_results=old, raw_image=raw))
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap",
                               side_effect=[action_frame, None if mode == "missing" else later]) as grab,
                  patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 176}),
                  patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                  patch.object(trade, "_manual_two_city_capture_offer_prices"),
                  patch.object(trade, "_manual_two_city_active_leg", return_value={}),
                  patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}) as save,
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertEqual(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, arg),
                                 mode not in ("stop", "pending"))
                click.assert_not_called()
                self.assertLessEqual(grab.call_count, 2)
                if mode in ("stop", "pending", "sold_out"):
                    save.assert_not_called()
                    self.assertNotIn("product_scan_pages", state)
                    if mode == "sold_out":
                        self.assertEqual(state["product_scan_stop_reason"], "sold_out")
                    continue
                passed = mode in ("full", "none", "empty", "duplicate", "price")
                self.assertEqual(state["product_scan_buy_lots"].get("水泥"), 176 if passed else None)
                self.assertEqual(state["product_scan_statuses"]["水泥"], "locked" if mode == "locked" else "normal")
                if passed:
                    self.assertEqual(grab.call_count, 2)
                    self.assertEqual(reads, [(False, 574), (False, 580), (True, 560), (True, 569)])
                    self.assertEqual(state["product_scan_stop_reason"], "all_targets_observed")
                elif mode != "locked":
                    self.assertFalse(state["product_scan_stop_reason"])
                if mode in ("two_values", "full_conflict", "offset_conflict", "overlap", "obscured"):
                    grab.assert_called_once()
                    self.assertEqual(state["product_scan_pages"][-1]["focus_missing_buy_lot"], ["水泥"])

    def test_an_unreadable_footer_cannot_choose_between_label_and_icon(self):
        # Separate OCR regions of one action frame. The printed number stays
        # 176 while the white footer is obscured and one box reads 175.
        name = "水泥"
        label = box(name, [793, 464, 41, 23], .999873)
        for mode in ("conflict", "reversed", "shift", "repeated", "same", "price", "other", "aligned",
                     "covered", "notation"):
            image = stock_frame(176, 552)
            if mode != "aligned":
                image[552:554] = 0
            state = dict(product_scan_city="远星大桥", product_scan_targets=[name],
                         product_scan_city_trade_due=True, product_scan_stock_only=True, product_scan_tax_rate=.05,
                         product_scan_expected_buy_lots={name: 176}, product_scan_buy_lots={name: 176})
            value = "175" if mode in ("conflict", "shift", "repeated") else "176"
            if mode == "notation":
                value = "×176"
            current = [label, box(value, [586, 537, 25, 15], .998)]
            icon = box("175" if mode == "reversed" else "176", [588, 539, 21, 12], .926796)
            if mode in ("aligned", "covered"):
                icon = box("76", [592, 539, 18, 12], .926796)
            if mode in ("price", "other"):
                current.append(box("175", [867 if mode == "price" else 588, 539 if mode == "price" else 420,
                                           21, 12], .998))
            earlier, raw = current, image
            if mode == "shift":
                earlier = [box(name, [793, 481, 40, 24], .999), box("扇贝", [793, 361, 39, 24], .999)]
                current.append(box("扇贝", [794, 346, 37, 21], .999))
                raw = None
            if mode == "repeated":
                earlier, raw = [label], None
            arg = SimpleNamespace(custom_action_param={"page_index": 3},
                                  reco_detail=SimpleNamespace(hit=True, all_results=earlier, raw_image=raw))
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=Mock(side_effect=[
                SimpleNamespace(hit=True, all_results=[icon]), SimpleNamespace(hit=True, all_results=current)]))
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=image) as grab,
                  patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 175}),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, arg))
                ok = mode in ("same", "price", "other", "aligned", "notation")
                self.assertEqual(state["product_scan_buy_lots"], {name: 176} if ok else {})
                self.assertEqual(state["product_scan_stop_reason"], "all_targets_observed" if ok else "")
                if not ok:
                    record = state["product_scan_pages"][-1]["records"][0]
                    self.assertTrue(record["row_lot_ocr"]["candidate_selection"]["digit_conflict"])
                grab.assert_called_once()
                click.assert_not_called()

    def test_page_eight_error_cannot_commit_an_interrupted_tax_rescan(self):
        # Synthetic sequence. The first pass lacks tax only. The retry sees
        # tax but has not covered the list when page 8 goes to Complete.
        lots = {"扇贝": 161, "水泥": 176}
        source = np.zeros((720, 1280, 3), np.uint8)
        scan = trade.ManualTwoCityBusinessProductScanPageAction()
        complete = trade.ManualTwoCityBusinessProductScanCompleteAction()
        retry = trade.ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction()

        def page(index, y, both=False):
            entries = []
            for name, lot in lots.items():
                entries.extend([box(name, [733, y-10, 97, 20], .999),
                                box(str(lot), [583, y+64, 27, 13], .999)])
                if not both:
                    break
                y += 119
            return SimpleNamespace(custom_action_param={"page_index": index},
                                   reco_detail=SimpleNamespace(hit=True, all_results=entries, raw_image=source))

        for mode in ("disconnect", "stopped", "ok"):
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                                  run_recognition=Mock(return_value=SimpleNamespace(hit=False, all_results=[])))
            state = dict(product_scan_city="远星大桥", product_scan_targets=list(lots),
                         product_scan_expected_buy_lots=lots.copy(), product_scan_city_trade_due=True)
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=source) as capture,
                  patch.object(trade, "_manual_two_city_read_buy_page_tax_rate",
                               side_effect=[(None, []), (.05, ["税率5%"])]),
                  patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}) as statuses,
                  patch.object(trade, "_manual_two_city_update_city_trade_observation", return_value={}) as save,
                  patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=True) as replan,
                  patch.object(trade, "_manual_two_city_apply_offer_prices", return_value={"goods": ["扇贝"]}),
                  patch.object(trade, "_manual_two_city_capture_offer_prices"),
                  patch.object(trade, "_manual_two_city_active_leg", return_value={}),
                  patch.object(trade, "_manual_two_city_leg_run_marker", return_value=1),
                  patch.object(trade, "_manual_two_city_known_account_context", return_value=(None, {}, "", False)),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(scan.run(ctx, page(1, 200, both=True)))
                self.assertFalse(complete.run(ctx, None))
                self.assertTrue(state["product_scan_retry_missing_trade_fields"]["missing_tax_rate"])
                self.assertTrue(retry.run(ctx, None))
                for i in range(1, 8):
                    self.assertTrue(scan.run(ctx, page(i, 555 - 50*i)))
                    self.assertFalse(state["product_scan_stop_reason"])
                self.assertEqual(state["product_scan_tax_rate"], .05)
                self.assertEqual(state["product_scan_active_seen_goods"], ["扇贝"])

                def disconnect(context):
                    state.update(transaction_verification_required=True, terminal_status="failed",
                                 terminal_reason="交易期间连接中断")

                if mode == "disconnect":
                    capture.side_effect = disconnect
                self.assertEqual(scan.run(ctx, page(8, 200, both=True)), mode != "disconnect")
                ctx.tasker.stopping = mode == "stopped"
                statuses.reset_mock()
                save.reset_mock()
                result = complete.run(ctx, None)
                click.assert_not_called()
                if mode == "ok":
                    self.assertTrue(result)
                    self.assertTrue(save.call_args.kwargs["mark_read"])
                    self.assertEqual(save.call_args.kwargs["product_buy_lots"], lots)
                    replan.assert_called_once()
                    continue
                statuses.assert_not_called()
                save.assert_not_called()
                replan.assert_not_called()
                self.assertFalse(result)
                self.assertTrue(state["market_replan_failed"])
                self.assertNotIn("product_scan_stock_checked_leg", state)
                self.assertFalse(state.get("product_scan_completed_cities"))
                self.assertFalse((state.get("product_scan_retry_missing_trade_fields") or {}).get("needed"))
                if mode == "disconnect":
                    self.assertTrue(state["transaction_verification_required"])
                    self.assertEqual(state["terminal_reason"], "交易期间连接中断")

    def test_interrupt_between_complete_and_retry_cannot_request_exchange_recovery(self):
        for pending in (True, False):
            state = dict(product_scan_city="远星大桥", transaction_verification_required=pending,
                         product_scan_retry_missing_trade_fields={"needed": True, "missing_tax_rate": True})
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=not pending))
            with (self.subTest(pending=pending), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertFalse(trade.ManualTwoCityBusinessProductScanRetryMissingTradeFieldsAction().run(ctx, None))
                self.assertNotIn("product_scan_missing_trade_field_retry_count", state)
                self.assertFalse(trade.ManualTwoCityBusinessRequestRecoveryAction().run(
                    ctx, SimpleNamespace(custom_action_param={"target": "trade_page"})))
                self.assertNotIn("recovery_attempt_counts", state)
                reason = state["terminal_reason"]
                self.assertIn("待核实" if pending else "停止", reason)
                self.assertTrue(trade.ManualTwoCityBusinessStageAction().run(
                    ctx, SimpleNamespace(custom_action_param={
                        "stage": "跑商入口失败", "detail": "未能进入交易所", "terminal_status": "failed",
                    })))
                self.assertEqual(state["terminal_reason"], reason)

    def test_scroll_cannot_erase_a_lock_or_assume_an_unseen_one(self):
        from maa_resonance.logic.shelf_lot import shifted_stock_page

        def rows(y, locked):
            return {n: dict(center_y=y - 119 * (2 - n),
                            unlocked=not (n == 2 and locked), locked=n == 2 and locked) for n in range(3)}

        self.assertTrue(shifted_stock_page(rows(644, False), rows(626, True)))
        for old, new in ((rows(644, True), rows(626, False)), (rows(626, False), rows(608, True)),
                         (rows(668, False), rows(650, True)), (rows(626, False), rows(644, True))):
            self.assertFalse(shifted_stock_page(old, new))
        old, new = rows(644, False), rows(626, True)
        old.pop(0)
        new.pop(0)
        self.assertFalse(shifted_stock_page(old, new))

    def test_old_short_box_cannot_veto_a_verified_prefix_or_replace_a_real_low_stock(self):
        # MuMu page 3. Replay the original title and fragment. Use the
        # existing synthetic 137 glyphs for the freshly detected full row.
        name = "钢筋混凝土轨枕"
        source = stock_frame(137, 404)
        for mode in ("partial", "no_raw", "empty_raw", "bad_shape", "wrong_type", "right_aligned",
                     "different", "real_13", "weak", "extra"):
            state = dict(product_scan_city="曼德矿场", product_scan_targets=[name],
                         product_scan_expected_buy_lots={name: 114}, product_scan_city_trade_due=True,
                         product_scan_tax_rate=.05, product_scan_stock_only=True,
                         product_scan_pages=[{"records": [dict(good=name, row_lot_ocr={
                             "candidate_selection": {"digit_conflict": True},
                         })]}])
            raw = None if mode == "no_raw" else stock_frame(13 if mode == "real_13" else 137, 425)
            if mode == "empty_raw":
                raw = np.empty((0, 0, 3), dtype=np.uint8)
            if mode == "bad_shape":
                raw = raw[:425]
            if mode == "wrong_type":
                raw = np.empty((0, 0, 3), dtype=np.float32)
            prior = [box(name, [712, 338, 121, 20], .998921), box("黄铜", [795, 217, 39, 24], .9997),
                     box("12" if mode == "different" else "13",
                         [592 if mode == "right_aligned" else 587, 412, 18, 9], .980511)]
            if mode == "extra":
                prior.append(box("13", [592, 411, 18, 10], .95))
            argv = SimpleNamespace(custom_action_param={"page_index": 3},
                                   reco_detail=SimpleNamespace(all_results=prior, raw_image=raw))
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            seen = []

            def recognize(node, frame, override):
                self.assertIs(frame, source)
                roi = override[node]["roi"]
                if node.endswith("Title"):
                    results = [box(name, [712, 317, 121, 20], .999208), box("黄铜", [796, 197, 37, 20], .999031)]
                elif node.endswith("Field"):
                    results = [box("137", [583, 389, 28, 15], .998007)]
                elif override[node].get("only_rec"):
                    seen.append(roi)
                    results = [box("137", roi, .72 if mode == "weak" and len(seen) == 2 else .993539)]
                else:
                    results = []
                return SimpleNamespace(hit=bool(results), all_results=results)

            ctx.run_recognition = Mock(side_effect=recognize)
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", return_value=source) as grab,
                  patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 137}),
                  patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv))
                expected = mode in ("partial", "no_raw", "empty_raw")
                self.assertEqual(state["product_scan_buy_lots"], {name: 137} if expected else {})
                self.assertEqual(state["product_scan_stop_reason"] == "all_targets_observed", expected)
                if expected:
                    self.assertEqual(seen, [[574, 391, 41, 13], [580, 391, 35, 13]])
                grab.assert_called_once()
                click.assert_not_called()

    def test_scrolled_middle_digit_requires_a_new_complete_detection(self):
        good, neighbour = "钢筋混凝土轨枕", "黄铜"
        for mode in ("full", "none", "empty", "right", "wrong", "multiple", "weak", "real_3",
                     "other_full", "cut", "weak_field", "weak_line", "wrong_line", "same_137",
                     "adjacent", "bad_height", "missing_offset", "interrupted", "pending"):
            # MuMu pairs 7 and 8. Replay the old title and digit boxes, new
            # title centres and fitted OCR results. The pixels, other boxes,
            # detector scores and the location of the earlier 13 are simulated.
            state = dict(product_scan_city="曼德矿场", product_scan_targets=[neighbour, good],
                         product_scan_active_targets=[neighbour, good], product_scan_focus_targets=[neighbour],
                         product_scan_expected_buy_lots={neighbour: 95, good: 113},
                         product_scan_buy_lots={good: 137}, product_scan_tax_rate=.035,
                         product_scan_missing_trade_field_retry_count=1, product_scan_stock_only=True,
                         product_scan_city_trade_due=True)
            old7 = [box(neighbour, [796, 445, 36, 20], .998417), box(good, [712, 563, 120, 22], .998105)]
            new7 = [box(neighbour, [796, 425, 36, 21], .999), box("114", [582, 500, 28, 13], .997),
                    box(good, [712, 544, 120, 22], .999), box("13", [592, 619, 18, 12], .995)]
            text = {"wrong": "8", "same_137": "137"}.get(mode, "3")
            loc = {"right": [601, 424, 9, 9], "same_137": [583, 423, 27, 13],
                   "adjacent": [592, 424, 15, 9], "bad_height": [590, 419, 14, 9],
                   "missing_offset": [590, 422, 14, 9]}.get(mode, [590, 424, 14, 9])
            old8 = [box(neighbour, [796, 229, 37, 21], .994896), box(good, [713, 350, 119, 18], .990427),
                    box(text, loc, .85 if mode == "weak" else .995687)]
            if mode == "multiple":
                old8.append(box("3", [592, 423, 9, 12], .991))
            new8 = [box(neighbour, [796, 210, 37, 20], .999), box("114", [582, 283, 28, 14], .997),
                    box(good, [713, 330, 119, 20], .999)]
            raw = stock_frame({"real_3": 3, "other_full": 138}.get(mode, 137), 436)
            if mode in ("none", "missing_offset"):
                raw = None
            elif mode == "empty":
                raw = np.empty((0, 0, 3), np.uint8)
            elif mode == "cut":
                raw = raw[:436]
            first, second = stock_frame(137, 632), stock_frame(137, 417)
            calls = []

            def recognition(node, image, override):
                self.assertTrue(image is first or image is second)
                roi = override[node]["roi"]
                if node.endswith("Title"):
                    rows = new7 if image is first else new8
                elif node.startswith("ManualTwoCityProductScanIconLots"):
                    rows = [box("137", [583, 619 if image is first else 404, 27, 13], .997)]
                elif node.endswith("Field"):
                    rows = [box("137", [583, 404, 27, 13], .899 if mode == "weak_field" else .995)]
                elif override[node].get("only_rec"):
                    calls.append(roi)
                    score = {574: .992394, 580: .994801}.get(roi[0], .997)
                    if mode == "weak_line" and roi[0] == 580:
                        score = .899
                    rows = [box("138" if mode == "wrong_line" else "137", roi, score)]
                    if mode == "interrupted":
                        ctx.tasker.stopping = True
                    if mode == "pending":
                        state["transaction_verification_required"] = True
                else:
                    rows = []
                return SimpleNamespace(hit=bool(rows), all_results=rows)

            def page(i, rows, frame):
                return SimpleNamespace(custom_action_param={"page_index": i},
                                       reco_detail=SimpleNamespace(hit=True, all_results=rows, raw_image=frame))

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=Mock(side_effect=recognition))
            action = trade.ManualTwoCityBusinessProductScanPageAction()
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_manual_two_city_screencap", side_effect=[first, second]) as grab,
                  patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", return_value={"buy_lot": 137}),
                  patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
                  patch.object(trade, "_manual_two_city_update_city_product_statuses") as save,
                  patch.object(trade, "_manual_two_city_click") as click,
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
                self.assertTrue(action.run(ctx, page(2, old7, None)))
                self.assertEqual(state["product_scan_buy_lots"], {neighbour: 114})
                self.assertEqual(state["product_scan_pages"][-1]["focus_missing_buy_lot"], [good])
                stopped = mode in ("interrupted", "pending")
                self.assertEqual(action.run(ctx, page(3, old8, raw)), not stopped)
                self.assertEqual(grab.call_count, 2)
                click.assert_not_called()
                save.assert_not_called()
                self.assertTrue(all(p["rebuilt_on_icon_frame"] for p in state["product_scan_pages"]))
                ok = mode in ("full", "none", "empty", "same_137")
                if ok:
                    self.assertEqual(calls, [[574, 404, 41, 13], [580, 404, 35, 13]])
                self.assertEqual(state["product_scan_buy_lots"].get(good), 137 if ok else None)
                if not stopped:
                    self.assertEqual(state["product_scan_stop_reason"], "all_targets_observed" if ok else "")
                if mode in ("full", "none", "empty"):
                    row = next(r for r in state["product_scan_pages"][-1]["records"] if r["good"] == good)
                    self.assertEqual(row["row_lot_ocr"]["earlier_interior"], 3)
                    self.assertEqual(row["row_lot_ocr"]["candidate_selection"]["verified_digits"], "137")

    def test_repeated_stock_digits_still_need_the_exact_non_terminal_cells(self):
        from maa_resonance.logic.shelf_lot import stock_fragment_offset

        def locate(digits, fragment, x, width, *, detected=True):
            entry = dict(text=fragment, score=.99, x=x, y=424, w=width, h=9,
                         center_x=x + width / 2, center_y=428.5)
            return stock_fragment_offset([entry], 359, None, 413, int(fragment), digits,
                                         full_detection=detected)

        self.assertEqual(locate("133", "3", 592, 9), 1)
        self.assertIsNone(locate("133", "3", 601, 9))
        self.assertIsNone(locate("133", "3", 592, 9, detected=False))
        self.assertEqual(locate("1313", "13", 574, 18, detected=False), 0)
        self.assertIsNone(locate("1313", "13", 592, 18))
        self.assertEqual(locate("1234", "23", 583, 18), 1)
        self.assertIsNone(locate("1234", "23", 582, 24))
        self.assertIsNone(locate("1234", "23", 574, 18))

    def test_ambiguous_direct_candidates_cannot_reuse_the_cached_lot(self):
        for values in ((11, 12), (12, 11, 11)):
            with self.subTest(values=values):
                row = self.run_scan(direct=[{"buy_lot": v} for v in values] + [{}] * 6)
                self.assertIsNone(row["buy_lot"])
                self.assertTrue(row["candidate_selection"].get("digit_conflict"))

    def test_conflicting_crops_need_the_wide_detector_and_complete_recognizer(self):
        def read(wide, first=("11", .997)):
            return self.run_scan(values=(first,), direct=[{"buy_lot": n} for n in (12, 11, 11)] + [{}]*3,
                                 wide=wide)
        correct = box("11", [592, 231, 18, 13], .993)
        self.assertEqual(read([correct])["buy_lot"], 11)
        for second, expected in ((("11", .99), 11), (("1", .999), None)):
            row = self.run_scan(values=(("11", .99), second),
                                direct=[{"buy_lot": n} for n in (12, 11, 11)] + [{}]*3,
                                wide=[dict(correct, score=.826362)])
            self.assertEqual(row["buy_lot"], expected)
        for bad in ([], [dict(correct, text="12")], [dict(correct, score=.6)],
                    [dict(correct, box=[601, 231, 9, 13])], [correct, dict(correct, text="1")]):
            self.assertIsNone(read(bad)["buy_lot"])
        self.assertIsNone(read([correct], ("12", .995))["buy_lot"])

    def test_native_short_boxes_are_not_full_quantity_votes(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        cases = (
            (14, 471, "7", [593,536,14,8], .933681),
            (55, 441, "07", [589,506,18,7], .800809),
            (59, 474.5, "76", [587,534,23,17], .977045),
            (62, 233, "76", [587,295,22,14], .995821),
            (73, 194, "5", [593,259,13,9], .998874),
        )
        with np.load(FIXTURES / "shelf_fields.npz", allow_pickle=False) as data:
            for index, center, text, xywh, score in cases:
                with self.subTest(number=data["numbers"][index]):
                    image = np.zeros((720, 1280, 3), np.uint8)
                    bottom = int(data["bottoms"][index])
                    image[bottom-22:bottom+6,560:615] = data["strips"][index]
                    line = verified_stock_line(image, bottom-22)
                    entries = trade._ocr_entries_from_detail(
                        SimpleNamespace(all_results=[box(text, xywh, score)]), include_score=True,
                    )
                    self.assertFalse(line.conflicts(entries, center))
                    self.assertIsNone(line.check(entries, line.rois()[0]).value)

        # A detector can cover a narrow 1 only partially, or pad a single
        # rounded glyph. A short detection still cannot prove a whole field.
        from maa_resonance.logic.shelf_lot import StockLine
        item = dict(text="3", x=588, y=656, w=17, h=8, center_x=596.5, center_y=660, score=.982974)
        self.assertFalse(StockLine(668, "230").conflicts([item], 591))
        self.assertTrue(StockLine(668, "230").conflicts([dict(item, w=27)], 591))

    def test_historical_fields_never_predict_another_quantity(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        with np.load(FIXTURES / "shelf_fields.npz", allow_pickle=False) as data:
            rows = list(zip(data["strips"], data["numbers"], data["bottoms"], data["frames"], strict=True))
        self.assertEqual(len(rows), 95)
        for i, (strip, quantity, bottom, frame) in enumerate(rows):
            with self.subTest(frame=frame, quantity=quantity):
                image.fill(0)
                top = int(bottom) - 22
                image[top:top+28,560:615] = strip
                line = verified_stock_line(image, top)
                if line is None:
                    self.assertIn(i, {6, 8, 27, 29, 42, 44})
                else:
                    self.assertEqual(line.digits, str(quantity))

    def test_missing_or_inconsistent_line_cannot_be_overridden_by_named_icon(self):
        row = self.run_scan((("11", .99), ("1", .998)))
        records = [dict(good="岚心锦服", center_y=167.5, status=trade.PRODUCT_STATUS_NORMAL,
                        row_lot_ocr=row)]
        icon = dict(text="12", center_x=601, center_y=236, score=.99, x=593, y=231, w=16, h=11)
        self.assertFalse(trade._manual_two_city_named_icon_lots(
            [icon], {"岚心锦服": 9}, records, ["岚心锦服"], {},
        ))

    def test_never_promote_partial_different_weak_or_malformed_lines(self):
        for value in (("1", .998), ("12", .999), ("111", .999), ("011", .999),
                      ("+11", .99), ("11%", .99), ("11", .71), ("11", None), (None, None)):
            with self.subTest(value=value):
                self.assertIsNone(self.run_scan((("11", .98), value))["buy_lot"])
        self.assertIsNone(self.run_scan((("1", .998), ("1", .998)))["buy_lot"])
        self.assertIsNone(self.run_scan(box_override=[600, 231, 15, 13])["buy_lot"])

    def test_wrong_row_depleted_interrupted_and_disputed_numbers(self):
        for options in (dict(title="黑毛牛排"), dict(stop_after=1), dict(stop_after=2),
                        dict(title="黑毛牛排", direct=[{"buy_lot": 11}, {}, {}, {}, {}, {}]),
                        dict(title="黑毛牛排", direct=[{"buy_lot": 11}, {"buy_lot": 11}]),
                        dict(extra=[box("可补充", [539, 214, 52, 20], .99)]),
                        dict(extra=[box("12", [592, 231, 16, 11], .98)]),
                        dict(earlier=[dict(text="12", center_x=601, center_y=236, score=.99)]),
                        dict(direct=[{"buy_lot": 12}, {}, {}, {}, {}, {}])):
            with self.subTest(options=options):
                self.assertIsNone(self.run_scan(**options)["buy_lot"])
                if options.get("stop_after"):
                    self.assertEqual(len(self.line_rois), options["stop_after"])

    def test_stem_count_leading_digit_and_background(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = shelf()
        for n, top in ((11, 222), (23, 340), (62, 460), (85, 580)):
            with self.subTest(n=n):
                field = verified_stock_line(image, top)
                self.assertIsNotNone(field)
                self.assertEqual(field.digits, str(n))
        for key, expected, top in (("adb108", "108", 222), ("adb19", "19", 340)):
            with np.load(FIXTURES / "shelf_lot.npz", allow_pickle=False) as crops:
                other = np.zeros_like(image)
                other[top-30:top+52, 560:652] = crops[key]
            self.assertEqual(verified_stock_line(other, top).digits, expected)
        blank, footer, sign = image.copy(), image.copy(), image.copy()
        blank[231:244, 592:601] = 140
        footer[244:252, 560:615] = 0
        sign[236:238, 584:590] = 255
        for bad in (None, image[:245], np.zeros_like(image), blank, footer, sign):
            self.assertIsNone(verified_stock_line(bad, 222))

    def test_mumu_partial_box_only_explains_the_glyph_under_it(self):
        from maa_resonance.logic.shelf_lot import verified_stock_line
        image = np.zeros_like(shelf())
        with np.load(FIXTURES / "shelf_mumu.npz", allow_pickle=False) as crops:
            for first, values in ((134, (11, 23, 62, 85)), (200, (116, 137, 192, 259))):
                for i, n in enumerate(values):
                    y = first + 120*i
                    image[y:y+120, 500:930] = crops[f"lot{n}"]
                    self.assertEqual(verified_stock_line(image, y+87).digits, str(n))
        line = verified_stock_line(image, 525)
        # Raw page result over the middle of 192, same model as the log.
        fragment = dict(text="9", x=591, y=536, w=13, h=9, center_x=597.5, center_y=540.5, score=.969612)
        self.assertFalse(line.conflicts([fragment], 471))
        self.assertIsNone(line.check([fragment], line.rois()[0]).value)
        for bad in (dict(fragment, text="8"), dict(fragment, x=600, center_x=606.5),
                    dict(fragment, x=583, w=27), dict(fragment, score=None),
                    dict(fragment, text="1920"), dict(fragment, y=520, center_y=524.5)):
            self.assertTrue(line.conflicts([fragment, bad], 471), bad)

    def test_field_crops_cover_all_cells_and_require_the_selected_geometry(self):
        from maa_resonance.logic.shelf_lot import StockLine

        for digits in ("47", "274", "1234", "12345"):
            line = StockLine(244, digits)
            for fitted in (False, True):
                regions = line.rois(fitted=fitted)
                self.assertEqual(len({tuple(roi) for roi in regions}), 2)
                for x, y, w, h in regions:
                    self.assertGreaterEqual(x, 560)
                    self.assertLess(x, 610 - 9 * len(digits))
                    self.assertEqual((x + w, y, h), (615, 231, 13))
        line = StockLine(244, "47")
        roi = line.rois(fitted=True)[0]
        entry = dict(text="47", score=.999, x=roi[0], y=roi[1], w=roi[2], h=roi[3])
        self.assertIsNone(line.check([entry], roi).value)
        self.assertIsNone(line.check([entry], line.rois(fitted=True)[1], fitted=True).value)
        self.assertEqual(line.check([entry], roi, fitted=True).value, 47)

    def read_mande_retry(self, amount, *, line_override=None, detector=None, title=None, stop_on=None,
                         expanded=None, expanded_hit=True):
        # PC and MuMu, 2027-01-01. Reconstruct a field from the public glyphs.
        # The model readings below come from real Mande cards, not the
        # reconstructed image. Real-frame replay is a separate device check.
        good, center, bottom, expected, other = {
            41: ("图形加速卡", 167.5, 244, 41, 61),
            47: ("图形加速卡", 167.5, 244, 41, 67),
            274: ("砂石", 590.5, 668, 227, 275),
        }[amount]
        source = stock_frame(amount, bottom)
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        measured = {
            41: {560: ("41", .757375), 569: ("41", .946113), 583: ("41", .996460), 589: ("41", .997673)},
            47: {560: ("47", .9387), 569: ("47", .7224), 583: ("47", .9925), 589: ("47", .9913)},
            274: {560: ("“274", .9063), 569: ("“274", .8491), 574: ("274", .9938), 580: ("274", .9956)},
        }
        aligned = {41: [590, 229, 19, 15], 47: [591, 231, 18, 11], 274: [583, 653, 28, 15]}
        self.line_rois = []
        self.expanded_rois = []

        def recognize(node, image, override):
            self.assertIs(image, source)
            data = override[node]
            roi = data["roi"]
            self.assertEqual(data["action"], "DoNothing")
            if data.get("only_rec"):
                self.line_rois.append(roi)
                label, score = measured[amount][roi[0]]
                if line_override and len(self.line_rois) == 2:
                    label, score = line_override
                rows = [box(label, roi, score)]
                if stop_on == len(self.line_rois):
                    ctx.tasker.stopping = True
            elif roi == trade.PRODUCT_SCAN_LIST_ROI:
                rows = [box(title or good, [765, int(center)-9, 74, 19], .999)]
            elif roi == [560, bottom-23, 92, 32]:
                rows = detector if detector is not None else [box(str(amount), aligned[amount], .9973)]
                if stop_on == "detector":
                    ctx.tasker.stopping = True
                if rows and not rows[0]["text"]:
                    return SimpleNamespace(hit=False, all_results=rows)
            elif roi == [560, bottom-32, 92, 40]:
                self.expanded_rois.append(roi)
                if stop_on == "expanded":
                    ctx.tasker.stopping = True
                rows = expanded if expanded is not None else []
                return SimpleNamespace(hit=bool(rows) and expanded_hit, all_results=rows)
            else:
                rows = [box("3", [595, 232, 7, 8], .13)] if amount == 47 else []
            return SimpleNamespace(hit=bool(rows), all_results=rows)

        ctx.run_recognition = Mock(side_effect=recognize)
        direct = [{"buy_lot": amount}, {"buy_lot": other}, {}, {}, {}, {"buy_lot": amount}]
        if amount == 41:
            direct[2] = {"buy_lot": 41}
        with (patch.object(trade, "_manual_two_city_direct_digit_lot_ocr", side_effect=direct),
              patch.object(trade, "_manual_two_city_scaled_digit_lot_ocr", return_value={}),
              patch.object(trade, "_manual_two_city_screencap") as capture,
              patch.object(trade, "_manual_two_city_click") as click):
            result = trade._manual_two_city_read_product_icon_lot_by_row(
                ctx, 1, 1, good, center, image=source, expected_lot=expected, recheck=True,
            )
        capture.assert_not_called()
        click.assert_not_called()
        return result

    def test_pc_mande_empty_or_letter_detection_gets_one_fixed_full_field(self):
        # PC: the first detector returned A or no text. The placeholder
        # letter box is simulated. Direct crop 3 already supplied a 41.
        full = box("41", [590, 229, 19, 15], .998516)
        for primary in ([], [box("", [591, 230, 14, 10], 0)], [box("A", [590, 229, 19, 15], .761923)]):
            with self.subTest(primary=primary):
                row = self.read_mande_retry(41, detector=primary, expanded=[full])
                self.assertEqual(row["buy_lot"], 41)
                self.assertTrue(row["trusted"])
                choice = row["candidate_selection"]
                self.assertEqual(choice["verified_digits"], "41")
                self.assertEqual(choice["selected"]["sources"], ["direct:1", "direct:3", "direct:6", "row_ocr"])
                self.assertEqual(self.expanded_rois, [[560, 212, 92, 40]])
                self.assertEqual(self.line_rois, [[583, 231, 32, 13], [589, 231, 26, 13]])
                self.assertEqual(row["roi"], self.expanded_rois[0])

    def test_pc_mande_second_detector_never_overrules_a_reading(self):
        full = box("41", [590, 229, 19, 15], .998516)
        for text in ("61", "1", "41", "-41", "4A", "＋", "×"):
            with self.subTest(text=text):
                primary = [box(text, [590, 229, 19, 15], .81)]
                row = self.read_mande_retry(41, detector=primary, expanded=[full])
                self.assertIsNone(row["buy_lot"])
                self.assertEqual(self.expanded_rois, [])
        for options in (
            {"expanded": []}, {"expanded_hit": False}, {"expanded": [full, box("1", [600, 230, 8, 12], .99)]},
            {"expanded": [box("61", [590, 229, 19, 15], .999)]},
            {"expanded": [box("41", [590, 229, 19, 15], .899)]},
            {"expanded": [box("41", [580, 229, 19, 15], .999)]},
            {"line_override": ("41", .899)}, {"line_override": ("61", .999)},
            {"stop_on": "detector"}, {"stop_on": "expanded"}, {"stop_on": 1},
            {"title": "砂石"},
        ):
            with self.subTest(options=options):
                row = self.read_mande_retry(41, **{"detector": [], "expanded": [full], **options})
                self.assertIsNone(row["buy_lot"])
                self.assertFalse(row["trusted"])
                self.assertTrue(row["candidate_selection"]["digit_conflict"])
                self.assertLessEqual(len(self.expanded_rois), 1)
                if "stop_on" in options or "title" in options:
                    self.assertEqual(len(self.line_rois), int(options.get("stop_on") == 1))
                    self.assertEqual(len(self.expanded_rois), int(options.get("stop_on") in ("expanded", 1)))

    def test_disputed_mande_lots_require_two_complete_reads_and_a_detector(self):
        for amount, bottom, left in ((47, 244, 592), (274, 668, 583)):
            with self.subTest(amount=amount):
                row = self.read_mande_retry(amount)
                self.assertEqual(row["buy_lot"], amount)
                self.assertTrue(row["trusted"])
                self.assertEqual(row["candidate_selection"]["verified_digits"], str(amount))
                self.assertEqual(row["candidate_selection"]["selected"]["independent_votes"], 3)
                self.assertEqual(len({tuple(v) for v in self.line_rois}), 2)
                for x, y, w, h in self.line_rois:
                    self.assertLess(x, left)
                    self.assertEqual((y, x+w, h), (bottom-13, 615, 13))

    def test_recheck_never_uses_a_suffix_or_a_weaker_confirmation(self):
        for kwargs in ({"title": "石材"}, {"line_override": ("74", .99)},
                       {"line_override": ("274", .899)}, {"line_override": ("“274", .999)},
                       {"detector": []}, {"detector": [box("275", [583, 653, 28, 15], .999)]},
                       {"detector": [box("274", [592, 653, 16, 15], .999)]},
                       {"detector": [box("274", [583, 653, 28, 15], .69)]},
                       {"detector": [box("274", [583, 653, 28, 15], .899)]},
                       {"detector": [box("274", [583, 653, 28, 15], .999), box("7", [593, 653, 8, 12], .99)]},
                       {"stop_on": "detector"}, {"stop_on": 1}, {"stop_on": 2}):
            with self.subTest(options=kwargs):
                row = self.read_mande_retry(274, **kwargs)
                self.assertIsNone(row["buy_lot"])
                self.assertFalse(row["trusted"])
                self.assertTrue(row["candidate_selection"]["digit_conflict"])
                self.assertNotIn("verified_digits", row["candidate_selection"])
                if "stop_on" in kwargs:
                    calls = 0 if kwargs["stop_on"] == "detector" else kwargs["stop_on"]
                    self.assertEqual(len(self.line_rois), calls)
