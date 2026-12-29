"""PC/MuMu #89. Replay title boxes independently of the product named in the plan."""
import json
import unittest
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maa_resonance.logic import manual_trade
from maa_resonance.logic.trade_parser import match_trade_good, trade_good_labels
from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import trade


# Only shelf OCR text, box, confidence and separate icon reads. No player data.
DATA = json.loads(Path(__file__).with_name("fixtures").joinpath("trade_goods89.json").read_text("utf8"))
CITY = "维蒂林场"
OAK, CLOCK, WALNUT = "烟熏橡木", "黑胡桃木座钟", "胡桃木"


def replay(rows, index=1):
    arg = page(*({"text": t, "box": b, "score": s} for t, b, s in rows))
    arg.custom_action_param = {"page_index": index}
    arg.reco_detail.reco_id = 456
    arg.node_name = f"ManualTwoCityBusinessSelectBuyGoodsPage{index:03d}"
    return arg


def entries(rows):
    return trade._ocr_entries_from_detail(replay(rows).reco_detail, include_score=True)


class TradeGoodsIdentityTest(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.enterContext(patch.object(trade, "_manual_two_city_swipe"))
        self.enterContext(patch.object(trade, "_manual_two_city_product_scan_reset_top_if_needed"))
        self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=None))
        self.enterContext(patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=True))
        self.enterContext(patch.object(trade, "_manual_two_city_capture_offer_prices"))
        self.enterContext(patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]))
        self.enterContext(patch.object(trade, "_manual_two_city_quoted_restock", return_value=False))
        self.read_lock = trade._manual_two_city_product_locked_after_click
        self.lock = self.enterContext(patch.object(
            trade, "_manual_two_city_product_locked_after_click", return_value=(False, [])))
        self.cargo = self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry"))
        self.enterContext(patch.object(trade, "_manual_two_city_update_product_status"))
        self.entry = self.enterContext(patch.object(trade, "_manual_two_city_ocr_entries"))
        self.row = self.enterContext(patch.object(trade, "_manual_two_city_read_product_icon_lot_by_row"))
        self.account = {"uid": "sample", "trade": {}, "planner": {}}
        path = Path(self.enterContext(TemporaryDirectory())) / "sample.json"
        self.enterContext(patch.object(trade, "_manual_two_city_load_account_config_for_result",
                                       return_value=(path, self.account)))
        self.enterContext(patch.object(trade, "_manual_two_city_known_account_context",
                                       return_value=(path, self.account, "sample", True)))

    def select(self, city, goods, frame, auto=False, leg_index=0, after=85):
        self.click.reset_mock()
        self.log.reset_mock()
        self.state.clear()
        self.state.update(auto_route_enabled=auto, active_leg_index=leg_index)
        self.cargo.side_effect = [
            ({"used": 10, "capacity": 1170}, [], []),
            ({"used": after, "capacity": 1170} if after is not None else None, [], []),
        ]
        leg = dict(buy_city=city, sell_city="曼德矿场", goods=goods,
                   goods_detail=[dict(name=g, num=75) for g in goods])
        with patch.object(trade, "_manual_two_city_set_active_leg_by_visible_goods", return_value=leg):
            trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(None, frame)
        return [call.kwargs["data"] for call in self.log.call_args_list
                if call.kwargs.get("event") == "manual_two_city_buy_good_click"]

    def test_all_same_city_overlaps_in_catalogue_do_not_borrow_absent_or_earlier_row(self):
        pairs = [(city, long, short) for city, goods in manual_trade._known_buy_goods_by_city().items()
                 for long in goods for short in goods if short != long and short in long]
        self.assertGreaterEqual(len(pairs), 7)
        for city, long, short in pairs:
            with self.subTest(city=city, long=long, short=short):
                # 鹅绒 can be both the longer title and a prefix of 鹅绒被.
                # Use the same right-aligned title column as the captured shelf.
                x = 832 - 8 * len(long)
                a = {"text": long, "score": .99, "box": [832 - 16 * len(long), 159, 16 * len(long), 16]}
                b = box(short, 806, 286)
                self.assertIsNone(match_trade_good(long, [short]))
                self.assertIsNone(match_trade_good(short, [long]))
                self.assertFalse(self.select(city, [short], page(a)))
                self.click.assert_not_called()
                self.select(city, [short], page(a, b))
                self.click.assert_called_once_with(None, (806, 286), .35)
                self.select(city, [long], page(b, a))
                self.click.assert_called_once_with(None, (x, 167), .35)

    def test_ambiguous_weak_split_and_clipped_titles_are_not_stock_or_clicks(self):
        for rows in (
            [box(WALNUT, 806, 167, .42)], [box(WALNUT, 806, 167), box(CLOCK, 780, 166)],
            [box("黑", 735, 167), box(WALNUT, 770, 167), box("座钟", 810, 167)],
            [box(WALNUT, 770, 167), box(WALNUT, 806, 525)],
            [box(WALNUT, 806, 135)], [box(WALNUT, 806, 679)], [box("黑胡桃木座", 798, 230)],
        ):
            with self.subTest(rows=rows):
                arg = page(*rows)
                labels = trade_good_labels(trade._ocr_entries(arg, include_score=True),
                                           trade._known_buy_goods_for_city(CITY))
                self.assertFalse(labels)
                self.assertFalse(self.select(CITY, [WALNUT], arg))
                self.click.assert_not_called()
        self.assertIsNone(match_trade_good("煙熏橡木", [OAK, "煙熏橡木"]))
        self.assertIsNone(match_trade_good("熏橡木", [OAK]))
        self.assertEqual(match_trade_good("竹英鱼", ["竹荚鱼"]), "竹荚鱼")
        for spelling in ("烟熏橡木", "煙熏橡木", "煙燻橡木", "烟燻橡木"):
            self.assertEqual(match_trade_good(spelling, [OAK]), OAK)

    def test_ocr_correction_is_one_way_and_cannot_merge_two_catalogue_items(self):
        self.assertEqual(match_trade_good("竹英鱼", ["竹英鱼", "竹荚鱼"]), "竹英鱼")
        self.assertIsNone(match_trade_good("竹荚鱼", ["竹英鱼"]))
        rows = trade._ocr_entries(page(box("竹英鱼", 806, 286), box("竹荚鱼", 806, 286)), include_score=True)
        self.assertFalse(trade_good_labels(rows, ["竹英鱼", "竹荚鱼"]))
        self.assertEqual(set(trade_good_labels(rows, ["竹荚鱼"])), {"竹荚鱼"})

    def test_mixed_clock_fragments_cannot_create_a_walnut_even_if_the_real_name_is_weak(self):
        # MuMu #89. Change the segmentation of the top title only.
        for mode, source in DATA["mumu"].items():
            for score in (None, .61, .99):
                with self.subTest(mode=mode, real=score):
                    rows = [r for r in source if r[0] not in (CLOCK, WALNUT)]
                    rows += [["黑", [731, 159, 17, 18], .69], [WALNUT, [748, 159, 51, 18], .99],
                             ["座钟", [799, 159, 33, 18], .69]]
                    if score is not None:
                        rows.append([WALNUT, [779, 515, 54, 21], score])
                    evidence = self.select(CITY, [WALNUT], replay(rows), auto=mode == "Auto")
                    self.assertEqual([e["target"] for e in evidence], [[806, 525]] if score == .99 else [])
                    labels = trade.visible_product_unlock_status(entries(rows), trade._known_buy_goods_for_city(CITY))
                    self.assertNotIn(CLOCK, labels)
                    self.assertEqual(WALNUT in labels, score == .99)

    def test_clipped_prefix_and_weak_suffix_for_each_overlapping_city_product(self):
        # MuMu #61 read the 玄武岩纤维 row as 玄武岩 ending at x=805.
        for city, goods in manual_trade._known_buy_goods_by_city().items():
            for long in goods:
                for short in goods:
                    if short == long or short not in long:
                        continue
                    with self.subTest(city=city, long=long, short=short):
                        prefix, _, suffix = long.partition(short)
                        near = box(suffix or prefix, 826 if suffix else 787, 405, .45)
                        good = box(short, 806, 406)
                        self.assertFalse(self.select(city, [short], page(good, near)))
                        self.click.assert_not_called()
                        if suffix:
                            self.assertFalse(self.select(city, [short], page(box(short, 795, 407))))
                            self.click.assert_not_called()
                        self.select(city, [short], page(good, box("国", 770, 406, .2),
                                                        box(suffix or prefix, 826, 525, .55)))
                        self.click.assert_called_once_with(None, (806, 406), .35)

    def test_contradictory_long_name_in_lock_crop_cannot_be_logged_as_load(self):
        self.lock.side_effect = self.read_lock
        for label in (CLOCK, "胡桃木座钟", "胡桃木座钱"):
            self.entry.return_value = True, entries([[label, [745, 157, 90, 21], .98]]), [label]
            event, = self.select(CITY, [WALNUT], page(box(WALNUT, 806, 167)))
            self.assertEqual(event["result"], "title_conflict")
            self.assertTrue(self.state["market_replan_failed"])
            self.assertFalse(self.state.get("selected_buy_goods_actual_load"))

    def test_post_click_edge_dot_cannot_change_a_verified_product_or_authorize_a_tap(self):
        # PC #112, last visible row. MuMu #89, adjacent longer clock title.
        self.lock.side_effect = self.read_lock
        for auto in (False, True):
            for good, bounds in (("树脂", [792, 633, 42, 24]), (WALNUT, [779, 515, 54, 21])):
                for mark in (".", "．", "。", "·"):
                    with self.subTest(auto=auto, good=good, mark=mark):
                        frame = replay([[good, bounds, .999892]])
                        x, y, w, h = bounds
                        label = good + mark
                        post = [[label, [x + 1, y, w + 10, h - 1], .946638]]
                        self.entry.return_value = True, entries(post), [label]
                        event, = self.select(CITY, [good], frame, auto=auto, after=162)
                        self.assertEqual((event["result"], event["cargo_delta"]), ("selected", 152))
                        self.click.assert_called_once()
                        self.assertFalse(self.select(CITY, [good], replay(post), auto=auto))
                        self.click.assert_not_called()

    def test_post_click_conflicts_still_veto_a_dotted_short_title(self):
        self.lock.side_effect = self.read_lock
        for auto in (False, True):
            for label, other in (("树脂复合木板.", ""), ("树脂2", ""), ("树脂A", ""),
                                 ("树脂..", ""), ("树脂.", "复合木板"), ("树脂.", "复合"),
                                 ("树脂.", "松香"), ("树脂.", "树脂复合木板.")):
                with self.subTest(auto=auto, label=label, other=other):
                    frame = replay([["树脂", [792, 633, 42, 24], .999892]])
                    post = [[label, [793, 633, 52, 23], .946638]]
                    if other:
                        post.append([other, [737, 634, 49, 20], .99 if other == "松香" else .43])
                    self.entry.return_value = True, entries(post), [r[0] for r in post]
                    event, = self.select(CITY, ["树脂"], frame, auto=auto)
                    self.assertEqual(event["result"], "title_conflict")
                    self.assertTrue(self.state["market_replan_failed"])
                    self.assertFalse(self.state.get("selected_buy_goods_actual_load"))

    def test_mumu_real_shelf_and_click_evidence_in_both_modes(self):
        for mode, rows in DATA["mumu"].items():
            for name, target in ((OAK, [797, 645]), (WALNUT, [806, 525]), (CLOCK, [781, 168])):
                with self.subTest(mode=mode, good=name):
                    auto = mode == "Auto"
                    evidence, = self.select(CITY, [name], replay(rows), auto, int(auto))
                    self.click.assert_called_once_with(None, tuple(target), .35)
                    raw, bounds, score = next(r for r in rows if r[0] == ("煙熏橡木" if name == OAK else name))
                    self.assertEqual(evidence["box"], bounds)
                    self.assertEqual(evidence["score"], score)
                    self.assertEqual(evidence["raw_text"], raw)
                    self.assertEqual(evidence["target"], target)
                    self.assertEqual(evidence["good"], name)
                    self.assertEqual(evidence["mode"], mode.lower())
                    self.assertEqual(evidence["leg"], int(auto))
                    self.assertEqual(evidence["reco_id"], 456)
                    self.assertEqual(evidence["node"], "ManualTwoCityBusinessSelectBuyGoodsPage001")
                    self.assertEqual([evidence[k] for k in ("before_used", "after_used", "cargo_delta", "capacity")],
                                     [10, 85, 75, 1170])
                    self.assertEqual(evidence["result"], "selected")
                    self.assertEqual(self.state["selected_buy_goods_actual_load"], {name: 75})

    def test_click_with_unknown_or_unchanged_load_never_certifies_a_quantity(self):
        for after, result in ((10, "no_delta"), (None, "cargo_unconfirmed")):
            evidence, = self.select(CITY, [WALNUT], replay(DATA["mumu"]["Manual"]), after=after)
            self.assertEqual(evidence["result"], result)
            self.assertEqual(evidence["cargo_delta"], 0 if after else None)
            self.assertFalse(self.state["selected_buy_goods_actual_load"])
        self.lock.return_value = True, ["未解锁"]
        evidence, = self.select(CITY, [WALNUT], replay(DATA["mumu"]["Manual"]))
        self.assertEqual(evidence["result"], "locked")
        self.assertIsNone(evidence["cargo_delta"])
        self.assertFalse(self.state["selected_buy_goods_actual_load"])
        self.lock.side_effect = RuntimeError("interrupted OCR")
        evidence, = self.select(CITY, [WALNUT, CLOCK], replay(DATA["mumu"]["Manual"]))
        self.assertEqual(evidence["result"], "cargo_unconfirmed")
        self.assertTrue(self.state["buy_selection_cargo_error"])
        self.click.assert_called_once_with(None, (806, 525), .35)

    def scan(self, pages, *, stock_only=False):
        self.state.update(product_scan_city=CITY, product_scan_stock_only=stock_only,
                          product_scan_city_trade_due=not stock_only, product_scan_tax_rate=.05,
                          product_scan_expected_buy_lots=DATA["expected"],
                          product_scan_targets=trade._known_buy_goods_for_city(CITY),
                          product_scan_active_seen_goods=[])
        scan = trade.ManualTwoCityBusinessProductScanPageAction()
        for i, frame in enumerate(pages, 1):
            self.entry.return_value = True, entries(frame["icons"]), []
            self.row.side_effect = lambda c, p, n, g, y, **kw: {"good": g, "buy_lot": frame["lots"].get(g)}
            scan.run(None, replay(frame["rows"], i))
            if self.state.get("product_scan_stop_reason"):
                break
        with patch.object(trade, "_manual_two_city_apply_offer_prices", return_value={"goods": [OAK]}):
            return trade.ManualTwoCityBusinessProductScanCompleteAction().run(None, None)

    def test_pc_six_pages_and_dirty_cache_replaced_only_by_eight_named_rows(self):
        status = dict.fromkeys(DATA["expected"], "normal")
        status.update({CLOCK: "missing", OAK: "missing", WALNUT: "locked", "高山云杉": "locked"})
        old = {g: n for g, n in DATA["expected"].items() if status[g] != "locked"}
        old[CLOCK] = 50
        for k in ("trade", "planner"):
            self.account[k] = {"product_status_by_city": {CITY: status.copy()},
                               "product_buy_lot_by_city": {CITY: old.copy(), "贡露城": {"火腿": 40}},
                               "city_tax_rate_by_city": {CITY: .05},
                               "city_trade_read": {CITY: {"product_buy_lot_count": 9, "tax_rate_read": True,
                                                         "last_read_date": date.today().isoformat()}}}
        self.state["account_profile_read_mode"] = "smart"
        self.account["city_trade_read"] = deepcopy(self.account["trade"]["city_trade_read"])
        self.assertEqual(trade._manual_two_city_city_trade_read_status(CITY)["reason"],
                         "inconsistent_saved_product_rows")
        self.assertTrue(self.scan(DATA["pc"]))
        self.assertEqual(len(self.state["product_scan_pages"]), 6)
        expected = {g: n for g, n in DATA["expected"].items() if g not in (CLOCK, WALNUT, "高山云杉")}
        for k in ("trade", "planner"):
            saved = self.account[k]
            self.assertEqual(saved["product_status_by_city"][CITY][CLOCK], "missing")
            self.assertEqual(saved["product_status_by_city"][CITY][WALNUT], "locked")
            self.assertEqual(saved["product_buy_lot_by_city"][CITY], expected)
            self.assertEqual(saved["product_buy_lot_by_city"]["贡露城"], {"火腿": 40})
            self.assertEqual(saved["city_trade_read"][CITY]["product_buy_lot_count"], 8)
        self.assertEqual(manual_trade._complete_product_buy_lot_by_city(self.account)[CITY], expected)
        self.assertFalse(trade._manual_two_city_city_trade_read_status(CITY)["due"])

    def test_unlock_cannot_reactivate_previously_unseen_quantity(self):
        self.state["current_city"] = CITY
        for k in ("trade", "planner"):
            self.account[k] = {"product_status_by_city": {CITY: {OAK: "missing", WALNUT: "normal"}},
                               "product_buy_lot_by_city": {CITY: {OAK: 50, WALNUT: 55}},
                               "city_trade_read": {CITY: {"product_buy_lot_count": 2}}}
        trade._manual_two_city_update_city_product_statuses(CITY, {OAK: "normal"}, reason="test")
        for k in ("trade", "planner"):
            self.assertEqual(self.account[k]["product_buy_lot_by_city"][CITY], {WALNUT: 55})
            self.assertNotIn("product_buy_lot_count", self.account[k]["city_trade_read"][CITY])

    def test_focus_scan_skips_long_name_even_when_only_short_good_is_requested(self):
        self.state.update(product_scan_city=CITY, product_scan_targets=[WALNUT],
                          product_scan_active_targets=[WALNUT], product_scan_city_trade_due=True,
                          product_scan_expected_buy_lots={WALNUT: 50}, product_scan_tax_rate=.05)
        self.entry.return_value = True, entries([["50", [592, 224, 18, 16], .996]]), []
        arg = page(box(CLOCK, 780, 167), box("50", 601, 232))
        trade.ManualTwoCityBusinessProductScanPageAction().run(None, arg)
        self.assertFalse(self.state["product_scan_buy_lots"])
        self.assertFalse(self.state["product_scan_active_seen_goods"])
        self.assertFalse(trade.ManualTwoCityBusinessProductScanCompleteAction().run(None, None))
        self.assertEqual(self.account["trade"], {})

    def test_full_shelf_requires_start_gap_free_overlap_and_a_repeated_bottom(self):
        for change in ("bottom_only", "gap", "no_repeat", "unsteady", "conflict", "no_top"):
            with self.subTest(change=change):
                pages = deepcopy(DATA["pc"])
                if change == "bottom_only":
                    pages = pages[-2:]
                elif change == "gap":
                    pages = pages[:1] + pages[3:]
                elif change == "no_repeat":
                    pages.pop()
                elif change == "unsteady":
                    for _, b, _ in pages[-1]["rows"]:
                        b[1] -= 7
                elif change == "conflict":
                    pages[0]["rows"].append([CLOCK, [760, 276, 73, 21], .98])
                else:
                    pages = pages[1:]
                self.state.clear()
                self.assertFalse(self.scan(pages, stock_only=True))
                self.assertTrue(self.state["product_scan_retry_missing_trade_fields"]["needed"])
                self.assertFalse(self.state.get("product_scan_stock_checked_leg"))

    def test_stock_only_and_cleanup_share_full_shelf_and_stop_on_initial_depletion(self):
        for depleted in (True, False):
            pages = deepcopy(DATA["pc"])
            if depleted:
                pages[-1]["rows"].append(["可补充", [548, 398, 51, 20], .99])
            self.state.clear()
            self.assertEqual(self.scan(pages, stock_only=True), not depleted)
            if depleted:
                self.assertIn("售罄", self.state["terminal_reason"])
            self.state.clear()
            self.state["current_city"] = CITY
            # The historical crops have no header. Supply its full-frame position separately.
            header = ["预计买入", [878, 91, 87, 24], .99]
            self.entry.side_effect = [(True, entries([header] + p["rows"]), ["预计买入"]) for p in pages]
            self.assertEqual(trade._manual_two_city_check_stock_before_cleanup(None, self.state, CITY), not depleted)
            if depleted:
                self.assertIn("售罄", self.state["terminal_reason"])
            self.assertEqual(self.account["trade"], {})
