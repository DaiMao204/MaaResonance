"""Offline verification of the shop slider and exchange quotes on both clients."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop
from maa_resonance.logic.auto_shop import (
    exact_exchange_debit, exchange_quote_matches, parse_exchange_shop_rows,
    parse_hq_limit_badge, parse_shop_confirm_popup, read_shop_quantity,
)


def e(text, x, y, w=30, h=23, score=.99):
    return dict(text=text, box=[x, y, w, h], score=score)


def offer(quantity="114", price=50, count=1):
    # PC #53, FumingR0Pop0 at 03:04:03 and 03:04:51. Both full reads
    # lost the separator even though the confidence on 114 was .858338.
    return [
        e("取消", 322, 519, 53, 31), e("最少", 364, 366, 43, 24),
        e(f"确认消耗以上素材兑换一般武装改造凭证×{count}吗？", 421, 431, 425, 24),
        e(str(price), 514, 284, 27, 20), e("》", 603, 210, 63, 74, .58),
        e(quantity, 617, 351, 47, 27, .858338), e("+1", 813, 368, 25, 17),
        e("最多", 872, 365, 40, 25), e("确定", 957, 518, 51, 32),
    ]


class ShopQuantityTest(unittest.TestCase):
    def setUp(self):
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.frame[197:214, 452:514] = (215, 115, 52)
        self.row = dict(name="一般武装改造凭证", remaining=4, period="daily", sold_out=False,
                        costs=[dict(balance=11500, unit_cost=50, medal="purple_medal")],
                        balance_texts={"purple_medal": "11.5k"}, exchange_point=(1178, 463), button_visible=True)

    def test_real_slider_crops_with_packaged_ocr(self):
        # Bind only an in-memory source. Nothing can reach a device here.
        from tests.offline_ocr import OfflineOCR

        root = Path(__file__).resolve().parents[1]
        context = OfflineOCR(root)
        with np.load(root / "tests/fixtures/shop_quantity/fuming.npz", allow_pickle=False) as crops:
            for client, maximum in (("pc", 4), ("adb", 5)):
                for current in (1, 2):
                    key = f"{client}_{current}"
                    self.frame[350:380, 560:720] = crops[key]
                    with self.subTest(key=key):
                        self.assertEqual(shop._local_quantity(context, self.frame, "OfflineShop", maximum=maximum),
                                         (current, maximum))

    def test_preserves_separators_and_rejects_bare_numbers_or_contradictions(self):
        for label in ("1/4", "１／４", "1|4", "1I4"):
            self.assertEqual(read_shop_quantity([e(label, 613, 350)], local=True), (1, 4))
        self.assertEqual(read_shop_quantity([e("1", 616, 353, 11), e("/4", 629, 353, 33)]), (1, 4))
        self.assertEqual(parse_hq_limit_badge("每日限购1|4"), ("daily", 1, 4))
        for label in ("114", "214", "0/4", "5/4", "1/0", "4/4/4"):
            self.assertIsNone(read_shop_quantity([e(label, 613, 350)], local=True))
        for conflict in (e("2/4", 612, 355), e("2/4", 612, 355, score=.13), e("2", 663, 355)):
            self.assertIsNone(read_shop_quantity([e("1/4", 614, 355), conflict]))

    def replay_full_exchange(self, client, *, fault="", native=None):
        # 2027-01-02 MuMu. Real popup and crop readings, simulated shelf,
        # ribbon and confirmation. No original popup pixels were archived.
        # Construct the equal digits from each client's existing 6/7 crop.
        from tests.test_shop_slider import frame
        image = frame(client + "_6")
        image[353:376, 645:665] = 0
        image[353:376, 647:661] = image[353:376, 620:634]
        image[197:214, 452:514] = (215, 115, 52)
        item = "星云物质(4钛)"
        row = dict(self.row, name=item, remaining=6,
                   costs=[dict(balance=11500, unit_cost=100, medal="purple_medal")])
        rule = shop.ShopBuyRule(item + ":日", item, "daily", max_buy=6)
        start = offer("1/6", 100, 1)
        start[2]["text"] = "确认消耗以上素材兑换星云物质（4钛）×1吗？"
        end = [
            e("取消", 322, 520, 53, 31), e("最少", 366, 366, 40, 23),
            e("确认消耗以上素材兑换星云物质（4钛）×6吗？", 425, 430, 417, 24, .952707),
            e("600", 504, 283, 38, 23, .988863), e("616", 617, 353, 45, 23, .971963),
            e("最多", 874, 366, 36, 21), e("确定", 956, 520, 52, 31),
        ]
        wide = [e("616", 619, 357, 42, 16, .880010)]
        short = [e("6", 621, 360, 13, 11, .993179), e("。", 647, 363, 10, 7, .117500)]
        enlarged = [e("6/6", 578, 332, 122, 61)]
        if fault == "no_slash":
            image[353:376, 634:646] = 0
        elif fault == "different_digits":
            image[350:380, 560:720] = frame(client + "_6")[350:380, 560:720]
        elif fault == "price":
            end[3]["text"] = "500"
        elif fault == "output":
            end[2]["text"] = end[2]["text"].replace("×6", "×5")
        elif fault == "currency":
            image[197:214, 452:514] = (40, 135, 235)
        elif fault == "full_conflict":
            end[4]["text"] = "516"
        elif fault == "extra":
            wide.append(e("3", 658, 357, 8, 16, .11))
        elif fault == "weak":
            enlarged[0]["score"] = .89
        elif fault == "merged":
            enlarged[0]["text"] = "616"
        elif fault == "stale":
            enlarged[0]["text"] = "5/6"
        elif fault == "limit":
            enlarged[0]["text"] = "6/7"
        full = iter((start, end))
        reads = []

        def read(ctx, pixels, name, roi):
            if roi == shop.EXCHANGE_LIST_ROI:
                return []
            if roi == shop.SHOP_POPUP_ROI:
                return next(full)
            reads.append(roi)
            if roi == shop.SHOP_QUANTITY_ROI:
                return wide
            if roi == shop.SHOP_SHORT_QUANTITY_ROI:
                return short
            self.assertEqual(roi, shop.SHOP_QUANTITY_PROBE_ROI)
            if fault == "stop":
                ctx.tasker.stopping = True
            return enlarged if native is None else native(pixels, name, roi)

        with (
            patch.object(shop, "safe_screencap", side_effect=[self.frame, self.frame, self.frame, image]),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "parse_exchange_shop_rows", return_value=[row]),
            patch.object(shop, "ocr_roi", side_effect=read),
            patch.object(shop, "tap_point", return_value=True) as tap,
            patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
        ):
            self.context.tasker.stopping = False
            ok, *_ = shop._run_exchange_shop(self.context, "Exchange", [rule], 2000, shop_kind="fuming")
        self.assertEqual(receipt.call_count, int(ok))
        self.assertEqual(sum("ConfirmR" in c.args[1] for c in tap.call_args_list), int(ok))
        return ok, reads, [c.args[-1] for c in tap.call_args_list]

    def test_full_slider_requires_a_real_separator_before_confirming(self):
        from tests.offline_ocr import OfflineOCR
        context = OfflineOCR(Path(__file__).resolve().parents[1])
        ocr = shop.ocr_roi
        for client in ("adb", "pc"):
            with self.subTest(client=client):
                result = self.replay_full_exchange(client, native=lambda *args: ocr(context, *args))
                self.assertEqual(result, (True, [shop.SHOP_QUANTITY_ROI, shop.SHOP_QUANTITY_PROBE_ROI],
                                          [(1178, 463), (892, 378), (982, 536)]))

    def test_merged_exchange_digits_are_never_a_quantity_or_a_quote(self):
        for fault in ("no_slash", "different_digits", "price", "output", "currency", "full_conflict",
                      "extra", "weak", "merged", "stale", "limit", "stop"):
            with self.subTest(fault=fault):
                ok, _, taps = self.replay_full_exchange("adb", fault=fault)
                self.assertFalse(ok)
                self.assertNotIn((982, 536), taps)
                if fault == "stop":
                    self.assertEqual(len(taps), 2)

    def replay(self, *, target=1, local="1/4", first=None, updated=None, after=None):
        full = iter([first or offer(), updated or offer(), after or offer("214", 100, 2)])

        def read(_ctx, _frame, name, roi):
            if roi == shop.SHOP_POPUP_ROI:
                return next(full)
            if roi == shop.EXCHANGE_LIST_ROI:
                return []
            if "PopRefreshed" in name:
                text = "214" if roi == shop.SHOP_QUANTITY_ROI else "2/4"
            else:
                text = local
            return [e(text, 617, 354, score=.992)]

        rule = shop.ShopBuyRule("一般武装改造凭证:日", self.row["name"], "daily", max_buy=target)
        with (
            patch.object(shop, "safe_screencap", return_value=self.frame),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "parse_exchange_shop_rows", return_value=[self.row]),
            patch.object(shop, "ocr_roi", side_effect=read),
            patch.object(shop, "tap_point", return_value=True) as tap,
            patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
        ):
            ok, *_ = shop._run_exchange_shop(self.context, "PC", [rule], 2000, shop_kind="fuming")
        self.assertEqual(receipt.call_count, int(ok))
        self.assertEqual(sum("ConfirmR" in call.args[1] for call in tap.call_args_list), int(ok))
        return ok, [call.args[-1] for call in tap.call_args_list]

    def test_pc_114_and_214_rechecked_at_initial_and_adjusted_quantities(self):
        self.assertEqual(self.replay(), (True, [(1178, 463), (386, 378), (982, 534)]))
        self.assertEqual(self.replay(target=2), (True, [(1178, 463), (386, 378), (826, 376), (982, 534)]))
        # MuMu #53 had a faint "(" from the thumb below 2/5 after pressing +1.
        self.row["remaining"] = 5
        stable = offer("2/5", 100, 2) + [e("(", 568, 380, 9, 15, .37)]
        self.assertEqual(self.replay(first=offer("1/5"), updated=stable, target=2),
                         (True, [(1178, 463), (826, 376), (982, 534)]))

    def test_direct_read_cannot_exceed_shelf_remaining_before_any_adjustment(self):
        for maximum in (5, 9999):
            with self.subTest(maximum=maximum):
                self.assertEqual(self.replay(first=offer(f"1/{maximum}"), target=2),
                                 (False, [(1178, 463), (348, 534)]))
        self.assertTrue(self.replay(first=offer("1/2"))[0])
        self.row["remaining"] = None
        self.assertTrue(self.replay(first=offer("1/5"))[0])

    def test_no_splitting_or_adjusting_through_conflicting_prices(self):
        for args in (dict(local="114"), dict(local="1/3"), dict(local="2/4"),
                     dict(first=offer(price=60)), dict(first=offer(count=2)),
                     dict(first=offer("1/4", 51)), dict(first=offer("1/4") + [e("桦石", 475, 196)]),
                     dict(updated=offer(price=55)), dict(updated=offer("2/4", 50)),
                     dict(target=2, after=offer("2/4", 105, 2)), dict(target=2, after=offer("2/4", 100, 1)),
                     dict(target=2, after=offer("2/5", 100, 2))):
            with self.subTest(args=args):
                self.assertFalse(self.replay(**args)[0])
        self.frame[197:214, 452:514] = (40, 135, 235)
        self.assertEqual(self.replay(first=offer("1/4")), (False, [(1178, 463), (348, 534)]))

    def test_double_medal_costs_are_not_added_or_exchanged(self):
        self.row["costs"].insert(0, dict(balance=5000, unit_cost=2, medal="gold_medal"))
        pair = offer("1/4") + [e("2", 374, 284)]
        for left in ((0, 0, 0), (215, 115, 52)):
            self.frame[197:214, 315:377] = left
            popup = parse_shop_confirm_popup(pair, self.frame, shop_kind="fuming")
            self.assertFalse(exchange_quote_matches(popup, self.row, 1))
        self.frame[197:214, 315:377] = (45, 140, 235)
        for price, ok in ((2, True), (3, False)):
            entries = offer("1/4") + [e(str(price), 374, 284)]
            popup = parse_shop_confirm_popup(entries, self.frame, shop_kind="fuming")
            self.assertEqual(exchange_quote_matches(popup, self.row, 1), ok)
        self.assertFalse(exchange_quote_matches(
            parse_shop_confirm_popup(offer("1/4", 52), self.frame, shop_kind="fuming"), self.row, 1))

    def test_headquarters_initial_and_adjusted_price_share_the_slider_reader(self):
        self.frame[430:472, 610:642] = (45, 175, 230)
        card = dict(name="进货采买书", currency="gold", unit_cost=300, remaining=4)
        def popup(qty, price):
            return [e("进货采买书", 590, 301, 100), e("取消", 322, 519), e("确定", 958, 518),
                    e("最少", 365, 364), e(qty, 617, 350, 48), e(str(price), 656, 439, 53)]
        initial = parse_shop_confirm_popup(popup("114", 300), self.frame)
        with (
            patch.object(shop, "safe_screencap", return_value=self.frame),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", return_value=True) as tap,
            patch.object(shop, "ocr_roi", side_effect=[
                popup("114", 300), [e("1/4", 617, 353)], popup("214", 750), [e("2/4", 617, 353)],
            ]),
        ):
            one = shop._recheck_shop_minimum(self.context, "HQ", initial, card, "hq")
            self.assertEqual((one["cur_qty"], one["max_qty"], one["price"]), (1, 4, 300))
            two = shop._adjust_popup_quantity(self.context, "HQ", one, 2, shop_kind="hq")
            self.assertEqual((two["cur_qty"], two["max_qty"], two["price"]), (2, 4, 750))
            self.assertEqual([call.args[-1] for call in tap.call_args_list], [(380, 376), (826, 377)])

    def test_fuming_clock_becomes_a_digit_only_over_the_pink_badge(self):
        rows = [e("特殊武装改造特许×1", 632, 634, 153, 22), e("95.3k/150", 814, 634, 81, 20),
                e("EXCHANGE", 1136, 587, 79, 13), e("当日剩余3次", 1141, 633, 97, 25)]
        self.frame[559:581, 825:862] = (220, 120, 70)
        for mark in (e("2", 1127, 639, 5, 7, .123),
                     *(e(str(digit), 1126, 638, 8, 9, score) for digit in range(10) for score in (.06, .786))):
            for pink in (False, True):
                self.frame[634:655, 1119:1140] = (220, 120, 255) if pink else 0
                row, = parse_exchange_shop_rows(rows + [mark], self.frame, classify_medal=True)
                self.assertEqual(bool(row["costs"]), pink)
            for wrong in (dict(mark, text="20"), dict(mark, box=[1117, 639, 7, 9])):
                row, = parse_exchange_shop_rows(rows + [wrong], self.frame, classify_medal=True)
                self.assertFalse(row["costs"])

    def test_exact_balance_is_checked_after_reward_without_repeating_payment(self):
        self.assertEqual(exact_exchange_debit("11,500", "11,450"), 50)
        self.assertIsNone(exact_exchange_debit("11.5k", "11.4k"))
        for readings, ok in ((["11500", "11450"], True), (["11400", "11400"], False),
                             (["11.5k"], True), (["11450"], True)):
            saved = {"quoted_costs": [dict(currency="purple_medal", balance_before_text="11500", total_price=50)]}
            with (
                patch.object(shop, "safe_screencap", return_value=object()),
                patch.object(shop, "sleep_with_stop", return_value=True),
                patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
                patch.object(shop, "ocr_roi", return_value=[e("获得物品", 600, 100)]),
                patch.object(shop, "parse_exchange_shop_rows", return_value=[]),
                patch.object(shop, "exchange_balance_after", side_effect=readings),
                patch.object(shop, "tap_point") as tap,
            ):
                self.assertEqual(shop._confirm_shop_receipt(self.context, "Paid", self.row, 1, "fuming",
                                                           write_receipt=lambda *_: saved), ok)
                tap.assert_not_called()
                self.assertEqual(saved["quoted_costs"][0]["balance_after_text"], readings[-1])
