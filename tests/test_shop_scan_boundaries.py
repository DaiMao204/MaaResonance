"""Replay shop paging after payments, including moving text on a stationary shelf."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from maa_resonance.logic.auto_shop import parse_shop_buy_rules, resolve_shop_buy_rules
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


GENERAL = "一般武装改造凭证"
SPECIAL = "特殊武装改造特许"
PC79 = json.loads((Path(__file__).parent / "fixtures/shop_pc79_shelf.json").read_text("utf8"))


class ShopScanBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def run_shelf(self, rules, shelf, *, kind="fuming", max_position=100, unconfirmed=None):
        position = 0
        scans, orders, submitted, swipes = [], [], [], []
        medal = "mileage" if kind == "chamber" else "purple_medal"

        def read(*args, **kwargs):
            scans.append(position)
            rows = []
            for name, y, period, *stock in shelf(position, len(scans), orders):
                cost = 50 if name == GENERAL else 150
                remaining = stock[0] if stock else 3
                sold_out = stock[1] if len(stock) > 1 else remaining == 0
                rows.append(dict(name=name, cy=y, period=period, sold_out=sold_out,
                                 remaining=remaining, limit_total=3, button_visible=True,
                                 output_per_exchange=1, balance_texts={medal: "94400"},
                                 currency="gold", unit_cost=cost, tap_point=(780, y), exchange_point=(1178, y),
                                 costs=[dict(medal=medal, balance=94400, unit_cost=cost)]))
            return rows

        def scroll(_ctx, tag, start, end, **kwargs):
            nonlocal position
            step = 1 if start[1] > end[1] else -1
            swipes.append(step)
            position = min(max_position, max(0, position + step))
            return True

        def popup(_ctx, label, _kind):
            rule = rules[int(label.split("R")[-1])]
            item = rule.item_name
            qty = rule.max_buy or 1
            cost = 50 if item == GENERAL else 150
            return None, dict(item_name=item, cur_qty=qty, max_qty=3, price=cost * qty, currency="gold",
                              exchange_quote=((cost * qty,), qty), exchange_medal=medal,
                              confirm_pt=(983, 534), cancel_pt=(349, 534)), False

        def confirm(_ctx, tag, row, qty, shop_kind, **kwargs):
            nonlocal position
            if kwargs["receipt_name"] == unconfirmed:
                return False
            orders.append((kwargs["receipt_name"], row["period"], qty))
            if max_position == 1:
                position = 0  # #75 returns to the first page after the receipt.
            return True

        with (
            patch.object(shop, "safe_screencap", return_value=object()),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", return_value=True),
            patch.object(shop, "swipe_points", side_effect=scroll),
            patch.object(shop, "ocr_roi", return_value=[]),
            patch.object(shop, "parse_hq_balances", return_value={"gold": 94400}),
            patch.object(shop, "parse_hq_shop_cards", side_effect=read),
            patch.object(shop, "parse_exchange_shop_rows", side_effect=read),
            patch.object(shop, "_wait_popup", side_effect=popup),
            patch.object(shop, "_confirm_shop_receipt", side_effect=confirm),
        ):
            if kind == "hq":
                result = shop._run_black_moon_hq(self.ctx, "HQ", rules, 0, False, [], 0,
                                                 submitted_orders=submitted)
            else:
                result = shop._run_exchange_shop(self.ctx, "Shop", rules, 0, shop_kind=kind,
                                                 submitted_orders=submitted)
        self.assertEqual(len(result[1]), len(orders))
        self.assertEqual(len(submitted), len(orders) + int(bool(unconfirmed)))
        return result[0], orders, swipes

    def test_two_voucher_receipts_then_scrolling_labels_at_the_top(self):
        rules = resolve_shop_buy_rules(
            {"pick_08": GENERAL + ":日", "pick_09": SPECIAL + ":日", "extra": f"{GENERAL}*1,{SPECIAL}*1"},
            pick_prefix="pick_", extra_key="extra", legacy_key="items", ui_configured_key="ui", default_items="")
        # #75 MuMu R2List0..4. A one-pixel shift crosses the old y // 8 boundary.
        ticker = ["般武装改造凭证", "设武装改造凭证×1-", "武装改造凭证×1—", "装改造凭证×1一般", "专改造凭证×1一般"]
        for device, top, second in (("MuMu", 253, 348), ("PC", 254, 222)):
            with self.subTest(device=device):
                def shelf(position, frame, orders):
                    if position:
                        return [(SPECIAL, second, "daily"), ("逮捕令", second + 131, "unlimited"),
                                (GENERAL, second + 262, "unlimited")]
                    name = ticker[frame % len(ticker)] if len(orders) == 2 else GENERAL
                    return [("自观测胶卷", top, "daily"), ("星云物质(4钛)", 383 + frame % 2, "daily"),
                            ("勘测信标", 514, "daily"), (name, 646, "daily")]

                ok, receipts, swipes = self.run_shelf(rules, shelf, max_position=1)
                self.assertTrue(ok)
                self.assertEqual(receipts, [(GENERAL, "daily", 1), (SPECIAL, "daily", 1)])
                self.assertLess(len(swipes), 13)
                ok, receipts, _ = self.run_shelf(rules, shelf, max_position=1, unconfirmed=SPECIAL)
                self.assertFalse(ok)
                self.assertEqual(receipts, [(GENERAL, "daily", 1)])
                ok, receipts, _ = self.run_shelf(
                    rules + parse_shop_buy_rules("进货采买书:月"), shelf, max_position=1)
                self.assertFalse(ok)
                self.assertEqual(len(receipts), 2)

    def test_two_exhausted_vouchers_scrolling_together_at_the_bottom(self):
        # PC #75 R0List8 identifies both daily rows before their long names
        # wrap on R2List1..3. MuMu's bottom page has a different vertical offset.
        frames = [("武装改造凭证", "朱武装改造特许"), ("装改造凭证", "武装改造特许×1特"),
                  ("表改造凭证×1一般i", ";装改造特许×1特殊")]
        rules = parse_shop_buy_rules(f"{GENERAL}:日,{SPECIAL}:日,{GENERAL}*1,{SPECIAL}*1")
        for device, top in (("PC", 276), ("MuMu", 242)):
            with self.subTest(device=device):
                def shelf(position, frame, orders):
                    if not position:
                        return [("错峰出行", 262, "account", 0), ("勘测信标", 392, "daily", 0),
                                ("般武装改造凭证", 524, "daily", 0), ("寺殊武装改造特许", 654, "daily", 0)]
                    first, second = frames[(frame - 4) % len(frames)]
                    return [("勘测信标", top, "daily", 0), (first, top + 131 + frame % 2, "daily", 0),
                            (second, top + 263, "daily", 0), ("仓库扩建许可证", top + 394, "account", 0)]

                ok, receipts, swipes = self.run_shelf(rules, shelf, max_position=1)
                self.assertTrue(ok)
                self.assertEqual(receipts, [])
                self.assertLess(len(swipes), 13)

    def test_same_positions_with_different_products_or_cycles_still_move(self):
        rows = [dict(name=name, cy=y, period="daily", remaining=0, sold_out=True)
                for name, y in [("勘测信标", 276), (GENERAL, 407), (SPECIAL, 539), ("仓库扩建许可证", 670)]]
        wrapped = [rows[0], dict(rows[1], name="凭证×1一般武装改造"),
                   dict(rows[2], name="造特许×1特殊武装改"), rows[3]]
        self.assertTrue(shop._same_shop_page(rows, wrapped))
        for changes in ({"period": "monthly"}, {"name": "进货采买书"}, {"name": SPECIAL},
                        {"cy": 418}, {"remaining": 2}, {"sold_out": False}):
            with self.subTest(changes=changes):
                other = [rows[0], dict(wrapped[1], **changes), *wrapped[2:]]
                self.assertFalse(shop._same_shop_page(rows, other))

    def test_pc79_verified_sold_out_rows_do_not_need_a_third_traversal(self):
        # Each row in the trace is [parsed name, y, period, remaining]. Both
        # vouchers are exhausted on R0List8 and still exhausted in R2List0.
        rules = parse_shop_buy_rules(f"{GENERAL}:日,{SPECIAL}:日,{GENERAL}*1,{SPECIAL}*1")
        pages = [PC79["R0"][0], *PC79["R0"], *PC79["R2"]]
        ok, receipts, swipes = self.run_shelf(rules, lambda pos, frame, orders: pages[frame - 1])
        self.assertTrue(ok)
        self.assertEqual(receipts, [])
        self.assertEqual(swipes, [1] * 11 + [-1] * 12)

    def test_pc79_short_scroll_and_missed_swipe_still_require_two_stationary_frames(self):
        # R3List8 -> 9 actually moves ~13px. 9 -> 10 stalls once mid-list,
        # then 11 reaches the real end. Repeat the final frame for confirmation.
        trace = PC79["R3"]
        ok, receipts, swipes = self.run_shelf(
            parse_shop_buy_rules(SPECIAL + "*1"),
            lambda pos, frame, orders: trace[min(pos, len(trace) - 1)], max_position=12)
        self.assertTrue(ok)
        self.assertEqual(receipts, [])
        self.assertEqual(swipes.index(-1), 13)

    def test_unknown_contradictory_and_new_cycle_rows_must_not_skip_the_next_rule(self):
        rules = parse_shop_buy_rules(f"{GENERAL}:日,{SPECIAL}:日,{GENERAL}*1,{SPECIAL}*2")
        for extra in (("daily", None, True), ("daily", 2, False), ("weekly", 3, False)):
            with self.subTest(extra=extra):
                def shelf(position, frame, orders):
                    if frame >= 12 and extra[0] == "daily":
                        # Interrupt the required rescan of the ambiguous row.
                        # Reusing the previous sweep would incorrectly succeed.
                        return []
                    if position:
                        return [(SPECIAL, 410, *extra)]
                    return [(GENERAL, 300, "daily", 0), (SPECIAL, 430, "daily", 0)]

                ok, receipts, swipes = self.run_shelf(rules, shelf, max_position=1)
                self.assertEqual(ok, extra[0] == "weekly")
                self.assertEqual(receipts, [(SPECIAL, "weekly", 2)] if ok else [])
                self.assertGreater(len(swipes), 6)

    def test_prior_purchase_does_not_certify_unseen_cycles_or_other_products(self):
        def shelf(position, frame, orders):
            if position:
                return [(SPECIAL, 413, "weekly", 3)]
            return [(GENERAL, 269, "daily", 0), (SPECIAL, 400, "daily", 0)]

        rules = parse_shop_buy_rules(f"{GENERAL}:日,{SPECIAL}:日,{GENERAL}*1,{SPECIAL}*1")
        ok, receipts, _ = self.run_shelf(rules, shelf, max_position=1)
        self.assertTrue(ok)
        self.assertEqual(receipts, [(SPECIAL, "weekly", 1)])
        for missing in (SPECIAL + ":月", "未见商品*1"):
            ok, receipts, _ = self.run_shelf(rules + parse_shop_buy_rules(missing), shelf, max_position=1)
            self.assertFalse(ok)
            self.assertEqual(receipts, [(SPECIAL, "weekly", 1)])

    def test_final_swipe_must_check_every_cycle_and_each_later_rule(self):
        for shop_kind, limit in (("fuming", 12), ("chamber", 8), ("hq", 8)):
            for last_cycle in (False, True):
                with self.subTest(shop=shop_kind, last_cycle=last_cycle):
                    def shelf(position, frame, orders):
                        if position == limit:
                            cycles = ["daily", "weekly"] + (["monthly"] if last_cycle else [])
                            return [(GENERAL, 210 + i * 131, period) for i, period in enumerate(cycles)]
                        return [(f"其他商品{position}", 260, "daily")]

                    rules = parse_shop_buy_rules(GENERAL + "*1")
                    ok, receipts, swipes = self.run_shelf(rules, shelf, kind=shop_kind)
                    self.assertEqual(ok, last_cycle)
                    self.assertEqual(len(swipes), limit)
                    self.assertEqual([p for _, p, _ in receipts],
                                     ["daily", "weekly"] + (["monthly"] if last_cycle else []))
                    if last_cycle:
                        ok, receipts, _ = self.run_shelf(
                            rules + parse_shop_buy_rules(SPECIAL + ":日*1"), shelf, kind=shop_kind)
                        self.assertFalse(ok)
                        self.assertEqual(len(receipts), 3)

    def test_late_legible_row_on_a_stationary_page_is_still_checked(self):
        def shelf(position, frame, orders):
            return [("勘测信标", 253, "daily"), ("广告投放券", 384, "weekly"),
                    (SPECIAL if frame >= 4 else f"滚动商品{frame}", 514, "daily")]

        ok, receipts, _ = self.run_shelf(parse_shop_buy_rules(SPECIAL + ":日*1"), shelf)
        self.assertTrue(ok)
        self.assertEqual(receipts, [(SPECIAL, "daily", 1)])

    def test_short_swipes_and_new_cycles_are_not_a_boundary(self):
        def shelf(position, frame, orders):
            return [(GENERAL, 210 + 7 * position, "daily"), ("勘测信标", 341 + 7 * position, "daily"),
                    (SPECIAL, 472 + 7 * position, "weekly" if position >= 4 else "daily")]

        ok, receipts, _ = self.run_shelf(parse_shop_buy_rules(SPECIAL + ":周*1"), shelf)
        self.assertTrue(ok)
        self.assertEqual(receipts, [(SPECIAL, "weekly", 1)])
