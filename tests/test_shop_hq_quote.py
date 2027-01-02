"""HQ replay. Shelf coordinates from #92 PC shop and #75 MuMu window,
modal geometry from #75 MuMu. Balances, prices, icon colours and faults are simulated.
"""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic import auto_shop as logic
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


# Item, badge, price, coin and ticket boxes at 1280x720.
LAYOUTS = {
    "PC": ((804, 582, 97, 24), (815, 563, 75, 14), (832, 623, 68, 18),
           (1032, 104, 115, 25), (878, 105, 69, 23)),
    "MuMu": ((807, 583, 93, 21), (818, 563, 73, 14), (833, 623, 68, 18),
             (1011, 104, 136, 25), (854, 100, 92, 31)),
}


def entry(text, box, score=.99):
    return dict(text=str(text), box=list(box), score=score)


def replay(device, *, unit, prices, budget, limit=2, currency="gold", retry_fault="", residue=8):
    name, badge, price_box, coins, tickets = LAYOUTS[device]
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    color = (45, 175, 230) if currency == "gold" else (210, 90, 155)
    image[430:471, 608:640] = color
    image[621:651, 808:829] = color
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    reserve = 3000000 if currency == "gold" else 10
    record = dict(device=device, budget=budget, reserve=reserve, inputs=[], shelf=[], modal=[], receipts=[])
    reads = Counter()
    qty = 1
    rules = logic.parse_shop_buy_rules(f"提神棒棒糖:周*{limit}", default_currency=currency)

    def ocr(_ctx, frame, tag, roi):
        if roi == shop.HQ_GRID_ROI:
            return [entry("提神棒棒糖", name), entry(f"每周限购{residue}/{residue}", badge), entry(unit, price_box)]
        if roi == shop.HQ_BALANCE_ROI:
            return [entry(reserve + budget, coins if currency == "gold" else tickets)]
        if roi == shop.REWARD_POPUP_TITLE_ROI:
            return [entry("获得物品", (600, 70, 60, 25))]
        if roi != shop.SHOP_POPUP_ROI:
            return []
        q, maximum, item = qty, residue, "提神棒棒糖"
        if "QuoteRecheck" in tag:
            if retry_fault == "stop":
                ctx.tasker.stopping = True
            if retry_fault == "missing":
                return []
            if retry_fault == "name":
                item = "进货采买书"
            if retry_fault == "quantity":
                q += 1
            if retry_fault == "maximum":
                maximum += 1
            if retry_fault == "currency":
                frame[430:471, 608:640] = (210, 90, 155)
        series = prices[qty]
        total = series[min(reads[qty], len(series) - 1)]
        reads[qty] += 1
        return [
            entry("取消", (322, 519, 53, 32)), entry("最少", (365, 365, 42, 25)),
            entry("售价", (533, 442, 47, 29)), entry(item, (586, 303, 106, 25)),
            entry("区", (605, 447, 19, 17), .159), entry(f"{q}/{maximum}", (617, 350, 47, 27)),
            entry(total, (651, 443, 64, 26)), entry("+1", (812, 367, 26, 18)),
            entry("最多", (870, 363, 44, 28)), entry("确定", (956, 524, 53, 32)),
        ]

    def tap(_, tag, point):
        nonlocal qty
        if "Step" in tag:
            qty += 1 if point[0] > 640 else -1
        if "EscDec" in tag:
            qty -= 1
        if "Jump" in tag:
            qty = residue if point[0] > 640 else 1
        record["inputs"].append((tag, point, qty))
        return True

    def cards(*args, **kwargs):
        parsed = logic.parse_hq_shop_cards(*args, **kwargs)
        record["shelf"].extend(c["unit_cost"] for c in parsed)
        return parsed

    def popup(*args, **kwargs):
        parsed = logic.parse_shop_confirm_popup(*args, **kwargs)
        if parsed:
            record["modal"].append((parsed["cur_qty"], parsed["price"]))
        return parsed

    def receipt(kind, card, count, evidence, total):
        record["receipts"].append((count, total))
        return {}

    with patch.multiple(
        shop, safe_screencap=lambda _: image, ocr_roi=ocr, tap_point=tap,
        parse_hq_shop_cards=cards, parse_shop_confirm_popup=popup,
        dismiss_reward_popup_if_present=lambda *a, **kw: True, sleep_with_stop=lambda *_: True,
    ):
        ok, _, _, partial = shop._run_black_moon_hq(
            ctx, "Audit", rules if currency == "gold" else [], reserve, currency == "ticket",
            rules if currency == "ticket" else [], reserve, write_receipt=receipt,
        )
    record.update(ok=ok, partial=partial, confirmed=[q for tag, _, q in record["inputs"] if "ConfirmR" in tag])
    return record


class HeadquartersQuoteTests(unittest.TestCase):
    def replay_daily_limit(self, fault=""):
        # PC 2027-01-02 12:23:12. Real grid OCR. The local re-read, colours,
        # wallet and popup are simulated, as the log contains no shop frame.
        grid = [
            entry("自观测胶卷", (810, 192, 89, 21), .999031),
            entry("每目限购5/5", (815, 170, 76, 14), .964147),
            entry("-100000", (825, 229, 76, 21), .912300),
        ]
        local = [grid[0].copy(), entry("每日限购5/5", (816, 169, 76, 16)), entry(100000, (842, 228, 58, 20))]
        shelf = np.zeros((720, 1280, 3), np.uint8)
        shelf[228:249, 816:842] = (45, 175, 230)
        modal = np.zeros_like(shelf)
        modal[430:471, 608:640] = (45, 175, 230)
        if fault == "unchanged":
            local[1] = grid[1]
        elif fault == "other_cycle":
            local[1]["text"] = "每月限购5/5"
        elif fault == "different_stock":
            local[1]["text"] = "每日限购4/5"
        elif fault == "sold":
            grid.append(entry("已售罄", (697, 210, 54, 20)))
        elif fault == "other_item":
            local[0]["text"] = "空白录像带"
        elif fault == "neighbor":
            local[1]["box"][0] += 310
        elif fault == "weak":
            local[1]["score"] = .89
        elif fault == "weak_primary":
            grid[1]["score"] = .89
        elif fault == "signed_price":
            local[2]["text"] = "-100000"
        elif fault == "different_price":
            local[2]["text"] = "10000"
        elif fault == "extra_price":
            local.append(entry("200000", (832, 226, 64, 21), .11))
        elif fault == "other_currency":
            modal[430:471, 608:640] = (210, 90, 155)
        elif fault == "clear":
            grid = local
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        checks = []

        def read(_ctx, image, name, roi):
            if roi == shop.HQ_GRID_ROI:
                return grid
            if roi == shop.HQ_BALANCE_ROI:
                return [entry(3500000, (1032, 104, 115, 25))]
            if roi == shop.SHOP_POPUP_ROI:
                return [
                    entry("取消", (322, 519, 53, 32)), entry("确定", (956, 524, 53, 32)),
                    entry("自观测胶卷", (586, 303, 106, 25)), entry("1/5", (617, 350, 47, 27)),
                    entry(100000, (651, 443, 64, 26)),
                ]
            self.assertIs(image, shelf)
            checks.append(roi)
            if fault == "stop":
                ctx.tasker.stopping = True
            return local

        rules = logic.parse_shop_buy_rules("自观测胶卷:日*1", default_currency="gold")
        with (
            patch.object(shop, "safe_screencap", side_effect=[shelf, shelf, modal]),
            patch.object(shop, "ocr_roi", side_effect=read),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", return_value=True) as tap,
            patch.object(shop, "_step_shop_scroll", return_value=(False, 0)),
            patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
        ):
            ok, logs, _, _ = shop._run_black_moon_hq(ctx, "PC", rules, 3000000, False, [], 0)
        self.assertEqual(receipt.call_count, int(ok))
        return ok, logs, checks, [call.args[-1] for call in tap.call_args_list]

    def test_only_an_explicit_daily_card_can_recover_a_malformed_period(self):
        self.assertIsNone(logic.parse_hq_limit_badge("每目限购5/5"))
        for case in ("", "clear"):
            with self.subTest(case=case):
                ok, logs, checks, taps = self.replay_daily_limit(case)
                self.assertTrue(ok)
                self.assertEqual(logs, ["自观测胶卷(daily)x1@100000"])
                self.assertEqual(len(checks), int(not case))
                self.assertEqual(taps, [(780, 202), (982, 540)])

    def test_badge_reread_cannot_change_card_stock_currency_or_budget(self):
        for case in ("unchanged", "other_cycle", "different_stock", "sold", "other_item", "neighbor",
                     "weak", "weak_primary", "signed_price", "different_price", "extra_price", "stop", "other_currency"):
            with self.subTest(case=case):
                ok, logs, checks, taps = self.replay_daily_limit(case)
                self.assertFalse(ok)
                self.assertEqual(logs, [])
                self.assertLessEqual(len(checks), 1)
                self.assertEqual(taps, [(780, 202), (348, 535)] if case == "other_currency" else [])

    def check(self, expected, **kwargs):
        for device in LAYOUTS:
            with self.subTest(device=device, **kwargs):
                result = replay(device, **kwargs)
                self.assertEqual(result["ok"], bool(expected), result)
                self.assertEqual(result["confirmed"], [q for q, _ in expected], result)
                self.assertEqual(result["receipts"], expected, result)
                for _, total in expected:
                    self.assertLessEqual(total, result["budget"])
                yield result

    def test_price_floor_at_initial_quantity_and_after_step(self):
        for initial, adjusted, expected in (
            ([1000], [2000], []),
            ([1000, 10000], [20000], [(1, 10000)]),
            ([10000], [20000], [(1, 10000)]),
        ):
            for result in self.check(expected, unit=10000, prices={1: initial, 2: adjusted}, budget=10000):
                self.assertTrue(all(qty == 1 for _, _, qty in result["inputs"]))
                self.assertEqual(len(result["modal"]), 1 + int(initial[0] == 1000))

    def test_tiered_total_never_replaced_by_linear_estimate(self):
        for second, expected in (
            ([100000], []), ([300000], []), ([599999], []),
            ([100000, 1100000], [(1, 300000)]), ([300000, 750000], [(2, 750000)]),
            ([600000], [(2, 600000)]), ([1100000], [(1, 300000)]),
        ):
            for result in self.check(expected, unit=300000, prices={1: [300000], 2: second}, budget=800000):
                self.assertEqual(sum(q == 2 for q, _ in result["modal"]), 1 + int(second[0] < 600000))
                self.assertEqual(sum("Step" in tag for tag, _, _ in result["inputs"]), 1)

    def test_decrement_rechecks_stale_total_even_above_floor(self):
        for second, expected in (([1500000], []), ([1500000, 900000], [(2, 900000)])):
            for result in self.check(expected, unit=300000, limit=3, budget=1000000,
                                     prices={1: [300000], 2: second, 3: [1500000]}):
                self.assertEqual(sum("EscDec" in tag for tag, _, _ in result["inputs"]), 1)

    def test_recheck_must_keep_full_order_identity_and_respect_stop(self):
        for fault in ("name", "maximum", "quantity", "currency", "missing", "stop"):
            for result in self.check([], unit=10000, prices={1: [10000], 2: [10000, 20000]},
                                     budget=20000, retry_fault=fault):
                if fault in ("missing", "stop"):
                    self.assertTrue(result["inputs"][-1][0].endswith("Step"))

    def test_ticket_reserve_uses_the_same_checks(self):
        for second, expected in (([2], []), ([2, 5], [(2, 5)])):
            for result in self.check(expected, unit=2, currency="ticket", prices={1: [2], 2: second}, budget=5):
                self.assertEqual(result["reserve"], 10)

    def test_detached_units_in_prices_are_never_dropped(self):
        for suffix in ("Ｋ", "ｍ", "W", "／", "．", "亿"):
            for score in (.2, .95):
                with self.subTest(suffix=suffix, score=score):
                    buttons = [entry("取消", (322, 519, 53, 32)), entry("确定", (956, 524, 53, 32))]
                    hq = logic.parse_shop_confirm_popup(buttons + [
                        entry("1000", (651, 443, 64, 26)), entry(suffix, (716, 446, 12, 18), score)])
                    self.assertIsNone(hq["price"])
                    for kind in ("chamber", "fuming"):
                        popup = logic.parse_shop_confirm_popup(buttons + [
                            entry("确认消耗以上素材兑换进货采买书×1吗？", (445, 430, 370, 26)),
                            entry("150", (505, 284, 37, 23)), entry(suffix, (543, 285, 12, 20), score),
                        ], shop_kind=kind)
                        self.assertIsNone(popup["exchange_quote"])
                        row, = logic.parse_exchange_shop_rows([
                            entry("进货采买书×1", (655, 240, 108, 20)), entry("11.2k/150", (814, 238, 81, 21)),
                            entry("本月剩余8次", (1140, 240, 95, 20)), entry(suffix, (897, 239, 12, 18), score),
                        ], classify_medal=kind == "fuming")
                        self.assertFalse(row["costs"])
