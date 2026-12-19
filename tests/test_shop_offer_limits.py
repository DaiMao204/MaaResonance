"""PC and MuMu runs of one shop task with changing shelf OCR after payment."""
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic import auto_shop as logic
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


ITEM = "特殊武装改造特许"
# #69 voucher, AutoShopStartFumingR1List7 (PC) and R1List5 (MuMu).
# Keep the actual shelf and modal boxes, including their different spellings.
# Use 3 remaining instead of the last 1 to expose a second possible submission.
LAYOUTS = {
    "PC": ("寺", (635, 212, 152, 19), (816, 210, 78, 20), (1130, 149, 92, 35),
           (1141, 209, 97, 23), (616, 351, 47, 27), (504, 284, 37, 20), (957, 518, 51, 32)),
    "MuMu": ("诗", (633, 337, 156, 22), (814, 336, 81, 20), (1132, 285, 90, 22),
             (1142, 336, 95, 23), (619, 354, 40, 19), (505, 283, 37, 23), (956, 524, 53, 32)),
}


def entry(text, box):
    return dict(text=text, box=list(box), score=.99)


class ChamberClockTest(unittest.TestCase):
    # AutoShopStartChamberR0List1. Real OCR boxes, synthetic pink clock pixels.
    shelves = {
        "PC": (  # #91 chamber, 00:20:56
            "进货采买书", "monthly", 8, 150,
            [entry("进货采买书×1", (657, 490, 110, 20)), entry("11.2k/150", (814, 487, 81, 20)),
             entry("EXCHANGE", (1134, 437, 87, 21)), entry("本月剩余8次", (1141, 490, 95, 20)),
             dict(entry("2", (1127, 494, 5, 7)), score=.081)]),
        "MuMu": (  # #85 window
            "银枝薄荷糖", "weekly", 3, 50,
            [entry("银枝薄荷糖×1", (657, 223, 108, 20)), entry("22.1k/50", (818, 220, 72, 23)),
             entry("EXCHANGE", (1136, 174, 83, 16)), entry("本周剩余3次", (1144, 225, 91, 18)),
             dict(entry("2", (1127, 228, 5, 6)), score=.076)]),
    }

    @staticmethod
    def frame(entries, device):
        image = np.zeros((720, 1280, 3), np.uint8)
        y = entries[-1]["box"][1] + 3
        image[y - 6:y + 6, 1123:1135] = (220, 120, 255)
        return image if device == "PC" else np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

    def test_only_a_single_weak_digit_on_the_clock_can_pass(self):
        for device, (name, period, left, price, src) in self.shelves.items():
            image = self.frame(src, device)
            mark = src[-1]
            y = mark["box"][1]
            for digit in ("2", "7"):
                with self.subTest(device=device, digit=digit):
                    row, = logic.parse_exchange_shop_rows(src[:-1] + [dict(mark, text=digit)], image)
                    self.assertEqual((row["name"], row["period"], row["remaining"]), (name, period, left))
                    self.assertTrue(row["require_chamber_quote"])
                    cost, = row["costs"]
                    self.assertEqual((cost["medal"], cost["unit_cost"]), ("mileage", price))
            for bad_frame in (None, np.zeros_like(image)):
                self.assertFalse(logic.parse_exchange_shop_rows(src, bad_frame)[0]["costs"])
            for i, changes in (
                (4, {"text": "20"}), (4, {"score": .89}), (4, {"score": None}),
                (4, {"box": [1117, y, 7, 7]}), (4, {"box": [889, y, 5, 7]}),
                (1, {"text": "11.2k/"}), (1, {"score": .15}), (2, {"text": ""}),
                (3, {"score": .1}), (3, {"box": [1170, y, 90, 17]}),
            ):
                with self.subTest(device=device, index=i, mutation=changes):
                    rows = src[:i] + [dict(src[i], **changes)] + src[i+1:]
                    self.assertFalse(logic.parse_exchange_shop_rows(rows, image)[0]["costs"])
            for extra in (mark, entry("23/50", (940, y, 60, 18)), entry("1", (908, y, 8, 7))):
                self.assertFalse(logic.parse_exchange_shop_rows(src + [extra], image)[0]["costs"])

    def test_clock_still_requires_matching_modal_and_receipt(self):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for device, (name, period, left, price, src) in self.shelves.items():
            image = self.frame(src, device)
            rule = shop.ShopBuyRule(name, name, period, max_buy=1)
            popup = [
                entry("取消", (321, 519, 54, 32)), entry("最少", (365, 365, 42, 25)),
                entry(f"确认消耗以上素材兑换{name}×1吗？", (451, 431, 364, 24)),
                entry(str(price), (502, 279, 41, 27)), entry(f"1/{left}", (618, 352, 45, 24)),
                entry("最多", (871, 363, 42, 28)), entry("确定", (956, 519, 52, 32)),
            ]
            for case, delivered in (("valid", True), ("valid", False), ("price", True),
                                    ("item", True), ("currency", True), ("quantity", True)):
                modal = list(popup)
                if case == "price":
                    modal[3] = dict(modal[3], text=str(price + 1))
                elif case == "item":
                    modal[2] = dict(modal[2], text="确认消耗以上素材兑换广告投放券×1吗？")
                elif case == "currency":
                    modal.append(entry("桦石", (453, 278, 41, 27)))
                elif case == "quantity":
                    modal[4] = dict(modal[4], text=f"1/{left + 1}")

                def read(_ctx, _image, _tag, roi):
                    if roi == shop.SHOP_POPUP_ROI:
                        return modal
                    if roi == shop.REWARD_POPUP_TITLE_ROI:
                        return [entry("获得物品", (600, 70, 60, 25))] if delivered else []
                    return src

                with (
                    self.subTest(device=device, case=case, delivered=delivered),
                    patch.object(shop, "safe_screencap", return_value=image),
                    patch.object(shop, "sleep_with_stop", return_value=True),
                    patch.object(shop, "tap_point", return_value=True) as tap,
                    patch.object(shop, "ocr_roi", side_effect=read),
                    patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
                ):
                    ok, bought, *_ = shop._run_exchange_shop(ctx, device, [rule], 1000, shop_kind="chamber")
                    self.assertEqual(sum("ConfirmR" in c.args[1] for c in tap.call_args_list), int(case == "valid"))
                    self.assertEqual(ok, case == "valid" and delivered)
                    self.assertEqual(bought, [f"{name}({period})x1"] if ok else [])


class ShopOfferLimitsTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def replay(self, device, after, *, kind="fuming", checkbox=False, proof="reward", popup_name=ITEM):
        first, name_box, cost, button, badge, quantity, price, confirm = LAYOUTS[device]
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[197:214, 452:514] = (215, 115, 52)
        y = cost[1]
        frame[y-75:y-53, 825:862] = (220, 120, 70)
        cfg = {"ui": True, "extra": ITEM + "*1"}
        if checkbox:
            cfg["pick_1"] = ITEM + ":日"
        rules = logic.resolve_shop_buy_rules(cfg, pick_prefix="pick_", extra_key="extra", legacy_key="items",
                                             ui_configured_key="ui", default_items="")
        submitted, receipts = [], []

        def read(ctx, img, tag, roi):
            count = len(submitted)
            if roi == shop.SHOP_POPUP_ROI:
                return [
                    entry("取消", (322, 519, 53, 31)), entry("最少", (364, 366, 43, 24)),
                    entry(f"确认消耗以上素材兑换{popup_name}×1吗？", (421, 431, 425, 24)),
                    entry("150", price), entry(f"1/{3-count}", quantity),
                    entry("最多", (872, 365, 40, 25)), entry("确定", confirm),
                ]
            if roi == shop.REWARD_POPUP_TITLE_ROI:
                return [entry("获得物品", (600, 70, 60, 25))] if proof == "reward" else []
            name = after if count else first + ITEM[1:]
            remaining = 3 - count if proof else 3
            return [
                entry(name + "×1", name_box), entry(f"{11300-150*count}/150", cost),
                entry("EXCHANGE", button), entry(f"当日剩余{remaining}次", badge),
            ]

        def write(shop_kind, item, qty, evidence, total):
            receipt = logic.record_shop_receipt({}, "123", kind, datetime.now(), item, qty, evidence, total)
            receipts.append(receipt)
            return receipt

        with (
            patch.object(shop, "safe_screencap", return_value=frame),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", return_value=True) as taps,
            patch.object(shop, "ocr_roi", side_effect=read),
            patch.object(shop, "_step_shop_scroll", return_value=(True, 0)),
            patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
        ):
            ok, logs, periods, _ = shop._run_exchange_shop(
                self.ctx, device, rules, 2000, shop_kind=kind, submitted_orders=submitted, write_receipt=write,
            )
        self.assertEqual(periods, {"daily"})
        self.assertEqual(ok, bool(proof))
        self.assertEqual([c.args[1] for c in taps.call_args_list], [device + "TapR0", device + "ConfirmR0"])
        self.assertEqual(len(submitted), 1)
        if proof:
            receipt, = receipts
            self.assertEqual((receipt["evidence"], receipt["quantity"]), (proof, 1))
            self.assertEqual(logs, [f"{receipt['name']}(daily)x1"])
            return receipt
        self.assertEqual((logs, receipts), ([], []))

    def test_changed_shelf_cannot_reset_the_limit_or_override_the_extra_input(self):
        for device in LAYOUTS:
            for checkbox in (False, True):
                for after in (ITEM, "寺" + ITEM[1:], "诗" + ITEM[1:], ITEM[1:]):
                    with self.subTest(device=device, checkbox=checkbox, after=after):
                        receipt = self.replay(device, after, checkbox=checkbox)
                        self.assertEqual(receipt["name"], ITEM)
                        if after == ITEM:
                            self.assertEqual(receipt["quoted_costs"][0]["observed_balance_change"], -150)

    def test_stock_reconciles_exact_popup_spelling_and_requires_a_real_decrement(self):
        for device in LAYOUTS:
            with self.subTest(device=device):
                self.replay(device, ITEM, proof="stock")
                self.replay(device, ITEM, proof=None)
                receipt = self.replay(device, ITEM, popup_name=ITEM[1:])
                self.assertEqual(receipt["name"], LAYOUTS[device][0] + ITEM[1:])

    def test_other_shop_uses_same_cap_and_stops_on_unconfirmed_payment(self):
        for device in LAYOUTS:
            with self.subTest(device=device):
                self.replay(device, ITEM, kind="chamber")
                self.replay(device, ITEM, kind="chamber", proof=None)

    def test_hq_and_exchange_limits_are_per_actual_period_and_hq_currency(self):
        pinned, = logic.resolve_shop_buy_rules(
            {"pick_1": ITEM + ":日", "extra": f"{ITEM}:日*1, ^{ITEM}:日"},
            pick_prefix="pick_", extra_key="extra", legacy_key="items", ui_configured_key="ui", default_items="",
        )
        self.assertTrue(pinned.pin_top)
        self.assertEqual(pinned.max_buy, 1)
        rules = logic.parse_shop_buy_rules(f"{ITEM}:日,{ITEM}*2,{ITEM}:日*1,{ITEM}:日@采购券*3",
                                           default_currency="gold")
        offers = logic.ShopOffers(rules, hq=True)
        daily = offers.resolve(ITEM, "daily", "gold")
        weekly = offers.resolve(ITEM[1:], "weekly", "gold")
        ticket = offers.resolve(ITEM, "daily", "ticket")
        self.assertEqual((daily.max_buy, weekly.max_buy, ticket.max_buy), (1, 2, 3))
        self.assertEqual(offers.hq_purchases({
            ("寺" + ITEM[1:], "daily", "gold"): 1, (ITEM[1:], "weekly", "gold"): 1,
            (ITEM, "weekly", "gold"): 1, (ITEM, "daily", "ticket"): 2,
        }), {daily: 1, weekly: 2, ticket: 2})
        offers = logic.ShopOffers(logic.parse_shop_buy_rules(f"{ITEM}:周*1, {ITEM}*2"))
        self.assertEqual(offers.resolve(ITEM, "daily").max_buy, 2)
        self.assertEqual(offers.resolve(ITEM, "weekly").max_buy, 1)
        self.assertIsNone(offers.resolve(ITEM, "account"))

    def test_two_cycles_do_not_share_a_limit_or_reuse_a_stale_balance(self):
        for kind in ("hq", "fuming", "chamber"):
            for funds, expected in ((1300, 2), (1150, 1)):
                with self.subTest(kind=kind, funds=funds):
                    rules = logic.parse_shop_buy_rules(f"{ITEM}:日, {ITEM}*1")
                    submitted = []
                    medal = "purple_medal" if kind == "fuming" else "mileage"

                    def shelf(*args, **kwargs):
                        return [dict(name=ITEM if submitted else "寺" + ITEM[1:], period=period, sold_out=False,
                                     remaining=3, limit_total=3, currency="gold", unit_cost=150,
                                     costs=[dict(medal=medal, balance=funds, unit_cost=150)],
                                     exchange_point=(1178, y), button_visible=True, tap_point=(780, y))
                                for period, y in (("daily", 230), ("weekly", 365))]

                    popup = dict(item_name=ITEM, currency="gold", cur_qty=1, max_qty=3, price=150,
                                 confirm_pt=(983, 534), cancel_pt=(349, 534), exchange_medal=medal,
                                 exchange_quote=((150,), 1))
                    with (
                        patch.object(shop, "safe_screencap", return_value=object()),
                        patch.object(shop, "sleep_with_stop", return_value=True),
                        patch.object(shop, "tap_point", return_value=True) as taps,
                        patch.object(shop, "ocr_roi", return_value=[]),
                        patch.object(shop, "parse_hq_balances", return_value={"gold": funds}),
                        patch.object(shop, "parse_hq_shop_cards", side_effect=shelf),
                        patch.object(shop, "parse_exchange_shop_rows", side_effect=shelf),
                        patch.object(shop, "_wait_popup", return_value=(None, popup, False)),
                        patch.object(shop, "_step_shop_scroll", return_value=(True, 0)),
                        patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
                    ):
                        if kind == "hq":
                            result = shop._run_black_moon_hq(self.ctx, "HQ", rules, 1000, False, [], 0,
                                                             submitted_orders=submitted)
                        else:
                            result = shop._run_exchange_shop(self.ctx, "EX", rules, 1000, shop_kind=kind,
                                                             submitted_orders=submitted)
                    ok, logs, periods, partial = result
                    self.assertTrue(ok)
                    self.assertEqual((len(logs), periods, partial), (expected, {"daily", "weekly"}, expected == 1))
                    self.assertEqual(len(submitted), expected)
                    self.assertEqual([t.args[2][1] for t in taps.call_args_list if "TapR" in t.args[1]],
                                     [230, 365][:expected])
                    self.assertEqual([r.kwargs["receipt_name"] for r in receipt.call_args_list], [ITEM] * expected)

    def test_fuzzy_match_cannot_select_between_two_distinct_configured_items(self):
        second = "新" + ITEM[1:]
        offers = logic.ShopOffers(logic.parse_shop_buy_rules(f"{ITEM}:日*1,{second}:日*2"))
        self.assertIsNone(offers.resolve(ITEM[1:], "daily"))
        self.assertEqual(offers.resolve(second, "daily").max_buy, 2)
        self.assertEqual(offers.resolve(ITEM, "daily").max_buy, 1)

    def test_only_a_confirmed_payment_can_limit_a_later_exchange(self):
        rules = logic.parse_shop_buy_rules("进货采买书:周,进货采买书:月")
        for kind, reserve, medal in (("chamber", 1000, "mileage"), ("fuming", 2000, "purple_medal")):
            for first, second, expected in (
                (200, reserve + 200, ["monthly"]),  # missing leading digit, no first payment
                (reserve + 200, reserve + 200, ["weekly"]),  # delayed refresh after payment
                (reserve + 600, reserve + 100, ["weekly"]),  # fresh balance lower than projected
            ):
                with self.subTest(kind=kind, first=first, second=second):
                    def shelf(label, *args, **kwargs):
                        funds = second if "R1List" in label else first
                        return [dict(name="进货采买书", period=period, sold_out=False, remaining=1,
                                     balance_texts={medal: str(funds)},
                                     costs=[dict(medal=medal, balance=funds, unit_cost=150)],
                                     exchange_point=(1178, y), button_visible=True)
                                for period, y in (("weekly", 230), ("monthly", 365))]

                    popup = dict(item_name="进货采买书", cur_qty=1, max_qty=1, confirm_pt=(983, 534),
                                 exchange_medal=medal, exchange_quote=((150,), 1))
                    with (
                        patch.object(shop, "safe_screencap", return_value=object()),
                        patch.object(shop, "sleep_with_stop", return_value=True),
                        patch.object(shop, "tap_point", return_value=True),
                        patch.object(shop, "ocr_roi", side_effect=lambda _, f, label, roi: label),
                        patch.object(shop, "parse_exchange_shop_rows", side_effect=shelf),
                        patch.object(shop, "_wait_popup", return_value=(None, popup, False)),
                        patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
                    ):
                        ok, _, _, partial = shop._run_exchange_shop(self.ctx, "Budget", rules, reserve, shop_kind=kind)
                    self.assertTrue(ok and partial)
                    self.assertEqual([call.args[2]["period"] for call in receipt.call_args_list], expected)

    def test_hq_cannot_use_a_conflicting_cycle_or_an_optimistic_rounded_balance(self):
        cards = [entry(ITEM, (750, 205, 140, 20)), entry("每周限购2/3", (755, 184, 100, 18))]
        self.assertEqual(shop.parse_hq_shop_cards(cards)[0]["period"], "weekly")
        for badge in ("每月限购2/3", "每周限购3/3"):
            self.assertFalse(shop.parse_hq_shop_cards(cards + [entry(badge, (754, 185, 100, 18))]))
        self.assertEqual(shop.parse_hq_balances([entry("3.1M", (1000, 100, 85, 20))])["gold"], 3_050_000)
