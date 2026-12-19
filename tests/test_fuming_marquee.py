"""Fuming shelf movement, missing fields and independent pre-payment checks."""
import unittest

import numpy as np

from maa_resonance.logic.auto_shop import ShopOffers, parse_exchange_shop_rows, parse_shop_buy_rules
from tests.test_fuming_moving_shelf import ITEM, run_shelf, shelf


def scrolling(y, dx, *, name=ITEM, suffix="", scale=1, **fields):
    entries, frame = shelf(y, name=name, **fields)
    entries[0]["text"] += suffix
    # A fixed nonuniform icon and an independent moving text strip. No
    # expected item or price is encoded in these two visual witnesses.
    rows, cols = np.indices((61, 108))
    frame[y-82:y-21, 664:772] = ((rows + cols) % 11 < 4)[:, :, None] * 224
    ink = np.random.default_rng(551).random((14, 202)) < .35
    frame[y-7:y+7, 638:788] = ink[:, dx:dx+150, None] * 231
    if scale != 1:
        frame = frame.repeat(scale, 0).repeat(scale, 1)
    return entries, frame


def rows(frame):
    return parse_exchange_shop_rows(*frame, classify_medal=True)


def partial(*, missing_icon=False, y=422, **fields):
    entries, image = shelf(y, **fields)
    if missing_icon:
        image[y-90:y-30, 815:880] = 0
    else:
        del entries[1]
    return entries, image


class FumingMarqueeTest(unittest.TestCase):
    def test_only_an_anchored_moving_core_can_follow_the_row(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                anchor = scrolling(408, 0, name=ITEM[1:], scale=scale)
                first = scrolling(420, 12, name="朱" + ITEM[2:], scale=scale)
                for name, tail in (("卡" + ITEM[2:], ""), (ITEM[2:], "特"), (ITEM[2:], "")):
                    second = scrolling(421, 16, name=name, suffix=tail, scale=scale)
                    result = run_shelf([anchor, first, second])
                    self.assertEqual(result, dict(ok=True, bought=[f"{ITEM}(daily)x1"], submitted=1,
                                                  receipts=1, taps=[(1177, 369), (983, 534)], polls=2))
                # These are never aliases for discovering a product or a receipt.
                offers = ShopOffers(parse_shop_buy_rules(ITEM + ":日*1"))
                self.assertIsNone(offers.resolve(rows(first)[0]["name"], "daily"))
                self.assertIsNone(offers.resolve(rows(second)[0]["name"], "daily"))

    def test_no_static_blank_ambiguous_or_changed_product(self):
        anchor = scrolling(408, 0, name=ITEM[1:])
        core = ITEM[2:]
        moved = scrolling(420, 12, name="朱" + core)
        damaged = scrolling(420, 16, name="卡" + core)
        damaged[1][338:399, 664:772] = 0
        weak = scrolling(420, 16, name="卡" + core)
        weak[0][0]["score"] = .71
        dup = scrolling(420, 16, name="卡" + core)
        dup[0].append(dict(dup[0][0], text="另一件商品×1"))
        controls = [damaged, weak, dup, scrolling(420, 0, name="卡" + core), shelf(420, name=core)]
        for name, suffix in (("新" + core, ""), (core, "牛"), (core[:-1], ""), ("一般武装改造凭证", ""),
                             ("高级" + core, ""), (core, "特优")):
            controls.append(scrolling(420, 16, name=name, suffix=suffix))
        for fault in controls:
            with self.subTest(text=fault[0][0]["text"]):
                self.assertEqual(run_shelf([anchor, moved] + [fault] * 4)["taps"], [])
        ambiguous = ShopOffers(parse_shop_buy_rules(ITEM + ":日*1,高级" + core + ":日*1"))
        offer = ambiguous.resolve(ITEM, "daily")
        self.assertFalse(ambiguous.matches_fuming_marquee(
            offer, rows(anchor)[0], rows(moved)[0], anchor[1], moved[1]))

    def test_second_item_uses_its_own_core_only(self):
        item = "一般武装改造凭证"
        offers = ShopOffers(parse_shop_buy_rules(item + ":日*1," + ITEM + ":日*1"))
        anchor = scrolling(408, 0, name=item)
        offer = offers.resolve(item, "daily")
        for name, valid in (("设" + item[2:], True), ("朱" + item[2:], False), ("投" + ITEM[2:], False)):
            follow = scrolling(420, 12, name=name)
            self.assertEqual(offers.matches_fuming_marquee(
                offer, rows(anchor)[0], rows(follow)[0], anchor[1], follow[1]), valid)

    def test_every_frame_must_agree_and_be_unique(self):
        first = scrolling(408, 0)
        second = scrolling(420, 12, name="朱" + ITEM[2:])
        for fields in (dict(price="93.1k/15"), dict(price="93.2k/150"), dict(output=2),
                       dict(badge="当日剩余1次"), dict(medal="gold"), dict(button=False),
                       dict(badge="本周剩余2次"), dict(badge="当日剩余0次")):
            with self.subTest(fields=fields):
                last = scrolling(420, 16, name="卡" + ITEM[2:], **fields)
                self.assertEqual(run_shelf([first, second] + [last] * 4)["taps"], [])
        extra = shelf(551)
        duplicate = second[0] + extra[0], np.maximum(second[1], extra[1])
        self.assertEqual(run_shelf([first, second, duplicate])["taps"], [])

    def test_missing_fields_are_vetoes_only_until_two_whole_frames(self):
        complete = shelf(422)
        no_icon, no_price = partial(missing_icon=True), partial()
        for first in (no_icon, no_price):
            self.assertFalse(rows(first)[0]["costs"])
            for scroll in (False, True):
                with self.subTest(scroll=scroll):
                    result = run_shelf([first, complete, no_price, complete, complete], scroll=scroll)
                    self.assertEqual((result["polls"], result["submitted"], result["receipts"]), (4, 1, 1))
                    self.assertEqual(run_shelf([first, no_price, no_icon, no_price, no_icon, complete, no_icon],
                                               scroll=scroll)["taps"], [])
                    self.assertEqual(run_shelf([first, complete, complete], scroll=scroll, reserve=93000)["taps"], [])
        for anchor, conflict in ((no_price, shelf(422, medal="gold")), (no_icon, shelf(422, price="93.1k/15")),
                                 (no_icon, shelf(422, price="93.2k/150")), (no_price, shelf(422, output=2)),
                                 (no_price, shelf(422, badge="当日剩余1次"))):
            self.assertEqual(run_shelf([anchor, conflict, complete, complete])["taps"], [])
        absent = partial()
        absent[1][:] = 0
        self.assertEqual(run_shelf([absent, complete, shelf(422, price="93.2k/150"), complete, complete])["taps"], [])
        self.assertEqual(run_shelf([no_icon, no_price, shelf(422, price="93.1k/15"), complete, complete])["taps"], [])

    def test_only_a_whole_fifth_read_after_a_gap_gets_one_confirmation(self):
        anchor = shelf(398)
        valid = shelf(422)
        blank = ([], valid[1])
        tail = [shelf(423), shelf(423)]
        for gap in ([blank] * 4, [valid, blank, partial(), shelf(420, button=False)]):
            prefix = [anchor, *gap, valid]
            result = run_shelf(prefix + tail)
            self.assertEqual((result["polls"], result["taps"]), (6, [(1177, 371), (983, 534)]))
            for wrong in (blank, partial(), shelf(426), shelf(423, offset=6), shelf(423, price="93.1k/15"),
                          shelf(423, medal="gold"), shelf(423, badge="当日剩余1次")):
                result = run_shelf(prefix + [wrong] + tail)
                self.assertEqual((result["polls"], result["taps"]), (6, []))
            result = run_shelf(prefix + tail, popup={"item_name": ITEM[1:]})
            self.assertEqual((result["taps"][-1], result["submitted"]), ((349, 534), 0))
        for final in ([blank, blank], [blank, partial()], [shelf(414), valid], [valid, shelf(422, offset=6)]):
            result = run_shelf([anchor] + [blank] * 3 + final + tail)
            self.assertEqual((result["polls"], result["taps"]), (5, []))

    def test_malformed_or_extra_costs_are_not_missing_fields(self):
        second_slot = partial()
        second_slot[1][336:362, 912:954] = (45, 140, 235)
        weak_price = shelf(422)
        weak_price[0][1]["score"] = .1
        conflict = shelf(422)
        conflict[0].append(dict(conflict[0][0], text="另一件商品×1"))
        for frame in (conflict, second_slot, weak_price, shelf(422, price="93.1k/"), shelf(422, price="150")):
            row = rows(frame)[0]
            self.assertFalse(row["pending_fuming_quote"])
            self.assertEqual(run_shelf([frame, shelf(422), shelf(422)])["taps"], [])

    def test_no_alias_in_modal_no_reselection_and_no_payment_retry(self):
        for frames in ([scrolling(408, 0), scrolling(420, 12, name="朱" + ITEM[2:]),
                        scrolling(420, 16, name=ITEM[2:])],
                       [partial(), shelf(422), shelf(422)]):
            self.assertEqual(run_shelf(frames, popup=False)["submitted"], 0)
            for fault in (dict(item_name=ITEM[1:]), dict(item_name="寺" + ITEM[1:]),
                          dict(max_qty=3), dict(exchange_quote=((15,), 1)), dict(exchange_medal="gold_medal")):
                with self.subTest(fault=fault):
                    result = run_shelf(frames, popup=fault)
                    self.assertEqual((result["submitted"], result["receipts"], result["taps"][1:]),
                                     (0, 0, [(349, 534)]))
            unpaid = run_shelf(frames, delivered=False)
            self.assertEqual((unpaid["ok"], unpaid["bought"], unpaid["submitted"], unpaid["receipts"]),
                             (False, [], 1, 1))
