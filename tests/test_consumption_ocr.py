"""Exercise the real all_results/filtered_results boundary without a device."""
from contextlib import ExitStack
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop, clarity_recovery_action as clarity


def item(text, x, y, score=0.99):
    entry = {"text": text, "box": [x - 20, y - 10, 40, 20]}
    if score is not None:
        entry["score"] = score
    return entry


def context_for(read):
    def recognize(name, frame, override):
        rows = read(name, tuple(override[name]["roi"]))
        accepted = [e for e in rows if e.get("score", 0) >= 0.3]
        return SimpleNamespace(all_results=rows, filtered_results=accepted, hit=bool(accepted),
                               best_result=accepted[0] if accepted else None)

    return SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)


class ShopClock(datetime):
    @classmethod
    def now(cls):
        return cls(2026, 12, 16, 11)


class ConsumptionEvidenceTest(unittest.TestCase):
    def test_unfiltered_zero_stock_neither_spends_currency_nor_ends_bounty(self):
        picker = [item("请选择恢复方式", 435, 365), item("仙人掌能量跳糖", 860, 563),
                  item("每日限购8/8", 997, 528), item("桦石", 1070, 555)]
        for score in (None, 0.1, 0.99):
            for allow in (0, 1):
                with self.subTest(score=score, huashi=allow), ExitStack() as stack:
                    screen = picker + [item("0", 673, 635, score)]
                    popup = [item("使用桦石", 555, 311), item("请选择补充次数", 600, 345),
                             item("1/8", 641, 378), item("确认", 990, 575), item("取消", 290, 575)]
                    ack = [dict(e, text="每日限购7/8") if e["text"] == "每日限购8/8" else e for e in screen]

                    def read(name, roi):
                        return screen if "Scan" in name else popup if "Popup" in name else ack

                    ctx = context_for(read)
                    args = SimpleNamespace(node_name="Clarity", task_detail=SimpleNamespace(task_id=31),
                                           custom_action_param={"candy_use_limit": 1, "huashi_use_limit": allow})
                    for key, value in (("_EXHAUSTED_TASKS", set()), ("_PENDING_RECOVERY_TASKS", set()),
                                       ("_CLARITY_USED_BY_TASK", {})):
                        stack.enter_context(patch.object(clarity, key, value))
                    for key in ("sleep_with_stop", "safe_screencap"):
                        stack.enter_context(patch.object(clarity, key, return_value=True))
                    tap = stack.enter_context(patch.object(clarity, "tap_point", return_value=True))
                    paid = score == 0.99 and allow == 1
                    self.assertEqual(clarity.ClarityRecoveryAction().run(ctx, args), paid)
                    exhausted = clarity.ClarityRecoveryExhausted().analyze(ctx, args) is not None
                    self.assertEqual(exhausted, score == 0.99 and not allow)
                    self.assertEqual([c.args[2] for c in tap.call_args_list],
                                     [(1085, 585), (990, 575), (63, 32)] if paid else [])

    def exchange(self, amount, *, kind="chamber", badge="本月剩余1次", score=0.99,
                 blank=False, extra=(), rules="进货采买书:月", allow_gold=False):
        shelf = [item("进货采买书×1", 710, 250), item(amount, 950, 250, score),
                 item("EXCHANGE", 1177, 194), *extra]
        if badge:
            shelf.append(item(badge, 1177, 250))
        popup = [item("取消", 349, 534), item("确定", 983, 534), item("1/1", 640, 377),
                 item("4000", 520, 295),
                 item("确认消耗以上素材兑换进货采买书×1吗？", 640, 445)]

        def read(name, roi):
            if roi == shop.EXCHANGE_LIST_ROI:
                if name.endswith("BalanceAfter"):
                    return [shelf[0], item("1，000/4 000", 950, 250), item("本月剩余0次", 1177, 250)]
                return [] if blank and "Init" not in name else shelf
            if roi == shop.SHOP_POPUP_ROI:
                return popup
            if roi == shop.REWARD_POPUP_TITLE_ROI:
                return [item("获得物品", 615, 88)]
            return []

        state = {"accounts": {}}
        params = {"hq_enabled": False, "fuming_enabled": kind == "fuming", "chamber_enabled": kind == "chamber",
                  "fuming_allow_gold_medal": allow_gold, f"{kind}_items": rules, "chamber_reserve": 1000}
        args = SimpleNamespace(node_name="Shop", custom_action_param=params)
        with ExitStack() as stack:
            stack.enter_context(patch.object(shop, "datetime", ShopClock))
            values = dict(open_drawer=(object(), []), read_drawer_uid="123456789", enter_mall_from_open_drawer=True,
                          select_mall_tab=(True, object(), []), enter_current_city_chamber_exchange=(True, ""),
                          load_auto_shop_state=state, save_auto_shop_state=None, return_to_lobby=True,
                          dismiss_reward_popup_if_present=True, safe_screencap=object(), tap_point=True,
                          sleep_with_stop=True, swipe_points=True)
            mocks = {k: stack.enter_context(patch.object(shop, k, return_value=v)) for k, v in values.items()}
            ok = shop.AutoShopRunAction().run(context_for(read), args).success
            taps = [call.args[2] for call in mocks["tap_point"].call_args_list]
            # Each verified order is persisted before the completed scan.
            self.assertEqual(mocks["save_auto_shop_state"].call_count, int(ok) + taps.count((983, 534)))
            if not ok:
                self.assertEqual(state["accounts"], {})
            record = state["accounts"].get("123456789", {}).get("chamber_mileage", {})
            return ok, taps, record.get("next_run_at")

    def test_complete_exchange_price_preserves_reserve_and_valid_purchase(self):
        for cost in ("5,000", "5，000", "5 000", "5000", "5k"):
            with self.subTest(cost=cost):
                self.assertEqual(self.exchange("5000/" + cost), (True, [], "2026-12-17 05:00:00"))
        self.assertEqual(self.exchange("5，000/4 000"),
                         (True, [(1177, 194), (983, 534)], "2027-01-01 05:00:00"))
        self.assertEqual(self.exchange("", badge="本月剩余0次"), (True, [], "2027-01-01 05:00:00"))

    def test_incomplete_scans_do_not_advance_a_shop_schedule(self):
        for options in ({"blank": True}, {"badge": ""}, {"badge": "本周剩余1次"},
                        {"score": 0.1}, {"score": None}, {"kind": "fuming"},
                        {"kind": "fuming", "allow_gold": True},
                        {"badge": "本月剩余0次", "rules": "进货采买书:月,进货采买书:周"}):
            with self.subTest(options=options):
                self.assertEqual(self.exchange("5000/500", **options), (False, [], None))
        for fragment in (",000", "，000", "000", "k", "2/10"):
            for score in (0.1, 0.99):
                with self.subTest(fragment=fragment, score=score):
                    self.assertEqual(self.exchange("5000/5", extra=[item(fragment, 1000, 250, score)]),
                                     (False, [], None))
        self.assertEqual(self.exchange("5000/5", extra=[item("，000", 1120, 250)]), (False, [], None))

    def test_hq_requires_verified_rule_after_initial_load(self):
        card = dict(name="进货采买书", period="monthly", sold_out=True, currency="gold", remaining=0)
        rule = shop.ShopBuyRule("进货采买书:月", card["name"], "monthly", "gold")
        for cards, expected in (([], False), ([dict(card, period="unlimited")], False),
                                ([dict(card, currency="huashi_or_unknown")], False), ([card], True)):
            with self.subTest(cards=cards), ExitStack() as stack:
                for key, value in dict(safe_screencap=object(), ocr_roi=[], sleep_with_stop=True,
                                       swipe_points=True, parse_hq_balances={"gold": 3000000}).items():
                    stack.enter_context(patch.object(shop, key, return_value=value))
                stack.enter_context(patch.object(shop, "parse_hq_shop_cards", side_effect=[[card]] + [cards] * 12))
                tap = stack.enter_context(patch.object(shop, "tap_point"))
                ok, *_ = shop._run_black_moon_hq(SimpleNamespace(), "HQ", [rule], 0, False, [], 0)
                self.assertEqual(ok, expected)
                tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
