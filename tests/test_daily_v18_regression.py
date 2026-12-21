"""Replay the shop, battle and assault evidence from the 2026-12-16 build."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop, battle_autoplay_action as battle, coop_assault_action as coop
from maa_resonance.logic import auto_shop as purchases


def row(text, x, y, w=44, h=26, score=0.99):
    return dict(text=text, box=[x, y, w, h], score=score)


class Replay(TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.args = SimpleNamespace(node_name="Replay", task_detail=SimpleNamespace(task_id=id(self)),
                                    custom_action_param={}, box=[1149, 394, 86, 27], image=object())
        self.stack = self.enterContext(ExitStack())

    def mock(self, module, **values):
        return {k: self.stack.enter_context(patch.object(module, k, return_value=v)) for k, v in values.items()}

    def test_short_ticket_price_and_huashi_guard(self):
        entries = [row("取消", 321, 519, 54, 32), row("确定", 956, 518, 53, 33),
                   row("售价", 532, 437), row("拉普拉斯协议", 576, 301, 126, 27),
                   row("1/10", 612, 351, 57, 27), row("20", 667, 439, 31, 25, 0.987805)]
        image = np.full((720, 1280, 3), 30, dtype=np.uint8)
        purple, gold = (210, 90, 150), (45, 175, 230)
        # As on the actual verification screenshot, only a thin slice is
        # visible to the relative crop, but the fixed icon is unambiguous.
        image[441:461, 608:630] = purple
        self.assertEqual(purchases.classify_hq_currency_patch(image, 627, 433, 675, 472), "huashi_or_unknown")
        for frame in (image, image[np.arange(1080) * 2 // 3][:, np.arange(1920) * 2 // 3]):
            popup = shop.parse_shop_confirm_popup(entries, frame)
            self.assertEqual((popup["currency"], popup["price"], popup["cur_qty"], popup["max_qty"]),
                             ("ticket", 20, 1, 10))
            self.assertIsNone(shop._verified_popup_quantity(popup, "拉普拉斯协议", "gold"))
        for extra in (row("桦石", 570, 430), row("200", 680, 437)):
            self.assertEqual(shop.parse_shop_confirm_popup(entries + [extra], image)["currency"], "huashi_or_unknown")
        image[441:461, 652:666] = gold
        self.assertEqual(shop.parse_shop_confirm_popup(entries, image)["currency"], "huashi_or_unknown")
        image[441:461, 607:616] = gold
        self.assertEqual(shop.parse_shop_confirm_popup(entries, image)["currency"], "huashi_or_unknown")
        image[430:472, 575:680] = 218
        self.assertEqual(shop.parse_shop_confirm_popup(entries, image)["currency"], "huashi_or_unknown")
        self.assertIsNone(purchases.parse_hq_limit_badge("每周限购78/8"))
        self.assertEqual(purchases.parse_hq_limit_badge("每周限购７／８"), ("weekly", 7, 8))

    def test_reenter_at_middle_scans_back_to_top_in_all_shops(self):
        wanted = dict(name="仙人掌能量棒棒糖", period="weekly", currency="gold", sold_out=True)
        other = dict(wanted, name="拉普拉斯协议")
        last = dict(wanted, name="广告投放券")
        pages = [[wanted], [other], [last]]
        stubs = self.mock(shop, safe_screencap=object(), ocr_roi=[], tap_point=True, sleep_with_stop=True,
                          swipe_points=True, parse_hq_shop_cards=[], parse_hq_balances={}, parse_exchange_shop_rows=[])
        for kind in ("hq", "fuming", "chamber"):
            pos = 1
            directions = []

            def swipe(ctx, name, start, end, **kwargs):
                nonlocal pos
                step = 1 if start[1] > end[1] else -1
                pos = min(2, max(0, pos + step))
                directions.append(step)
                return True

            stubs["swipe_points"].side_effect = swipe
            for name in ("parse_hq_shop_cards", "parse_exchange_shop_rows"):
                stubs[name].side_effect = lambda *a, **k: pages[pos]
            rule = shop.ShopBuyRule(wanted["name"], wanted["name"], "weekly", "gold" if kind == "hq" else None)
            result = (shop._run_black_moon_hq(self.ctx, "HQ", [rule], 0, False, [], 0)
                      if kind == "hq" else shop._run_exchange_shop(self.ctx, "EX", [rule], 0, shop_kind=kind))
            self.assertEqual(result, (True, [], {"weekly"}, False))
            # At the last page a downward swipe reports success but does
            # not move. Fuming verifies that stationary page once more.
            self.assertEqual(directions, [1, 1, 1, -1, -1] if kind == "fuming" else [1, 1, -1, -1])
            self.assertEqual(pos, 0)
            stubs["tap_point"].assert_not_called()

    def test_partial_receipt_survives_failed_ticket_then_quota_survives_stale_shelf(self):
        gold = dict(name="提神棒棒糖", period="weekly", currency="gold", sold_out=False, limit_total=8,
                    remaining=8, unit_cost=10000, tap_point=(780, 265))
        ticket = dict(gold, name="拉普拉斯协议", currency="ticket", limit_total=10, remaining=10, unit_cost=20)
        popup = dict(item_name=gold["name"], currency="gold", cur_qty=1, max_qty=8, price=10000,
                     cancel_pt=(350, 540), confirm_pt=(982, 535))
        bad = dict(popup, item_name=ticket["name"], currency="huashi_or_unknown", max_qty=10, price=20)
        self.args.custom_action_param = dict(hq_enabled=True, hq_gold_items="提神棒棒糖:周*1",
                                             hq_ticket_enabled=True, hq_ticket_items="拉普拉斯协议:周*1",
                                             fuming_enabled=False, chamber_enabled=False)
        state = {"accounts": {}}
        snapshots = []
        stubs = self.mock(shop, open_drawer=(object(), []), read_drawer_uid="123456789",
                          enter_mall_from_open_drawer=True, select_mall_tab=(True, object(), []),
                          load_auto_shop_state=state, save_auto_shop_state=None, return_to_lobby=True,
                          safe_screencap=object(), sleep_with_stop=True, tap_point=True,
                          parse_hq_balances={"gold": 15183473418, "ticket": 800},
                          parse_hq_shop_cards=[gold, ticket], _wait_popup=None,
                          ocr_roi=[row("获得物品", 600, 80)], dismiss_reward_popup_if_present=True)
        stubs["save_auto_shop_state"].side_effect = lambda _, data: snapshots.append(deepcopy(data))
        stubs["_wait_popup"].side_effect = [(None, popup, False), (None, bad, False)]
        action = shop.AutoShopRunAction()
        self.assertFalse(action.run(self.ctx, self.args).success)
        self.assertEqual(len(snapshots), 1)
        record = snapshots[0]["accounts"]["123456789"]["black_moon_hq"]
        self.assertTrue(record["incomplete"])
        self.assertNotIn("next_run_at", record)
        receipt, = record["receipts"]
        self.assertEqual((receipt["name"], receipt["quantity"], receipt["currency"], receipt["total_price"]),
                         ("提神棒棒糖", 1, "gold", 10000))
        self.assertEqual(purchases.should_run_shop(state, "123456789", "black_moon_hq", "", datetime.now()),
                         (True, "incomplete"))
        stubs["return_to_lobby"].assert_called_once()
        self.assertEqual([c.args[2] for c in stubs["tap_point"].call_args_list], [
            (780, 265), (982, 535), (780, 265), (350, 540)])
        self.args.custom_action_param["hq_ticket_enabled"] = False
        stubs["tap_point"].reset_mock()
        self.assertTrue(action.run(self.ctx, self.args).success)
        stubs["tap_point"].assert_not_called()
        record = snapshots[-1]["accounts"]["123456789"]["black_moon_hq"]
        self.assertNotIn("incomplete", record)
        self.assertIn("next_run_at", record)
        self.assertEqual(record["receipts"], [receipt])
        self.assertEqual(purchases.current_hq_purchases(state, "other", datetime.now()), {})
        reset = purchases.parse_timestamp(receipt["reset_at"])
        self.assertEqual(purchases.current_hq_purchases(state, "123456789", reset), {})
        rule = shop.ShopBuyRule("提神棒棒糖", "提神棒棒糖", "weekly", "gold", 3)
        self.assertEqual(shop.compute_rule_remaining_quota(rule, remaining=7, limit_total=8, confirmed=1), 2)

    def test_earned_receipt_is_independent_of_dismissal_and_unverified_submit(self):
        stubs = self.mock(shop, safe_screencap=object(), sleep_with_stop=True, ocr_roi=[],
                          parse_exchange_shop_rows=[], dismiss_reward_popup_if_present=False)
        writes = []
        item = dict(name="进货采买书", period="weekly", remaining=4)
        def confirm():
            return shop._confirm_shop_receipt(self.ctx, "paid", item, 1, "chamber",
                                              write_receipt=lambda *a: writes.append(a))
        self.assertFalse(confirm())
        self.assertFalse(writes)
        stubs["ocr_roi"].return_value = [row("获得物品", 605, 88)]
        self.assertFalse(confirm())
        self.assertEqual(writes, [("chamber", item, 1, "reward", None)])

    def test_assault_count_filters_progress_conflicts_and_repeated_start(self):
        label = row("当前剩余讨伐次数", 1024, 29, 152, 25)
        left = row("1/4", 110, 113)
        right = row("1/4", 1129, 112)
        three, two = row("3/5", 1180, 27), row("2/5", 1178, 29)
        for rows, expected in (([left, three], (3, 5)), ([right, left, two], (2, 5)),
                               ([left, right], None), ([three, two], None), ([dict(three, score=0.3)], None),
                               ([dict(two, text="215")], None), ([dict(two, text="1/4")], None)):
            self.assertEqual(coop.parse_coop_remaining_attempts(rows), expected)
        stubs = self.mock(coop, ocr_roi=[], _resolve_coop_params={"max_runs": 1}, tap_point=True,
                          sleep_with_stop=True, safe_screencap=object(), parse_coop_boss_slots=[],
                          choose_coop_boss_slot=dict(slot="right", name="玛丽·苏", hp_pct=100, tap_point=(1045, 260)),
                          _wait_for_prepare=object(), _select_difficulty_and_enter=True)
        coop._COOP_STATE_BY_TASK.pop(id(self), None)
        fight = coop.CoopAssaultShouldFightRecognition().analyze
        finish = coop.CoopAssaultShouldFinishRecognition().analyze
        start = coop.CoopAssaultStartBattleAction().run
        local, full = [], [label, left, three]
        stubs["ocr_roi"].side_effect = lambda ctx, img, name, roi: local if roi == coop.COOP_REMAINING_ROI else full
        self.assertIsNotNone(fight(self.ctx, self.args))
        local = [two]
        self.assertIsNone(fight(self.ctx, self.args))
        self.assertFalse(coop.CoopAssaultPrepareAndEnterAction().run(self.ctx, self.args).success)
        local = [three]
        self.assertTrue(coop.CoopAssaultPrepareAndEnterAction().run(self.ctx, self.args).success)
        self.assertTrue(start(self.ctx, self.args))
        self.assertFalse(start(self.ctx, self.args))
        self.assertIsNone(fight(self.ctx, self.args))
        self.assertIsNone(finish(self.ctx, self.args))
        local, full = [], [label, left, right, two]
        self.assertIsNone(fight(self.ctx, self.args))
        self.assertIsNotNone(finish(self.ctx, self.args))
        self.assertEqual([c.args[2] for c in stubs["tap_point"].call_args_list], [(1045, 260), (1192, 408)])

    def replay_battle(self, frames):
        header = row("请选择一张战术技加入手牌", 484, 38, 378, 36)
        names = [row("女皇", 260, 445), row("皇帝", 521, 442), row("教皇", 782, 442)]
        clock = [0.0]
        def recognize(name, image, override):
            if name.endswith("ActiveCheck"):
                text = {"win": "作战胜利", "defeat": "作战失败", "choice": "告选择一张战术技力"}.get(image, "")
                return SimpleNamespace(hit=image in ("on", "off"), raw_detail={"bottom_texts": [text]})
            if name.endswith("Header"):
                rows = {"choice": [header], "wrong": [header],
                        "records": [row("通关记录", 389, 54, 108, 33)],
                        "misplaced": [row("通关记录", 1020, 54, 108, 33)],
                        "story": [row("回顾", 80, 23), row("跳过", 1149, 21, 88, 27)]}.get(image, [])
            else:
                rows = names if image == "choice" else [names[1]]
            return SimpleNamespace(all_results=rows)
        def pause(ctx, seconds, **kwargs):
            clock[0] += seconds
            return True
        self.ctx.run_recognition = recognize
        self.args.node_name = "AutoBattleStart"
        self.args.custom_action_param = {"prefer_native_auto": True, "read_option_nodes": False}
        self.ctx.get_node_data = lambda key: self.fail("Unexpected node query: " + key)
        action = battle.BattleAutoplayLoopAction()
        with (patch.object(battle, "safe_screencap", side_effect=frames),
              patch.object(battle, "sleep_with_stop", side_effect=pause),
              patch.object(battle.time, "monotonic", side_effect=lambda: clock[0]),
              patch.object(battle, "is_native_auto_enabled", side_effect=lambda f: f == "on"),
              patch.object(battle, "_tap_point", return_value=True) as tap,
              patch.object(battle, "_drag_card") as drag):
            result = action.run(self.ctx, self.args)
            drag.assert_not_called()
            return result, action.victory_seen, [c.args[2:] for c in tap.call_args_list]

    def test_ocr_only_hud_probes_native_auto_then_handles_tactical_choice_once(self):
        frames = ["off"] * 3 + ["on", "choice", "choice", "on", "win"]
        self.assertEqual(self.replay_battle(frames), (True, True, [(126, 42), (640, 642)]))
        self.assertEqual(self.replay_battle(["on", "story"]), (True, False, []))
        self.assertEqual(self.replay_battle(["on", "defeat"]), (False, False, []))

    def test_missing_hud_or_unresolved_tactical_modal_never_means_success(self):
        # Native auto polls every 450 ms. Exhaust the full post-combat wait
        # without a result, and check that an earlier delayed victory is accepted.
        self.assertEqual(self.replay_battle(["on"] + ["blank"] * 40 + ["win"]), (False, False, []))
        self.assertEqual(self.replay_battle(["on"] + ["blank"] * 16 + ["win"]), (True, True, []))
        for missing, clicks in (("wrong", []), ("choice", [(640, 642)])):
            self.assertEqual(self.replay_battle(["on"] + [missing] * 16), (False, False, clicks))

    def test_training_records_resume_settlement_after_combat_only(self):
        self.assertEqual(self.replay_battle(["on", "records"]), (True, False, []))
        self.assertEqual(self.replay_battle(["records"] * 16), (False, False, []))
        self.assertEqual(self.replay_battle(["on"] + ["misplaced"] * 16), (False, False, []))
