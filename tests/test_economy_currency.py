"""Cross-device price and currency checks, including the package 69 counterexamples."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.planning.island_scanner import parse_island_invest_cards, parse_island_ops_coins
from maa_resonance.logic.planning.prison_auto_guards import (
    WAREHOUSE_MODAL_COIN_PATCH_ROI, parse_exchange_shop_item_rows, parse_exchange_shop_recipe_rows,
    parse_room_build_panel, parse_workshop_machine_upgrade_cost, warehouse_coin_unit_price,
)
from maa_resonance.logic.planning.prison_scanner import parse_warehouse_screen, warehouse_receipt_coins
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import island_plan_action as island, prison_plan_action as prison


def box(text, x, y, w=80, h=22, score=.99):
    return dict(text=str(text), box=[x, y, w, h], score=score)


def wallet(layout, coins):
    # PC windowExtra, MuMu wakeother and the older three-currency layout.
    if layout == "PC":
        return [box(coins, 947, 26, 104, 18), box("14880+", 1191, 25, 70, 21)]
    if layout == "MuMu":
        return [box(coins, 930, 25, 122, 20), box("0", 1076, 10, 46, 48, .06),
                box("14880", 1170, 25, 91, 21)]
    return [box(coins, 560, 24), box("14,880", 790, 24), box("7500", 990, 24, 70)]


class WarehouseCurrencyTests(unittest.TestCase):
    def test_layout_identical_before_and_after_payment(self):
        for layout in ("PC", "MuMu", "legacy"):
            for coins in ("0", "7500", "70,385,293", "15199446443"):
                entries = wallet(layout, coins)[::-1]
                expected = int(coins.replace(",", ""))
                self.assertEqual(parse_warehouse_screen(entries, [], exact_balances=True)["coins"], expected)
                self.assertEqual(warehouse_receipt_coins(entries), expected)
            for bad in ("15.2B", "31.6M", "12,34", "15K"):
                self.assertIsNone(warehouse_receipt_coins(wallet(layout, bad)))
            rows = wallet(layout, "70885293")
            self.assertIsNone(warehouse_receipt_coins([*rows, dict(rows[0], text="345")]))
            self.assertIsNone(warehouse_receipt_coins([dict(rows[0], score=.79), *rows[1:]]))
        legacy = wallet("legacy", "31.6M")
        self.assertEqual(parse_warehouse_screen(legacy, [])["coins"], 31_600_000)
        self.assertNotIn("coins", parse_warehouse_screen(legacy, [], exact_balances=True))
        for partial in (legacy[1:], legacy[::2], legacy[2:], [*legacy, box("1234", 1170, 25)]):
            self.assertIsNone(warehouse_receipt_coins(partial))
        labeled = [box("铁盟币", 521, 22, 63), box("７０，３８５，２９３", 588, 22, 120),
                   box("桦石 14,880", 780, 22, 115), box("工票 7,500", 980, 22, 120)]
        self.assertEqual(warehouse_receipt_coins(labeled), 70_385_293)
        self.assertIsNone(warehouse_receipt_coins(labeled[2:]))
        self.assertIsNone(warehouse_receipt_coins([*labeled, box("金币1234", 320, 25)]))

    def test_both_warehouses_debit_the_same_currency(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y, w, h = WAREHOUSE_MODAL_COIN_PATCH_ROI
        frame[y:y+h, x:x+w] = 245
        for layout in ("PC", "MuMu", "legacy", "mismatch"):
            with self.subTest(layout=layout):
                initial = 70_885_293
                state = prison._ExecState(initial, 7500, 14880, 30_000_000, warehouse_batch_cap=10)
                taps = []

                def read(_, frame, name, roi, **kw):
                    if "WhPostBalance" in name:
                        self.assertTrue(kw["include_score"])
                        if layout == "mismatch":
                            return wallet("legacy", 7654321)
                        if layout == "legacy" and "Retry" not in name:
                            return wallet(layout, initial)[2:]
                        return wallet(layout, initial - 500_000 * len(taps))
                    if "WhExecDock" in name:
                        return [box("仓库", 55, 600)]
                    if "WhChk" in name or "WhExitWhChk" in name:
                        return [box("原料仓库 0/400", 220, 130, 160), box("成品仓库 0/400", 640, 130, 160)]
                    if "WhModalTabs" in name or "WhReChk" in name:
                        return [box("10000", 486, 436, 64), box("剩余50次", 463, 497, 71)]
                    if "WhInitQty" in name or "WhPreQty" in name:
                        return [box("1/50" if "WhInitQty" in name else "50/50", 500, 350)]
                    return []

                def tap(_, name, pt):
                    if "WhConfirm" in name:
                        taps.append(name)
                    return True

                with patch.multiple(prison, is_stopping=lambda _: False, _back_to_prison_overview=lambda *_: True,
                                    safe_screencap=lambda *_: frame, sleep_with_stop=lambda *_: True,
                                    ocr_roi=read, tap_point=tap):
                    prison._exec_expand_warehouses_coins_only(SimpleNamespace(), state, "Warehouse")
                failed = layout == "mismatch"
                self.assertEqual(len(taps), 1 if failed else 2)
                self.assertEqual(state.live_coins, initial if failed else initial - 1_000_000)
                self.assertEqual(bool(state.interrupted_reason), failed)


class PaymentQuoteTests(unittest.TestCase):
    def test_investment_digit_is_not_an_icon_without_a_matching_quote(self):
        base = [box("获得20票价奖励", 1088, 508, 120), box("投资", 1145, 594, 40)]
        for digit in ("1", "１"):
            for score in (.2, .99):
                split = base + [box(digit, 1114, 640, 12, score=score), box("２０Ｋ", 1128, 640, 55)]
                for header in ([], [box("投资120000铁盟币", 1070, 467, 165)],
                               [box("投资20000铁盟币", 1070, 467, 165, score=.1)]):
                    card, = parse_island_invest_cards(split + header)
                    self.assertEqual((card["cost_coins"], card["tap_point"]), (0, None))
        # PC investment board, including a weak 8x5 coin-icon detection.
        card, = parse_island_invest_cards([box("投资60000铁盟币", 633, 466, 154),
            box("2", 670, 648, 8, 5, .076), box("60000", 695, 641, 56, 18), box("投资", 704, 595, 42)])
        self.assertEqual(card["cost_coins"], 60000)

    def test_distant_shop_decoration_is_not_a_price_sign(self):
        entries = [box("牛仔裤缝制法", 510, 202, 110), box("31.8M/180K", 700, 205, 60),
                   box("7.7k/1,800", 805, 205, 70)]
        recipe, = parse_exchange_shop_recipe_rows([*entries, box("-", 466, 205, 12)])
        self.assertEqual(recipe["coin_cost"], 180_000)
        self.assertFalse(parse_exchange_shop_recipe_rows([*entries, box("－", 770, 205, 12)]))

    def test_island_investment_rejects_partial_and_rounded_receipts(self):
        for amount, x, width in ((646996767, 1142, 117), (15224883990, 1118, 140)):
            full = box(f"{amount}+", x, 25, width)
            self.assertEqual(parse_island_ops_coins([full]), amount)
            for fragment in ("２", "，", "Ｋ"):
                self.assertIsNone(parse_island_ops_coins([full, box(fragment, x-18, 25, 14, score=.28)]))
        self.assertIsNone(parse_island_ops_coins([box("15.2M+", 1142, 25)]))

    def test_split_price_cannot_cross_island_reserve(self):
        for price, suffix, confirm in (
            ("600000", "", False), ("６００Ｋ", "", False), ("６００", "，０００", False),
            ("600", "０００", False), ("６", "００K", False), ("600", "Ｋ", False),
            ("600", "．0K", False), ("１２０Ｋ", "", True), ("120,000", "", True),
        ):
            with self.subTest(price=price, suffix=suffix):
                rows = [box("海岛扩建", 535, 130), box("是否确认解锁02号岛?", 531, 246),
                        box("需求：海岛LV6", 526, 310), box("15.2M／" + price, 450, 411, 95),
                        box("70K/6K", 725, 411)]
                if suffix:
                    rows.insert(0, box(suffix, 546, 411, 34, score=.22))
                buttons = [box("取消", 360, 545), box("确认", 900, 545)]
                taps = []
                with patch.multiple(
                    island, safe_screencap=lambda *_: object(), sleep_with_stop=lambda *_: True,
                    is_stopping=lambda _: False, _ensure_on_island_main=lambda *_: True,
                    dismiss_reward_popup_if_present=lambda *_: False,
                    tap_point=lambda _, name, pt: taps.append(name) or True,
                    ocr_roi=lambda _, f, name, roi, **kw: buttons if "ExpBtns" in name else rows,
                ):
                    island._scan_and_maybe_expand_island(
                        SimpleNamespace(), "Case", allow_execute=True, current_level=14,
                        live_coins=15_200_000, live_tickets=70_000, reserve_coins=15_000_000,
                        state=island._IslandExecState(),
                    )
                self.assertEqual(taps, ["CaseOpenExp", "CaseExpConfirm" if confirm else "CaseExpGuardCancel"])

    def test_adjacent_fragment_vetoes_prices_on_either_side(self):
        for suffix in ("０", "，０００", "Ｋ", "．５万", "，", "０１Ｋ"):
            with self.subTest(fragment=suffix):
                machine = parse_workshop_machine_upgrade_cost(
                    [box("１５Ｍ／１００", 941, 675, 58), box(suffix, 1007, 675, 20),
                     box("2,600/100", 1050, 675, 65)], [box("机器升级", 1145, 645)])
                self.assertIsNone(machine["required_coins"])
                build = parse_room_build_panel(
                    [box(suffix, 751, 529, 22), box("５０／１５Ｍ", 798, 529, 71),
                     box("500/2600", 895, 529, 90)], [box("建造", 980, 595)])
                self.assertIsNone(build["required_coins"])
                self.assertFalse(parse_exchange_shop_recipe_rows([
                    box("牛仔裤缝制法", 510, 202, 110), box("31.8M/180", 700, 205, 60),
                    box(suffix, 770, 205, 19), box("7.7k/1,800", 805, 205, 70)]))
                self.assertFalse(parse_exchange_shop_item_rows([
                    box("拉普拉斯协议", 480, 455, 110), box("200,000/180", 680, 460),
                    box(suffix, 770, 460, 19)]))
                self.assertIsNone(warehouse_coin_unit_price([box("10000", 486, 436), box(suffix, 574, 436, 19)]))
