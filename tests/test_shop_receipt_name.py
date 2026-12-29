"""Replay the #67 PC Fuming voucher receipt with both supported purchase proofs."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


RULE = "特殊武装改造特许"
SHELF = "寺殊武装改造特许"


class ShopReceiptNameTest(unittest.TestCase):
    def replay(self, *, popup=RULE, proof="reward", shelf=SHELF):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        args = SimpleNamespace(node_name="AutoShop", custom_action_param=dict(
            hq_enabled=False, chamber_enabled=False, fuming_items=f"{RULE}:日*1"))
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[197:214, 452:514] = (215, 115, 52)
        row = dict(name=shelf, remaining=3, period="daily", sold_out=False,
                   exchange_point=(1178, 463), button_visible=True, balance_texts={"purple_medal": "11.3k"},
                   costs=[dict(balance=11300, unit_cost=150, medal="purple_medal")])
        after = dict(row, remaining=2, balance_texts={"purple_medal": "11.1k"})
        snapshots, submitted, log = [], [], StringIO()

        def ocr(_ctx, _frame, tag, roi):
            if roi == shop.SHOP_POPUP_ROI:
                return [
                    dict(text="取消", box=[322, 519, 53, 31], score=.99),
                    dict(text="最少", box=[364, 366, 43, 24], score=.99),
                    dict(text=f"确认消耗以上素材兑换{popup}×1吗？", box=[421, 431, 425, 24], score=.99),
                    dict(text="150", box=[514, 284, 27, 20], score=.99),
                    dict(text="1/3", box=[617, 351, 47, 27], score=.99),
                    dict(text="最多", box=[872, 365, 40, 25], score=.99),
                    dict(text="确定", box=[957, 518, 51, 32], score=.99),
                ]
            if roi == shop.REWARD_POPUP_TITLE_ROI:
                return [dict(text="获得物品", score=.99)] if proof == "reward" else []
            return [after] if "AfterBuy" in tag and proof else [row]

        with (
            redirect_stdout(log),
            patch.object(shop, "open_drawer", return_value=(frame, [])),
            patch.object(shop, "read_drawer_uid", return_value="123456789"),
            patch.object(shop, "enter_mall_from_open_drawer", return_value=True),
            patch.object(shop, "select_mall_tab", return_value=(True, frame, [])),
            patch.object(shop, "return_to_lobby", return_value=True),
            patch.object(shop, "load_auto_shop_state", return_value={"accounts": {}}),
            patch.object(shop, "save_auto_shop_state", side_effect=lambda _, s: snapshots.append(
                deepcopy(s["accounts"]["123456789"]["fuming"]))),
            patch.object(shop, "safe_screencap", return_value=frame),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", return_value=True) as tap,
            patch.object(shop, "ocr_roi", side_effect=ocr),
            patch.object(shop, "parse_exchange_shop_rows", side_effect=lambda rows, *_a, **_kw: rows),
            patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
        ):
            result = shop.AutoShopRunAction()._run_from_lobby(context, args, submitted)
        self.assertEqual(result.success, bool(proof), log.getvalue())
        self.assertEqual(row["name"], shelf)
        self.assertEqual([c.args[-1] for c in tap.call_args_list], [(1178, 463), (982, 534)])
        return snapshots, submitted, log.getvalue()

    def test_exact_popup_after_reward_or_stock_change(self):
        for proof in ("reward", "stock"):
            with self.subTest(proof=proof):
                (saved, final), submitted, log = self.replay(proof=proof)
                receipt, = saved["receipts"]
                self.assertEqual((receipt["name"], receipt["shelf_name"], receipt["evidence"]), (RULE, SHELF, proof))
                self.assertEqual(final["summary"], f"{RULE}(daily)x1")
                self.assertEqual(submitted, [f"赴命商店 {RULE} × 1"])
                self.assertNotIn(SHELF, log)
                self.assertNotIn("123456789", log)
                self.assertIn("1234***89", log)
                self.assertIn(f"已保存购买回执 {RULE} × 1", log)
                self.assertIn(f"{RULE} × 1 标价 150 蓝带紫章，货架余额显示 11.3k → 11.1k", log)

    def test_fuzzy_popup_or_already_correct_shelf_preserves_original_receipt(self):
        for popup, shelf in ((RULE[1:], SHELF), (RULE, RULE)):
            with self.subTest(popup=popup):
                (_, final), submitted, log = self.replay(popup=popup, shelf=shelf)
                receipt, = final["receipts"]
                self.assertEqual(receipt["name"], shelf)
                self.assertNotIn("shelf_name", receipt)
                self.assertEqual(final["summary"], f"{shelf}(daily)x1")
                self.assertEqual(submitted, [f"赴命商店 {shelf} × 1"])
                self.assertIn(f"已保存购买回执 {shelf} × 1", log)

    def test_exact_popup_without_proof_cannot_relabel_or_create_receipt(self):
        snapshots, submitted, log = self.replay(proof=None)
        self.assertEqual(snapshots, [])
        self.assertEqual(submitted, [f"赴命商店 {SHELF} × 1"])
        self.assertNotIn(RULE, log)
