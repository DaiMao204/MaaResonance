"""Replay the interrupted shop opening in package 32, using the original OCR boxes."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.offline_agent import offline_agent_import
from maa_resonance.logic.planning import AccountSnapshot, PrisonRunReceipt, plan_prison
from maa_resonance.logic.planning.prison_auto_guards import parse_exchange_shop_top_bar

with offline_agent_import():
    from agent import prison_plan_action as action


BALANCE = 15_183_438_731
ANIMATING = {
    "tickets": [
        {"box": [876, 8, 28, 23], "score": .081568, "text": "O"},
        {"box": [1001, 10, 48, 19], "score": .998892, "text": "3400"},
    ],
    "coins": [
        {"box": [1114, 32, 46, 12], "score": .997883, "text": "41000"},
        {"box": [1144, 8, 108, 8], "score": .909547, "text": "5183243873"},
        {"box": [1159, 33, 53, 11], "score": .979634, "text": "/67000"},
    ],
}
STABLE = {
    "tickets": [{"box": [1000, 22, 49, 24], "score": .998523, "text": "3400"}],
    "coins": [
        {"box": [1092, 30, 12, 8], "score": .224987, "text": "1"},
        {"box": [1136, 25, 120, 18], "score": .999916, "text": "15183438731"},
    ],
}
TEN_DIGITS = {"box": [1144, 25, 108, 18], "score": .999, "text": "5183243873"}


class PrisonShopBalanceTest(unittest.TestCase):
    def setUp(self):
        self.ctx = Mock()
        self.ctx.run_recognition.side_effect = self.recognize
        self.capture = self.enterContext(patch.object(action, "safe_screencap", return_value=STABLE))
        self.enterContext(patch.object(action, "sleep_with_stop", return_value=True))

    @staticmethod
    def recognize(name, frame, nodes):
        roi = tuple(nodes[name]["roi"])
        if name.endswith("Tabs"):
            entries = [{"box": [902, 91, 75, 28], "score": .998826, "text": "研发配方"}] if frame else []
        elif roi == action.SHOP_WORK_TICKETS_ROI:
            entries = frame["tickets"]
        elif roi == action.SHOP_COINS_ROI:
            entries = frame["coins"]
        else:
            entries = []
        return SimpleNamespace(all_results=entries)

    def read(self, first, known=BALANCE):
        return action._read_exchange_shop_balances(
            self.ctx, first, "ShopTickets", "ShopCoins", known_coins=known,
        )[1]

    def test_animated_top_bar_must_not_replace_the_warehouse_and_drawer(self):
        self.assertEqual(parse_exchange_shop_top_bar(ANIMATING["tickets"], ANIMATING["coins"]), {})
        clipped = dict(ANIMATING["coins"][1], score=.99999)
        self.assertNotIn("coins", parse_exchange_shop_top_bar([], [clipped]))
        with (
            patch.object(action, "tap_point", return_value=True),
            patch.object(action, "poll_screen", return_value=(ANIMATING, True, False)),
            patch.object(action, "_back_to_prison_overview", return_value=True),
        ):
            shop, _ = action._scan_exchange_shop_overview(self.ctx, [], "PrisonPlan", known_coins=BALANCE)
        self.capture.assert_called_once()
        self.assertEqual(shop, {"coins": BALANCE, "work_tickets": 3400})
        body = next(call for call in self.ctx.run_recognition.call_args_list if call.args[0].endswith("ShopScanBody"))
        self.assertIs(body.args[1], STABLE)
        drawer = {"coins": BALANCE}
        warehouse = action.parse_warehouse_screen([
            {"box": [932, 25, 120, 20], "score": .999791, "text": "15183438731"},
            {"box": [1169, 22, 92, 24], "score": .987756, "text": "691423+"},
        ], [])
        snapshot = AccountSnapshot(uid="123456789")
        wallet, _ = action._merge_scanned_prison_and_wallet(
            snapshot, uid=snapshot.uid, top_data={}, grid_data={}, drawer_wallet=drawer, warehouse_data=warehouse,
            orders_scanned=False, scanned_orders=[], shop_data=shop,
        )
        self.assertEqual(wallet["coins"], BALANCE)
        with patch.object(action, "_return_prison_to_lobby", return_value=True):
            receipt = action._finish_prison_scan(
                self.ctx, "", drawer_wallet=drawer, fresh_assets=shop,
                report=plan_prison(snapshot), receipt=PrisonRunReceipt(mode="execute_safe_auto"), diag=Mock(),
            )
        self.assertIsNone(receipt.entry_coins_delta)

    def test_actual_ten_digits_are_never_padded_or_truncated(self):
        ten = dict(STABLE, coins=[TEN_DIGITS])
        self.assertEqual(self.read(ten, known=None)["coins"], 5_183_243_873)
        self.capture.assert_not_called()
        self.capture.return_value = ten
        self.assertEqual(self.read(ten)["coins"], 5_183_243_873)
        self.capture.assert_called_once()
        self.capture.return_value = STABLE
        self.assertEqual(self.read(ten)["coins"], BALANCE)

    def test_uncertain_shop_does_not_supply_a_balance_or_guess_from_previous(self):
        for entries in (
            [dict(TEN_DIGITS, score=.41)], [dict(TEN_DIGITS, score=None)],
            [dict(TEN_DIGITS, text="5.18b")], [TEN_DIGITS, STABLE["coins"][1]], [],
        ):
            with self.subTest(entries=entries):
                image = dict(STABLE, coins=entries)
                self.capture.return_value = image
                self.assertNotIn("coins", self.read(image))
        self.capture.return_value = {}
        self.assertNotIn("coins", self.read(dict(STABLE, coins=[TEN_DIGITS])))
        self.capture.return_value = ANIMATING
        self.assertEqual(self.read(ANIMATING), {})

    def test_same_frame_coin_and_ticket_deductions_are_needed_after_exchange(self):
        image, values = action._read_exchange_shop_balances(
            self.ctx, ANIMATING, "ShopPostTix_0", "ShopPostCoins_0",
            known_coins=BALANCE, known_tickets=3400,
        )
        self.assertIs(image, STABLE)
        self.assertEqual(values, {"coins": BALANCE, "work_tickets": 3400})
        self.capture.assert_called_once()
