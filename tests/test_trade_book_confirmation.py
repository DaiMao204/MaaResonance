"""Reproduce a dropped PC confirmation and prevent duplicate book consumption."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_book_exhaustion_regression import BookDialog
from tests.test_trade_runtime_fix import isolated_book_account, trade


def picker(owned=1547, selected=1, limit=10):
    # MuMu and PC use the shared 1280x720 viewport. Boxes mirror PC #88 at 21:11:29.
    return [
        {"text": text, "center_x": x, "center_y": y, "score": .98}
        for text, x, y in (("取消", 345, 535), ("是否使用进货采买书增加交易品库存？", 633, 447),
                           (f"拥有：{owned}", 639, 317), (f"{selected}/{limit}", 639, 371),
                           ("确认", 981, 535))
    ]


class Picker(BookDialog):
    def __init__(self, scenario):
        super().__init__(1547)
        self.scenario = scenario
        self.attempts = 0

    def ocr(self, context, name, expected, **kwargs):
        if self.overlay == "popup":
            entries = picker(self.owned, self.selected)
            if self.attempts == 1 and name.startswith("ManualTwoCityBookOverlayAfter"):
                if self.scenario == "weak":
                    entries[2]["score"] = .4
                elif self.scenario == "changed":
                    entries[2]["text"] = "拥有：1546"
                elif self.scenario == "limit":
                    entries[3]["text"] = "1/9"
                elif self.scenario == "other":
                    entries[1]["text"] = "确认购买？"
                elif self.scenario == "delayed":
                    self.owned -= self.selected
                    self.overlay = ""
                    return True, [], ["全部买入"]
            return expected != trade.BUY_PAGE_READY_TEXTS, entries, [e["text"] for e in entries]
        hit, entries, texts = super().ocr(context, name, expected, **kwargs)
        for entry in entries:
            entry["score"] = .99
        if self.attempts and self.scenario == "weak_menu" and self.overlay == "menu":
            entries[-1]["score"] = .3
        return hit, entries, texts

    def click_text(self, context, name, expected, **kwargs):
        if "确认" in expected:
            self.attempts += 1
            if self.attempts == 1 or self.scenario == "stuck":
                return True, expected
            if not kwargs.get("verified"):
                raise AssertionError("Retry must require one verified confirm button")
            if self.scenario == "no_debit":
                self.overlay = ""
                return True, expected
        return super().click_text(context, name, expected, **kwargs)

    def close(self, context, name):
        if "RetryReset" in name and self.scenario == "late_debit":
            self.owned -= self.selected
        return super().close(context, name)


class BookConfirmationTest(unittest.TestCase):
    def run_case(self, scenario, count=1):
        ui = Picker(scenario)
        state = {"completed_rounds": 0, "active_leg_index": 1}
        leg = {"buy_city": "阿妮塔战备工厂", "sell_city": "7号自由港", "restock": count}
        with ExitStack() as stack:
            isolated_book_account(stack, state, leg)
            for name, value in (("state", state), ("active_leg", leg), ("existing_cargo_limited_buy", False)):
                stack.enter_context(patch.object(trade, "_manual_two_city_" + name, return_value=value))
            for name, func in (("ocr_entries", ui.ocr), ("click", ui.click),
                               ("click_ocr_text", ui.click_text), ("close_buy_book_menu", ui.close)):
                stack.enter_context(patch.object(trade, "_manual_two_city_" + name, side_effect=func))
            stack.enter_context(patch.object(trade, "_append_user_log"))
            stack.enter_context(patch.object(trade, "_json_payload"))
            action = trade.ManualTwoCityBusinessUseBuyBooksAction()
            ok = action.run(None, None)
            attempts = ui.attempts
            self.assertEqual(action.run(None, None), ok)
            self.assertEqual(ui.attempts, attempts)
            if not ok:
                reason = state["terminal_reason"]
                argv = SimpleNamespace(custom_action_param={"target": "trade_page"})
                self.assertFalse(trade.ManualTwoCityBusinessRequestRecoveryAction().run(None, argv))
                self.assertNotIn("recovery_attempt_counts", state)
                argv.custom_action_param = {"terminal_status": "failed", "detail": "跑商入口失败"}
                self.assertTrue(trade.ManualTwoCityBusinessStageAction().run(None, argv))
                self.assertEqual(state["terminal_reason"], reason)
                self.assertIn("进货书", reason)
        return ok, ui, state["buy_books_current_usage"]

    def test_pc_reopens_menu_and_confirms_exactly_one_batch(self):
        for count in (1, 3):
            ok, ui, usage = self.run_case("miss", count)
            self.assertTrue(ok, usage)
            self.assertEqual(ui.attempts, 2)
            self.assertEqual(ui.confirmed, [count])
            self.assertEqual(usage["inventory_samples"], [1547, 1547])
            self.assertEqual(usage["used_batches"], [count])
            self.assertEqual(ui.owned, 1547 - count)
            self.assertNotIn("pending_confirmation", usage)

    def test_mumu_delayed_close_requires_no_extra_confirm(self):
        ok, ui, usage = self.run_case("delayed")
        self.assertTrue(ok, usage)
        self.assertEqual(ui.attempts, 1)
        self.assertEqual(usage["used"], 1)

    def test_inconclusive_or_changed_evidence_never_repeats_confirmation(self):
        for scenario in ("weak", "changed", "limit", "other", "late_debit", "weak_menu"):
            with self.subTest(scenario=scenario):
                ok, ui, usage = self.run_case(scenario)
                self.assertFalse(ok)
                self.assertEqual(ui.attempts, 1)
                self.assertEqual(usage["used"], 0)

    def test_no_third_attempt_or_unverified_success(self):
        for scenario in ("stuck", "no_debit"):
            ok, ui, usage = self.run_case(scenario)
            self.assertFalse(ok)
            self.assertEqual(ui.attempts, 2)
            self.assertEqual(usage["used"], 0)
            self.assertTrue(usage["pending_confirmation"]["retried"])
