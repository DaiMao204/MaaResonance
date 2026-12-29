"""第 33 包快速截图时，议价成功动画覆盖幅度与按钮。"""
from __future__ import annotations

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


ACTIONS = {
    "buy": (trade.ManualTwoCityBusinessApplyBuyHaggleAction, "砍价"),
    "sell": (trade.ManualTwoCityBusinessApplySellHaggleAction, "抬价"),
}


def reading(*texts, hit=False):
    entries = [{"text": t, "center_x": 1144, "center_y": 461, "h": 24} for t in texts]
    return hit, entries, list(texts)


class HaggleAnimationTests(unittest.TestCase):
    def run_action(self, side, ocr, target=20, *, budget=None, click_error=False):
        state = {"use_haggle_book": True, "haggle_book_budgets": {side: budget or {"used": 0}}}
        with ExitStack() as stack:
            for func, value in (
                ("_manual_two_city_state", state),
                ("_manual_two_city_active_leg", {"buy_city": "贡露城", "sell_city": "远星大桥"}),
                ("_manual_two_city_buy_bargain_percent", target),
                ("_manual_two_city_sell_raise_percent", target),
            ):
                stack.enter_context(patch.object(trade, func, return_value=value))
            stack.enter_context(patch.object(trade.time, "sleep"))
            stack.enter_context(patch.object(trade.time, "perf_counter", return_value=0))
            stack.enter_context(patch.object(trade, "_append_user_log"))
            stack.enter_context(patch.object(trade, "_manual_two_city_ocr_entries", side_effect=ocr))
            payload = stack.enter_context(patch.object(trade, "_json_payload"))
            cancel = stack.enter_context(patch.object(trade, "_manual_two_city_cancel_haggle_book_popup",
                                                     return_value=(True, ["取消"])))
            tap = stack.enter_context(patch.object(trade, "_manual_two_city_click"))
            if click_error:
                tap.side_effect = RuntimeError("receipt lost")
            ok = ACTIONS[side][0]().run(None, None)
        self.state = state
        return ok, payload.call_args.args[1], tap.call_count, cancel.call_count, state["haggle_book_budgets"][side]

    def test_success_overlay_stale_percent_and_hidden_button_never_tap(self):
        for side, (_, verb) in ACTIONS.items():
            with self.subTest(side=side):
                # 16:57:33–38. Center shows 0.0%>13.0%, right crop is
                # briefly empty and button OCR reads only a weak “国”.
                percentages = iter(["0%", None, "0%", "13.0%", "13.0%", "20%", "20%"])
                seen = []

                def ocr(context, name, *args, **kwargs):
                    seen.append(name)
                    if name.endswith("BeforeRead002"):
                        return reading("0.0%>13.0%", verb + "成功")
                    if name == "ManualTwoCityReadBuyHagglePercent":
                        value = next(percentages)
                        return reading(value) if value is not None else reading()
                    if name.endswith("Wait3Button"):
                        return False, [], ["国"]
                    if "Button" in name:
                        return reading(verb, "5.0%", "+8", hit=True)
                    return reading()

                ok, data, clicks, cancels, budget = self.run_action(side, ocr)
                self.assertTrue(ok, data)
                self.assertEqual((data["final_percent"], data["click_count"], clicks), (20, 2, 2))
                self.assertEqual((budget, cancels), ({"used": 0}, 0))
                self.assertTrue(any(name.endswith("Wait3Button") for name in seen))
                self.assertTrue(any(name.endswith("Wait4Button") for name in seen))

    def test_target_already_reached_during_overlay_does_not_request_book(self):
        for side, (_, verb) in ACTIONS.items():
            with self.subTest(side=side):
                percentages = iter(["0%", "13.0%", "13.0%"])

                def ocr(context, name, *args, **kwargs):
                    if name.endswith("BeforeRead002"):
                        return reading("0.0%>13.0%", verb + "成功")
                    if name == "ManualTwoCityReadBuyHagglePercent":
                        return reading(next(percentages))
                    if name.endswith("Button001"):
                        return reading(verb, hit=True)
                    if "Button" in name:
                        raise AssertionError("must not negotiate again")
                    return reading()

                ok, data, clicks, cancels, budget = self.run_action(side, ocr, target=13)
                self.assertTrue(ok, data)
                self.assertTrue(data["target_reached"])
                self.assertEqual((clicks, cancels, budget), (1, 0, {"used": 0}))

    def test_failed_haggle_allows_next_attempt_after_normal_view_returns(self):
        for side, (_, verb) in ACTIONS.items():
            with self.subTest(side=side):
                percentages = iter(["0%", "0%", "20%", "20%"])

                def ocr(context, name, *args, **kwargs):
                    if name.endswith("BeforeRead002"):
                        return reading(verb + "失败")
                    if name == "ManualTwoCityReadBuyHagglePercent":
                        return reading(next(percentages))
                    if "Button" in name:
                        return reading(verb, hit=True)
                    return reading()

                ok, data, clicks, _, budget = self.run_action(side, ocr)
                self.assertTrue(ok, data)
                self.assertEqual((data["click_count"], clicks, budget), (2, 2, {"used": 0}))

    def test_book_dialog_arriving_during_wait_is_not_confirmation_authority(self):
        for side in ACTIONS:
            with self.subTest(side=side):
                def ocr(context, name, *args, **kwargs):
                    if name.endswith("Wait1"):
                        return reading("是否使用再交涉请求书重新议价?", "10/1", "确认", hit=True)
                    return reading()

                ok, data, clicks, cancels, budget = self.run_action(side, ocr)
                self.assertTrue(ok, data)
                self.assertEqual((clicks, cancels, budget), (0, 1, {"used": 0}))

    def test_persistent_blank_or_overlay_has_a_hard_limit_and_keeps_reservation(self):
        for side in ACTIONS:
            for screen in ((), ("0.0%>13.0%",), ("抬价成功",)):
                with self.subTest(side=side, screen=screen):
                    seen = []

                    def ocr(context, name, *args, **kwargs):
                        if "BeforeRead" in name:
                            seen.append(name)
                        return reading(*screen)

                    ok, data, clicks, cancels, budget = self.run_action(
                        side, ocr, budget={"used": 0, "requested": 1})
                    self.assertFalse(ok)
                    self.assertIn("议价动画", data["error"])
                    self.assertEqual(len(seen), trade.HAGGLE_SETTLE_MAX_READS)
                    self.assertEqual((clicks, cancels, budget), (0, 0, {"used": 0, "requested": 1}))

    def test_post_input_unknown_result_stops_page_recovery(self):
        for side, (_, verb) in ACTIONS.items():
            with self.subTest(side=side):
                amounts = iter([("0%",)] + [("7", ".4%")] * trade.HAGGLE_SETTLE_MAX_READS)

                def ocr(context, name, *args, **kwargs):
                    if name == "ManualTwoCityReadBuyHagglePercent":
                        return reading(*next(amounts))
                    if "Button" in name:
                        return reading(verb, hit=True)
                    return reading()

                ok, _, clicks, cancels, _ = self.run_action(side, ocr)
                self.assertFalse(ok)
                self.assertEqual((clicks, cancels), (1, 0))
                self.assertTrue(self.state.get("market_replan_failed"))
                self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)

    def test_lost_click_receipt_never_retries_the_click(self):
        for side, (_, verb) in ACTIONS.items():
            with self.subTest(side=side):
                def ocr(context, name, *args, **kwargs):
                    if name == "ManualTwoCityReadBuyHagglePercent":
                        return reading("0%")
                    if "Button" in name:
                        return reading(verb, hit=True)
                    return reading()

                ok, _, clicks, cancels, budget = self.run_action(side, ocr, click_error=True)
                self.assertFalse(ok)
                self.assertEqual((clicks, cancels, budget), (1, 0, {"used": 0}))
                self.assertTrue(self.state.get("market_replan_failed"))


if __name__ == "__main__":
    unittest.main()
