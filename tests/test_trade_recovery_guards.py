"""Exercise the buy/sell and fatigue actions with synthetic Maa OCR and input receipts."""
from contextlib import ExitStack
from itertools import count
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_runtime_fix import trade


def controller(rows, fail_at=None, weak=()):
    ctl = Mock()
    ctl.post_screencap.return_value.wait.return_value = SimpleNamespace(succeeded=True, result=object())
    ctl.post_click.return_value.wait.side_effect = lambda: SimpleNamespace(succeeded=ctl.post_click.call_count != fail_at)

    def recognize(name, image, nodes):
        cfg = nodes[name]
        expected = cfg["expected"]
        patterns = [expected] if isinstance(expected, str) else expected
        results = [{"text": text, "box": [x-20, y-10, 40, 20], "score": 0.10 if text in weak else 0.95}
                   for text, x, y in rows(cfg.get("roi"), ctl.post_click.call_count)]
        filtered = [r for r in results if r["score"] >= 0.3 and any(re.search(p, r["text"]) for p in patterns)]
        return SimpleNamespace(hit=bool(filtered), all_results=results, filtered_results=filtered)

    return SimpleNamespace(tasker=SimpleNamespace(controller=ctl, stopping=False), run_recognition=recognize)


class TradeRecoveryGuardsTest(unittest.TestCase):
    def setUp(self):
        self.state = trade._manual_two_city_defaults()
        self.state.update(result={"start_raise_percent": 20, "start_bargain_percent": 20})
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.user_log = stack.enter_context(patch.object(trade, "_append_user_log"))
        stack.enter_context(patch.object(trade.time, "sleep"))
        self.payload = stack.enter_context(patch.object(trade, "_json_payload"))
        self.debit = stack.enter_context(patch.object(trade, "_fatigue_decrement_option_config_limit",
                                                       return_value={"updated": True}))

    def negotiate(self, phase, *, enabled, percent="0%", button="再交涉x1", dialog=None, fail_at=None, weak=()):
        self.state.update(trade_phase=phase, use_haggle_book=enabled)
        action = (trade.ManualTwoCityBusinessApplyBuyHaggleAction if phase == "buy"
                  else trade.ManualTwoCityBusinessApplySellHaggleAction)

        def rows(roi, clicks):
            if roi == trade.BUY_HAGGLE_PERCENT_ROI:
                value = percent(clicks) if callable(percent) else percent
                return [(value, 1012, 465)] if value else []
            if roi == trade.BUY_HAGGLE_BUTTON_ROI:
                label = button(clicks) if callable(button) else button
                if isinstance(label, list):
                    return label
                return [(label, 1161, 461), ("15.0%", 1177, 505)]
            if clicks == 1 and dialog:
                if roi == trade.BUY_HAGGLE_BOOK_POPUP_ROI:
                    return [(text, 655, 330) for text in dialog]
                if roi == trade.BUY_HAGGLE_BOOK_CONFIRM_ROI:
                    return [("确认", 960, 540)]
                if roi == trade.BUY_HAGGLE_BOOK_CANCEL_ROI:
                    return [("取消", 320, 540)]
            return []

        ctx = controller(rows, fail_at, weak)
        success = action().run(ctx, None)
        clicks = [c.args for c in ctx.tasker.controller.post_click.call_args_list]
        return success, clicks, self.payload.call_args.args[1]

    def test_unsuccessful_normal_haggle_then_retry_does_not_restart_trade(self):
        for phase, label in (("sell", "抬价"), ("buy", "砍价")):
            ok, clicks, data = self.negotiate(phase, enabled=False,
                                              button=lambda n: label if n == 0 else "再交涉x1")
            self.assertTrue(ok)
            self.assertEqual(clicks, [(1161, 461)])
            self.assertEqual(data["stop_reason"], "book_disabled")
            self.assertEqual(data["final_percent"], 0)

    def test_disabled_retry_continues_at_current_percent_without_a_click(self):
        for phase in ("buy", "sell"):
            for percent in ("0%", "18%"):
                ok, clicks, data = self.negotiate(phase, enabled=False, percent=percent)
                self.assertTrue(ok)
                self.assertEqual(clicks, [])
                self.assertEqual(data["stop_reason"], "book_disabled")
                self.assertEqual(data["final_percent"], float(percent[:-1]))

    def test_enabled_retry_verifies_dialog_and_never_repeats_before_settlement(self):
        dialog = ["是否使用再交涉请求书重新议价？", "3/1", "确认"]
        for phase in ("buy", "sell"):
            ok, clicks, data = self.negotiate(phase, enabled=True, dialog=dialog)
            self.assertTrue(ok)
            self.assertEqual(clicks, [(1161, 461), (960, 540)])
            self.assertEqual(data["haggle_books_used"], 1)
            self.assertEqual(data["stop_reason"], "book_limit_reached")
            self.assertEqual(self.negotiate(phase, enabled=True)[:2], (True, []))

    def test_direct_and_unacknowledged_retries_keep_their_budget(self):
        for fail_at in (None, 1):
            self.state.pop("haggle_book_budgets", None)
            ok, clicks, data = self.negotiate("sell", enabled=True, button="重新交涉×1", fail_at=fail_at)
            self.assertEqual(ok, fail_at is None)
            self.assertEqual(clicks, [(1161, 461)])
            self.assertEqual((data["haggle_books_reserved"], data["haggle_books_used"]), (1, 0))
            self.assertEqual(self.negotiate("sell", enabled=True)[:2], (True, []))

    def test_missing_screen_after_confirm_does_not_verify_book_use(self):
        for phase in ("buy", "sell"):
            ok, clicks, data = self.negotiate(
                phase, enabled=True, percent=lambda n: "5%" if n < 2 else "",
                dialog=["是否使用再交涉请求书", "3/1", "确认"],
            )
            self.assertFalse(ok)
            self.assertEqual(clicks, [(1161, 461), (960, 540)])
            self.assertEqual((data["haggle_books_reserved"], data["haggle_books_used"]), (1, 0))
            self.assertEqual(self.negotiate(phase, enabled=True)[:2], (True, []))

    def test_retry_needs_recognized_button_percent_and_single_book_quote(self):
        for changed in ({"percent": ""}, {"button": "再交涉x2"}, {"button": "未知"}):
            self.assertEqual(self.negotiate("buy", enabled=True, **changed)[:2], (False, []))
        for amount in ("0/1", "3/2", "未知", "桦石"):
            self.state.pop("haggle_book_budgets", None)
            ok, clicks, data = self.negotiate("buy", enabled=True, dialog=["再交涉请求书", amount, "确认"])
            self.assertTrue(ok)
            self.assertEqual(clicks, [(1161, 461), (320, 540)])
            self.assertEqual(data["haggle_books_used"], 0)
        self.state.pop("haggle_book_budgets", None)
        self.assertEqual(self.negotiate("buy", enabled=True, dialog=["购买", "确认"])[:2],
                         (False, [(1161, 461)]))

    def test_retry_requires_reliable_unambiguous_evidence_on_both_sides(self):
        dialog = ["是否使用再交涉请求书重新议价？", "3/1", "确认"]
        for phase in ("buy", "sell"):
            for weak in (["0%"], ["再交涉x1"], [dialog[0]], ["3/1"], ["确认"], dialog):
                with self.subTest(phase=phase, weak=weak):
                    self.state.pop("haggle_book_budgets", None)
                    _, clicks, result = self.negotiate(phase, enabled=True, dialog=dialog, weak=weak)
                    self.assertNotIn((960, 540), clicks)
                    self.assertEqual(result.get("haggle_books_used", 0), 0)
                    budget = self.state["haggle_book_budgets"][phase]
                    self.assertEqual(budget["used"], 0)
                    self.assertEqual(bool(budget.get("requested")), bool(clicks))
                    if clicks:
                        self.assertEqual(self.negotiate(phase, enabled=True)[:2], (True, []))
            for percent in ("x1", "1", "20/1", "1.5% 2%"):
                self.state.pop("haggle_book_budgets", None)
                self.assertEqual(self.negotiate(phase, enabled=True, percent=percent)[:2], (False, []))
            for amount, y, weak in (("x2", 461, []), ("x1", 501, []), ("x1", 461, ["x1"])):
                rows = [("再交涉", 1140, 461), (amount, 1210, y)]
                self.assertEqual(self.negotiate(phase, enabled=True, button=rows, weak=weak)[:2], (False, []))
            for conflicts in (["3/2", "10/1"], ["10/1", "3/2"], ["0/1", "3/1"], ["3/1 2/2"],
                              ["3/1", "2"], ["3/1", "消耗2本"]):
                self.state.pop("haggle_book_budgets", None)
                _, clicks, result = self.negotiate(phase, enabled=True, dialog=[dialog[0], *conflicts, "确认"],
                                                   weak=["3/2"])
                self.assertEqual(clicks, [(1161, 461), (320, 540)])
                self.assertEqual(result["haggle_books_used"], 0)
            self.state.pop("haggle_book_budgets", None)
            ok, clicks, result = self.negotiate(phase, enabled=True, percent="12.3％", dialog=dialog,
                                                  button=[("再交涉", 1140, 461), ("×1", 1210, 465)])
            self.assertTrue(ok)
            self.assertEqual(clicks, [(1140, 461), (960, 540)])
            self.assertEqual(result["haggle_books_used"], 1)

    def test_retry_rejects_trailing_digits_and_explicit_conflicting_prompt(self):
        for phase in ("buy", "sell"):
            for weak in ([], ["2"]):
                self.state.pop("haggle_book_budgets", None)
                button = [("再交涉", 1110, 462), ("x1", 1160, 462), ("2", 1200, 462)]
                self.assertEqual(self.negotiate(phase, enabled=True, button=button, weak=weak)[:2], (False, []))
                dialog = ["是否使用再交涉请求书重新议价？", "3/1", "2", "确认"]
                _, clicks, _ = self.negotiate(phase, enabled=True, dialog=dialog, weak=weak)
                self.assertNotIn((960, 540), clicks)
            for quantity in ("2", "两", "1"):
                self.state.pop("haggle_book_budgets", None)
                dialog = [f"是否使用{quantity}本再交涉请求书重新议价？", "3/1", "确认"]
                _, clicks, result = self.negotiate(phase, enabled=True, dialog=dialog)
                self.assertEqual((960, 540) in clicks, quantity == "1")
                self.assertEqual(result["haggle_books_used"], int(quantity == "1"))

    def recover(self, quote, *, button=True, after="755/920", fail_at=None, limit=1, weak=(), extra=""):
        self.state.clear()
        self.state.update(trade_phase="buy", use_fatigue_medicine=True, huashi_use_limit=limit,
                          run_mode="until_fatigue_exhausted", strength_recovery_required=100,
                          strength_recovery_last_status={"current": 905, "total": 920, "remaining": 15})

        def rows(roi, clicks):
            if roi == trade.FATIGUE_HUASHI_ROI:
                return [("桦石", 900, 613)]
            if clicks >= 2:
                return [(after, 1010, 32)] if after else []
            if roi:
                return [("每日限购8/8", 900, 410)]
            return ([(quote, 620, 353), ("桦石", 900, 613)] + ([("确认", 961, 510)] if button else [])
                    + ([(extra, 630, 358)] if extra else []))

        ctx = controller(rows, fail_at, weak)
        self.recovery_ok = trade.ManualTwoCityBusinessRecoverStrengthOnceAction().run(ctx, None)
        return [c.args for c in ctx.tasker.controller.post_click.call_args_list]

    def test_cargo_threshold_message_distinguishes_partial_and_full_loads(self):
        for capacity, used, label in ((1170, 1166, "剩余 4 格"), (1096, 1096, "载量已满"),
                                      (1170, 1164, ""), (1096, 970, "")):
            cargo = {"used": used, "capacity": capacity}
            self.assertEqual(trade._manual_two_city_cargo_load_full(cargo), bool(label))
            message = trade._manual_two_city_cargo_full_message(cargo)
            if not label:
                self.assertEqual(message, "")
            self.assertIn(label, message)
            if used < capacity:
                self.assertNotIn("载量已满", message)

    def test_fatigue_picker_or_incomplete_quote_cannot_authorize_payment(self):
        for text, button in (("请选择恢复疲劳值方式", False), ("请选择恢复疲劳值方式", True),
                             ("消耗桦石恢复疲劳", True), ("消耗50桦石恢复150点疲劳", False),
                             ("消耗0桦石消除150点疲劳", True)):
            self.assertEqual(self.recover(text, button=button), [(900, 613)])
            self.debit.assert_not_called()
            self.assertFalse(self.state["strength_recovery"]["used"])
            self.assertEqual(self.state["huashi_use_limit"], 1)
            # A failed action here routes through the pipeline's blind Back fallback.
            self.assertTrue(self.recovery_ok)
            self.assertTrue(trade.ManualTwoCityBusinessAfterStrengthRecoveryAction().run(None, None))
            pending = trade.ManualTwoCityBusinessStrengthStopPendingRecognition().analyze(None, None)
            self.assertTrue(pending.detail["ok"])
            self.assertEqual(pending.detail["phase"], "buy")
            self.assertTrue(trade.ManualTwoCityBusinessStopIfFatigueExhaustedAction().run(None, None))
            self.assertFalse(trade.ManualTwoCityBusinessDoneAction().run(None, None))

    def test_huashi_requires_confirm_receipt_and_observed_recovery(self):
        quote = "本次消耗50桦石，消除150点疲劳值"
        for case in ({"after": ""}, {"after": "905/920"}, {"after": "755/930"},
                     {"after": "899/920"}, {"fail_at": 2}):
            self.assertEqual(self.recover(quote, **case), [(900, 613), (961, 510)])
            self.assertEqual(self.state["huashi_use_limit"], 1)
            self.debit.assert_not_called()
            self.assertTrue(self.state["strength_recovery_stop_pending"])
            self.assertTrue(trade.ManualTwoCityBusinessStopIfFatigueExhaustedAction().run(None, None))
            self.assertFalse(trade.ManualTwoCityBusinessDoneAction().run(None, None))
            self.assertFalse(trade._manual_two_city_medicine_limit_state(self.state, "桦石", huashi=True)[0])
        self.assertNotIn((900, 613), self.recover(quote, limit=0))
        self.debit.assert_not_called()
        self.assertEqual(self.recover(quote), [(900, 613), (961, 510)])
        self.debit.assert_called_once()
        self.assertEqual(self.state["huashi_use_limit"], 0)
        self.assertEqual(self.state["strength_recovery"]["used"], {"桦石": 1})
        self.assertEqual(self.state["strength_recovery"]["huashi_total_cost"], 50)
        self.assertEqual(self.state["strength_recovery_last_status"]["remaining"], 165)

    def test_huashi_live_refill_sheet_needs_reliable_quote_and_one_bottom_button(self):
        # PC and MuMu can return the tick separately or joined to 补充.
        quote = "消耗60桦石，消除150点疲劳值，今日还能"
        sheet = [("取消", 349, 584), ("当前疲劳值", 496, 417), ("852", 495, 389),
                 ("桦石", 533, 241), (quote, 699, 276), ("消除8次", 547, 295),
                 ("请选择补充次数", 639, 155), ("补充后疲劳值", 783, 417),
                 ("702", 782, 390), ("持有数量：7090", 818, 241)]
        button = ("补充", 982, 582)
        for buttons, weak, accepted in (
            ([("√", 927, 586), button], [], True),
            ([("√ 补充", 959, 585)], [], True),
            ([button], ["补充"], False), ([button], [quote], False),
            ([button, ("确定", 961, 510)], [], False),
            ([("补充", 983, 418)], [], False), ([("可补充", 982, 582)], [], False),
            ([button, ("消耗90桦石", 690, 290)], ["消耗90桦石"], False),
        ):
            with self.subTest(buttons=buttons, weak=weak):
                self.prepare_recovery(strength_recovery_last_status={"current": 853, "total": 920, "remaining": 67})

                def rows(roi, clicks):
                    if clicks >= 2:
                        return [("702/920", 1010, 32)]
                    if clicks == 1:
                        return sheet + buttons
                    if roi == trade.FATIGUE_HUASHI_ROI:
                        return [("桦石", 900, 613)]
                    return [("每日限购8/8", 900, 410)]

                clicks = self.run_recovery(controller(rows, weak=weak))
                self.assertEqual(clicks, [(900, 613)] + ([buttons[-1][1:]] if accepted else []))
                self.assertEqual(self.debit.call_count, int(accepted))
                if accepted:
                    self.assertEqual(self.state["strength_recovery"]["huashi_total_cost"], 60)
                    self.assertEqual(self.state["strength_recovery_last_status"]["remaining"], 218)

    def test_huashi_exhausted_uses_only_visible_cancel_button(self):
        for prompt in ("购买次数不足", "今日还能消除0次"):
            for cancel, expected in (([("取消", 349, 584)], [(349, 584)]), ([], [])):
                def rows(roi, clicks):
                    if clicks:
                        return [(prompt, 653, 260), ("补充", 980, 582)] + cancel
                    if roi == trade.FATIGUE_HUASHI_ROI:
                        return [("桦石", 900, 613)]
                    return [("每日限购8/8", 900, 410)]

                self.prepare_recovery()
                ctx = controller(rows)
                result = trade._manual_two_city_try_huashi_recovery(ctx, self.state, phase="buy")
                self.assertFalse(result["used"])
                clicks = [call.args for call in ctx.tasker.controller.post_click.call_args_list]
                self.assertEqual(clicks, [(900, 613)] + expected)
                self.debit.assert_not_called()

    def test_medicine_preview_rebases_one_natural_tick_only_with_consistent_receipt(self):
        def rows(roi, clicks):
            if roi == trade.FATIGUE_MEDICINE_POPUP_ROI:
                if not clicks:
                    return [("提神棒棒糖", 638, 315)]
                return [("当前疲劳值", 496, 416), ("补充后疲劳值", 782, 417),
                        ("持有数量3", 815, 242), ("补充", 1000, 585), ("1", 650, 479),
                        (str(before), 496, 388), (str(projected), 782, 391)]
            if roi in trade.FATIGUE_MEDICINE_COUNT_ROIS["提神棒棒糖"]:
                return [("3", 710, 267)]
            return [(after, 1010, 32)] if clicks >= 2 else []

        for before, projected, after, count, paid in (
            (904, 844, "844/920", 2, True), (904, 844, "845/920", 2, False),
            (904, 844, "844/930", 2, False), (904, 844, "843/920", 2, False),
            (904, 845, "845/920", 1, False), (903, 843, "843/920", 1, False),
            (906, 846, "846/920", 1, False),
        ):
            with self.subTest(before=before, projected=projected, after=after):
                self.prepare_recovery(lollipop_use_limit=1, strength_recovery_required=60)
                self.assertEqual(len(self.run_recovery(controller(rows))), count)
                self.assertEqual(self.debit.call_count, int(paid))

    def test_huashi_quote_button_and_post_status_are_verified_individually(self):
        quote = "本次消耗50桦石，消除150点疲劳值"
        for weak in (quote, "确认", "755/920"):
            clicks = self.recover(quote, weak=[weak])
            self.assertEqual(len(clicks), 2 if weak == "755/920" else 1)
            self.assertTrue(self.state["strength_recovery_stop_pending"])
            self.assertFalse(self.state["strength_recovery"]["used"])
            self.assertEqual(self.state["huashi_use_limit"], 1)
            self.debit.assert_not_called()
        self.assertEqual(len(self.recover(quote, after="755/920与905/920")), 2)
        self.assertTrue(self.state["strength_recovery_stop_pending"])
        self.debit.assert_not_called()
        for extra in ("本次消耗500桦石", "支付100个桦石", "消除50点疲劳值"):
            self.assertEqual(self.recover(quote, weak=[extra], extra=extra), [(900, 613)])
            self.assertTrue(self.state["strength_recovery_stop_pending"])
            self.debit.assert_not_called()

    def test_transfer_recovery_rejects_weak_or_conflicting_initial_status(self):
        self.state.update(initial_transfer_pending=True, initial_transfer_source_city="甲",
                          initial_transfer_destination_city="乙", initial_transfer_required_fatigue=100,
                          use_fatigue_medicine=True, huashi_use_limit=1)
        action = trade.ManualTwoCityBusinessInitialTransferStrengthCheckAction()
        for values, allowed in (([("905/920", 0.1)], False), ([("905/920", 0.98), ("805/920", 0.1)], False),
                                ([("905/920", 0.98)], True)):
            entries = [{"text": text, "score": score, "box": [980, 10, 90, 40]} for text, score in values]
            argv = SimpleNamespace(reco_detail=SimpleNamespace(all_results=entries))
            self.assertEqual(action.run(None, argv), allowed)
            self.assertEqual(self.state["initial_transfer_needs_recovery"], allowed)

    def prepare_recovery(self, **options):
        self.state.clear()
        self.state.update(trade_phase="buy", use_fatigue_medicine=True, huashi_use_limit=1,
                          run_mode="until_fatigue_exhausted", strength_recovery_required=100,
                          strength_recovery_last_status={"current": 905, "total": 920, "remaining": 15})
        self.state.update(options)
        self.debit.reset_mock()

    def run_recovery(self, ctx, *, exhausted=False):
        action = trade.ManualTwoCityBusinessRecoverStrengthOnceAction()
        self.assertTrue(action.run(ctx, None))
        if self.state.get("strength_recovery_stop_pending"):
            sent = ctx.tasker.controller.post_click.call_count
            self.assertTrue(action.run(ctx, None))
            self.assertEqual(ctx.tasker.controller.post_click.call_count, sent)
            self.assertTrue(trade.ManualTwoCityBusinessAfterStrengthRecoveryAction().run(None, None))
            self.assertTrue(trade.ManualTwoCityBusinessStopIfFatigueExhaustedAction().run(None, None))
            self.assertEqual(trade.ManualTwoCityBusinessDoneAction().run(None, None), exhausted)
        return [c.args for c in ctx.tasker.controller.post_click.call_args_list]

    def test_missing_or_stale_bento_status_must_refresh_before_more_spending(self):
        def rows(roi, clicks):
            screens = [
                [("前往便当柜", 1090, 572)],
                [("全部使用", 990, 418)],
                [("疲劳值已消除", 630, 412)],
                [("全部使用", 990, 418), (bento, 1012, 32)],
                [("请选择恢复疲劳值方式", 630, 104), ("桦石", 902, 588),
                 ("每日限购8/8", 900, 420), (picker, 1012, 32)],
                [("本次消耗50桦石，消除150点疲劳值", 603, 310), ("确认", 955, 507)],
                [("725/920", 1012, 32)],
            ]
            return [(t, x, y) for t, x, y in screens[clicks] if t and
                    (not roi or (roi[0] <= x <= roi[0]+roi[2] and roi[1] <= y <= roi[1]+roi[3]))]

        for bento, picker in (("755/920", ""), ("", "755/920"), ("905/920", "755/920"), ("875/920", "755/920")):
            self.prepare_recovery(use_bento=True)
            self.assertNotIn((902, 588), self.run_recovery(controller(rows)))
            self.assertEqual(self.state["strength_recovery"]["used"], {"便当": 1})
            self.assertEqual(self.state["strength_recovery_last_status"]["remaining"], 165)
            self.assertEqual(self.state["huashi_use_limit"], 1)
        for bento, picker in (("", ""), ("", "905/920"), ("", "755/930"), ("875/920", ""), ("875/920", "890/920")):
            self.prepare_recovery(use_bento=True)
            self.assertNotIn((902, 588), self.run_recovery(controller(rows)))
            self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
            self.assertIsNone(self.state["strength_recovery_last_status"])
            self.debit.assert_not_called()
        bento, picker = "", "875/920"
        self.prepare_recovery(use_bento=True)
        self.assertIn((955, 507), self.run_recovery(controller(rows)))
        self.assertEqual(self.state["strength_recovery"]["used"], {"便当": 1, "桦石": 1})
        self.assertEqual(self.state["strength_recovery_last_status"]["current"], 725)

    def test_medicine_reserves_until_receipt_and_never_escalates_to_huashi_on_failure(self):
        def rows(roi, clicks):
            if roi == trade.FATIGUE_MEDICINE_POPUP_ROI:
                if not clicks:
                    return [("提神棒棒糖", 638, 315)]
                return ([("当前疲劳值", 655, 209), ("持有数量3", 654, 251), ("补充", 1000, 585),
                         ("提神棒棒糖", 640, 286)]
                        + ([(str(selected), 650, 479)] if clicks > 1 else [(s, 650, 479) for s in initial]))
            if roi in trade.FATIGUE_MEDICINE_COUNT_ROIS["提神棒棒糖"]:
                return [("3", 710, 267)]
            if roi == trade.FATIGUE_HUASHI_ROI:
                return [("桦石", 900, 613)]
            return [(after, 1010, 32)] if clicks >= 2 and after else []

        selected = 1
        after = "845/920"
        for initial in ([], ["2"], ["1", "2"]):
            self.prepare_recovery(lollipop_use_limit=1, strength_recovery_required=60)
            self.assertNotIn((1000, 585), self.run_recovery(controller(rows, weak=["2"])))
            self.debit.assert_not_called()
        initial = ["1"]
        for after, weak, fail_at in (("", [], None), ("905/920", [], None), ("845/930", [], None),
                                     ("844/920", [], None), ("845/920", ["845/920"], None),
                                     ("845/920", [], 2), ("845/920", ["补充"], None)):
            self.prepare_recovery(lollipop_use_limit=1, strength_recovery_required=60)
            clicks = self.run_recovery(controller(rows, fail_at, weak))
            self.assertNotIn((900, 613), clicks)
            self.assertEqual(len(clicks), 1 if weak == ["补充"] else 2)
            self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
            self.assertEqual(self.state["lollipop_use_limit"], 1)
            self.assertFalse(self.state["strength_recovery"]["used"])
            self.debit.assert_not_called()
        for selected, after, required in ((1, "845/920", 60), (2, "785/920", 100)):
            self.prepare_recovery(lollipop_use_limit=selected, strength_recovery_required=required)
            self.assertIn((1000, 585), self.run_recovery(controller(rows)))
            self.assertEqual(self.state["strength_recovery"]["used"], {"提神棒棒糖": selected})
            self.assertEqual(self.state["lollipop_use_limit"], 0)
            self.assertEqual(self.state["strength_recovery_last_status"]["current"], int(after[:3]))
            self.assertFalse(self.state["strength_recovery"]["pending"])
            self.assertEqual(self.debit.call_args.args, ("提神棒棒糖", "medicine", selected))
        self.prepare_recovery(lollipop_use_limit=2)
        selected = 3
        self.assertNotIn((1000, 585), self.run_recovery(controller(rows)))
        self.debit.assert_not_called()

    def test_wrong_medicine_or_insufficient_budget_never_confirms(self):
        def rows(roi, clicks):
            if roi == trade.FATIGUE_MEDICINE_POPUP_ROI:
                if not clicks:
                    return [("提神棒棒糖", 638, 315)]
                label = changed if changed and clicks > 1 else description
                return [("当前疲劳值", 655, 209), (f"持有数量{inventory}", 654, 251), ("补充", 1000, 585),
                        (str(clicks), 650, 479), (label, 640, 286)] + extra
            if roi in trade.FATIGUE_MEDICINE_COUNT_ROIS["提神棒棒糖"]:
                return [(card, 710, 267)] if card else []
            if roi in trade.FATIGUE_MEDICINE_COUNT_ROIS["提神口香糖"]:
                return [("1", 948, 292)]
            return [("845/920", 1010, 32)] if clicks >= 2 else []

        correct = "提神棒棒糖，消除60点疲劳值"
        wrong = "提神口香糖，消除100点疲劳值"
        for description, extra, changed in (
            (wrong, [], ""), ("仙人掌提神跳糖，消除900点疲劳值", [], ""),
            ("提神棒棒糖，消除100点疲劳值", [], ""), ("", [], ""),
            (correct, [("805", 782, 382)], ""), (correct, [(wrong, 550, 292)], ""),
            (correct, [], wrong),
        ):
            with self.subTest(description=description, extra=extra, changed=changed):
                card, inventory = "3", 3
                self.prepare_recovery(lollipop_use_limit=2, huashi_use_limit=0,
                                      strength_recovery_required=100 if changed else 60)
                clicks = self.run_recovery(controller(rows, weak=[wrong] if extra else []))
                self.assertNotIn((1000, 585), clicks)
                self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
                self.debit.assert_not_called()

        description, changed, extra, inventory = correct, "", [], 1
        for card in ("", "2"):
            for gum in (0, 1):
                with self.subTest(card=card, gum=gum):
                    self.prepare_recovery(lollipop_use_limit=2, huashi_use_limit=0, gum_use_limit=gum)
                    ctx = controller(rows)
                    self.assertTrue(trade.ManualTwoCityBusinessRecoverStrengthOnceAction().run(ctx, None))
                    clicks = [call.args for call in ctx.tasker.controller.post_click.call_args_list]
                    self.assertEqual((1000, 585) in clicks, bool(gum))
                    self.assertEqual(self.debit.call_count, gum)
                    if not gum:
                        self.assertEqual(self.state["strength_recovery_stop_reason"], "actual_budget_insufficient")

    def test_huashi_missing_or_failed_entry_is_not_exhaustion_after_reentry(self):
        for failed in (None, 1):
            def rows(roi, _clicks):
                if roi == trade.FATIGUE_HUASHI_ROI:
                    return [("桦石", 900, 613)] if failed else []
                return [("每日限购8/8", 900, 410)]
            self.prepare_recovery(huashi_use_limit=1)
            ctx = controller(rows, fail_at=failed)
            self.assertTrue(trade.ManualTwoCityBusinessRecoverStrengthOnceAction().run(ctx, None))
            self.assertTrue(trade.ManualTwoCityBusinessStrengthRecoveryResumeAction().run(ctx, None))
            self.assertTrue(trade.ManualTwoCityBusinessShouldRecoverStrengthAction().run(ctx, None))
            self.assertTrue(trade.ManualTwoCityBusinessStopIfFatigueExhaustedAction().run(ctx, None))
            self.assertFalse(trade.ManualTwoCityBusinessDoneAction().run(ctx, None))
            self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
            self.debit.assert_not_called()

    def test_empty_medicine_popup_invalidates_picker_budget_before_huashi(self):
        # A 135-point leg plus the 50-point safety buffer needs 185. Only 15
        # remain, so an empty lollipop inventory makes one 150 refill useless.
        def rows(roi, clicks):
            if clicks == 0:
                if roi in trade.FATIGUE_MEDICINE_COUNT_ROIS["提神棒棒糖"]:
                    return [(card, 710, 267)] if card else []
                if roi == trade.FATIGUE_MEDICINE_POPUP_ROI:
                    return [("提神棒棒糖", 638, 315)]
                if roi == [790, 385, 230, 90]:
                    return [("每日限购8/8", 900, 410)]
                return [("905/920", 1010, 32)]
            if clicks == 1:
                return [("持有数量0", 654, 251), ("库存不足", 640, 286)]
            if clicks == 2:
                return [("桦石", 900, 613)]
            if clicks == 3:
                return [("消耗60桦石，消除150点疲劳值", 620, 353), ("补充", 982, 582)]
            return [("755/920", 1010, 32)]

        for mode in ("one_round", "until_fatigue_exhausted"):
            for card in ("1", ""):
                for tired in (135, 115):
                    with self.subTest(mode=mode, card=card, tired=tired):
                        self.prepare_recovery(lollipop_use_limit=1, run_mode=mode, strength_recovery_required=None,
                                              result={"summary": {"legs": [{"tired": tired}]}})
                        ctx = controller(rows)
                        self.assertTrue(trade.ManualTwoCityBusinessShouldRecoverStrengthAction().run(ctx, None))
                        self.assertEqual(self.state["strength_recovery_required"], tired + 50)
                        clicks = self.run_recovery(ctx, exhausted=mode == "until_fatigue_exhausted" and tired == 135)
                        self.assertEqual(clicks[:2], [(638, 315), trade.FATIGUE_MEDICINE_CANCEL_TARGET])
                        if tired == 115:
                            self.assertEqual(clicks[2:], [(900, 613), (982, 582)])
                            self.assertEqual(self.state["huashi_use_limit"], 0)
                            self.assertEqual(self.debit.call_count, 1)
                        else:
                            self.assertEqual(len(clicks), 2)
                            self.assertEqual(self.state["huashi_use_limit"], 1)
                            self.assertEqual(self.state["strength_recovery_stop_reason"], "actual_budget_insufficient")
                            self.assertEqual(self.state["terminal_status"], "failed" if mode == "one_round"
                                             else trade.MANUAL_TWO_CITY_TERMINAL_FATIGUE_EXHAUSTED)
                            self.debit.assert_not_called()

    def test_huashi_needs_consistent_daily_quota_and_enough_remaining_uses(self):
        def rows(roi, clicks):
            if not clicks:
                if roi == [790, 385, 230, 90]:
                    return [(text, 900, 410) for text in picker]
                if roi == trade.FATIGUE_HUASHI_ROI:
                    return [("桦石", 900, 613)]
                return []
            if clicks == 1:
                return ([("消耗60桦石，消除150点疲劳值", 620, 353), ("补充", 982, 582)]
                        + [(text, 620, 374) for text in popup])
            return [("755/920", 1010, 32)]

        two = ["每日限购2/8"]
        one = ["今日还能消除1次"]
        for picker, popup, weak, required, used, limit, expected in (
            ([], one, [], 185, 0, 2, "actual_budget_insufficient"),
            ([], one, [], 166, 0, 2, "actual_budget_insufficient"),
            ([], one, [], 165, 0, 2, "paid"),
            ([], ["今日还能", "消除2次"], [], 185, 1, 2, "paid"),
            (two, [], [], 185, 1, 2, "paid"),
            (two, one, [], 165, 0, 2, "huashi_unverified"),
            (two, one + ["今日还能消除2次"], one, 165, 0, 2, "huashi_unverified"),
            (two + ["限购1/8"], [], [], 165, 0, 2, "huashi_unverified"),
            ([], [], [], 165, 0, 2, "huashi_unverified"),
            ([], ["今日还能消除9次"], [], 165, 0, 2, "huashi_unverified"),
            ([], one, one, 165, 0, 2, "huashi_unverified"),
            (two, [], [], 185, 7, -1, "configured_budget_insufficient"),
            (two, [], [], 165, 7, -1, "paid"),
        ):
            with self.subTest(picker=picker, popup=popup, weak=weak, required=required, used=used, limit=limit):
                self.prepare_recovery(run_mode="one_round", strength_recovery_required=required, huashi_use_limit=limit,
                                      strength_recovery={"used": {"桦石": used}})
                ctx = controller(rows, weak=weak)
                clicks = self.run_recovery(ctx)
                paid = expected == "paid"
                self.assertEqual(clicks.count((982, 582)), int(paid))
                self.assertEqual(self.debit.call_count, int(paid))
                self.assertEqual(self.state["huashi_use_limit"], limit - int(paid) if limit > 0 else limit)
                self.assertEqual(self.state["strength_recovery"]["used"]["桦石"], used + int(paid))
                if not paid:
                    self.assertEqual(self.state["strength_recovery_stop_reason"], expected)
                elif required == 165:
                    self.assertTrue(trade.ManualTwoCityBusinessRecoverStrengthOnceAction().run(ctx, None))
                    self.assertEqual(ctx.tasker.controller.post_click.call_count, len(clicks))
                    self.assertEqual(self.debit.call_count, 1)

    def drink_steps(self, screens, weak=()):
        self.state.update(trade_phase="buy", drink_info_observed={"remaining": 6, "total": 6},
                          drink_used_count=0, drink_unavailable=False, auto_drink=True)

        def rows(roi, clicks):
            page = screens[min(clicks, len(screens) - 1)]
            if not roi:
                return page
            x, y, w, h = roi
            return [row for row in page if x <= row[1] <= x+w and y <= row[2] <= y+h]

        ctx = controller(rows, weak=weak)
        with patch.object(trade.time, "monotonic", side_effect=count()):
            trade.ManualTwoCityBusinessDrinkUntilCostAction().run(ctx, None)
        return [c.args for c in ctx.tasker.controller.post_click.call_args_list]

    def test_drink_free_selection_rejects_cost_unknown_stale_and_repeated_popups(self):
        free = [("银枝气泡水", 840, 419), ("本次免费！", 1068, 422)]
        for prompt, label in (("是否消耗银枝", "确认"), ("是否花费10银枝？", "确认"),
                              ("是否消耗100桦石购买？", "确认"), ("未知提示", "确认"),
                              ("本次免费", "不确定")):
            dialog = [(prompt, 645, 313), ("取消", 320, 503), (label, 982, 506)]
            self.assertEqual(self.drink_steps([free, dialog]), [(1068, 422), (320, 503)])
            self.assertEqual(self.state["drink_used_count"], 0)
        positive = [("本次免费", 645, 313), ("取消", 320, 503), ("确认", 982, 506)]
        self.assertEqual(self.drink_steps([free, positive]), [(1068, 422), (982, 506)])
        self.assertEqual(self.state["drink_used_count"], 0)
        self.assertEqual(self.drink_steps([positive]), [(320, 503)])
        self.assertEqual(self.drink_steps([free], weak=["本次免费！"]), [])
        self.assertEqual(self.drink_steps([free + [("500", 1050, 420)]]), [])

    def test_drink_real_free_to_paid_transition_preserves_buff_warning_and_skip(self):
        # MuMu had 6 material-free servings but the action changed to a price
        # after two cups. A buff replacement warning is distinct from payment.
        free = [("银枝气泡水", 840, 419), ("本次免费！", 1068, 422)]
        skip = [("SKIP", 1210, 45)]
        repeat = [("取消", 349, 504), ("还没有到失效时间，还要再喝一杯吗？", 640, 200),
                  ("当前生效：亚莉奈的心意", 610, 291), ("再喝一杯", 997, 501)]
        screens = [
            [("FATIGUE", 156, 70), ("前往休息区", 1112, 343), ("桦石", 850, 425), ("银枝", 850, 246)],
            [("休息区", 990, 176), ("喝一杯", 1162, 325)], free, skip,
            [("交易所抬价成功率+10%（剩余30分钟）", 640, 330), ("亚莉奈的心意", 620, 390)],
            free, repeat, skip, [("疲劳值已消除50点", 609, 390)],
            [("银枝气泡水", 840, 419), ("500", 1078, 422)],
        ]
        self.assertEqual(self.drink_steps(screens), [
            (1112, 343), (1162, 325), (1068, 422), (1210, 45), (640, 500),
            (1068, 422), (997, 501), (1210, 45), (640, 500),
        ])
        self.assertEqual(self.state["drink_used_count"], 2)
        self.assertTrue(self.state["drink_unavailable"])
        self.assertEqual(self.drink_steps([free, repeat]), [(1068, 422), (997, 501)])
        self.assertEqual(self.state["drink_used_count"], 0)

    def test_sell_precheck_uses_remaining_legs_for_both_origins_cleanup_and_resume(self):
        legs = [{"buy_city": "武林源", "sell_city": "岚心城", "tired": 81},
                {"buy_city": "岚心城", "sell_city": "武林源", "tired": 62}]
        self.state.update(result={"summary": {"legs": legs}}, trade_phase="sell", run_mode="one_round")
        required = trade._manual_two_city_required_fatigue_for_strength_check
        for first in (0, 1):
            second = 1 - first
            self.state.update(active_leg_index=first, round_legs_completed=0)
            self.assertEqual(trade._manual_two_city_next_leg_after_current(), (second, legs[second]))
            self.assertEqual(required(self.state, phase="sell"), legs[second]["tired"] + 50)
            self.state.update(active_leg_index=second, round_legs_completed=1)
            self.assertEqual(trade._manual_two_city_next_leg_after_current(), (-1, {}))
            self.assertEqual(required(self.state, phase="sell"), 0)
            ctx = controller(lambda *_: [])
            self.assertFalse(trade.ManualTwoCityBusinessShouldRecoverStrengthAction().run(ctx, None))
            ctx.tasker.controller.post_screencap.assert_not_called()
            self.assertFalse(self.state.get("strength_recovery_stop_pending"))
            self.state.update(pre_buy_cleanup=True)
            self.assertEqual(required(self.state, phase="sell"), legs[second]["tired"] + 50)
            self.state.update(pre_buy_cleanup=False, run_mode="until_fatigue_exhausted")
            self.assertEqual(required(self.state, phase="sell"), legs[first]["tired"] + 50)
            self.state.update(run_mode="one_round")
        self.state.pop("round_legs_completed")
        for index, wanted in ((0, 112), (1, 0)):
            self.state["active_leg_index"] = index
            self.assertEqual(required(self.state, phase="sell"), wanted)

    def test_picker_replays_right_aligned_inventory_and_mixed_size_fatigue(self):
        # Reproduce the digit bounds and native OCR results of the 1280x720
        # picker, including detector loss of "0/" and a 5-digit stock count.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[289:308, 727:734] = 255
        frame[289:308, 952:974] = 255
        frame[546:565, 670:735] = 255
        evidence = {
            (120, 579, 175, 52): "0/904",
            (721, 284, 24, 30): "1",
            (658, 282, 84, 34): "上",
            (946, 284, 39, 30): "91",
            (898, 282, 84, 34): "91",
            (664, 541, 81, 30): "69993",
            (658, 539, 84, 34): "69993",
        }
        def rows(roi, _clicks):
            if tuple(roi) in evidence:
                return [(evidence[tuple(roi)], roi[0]+10, roi[1]+10)]
            if roi == [790, 385, 230, 90]:
                return [("每日限购8/8", 856, 450)]
            if roi == [20, 480, 430, 220]:
                return [("1904", 180, 610)]
            return []

        ctx = controller(rows, weak=["上"])
        run = ctx.run_recognition
        def recognize(name, image, nodes):
            if tuple(nodes[name].get("roi", [])) in evidence:
                self.assertTrue(nodes[name]["only_rec"])
            return run(name, image, nodes)
        ctx.run_recognition = recognize
        self.prepare_recovery(lollipop_use_limit=-1, gum_use_limit=-1, cactus_candy_use_limit=999)
        with patch.object(trade, "_manual_two_city_screencap", return_value=frame):
            status, _ = trade._manual_two_city_read_strength_status(ctx, "Picker")
            self.assertEqual(status, {"current": 0, "total": 904, "remaining": 904})
            for value, wanted in (("69993", 69993), ("6999", None), ("6999B", 69993)):
                evidence[(658, 539, 84, 34)] = value
                self.assertTrue(trade._manual_two_city_probe_medicine_actual_budget(
                    ctx, self.state, status=self.state["strength_recovery_last_status"], required=100, phase="buy",
                ))
                details = self.user_log.call_args.kwargs["data"]["budget"]["details"]
                self.assertEqual([d["inventory"] for d in details[:3]], [1, 91, wanted])
                self.assertEqual(details[2]["actual_count"], 999 if wanted else 0)
                self.assertEqual(details[3]["daily_remaining"], 8)
        ctx.tasker.controller.post_click.assert_not_called()
        self.assertEqual(trade.medicine_inventory_count(["持有数量", "69,993"]), 69993)
        self.assertIsNone(trade.medicine_inventory_count(["当前疲劳值", "持有数量", "905/920"]))
        self.assertIsNone(trade.medicine_inventory_count(["持有数量69993", "拥有数量6"]))
