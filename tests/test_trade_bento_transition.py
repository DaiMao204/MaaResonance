"""PC #58 and MuMu #59 bento cabinet, delayed Back and recovery receipts."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


def row(text, box, score=.999):
    return dict(text=text, box=box, score=score)


CABINET = [row("便当柜", [420, 9, 90, 34]), row("BENTO CABINET", [421, 46, 112, 17], .97),
           row("全部使用", [1069, 414, 77, 24]), row("12/23", [670, 10, 112, 56])]
PICKER = [row("FATIGUE", [90, 116, 300, 73], .99), row("列车长疲劳值", [101, 248, 124, 23]),
          row("请选择恢复疲劳值方式", [572, 115, 217, 22], .99), row("前往便当柜", [1068, 594, 87, 22])]
TRADE = [row("交易所", [181, 547, 88, 34]), row("载货量", [894, 385, 56, 20]),
         row("631/904+", [964, 15, 86, 23])]


class BentoTransitionTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", {}))
        self.debit = self.enterContext(patch.object(trade, "_fatigue_decrement_option_config_limit", return_value={}))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.ocr = self.enterContext(patch.object(trade, "_manual_two_city_ocr_detail"))

    def frames(self, *frames):
        self.click.reset_mock()
        stream = iter(frames)

        def recognize(context, name, expected, **kwargs):
            rows = next(stream)
            # The shortage check can return positive stock in all_results
            # without matching the requested shortage text.
            hit = bool(rows) and expected != trade.FATIGUE_BENTO_SHORTAGE_TEXTS
            return SimpleNamespace(hit=hit, all_results=rows)

        self.ocr.side_effect = recognize

    def test_real_cabinet_gauge_not_exchange_gauge_and_one_back(self):
        for before, after, maximum, box, animation, stale in (
            (812, 631, 904, [1177, 21, 75, 22], [row(" 812》631", [529, 356, 219, 37], .887365)], True),
            (838, 662, 920, [1172, 21, 80, 22], [row(" 838》662", [530, 358, 199, 36], .868195),
                 row("疲劳值已消除176点", [570, 427, 138, 19], .971996),
                 row("触碰空白区域退出", [601, 673, 109, 17], .990937)], False),
        ):
            state = dict(use_bento=True, strength_recovery_last_status=dict(
                current=before, total=maximum, remaining=maximum-before))
            cabinet = CABINET + [row(f"{after}/{maximum}", box)]
            dialog = [row("取消", [320, 487, 50, 31]),
                      row(f"是否使用全部便当，以消除{before-after}疲劳值？", [438, 346, 390, 27], .98),
                      row("确认", [956, 487, 53, 30]), row("今日不再提示", [643, 596, 110, 20])]
            self.frames([], PICKER[-1:], [], CABINET, CABINET[2:3], dialog, animation, cabinet,
                        cabinet, *([cabinet] if stale else []), PICKER)
            result = trade._manual_two_city_try_bento_recovery(None, state, required=160, phase="buy")
            self.assertTrue(result["return_trade"])
            self.assertEqual(result["status"], dict(current=after, total=maximum, remaining=maximum-after))
            taps = [c.args[1] for c in self.click.call_args_list]
            self.assertEqual(taps, [(1111, 605), (1107, 426), (982, 502)]
                             + ([] if stale else [(640, 650)]) + [(83, 36)])

    def test_pc_stocked_cabinet_rechecks_entry_and_never_spends_on_an_ignored_tap(self):
        stocked = row("当前便当余量充足！", [1018, 407, 144, 30])
        picker = PICKER + [stocked]
        for frames, taps in (([picker] * 3, 2), ([PICKER] * 3, 1), ([TRADE], 1)):
            self.frames([stocked], PICKER[-1:], picker, picker, *frames)
            state = dict(use_bento=True, huashi_use_limit=2, strength_recovery_last_status=dict(
                current=846, total=920, remaining=74))
            result = trade._manual_two_city_try_bento_recovery(None, state, required=113, phase="sell")
            self.assertTrue(result["stop_pending"])
            self.assertEqual(state["huashi_use_limit"], 2)
            self.assertEqual([c.args[1] for c in self.click.call_args_list], [(1111, 605)] * taps)

    def test_pc_delayed_cabinet_and_mumu_picker_dropped_digit_do_not_override_receipt(self):
        stocked = row("当前便当余量充足！", [1018, 407, 144, 30])
        picker = PICKER + [stocked]
        dialog = [row("取消", [320, 487, 50, 31]),
                  row("是否使用全部便当，以消除39疲劳值？", [438, 346, 390, 27]),
                  row("确认", [956, 487, 53, 30])]
        cabinet = CABINET + [row("802/904", [1177, 21, 75, 22])]
        for delay, taps in (([CABINET], 1), ([picker, CABINET], 2)):
            self.frames([stocked], PICKER[-1:], picker, picker, *delay, CABINET[2:3], dialog,
                        cabinet, cabinet, PICKER)
            state = dict(use_bento=True, strength_recovery_last_status=dict(
                current=841, total=904, remaining=63))
            with patch.object(trade, "_manual_two_city_read_strength_status", return_value=(
                    dict(current=102, total=904, remaining=802), ["102/904"])) as crop:
                result = trade._manual_two_city_try_bento_recovery(None, state, required=113, phase="buy")
                crop.assert_not_called()
            self.assertFalse(result["return_trade"])
            self.assertEqual(result["status"], dict(current=802, total=904, remaining=102))
            self.assertEqual([c.args[1] for c in self.click.call_args_list],
                             [(1111, 605)] * taps + [(1107, 426), (982, 502), (83, 36)])

    def test_late_bento_confirmation_keeps_waiting_without_repeating_use_all(self):
        dialog = [row("取消", [320, 487, 50, 31]),
                  row("是否使用全部便当，以消除181疲劳值？", [438, 346, 390, 27]),
                  row("确认", [956, 487, 53, 30])]
        after = CABINET + [row("631/904", [1177, 21, 75, 22])]
        for delay in ([CABINET], [CABINET, CABINET], [[], CABINET]):
            with self.subTest(delay=len(delay)):
                state = dict(use_bento=True, strength_recovery_last_status=dict(
                    current=812, total=904, remaining=92))
                self.frames([], PICKER[-1:], [], CABINET, CABINET[2:3], *delay, dialog,
                            after, after, PICKER)
                result = trade._manual_two_city_try_bento_recovery(None, state, required=160, phase="buy")
                self.assertTrue(result["return_trade"])
                self.assertEqual(result["status"]["remaining"], 273)
                self.assertEqual([c.args[1] for c in self.click.call_args_list],
                                 [(1111, 605), (1107, 426), (982, 502), (83, 36)])

    def test_waits_for_target_and_only_retries_on_consecutive_cabinet_frames(self):
        for frames, expected, taps in (
            ([CABINET, CABINET, PICKER], True, 1),
            ([CABINET, [], CABINET, PICKER], True, 1),
            ([CABINET, CABINET, CABINET, PICKER], True, 1),
            ([CABINET] * 5, False, 1),
            ([CABINET] * 5 + [PICKER], True, 1),
            ([CABINET] * 6 + [[], CABINET, CABINET, PICKER], True, 1),
            ([CABINET] * 7 + [CABINET, PICKER], True, 2),
            ([CABINET] * 12, False, 2),
            ([CABINET] + [CABINET[2:]] * 10 + [PICKER], True, 1),
            ([CABINET, PICKER + [row("取消", [325, 487, 52, 32])], TRADE], False, 1),
            ([PICKER + CABINET], True, 0),
            ([TRADE + CABINET], False, 0),
            ([[], [], TRADE], False, 0),
            ([[dict(e, score=.1) for e in CABINET], TRADE], False, 0),
            ([[row("631/904", [1177, 21, 75, 22])], TRADE], False, 0),
            ([[], CABINET], False, 0),
        ):
            self.frames(*frames)
            ok, _ = trade._manual_two_city_return_from_bento_to_strength_page(None, "Return", attempts=len(frames))
            self.assertEqual((ok, self.click.call_count), (expected, taps))

    def bento_run(self, before, after, limit, *return_frames, context=None):
        state = trade._MANUAL_TWO_CITY_STATE
        state.clear()
        state.update(use_bento=True, huashi_use_limit=1, strength_recovery_required=120,
                     strength_recovery_last_status=dict(current=before, total=limit, remaining=limit-before))
        dialog = [row("取消", [320, 487, 50, 31]), row("确认", [956, 487, 53, 30]),
                  row(f"是否使用全部便当，以消除{before-after}疲劳值？", [438, 346, 390, 27])]
        notice = [row(f"疲劳值已消除{before-after}点", [570, 427, 138, 19])]
        cabinet = CABINET + [row(f"{after}/{limit}", [1172, 21, 80, 22])]
        self.frames([], PICKER[-1:], [], CABINET, CABINET[2:3], dialog,
                    [], notice, notice, cabinet, cabinet, *return_frames)
        self.debit.reset_mock()
        with patch.object(trade, "_json_payload"), patch.object(
                trade, "_manual_two_city_probe_medicine_actual_budget", side_effect=AssertionError):
            action = trade.ManualTwoCityBusinessRecoverStrengthOnceAction()
            self.assertTrue(action.run(context, None))
            if state.get("strength_recovery_stop_pending"):
                sent = self.click.call_count
                self.assertTrue(action.run(context, None))
                self.assertEqual(self.click.call_count, sent)
                self.assertEqual(state["strength_recovery_stop_terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
                self.debit.assert_not_called()
        self.assertEqual(state["huashi_use_limit"], 1)
        return state

    def test_pc_and_mumu_wait_for_picker_after_receipt_exactly_once(self):
        for before, after, limit, stale in ((837, 655, 920, 1), (819, 653, 904, 4)):
            cabinet = CABINET + [row(f"{after}/{limit}", [1172, 21, 80, 22])]
            state = self.bento_run(before, after, limit, *([cabinet] * stale), PICKER)
            self.assertEqual(state["strength_recovery_last_status"]["current"], after)
            self.assertEqual(state["strength_recovery"]["used"], {"便当": 1})
            self.debit.assert_called_once()
            self.assertEqual([c.args[1] for c in self.click.call_args_list],
                             [(1111, 605), (1107, 426), (982, 502), (640, 650), (83, 36)])

    def test_bento_lost_acknowledgement_timeout_and_wrong_page_stay_terminal(self):
        for failed in range(1, 6):
            self.click.side_effect = [None] * (failed-1) + [OSError("lost acknowledgement")]
            self.assertTrue(self.bento_run(819, 653, 904, PICKER)["strength_recovery_stop_pending"])
            self.assertEqual(self.click.call_count, failed)
        self.click.side_effect = None
        for frames in ([TRADE], [CABINET] * 11, [[]] * 11):
            self.assertTrue(self.bento_run(819, 653, 904, *frames)["strength_recovery_stop_pending"])
            self.assertLessEqual(self.click.call_count, 6)

    def test_stop_during_return_does_not_click_or_accept_the_picker(self):
        for last in (CABINET, PICKER):
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            def stop_on_read(*args, **kwargs):
                ctx.tasker.stopping = True
                return SimpleNamespace(hit=True, all_results=last)
            self.ocr.side_effect = stop_on_read
            self.assertFalse(trade._manual_two_city_return_from_bento_to_strength_page(ctx, "Return")[0])
            self.click.assert_not_called()
        for marker in ("strength_recovery_stop_pending", "transaction_verification_required"):
            with patch.dict(trade._MANUAL_TWO_CITY_STATE, {marker: True}):
                self.frames(CABINET, PICKER)
                self.assertFalse(trade._manual_two_city_return_from_bento_to_strength_page(None, "Return")[0])
                self.click.assert_not_called()

    def test_stop_marker_survives_and_other_errors_are_not_swallowed(self):
        state = trade._MANUAL_TWO_CITY_STATE
        state.update(use_bento=True)
        def stop_on_entry(*args, **kwargs):
            state.update(strength_recovery_stop_pending=True, strength_recovery_stop_terminal_reason="existing")
            return SimpleNamespace(hit=True, all_results=PICKER[-1:])
        self.ocr.side_effect = stop_on_entry
        result = trade._manual_two_city_try_bento_recovery(None, state, required=120, phase="buy")
        self.assertTrue(result["stop_pending"])
        self.assertEqual(state["strength_recovery_stop_terminal_reason"], "existing")
        self.click.assert_not_called()
        state.pop("strength_recovery_stop_pending")
        self.ocr.side_effect = RuntimeError("unexpected OCR failure")
        with self.assertRaisesRegex(RuntimeError, "unexpected OCR failure"):
            trade._manual_two_city_try_bento_recovery(None, state, required=120, phase="buy")

    def test_unknown_animation_or_exchange_never_triggers_dismissal(self):
        self.frames([row("812>631", [529, 356, 219, 39], .93)], [], TRADE)
        self.assertFalse(trade._manual_two_city_dismiss_bento_success_notice(None, "Dismiss")[0])
        self.click.assert_not_called()
