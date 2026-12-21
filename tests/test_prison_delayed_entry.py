"""Late order menus and production rewards on both clients."""
import unittest
from unittest.mock import patch

from tests.test_prison_live_regression import action, row
from tests import test_prison_post_action as post_action

panel = post_action.PrisonPostActionTests.panel
drive_raw = post_action.drive_raw


def orders(sequence, dock=None):
    taps = []
    frames = iter(sequence)

    def read(_, frame, name, roi):
        return frame[0] if roi == action.ORDERS_HEADER_ROI else frame[1]

    with (
        patch.object(action, "safe_screencap", side_effect=lambda _: next(frames)),
        patch.object(action, "sleep_with_stop", return_value=True),
        patch.object(action, "tap_point", side_effect=lambda _, n, pt: taps.append(pt) or True),
        patch.object(action, "ocr_roi", side_effect=read),
    ):
        _, entered, direct, aborted = action._enter_daily_orders_screen(
            None, dock or [row("订单站", 164, 615)], "Test",
        )
    return (entered, direct, aborted), taps


class DelayedOrderTests(unittest.TestCase):
    old = ([row("Lv60")], [row("仓库"), row("订单站")])
    card = ([], [row("需求物资"), row("奖励物品")])
    menu = ([], [row("黑月工作人员"), row("运输订单", 831, 319), row("每周订单", 831, 397)])

    def test_wait_for_both_hops_and_retry_only_on_a_stable_foyer(self):
        partial = ([row("COLUMBA"), row("帮助")], [])
        daily = action.ORDERS_FOYER_DAILY_POINT
        for old in (self.old, partial, ([], [])):
            with self.subTest(old=old):
                first = [old] * 8 + [self.menu]
                self.assertEqual(orders(first + [old] * 6 + [self.card]),
                                 ((True, False, False), [(164, 615), daily]))
                self.assertEqual(orders([old] * 10), ((False, False, False), [(164, 615)]))
                self.assertEqual(orders(first + [self.menu] * 6 + [old]),
                                 ((False, False, False), [(164, 615), daily]))
        self.assertEqual(orders([self.menu] * 8 + [self.card]),
                         ((True, False, False), [(164, 615), daily, (831, 319)]))
        self.assertEqual(orders([self.menu] * 15),
                         ((False, False, False), [(164, 615), daily, (831, 319)]))
        self.assertEqual(orders([self.card]), ((True, True, False), [(164, 615)]))

    def test_ambiguous_or_wrong_menu_does_not_authorize_a_second_tap(self):
        for bad in ([row("运输订单", 832, 395)], [row("运输订单", 831, 319)],
                    self.menu[1] + [row("运输订单", 831, 321)], self.menu[1] + [row("确认")]):
            with self.subTest(bad=bad):
                result, taps = orders([self.menu] + [([], bad)] * 7)
                self.assertFalse(result[0])
                self.assertEqual(taps, [(164, 615), action.ORDERS_FOYER_DAILY_POINT])


class PersistentRawRewardTests(unittest.TestCase):
    def test_confirm_title_tip_and_two_new_panels_before_acting(self):
        for text, amount in (("製作完成", 2456125), ("制作完成", 2405513)):
            before = panel(100, "终止")
            reward = {**before, action.PRISON_CLAIM_REWARD_ROI: [row(text, 676, 208)]}
            verified = {**reward, action.PRISON_TOOLTIP_EXIT_ROI: [row("触碰空白区域退出", 656, 682)]}
            after = panel(amount)
            for late in (0, 4):
                state, _, taps, reads = drive_raw(
                    [{}, before, reward, reward, reward] + [reward] * late + [verified, before, after, after],
                )
                self.assertEqual([r.action_type for r in state.executed], ["raw_claim"])
                self.assertEqual(sum("RawPanelClaimIcon" in t for t in taps), 1)
                self.assertEqual(sum("RawPanelClaimDismissRetry" in t for t in taps), 1)
                self.assertEqual(state.predeposit_balances["人造纤维原料车间"], amount)
                self.assertEqual(reads[-2:], [after, after])
                self.assertFalse(any("TapPreBtn" in t or "Confirm" in t or "Badge" in t for t in taps))

    def test_no_retry_on_weak_tip_or_modal_no_extra_click_if_still_blocked(self):
        before = panel(100, "终止")
        reward = {**before, action.PRISON_CLAIM_REWARD_ROI: [row("制作完成", 676, 208)]}
        valid = {**reward, action.PRISON_TOOLTIP_EXIT_ROI: [row("触碰空白区域退出", 656, 682)]}
        prefix = [{}, before, reward, reward]
        for conflict in ([row("确认")], [row("取消")], [row("原料仓库容量即将达到上限")]):
            blocked = {**valid, action.PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: conflict}
            state, _, taps, _ = drive_raw(prefix + [blocked] * 6, start=True)
            self.assertFalse(any("Retry" in t or "Confirm" in t or "Badge" in t for t in taps))
            self.assertTrue(state.interrupted_reason)
        for tip in (row("触碰空白区域退出", 656, 682, .3), row("触碰空白区域退出", 656, 390), row("确认")):
            weak = {**reward, action.PRISON_TOOLTIP_EXIT_ROI: [tip]}
            state, _, taps, _ = drive_raw(prefix + [weak] * 6)
            self.assertFalse(any("Retry" in t for t in taps))
            self.assertIsNone(state.predeposit_balances["人造纤维原料车间"])
        for invalid in ([valid] * 6, [panel(100), panel(2405513)] * 3):
            state, _, taps, _ = drive_raw(prefix + [valid, valid] + invalid, start=True)
            self.assertEqual(sum("RawPanelClaimDismiss" in t for t in taps), 2)
            self.assertFalse(any("TapPreBtn" in t or "RawSelPrisoner" in t or "Start" in t for t in taps))
            self.assertIsNone(state.predeposit_balances["人造纤维原料车间"])
