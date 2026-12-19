"""Friend entry can finish loading after both old four-frame waits."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily
    from agent.utils import lobby_nav


def row(text, box, score=.99):
    return {"text": text, "score": score, "box": box}


NAV = daily.FRIEND_NAV_ROI
COIN = daily.FRIEND_SUPPORT_COIN_ROI
GRID = daily.DRAWER_GRID_ROI
ENTRY = daily.DRAWER_FRIEND_ICON_POINT
DRAWER = {GRID: [row("委托", [250, 422, 39, 22]), row("营运总览", [349, 422, 65, 18])]}
CARD = {NAV: [row("我的名片", [1150, 128, 86, 27]), row("好友列表", [1164, 197, 85, 24])]}
GIFT = {COIN: [row("40K", [481, 292, 41, 28])]}


def observe(sequence):
    """Replay one full action with only device, drawer opening and exit stubbed."""
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    read, delays, coins = [], [], []

    def capture(context):
        frame = sequence[min(len(read), len(sequence) - 1)]
        read.append((frame, image.view()))
        if frame == "stop":
            context.tasker.stopping = True
            return None
        return read[-1][1] if frame is not None else None

    def ocr(context, frame, tag, roi, *, include_score=False):
        state, last = read[-1]
        assert frame is last, "reused stale page"
        if roi == NAV:
            assert include_score
        if roi == COIN:
            coins.append(len(read))
        return state.get(roi, [])

    def sleep(context, delay):
        delays.append(delay)
        return not context.tasker.stopping

    with (
        patch.object(daily, "_open_drawer", return_value=(image, [])),
        patch.object(daily, "safe_screencap", side_effect=capture),
        patch.object(daily, "sleep_with_stop", side_effect=sleep),
        patch.object(daily, "ocr_roi", side_effect=ocr),
        patch.object(lobby_nav, "ocr_roi", side_effect=ocr),
        patch.object(daily, "_tap_point", return_value=True) as tap,
        patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True) as dismiss,
        patch.object(daily, "_return_to_lobby", return_value=True) as home,
    ):
        result = daily.DailyRoutineFriendSupportAction().run(ctx, SimpleNamespace(node_name="DailyPrep"))
    return SimpleNamespace(ok=result.success, taps=[c.args[2] for c in tap.call_args_list],
                           reads=len(read), delays=delays, coins=coins, dismiss=dismiss.call_count,
                           returns=home.call_count)


class DailyFriendFramesTest(unittest.TestCase):
    def test_fast_target_late_target_and_retry_boundary(self):
        for lag in (0, 4, 8, 16, 23, 24):
            with self.subTest(lag=lag):
                got = observe([DRAWER] * lag + [CARD])
                self.assertTrue(got.ok)
                self.assertEqual((got.taps, got.coins, got.reads), ([ENTRY], [lag + 1], lag + 1))
                if lag == 0:
                    self.assertEqual(got.delays, [1.0])
                if lag == 24:
                    self.assertGreater(sum(got.delays), 8.14)

    def test_retry_only_on_fresh_unobscured_drawer_and_never_a_third_entry(self):
        got = observe([{}] * 24 + [DRAWER] + [{}] * 23 + [CARD])
        self.assertTrue(got.ok)
        self.assertEqual((got.taps, got.coins, got.reads), ([ENTRY, ENTRY], [49], 49))
        timeout = observe([DRAWER])
        self.assertFalse(timeout.ok)
        self.assertEqual((timeout.taps, timeout.coins, timeout.reads), ([ENTRY, ENTRY], [], 49))
        weak = {GRID: [dict(e, score=.1) for e in DRAWER[GRID]]}
        for last in ({}, weak, {GRID: DRAWER[GRID][:1]}, {GRID: DRAWER[GRID][:1] * 2},
                     {daily.REWARD_POPUP_TITLE_ROI: [{"text": "获得物品"}], **DRAWER},
                     {daily.DISPATCH_REPORT_TITLE_ROI: [{"text": "委托报告"}], **DRAWER}):
            with self.subTest(last=last):
                got = observe([DRAWER] * 24 + [last])
                self.assertFalse(got.ok)
                self.assertEqual((got.taps, got.reads, got.coins, got.returns), ([ENTRY], 25, [], 1))

    def test_mixed_frames_partial_and_low_score_never_authorize_a_claim_or_retap(self):
        partial = [{NAV: [item], **GIFT} for item in CARD[NAV]]
        for mixed in ({**DRAWER, **CARD}, {**CARD, daily.REWARD_POPUP_TITLE_ROI: [{"text": "获得物品"}]},
                      {NAV: [dict(item, score=.2) for item in CARD[NAV]]}):
            got = observe([{**mixed, **GIFT}, DRAWER])
            self.assertFalse(got.ok)
            self.assertEqual((got.taps, got.coins, got.dismiss), ([ENTRY], [], 0))
        got = observe(partial * 12 + [DRAWER])
        self.assertFalse(got.ok)
        self.assertEqual((got.taps, got.coins), ([ENTRY], []))
        got = observe([{**DRAWER, **CARD, **GIFT}, CARD])
        self.assertTrue(got.ok)
        self.assertEqual((got.taps, got.coins), ([ENTRY], [2]))

    def test_late_claim_occurs_once_and_never_reuses_the_first_frame(self):
        got = observe([{}] * 24 + [DRAWER, {**GIFT, **CARD}])
        self.assertTrue(got.ok)
        self.assertEqual((got.taps, got.coins, got.dismiss), ([ENTRY, ENTRY, (502, 288)], [26], 1))

    def test_stop_and_failed_capture_before_and_after_source_verification(self):
        for terminal in ("stop", None):
            for head in ([{}], [{}] * 24, [{}] * 24 + [DRAWER]):
                got = observe(head + [terminal])
                self.assertFalse(got.ok)
                self.assertEqual((got.coins, got.returns, got.dismiss), ([], 0, 0))
                self.assertEqual(got.taps, [ENTRY] * (2 if len(head) == 25 else 1))
