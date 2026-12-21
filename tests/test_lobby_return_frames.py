"""Shared return navigation on delayed PC and emulator captures."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from agent.utils import lobby_nav as nav


def observe(frames, *, guard=None, steps=6, stop_at=None):
    """Frames are (BGR screenshot, OCR rows by ROI). Preserve their association."""
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    stream = iter(frames)
    current = {}

    def capture(_ctx):
        nonlocal current
        if snap.call_count == stop_at:
            ctx.tasker.stopping = True
        img, current = next(stream)
        return img

    with (
        patch.object(nav, "safe_screencap", side_effect=capture) as snap,
        patch.object(nav, "ocr_roi", side_effect=lambda _c, _f, _n, roi, **kw: current.get(roi, [])),
        patch.object(nav, "tap_point", return_value=True) as tap,
        patch.object(nav, "sleep_with_stop", return_value=True),
    ):
        ok = nav.return_to_lobby(ctx, "Return", max_steps=steps, back_from=guard)
        return ok, [call.args[2] for call in tap.call_args_list], snap.call_count


def row(text, x=430, score=.98):
    return dict(text=text, box=[x, 35, 80, 27], score=score)


class LobbyReturnFramesTest(unittest.TestCase):
    def setUp(self):
        self.src = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.src[22:50, 175:220] = 240
        self.src[22:50, 26:56] = self.src[22:50, 110:140] = 245
        self.src[22:50, 62:104] = 220
        self.src[27:45, 72:94] = 0
        self.ready = np.zeros_like(self.src)
        self.ready[40:60, 1000:1150] = self.ready[650:680, 960:1050] = 245
        self.dark = (self.ready * .7).astype(np.uint8)
        labels = [{"text": t, "score": .99} for t in ("整备列车", "客运管理")]
        self.labels = {nav.LOBBY_BOTTOM_RIGHT_ROI: labels}
        self.mask = self.dark, self.labels
        self.lobby = self.ready, self.labels
        self.source = self.src, {nav.LOBBY_BOTTOM_RIGHT_ROI: [dict(text="自动战斗")]}
        self.blank = np.zeros_like(self.src), {}
        self.tabs = [row("每日活跃"), row("导航手册", 600)]
        self.manual = self.src, {nav.ACTIVITY_TOP_TABS_ROI: self.tabs}

    def test_pc_and_emulator_delayed_home_cannot_spill_taps_onto_lobby(self):
        for delay in (1, 2, 5, 10):
            for steps in (1, 6):
                frames = [self.source] * delay + [self.blank, self.mask, self.lobby]
                with self.subTest(delay=delay, steps=steps):
                    self.assertEqual(observe(frames, steps=steps), (True, [nav.TOP_HOME_POINT], len(frames)))
        self.assertEqual(observe([self.lobby]), (True, [], 1))

    def test_lobby_mask_rejects_retries_for_scaled_frames_even_with_readable_text(self):
        with patch.object(nav, "ocr_roi", side_effect=lambda _c, _f, _n, roi, **kw: self.labels.get(roi, [])):
            for scale in (1, 2):
                for frame, ok in ((self.ready, True), (self.dark, False)):
                    self.assertEqual(nav.unobstructed_lobby(None, "L", frame[::scale, ::scale]), ok)
            # A dark scene, or one occluded control, does not imply a full veil.
            half = self.dark.copy()
            half[630:] = self.ready[630:]
            self.assertTrue(nav.unobstructed_lobby(None, "L", half))

    def test_mask_then_confirmed_manual_can_be_closed_once_and_respects_guard(self):
        frames = [self.mask, self.blank, self.manual, self.manual, self.mask, self.manual, self.lobby]
        self.assertEqual(observe(frames), (True, [nav.TOP_HOME_POINT], len(frames)))
        self.assertEqual(observe(frames, guard=lambda *_: False), (False, [], 3))
        self.assertEqual(observe([self.source, self.manual, self.lobby]), (True, [nav.TOP_HOME_POINT], 3))
        self.assertEqual(observe([self.source] * 5 + frames), (True, [nav.TOP_HOME_POINT] * 2, 5 + len(frames)))

    def test_no_manual_recovery_from_partial_cross_frame_or_invalid_controls(self):
        weak = [row("每日活跃"), row("导航手册", 600, .4)]
        missing = dict(row("导航手册", 600))
        missing.pop("score")
        frames = [self.mask]
        for tabs in (self.tabs[:1], self.tabs[1:], weak, [row("每日活跃"), missing],
                     [row("导航手册"), row("导航手册")], [row("每日活跃"), row("导航手册", 55)]):
            frames.append((self.src, {nav.ACTIVITY_TOP_TABS_ROI: tabs}))
        frames += [(self.blank[0], self.manual[1]), self.lobby]
        self.assertEqual(observe(frames), (True, [], len(frames)))

    def test_bounded_wait_abort_missing_capture_and_stop(self):
        for frame, taps in ((self.mask, []), (self.source, [nav.TOP_HOME_POINT])):
            ok, actual, reads = observe([frame] * 40)
            self.assertFalse(ok)
            self.assertEqual(actual, taps)
            self.assertLessEqual(reads, 20)
            self.assertEqual(observe([frame, (None, {})]), (False, taps, 2))
            self.assertEqual(observe([frame, self.manual], stop_at=2), (False, taps, 2))

    def test_reward_priority_and_no_back_on_blank_frames(self):
        reward = (self.dark, {**self.labels, nav.REWARD_POPUP_TITLE_ROI: [dict(text="获得物品")]})
        self.assertEqual(observe([self.source, reward, self.source, self.lobby]),
                         (True, [nav.TOP_HOME_POINT, nav.REWARD_POPUP_DISMISS_POINT], 4))
        back = self.blank[0], {nav.DRAWER_GRID_ROI: [dict(text="列车清洗")]}
        self.assertEqual(observe([back, self.blank, self.blank, self.lobby]), (True, [nav.TOP_BACK_POINT], 4))
        self.assertEqual(observe([back, self.blank, self.blank, self.blank]), (False, [nav.TOP_BACK_POINT], 4))
