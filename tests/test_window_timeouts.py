from dataclasses import replace
"""Regression of the clipped 2 s FramePool frames in builds 85 and 89."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from agent.utils import input_guard as g


class WindowTimeoutTest(TestCase):
    def setUp(self):
        g.clear_recorded_controller_info()
        self.addCleanup(g.clear_recorded_controller_info)
        self.info = dict(type="win32", hwnd=123, mouse_method=256)
        self.pos = g._WindowPlacement(123, 1000, (-94, -595, 1842, 524),
            (-86, -564, 1920, 1080), (0, 0, 2560, 1440), (0, 0, 5120, 1440), (147, 449))
        self.c = Mock(info=self.info)
        self.ctx = NS(tasker=NS(controller=self.c, stopping=False, post_stop=Mock()))
        self.enterContext(patch.object(g, "_game_window_placement", return_value=self.pos))
        self.enterContext(patch.object(g, "is_physical_mouse_button_down", return_value=False))
        self.enterContext(patch.object(g, "_window_geometry", return_value=""))
        self.enterContext(patch.object(g, "_window_responsive", return_value=True, create=True))
        self.now = 0
        self.enterContext(patch.object(g.time, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(g.time, "sleep", side_effect=self.advance))
        self.image = np.full((720, 1280, 3), 80, np.uint8)
        self.image[:376] = 0

    def advance(self, sec):
        self.now += sec

    def test_slow_clipped_capture_ends_sequence_before_late_inactive(self):
        def slow():
            self.advance(2.012)
            return NS(succeeded=True, get=lambda: self.image)
        self.c.post_screencap.return_value.wait.side_effect = slow
        self.assertIsNone(g._raw_screencap(self.ctx))
        self.c.post_screencap.assert_called_once()
        self.c.post_inactive.assert_not_called()
        self.ctx.tasker.post_stop.assert_called_once()

    def test_slow_full_sized_frame_after_restoring_chamber_window_is_stale(self):
        # #85 kept returning an apparently complete frame at 2005–2008 ms.
        self.image[:] = 80
        def slow():
            self.advance(2.005)
            return NS(succeeded=True, get=lambda: self.image)
        self.c.post_screencap.return_value.wait.side_effect = slow
        self.assertIsNone(g._raw_screencap(self.ctx))
        self.ctx.tasker.post_stop.assert_called_once()
        self.c.post_screencap.assert_called_once()
        self.c.post_inactive.assert_not_called()

    def test_cached_complete_frame_cannot_authorize_input_to_an_unresponsive_game(self):
        self.c.cached_image = np.full_like(self.image, 100)
        self.ctx.run_action = Mock(return_value=NS(success=True))
        with patch.object(g, "_window_responsive", return_value=False):
            self.assertFalse(g.run_guarded_click(self.ctx, "tap", 155, 675))
        self.ctx.run_action.assert_not_called()
        self.ctx.tasker.post_stop.assert_called_once()
        self.c.post_inactive.assert_not_called()

    def test_no_synchronous_release_or_retries_after_timeout(self):
        job = NS(done=False, wait=Mock(side_effect=AssertionError("unbounded native wait")))
        self.c.post_inactive.return_value = job
        self.c.post_screencap.return_value.wait.return_value = NS(succeeded=True, get=lambda: self.image)
        self.assertIsNone(g._raw_screencap(self.ctx))
        self.assertLess(self.now, 1.5)
        self.c.post_inactive.assert_called_once()
        self.ctx.tasker.post_stop.assert_called_once()
        self.c.post_screencap.assert_called_once()

    def test_loading_window_rechecked_after_short_message_timeout(self):
        self.c.post_inactive.return_value = NS(done=True, succeeded=True)
        with patch.object(g, "_window_responsive", side_effect=[False, True]) as probe:
            self.assertTrue(g._release_window_position(self.c, self.pos, context=self.ctx))
        self.assertEqual(probe.call_count, 2)
        self.c.post_inactive.assert_called_once()
        self.ctx.tasker.post_stop.assert_not_called()

    def test_delayed_probe_checks_identity_pointer_and_cancellation_again(self):
        for what in ("window", "pointer", "mouse", "cancel"):
            self.ctx.tasker.stopping = False
            positions = [self.pos, self.pos]
            if what == "window":
                positions[-1] = replace(self.pos, hwnd=456)
            if what == "pointer":
                positions[-1] = replace(self.pos, cursor=(100, 400))
            with self.subTest(what=what), patch.object(g, "_window_responsive", side_effect=[False, True]), \
                 patch.object(g, "_game_window_placement", side_effect=positions), \
                 patch.object(g, "is_physical_mouse_button_down", side_effect=[False, what == "mouse"]):
                if what == "cancel":
                    def cancel(hwnd):
                        self.ctx.tasker.stopping = True
                        return False
                    with patch.object(g, "_window_responsive", side_effect=cancel):
                        self.assertFalse(g._release_window_position(self.c, self.pos, context=self.ctx))
                else:
                    self.assertFalse(g._release_window_position(self.c, self.pos, context=self.ctx))
                self.c.post_inactive.assert_not_called()

    def test_repeated_failure_cannot_start_an_inactive_request(self):
        with patch.object(g, "_window_responsive", return_value=False) as probe:
            with self.assertRaises(g._WindowJobTimeout):
                g._release_window_position(self.c, self.pos, context=self.ctx)
        self.assertEqual(probe.call_count, 10)
        self.c.post_inactive.assert_not_called()

    def test_build96_delayed_lobby_click_is_sent_once_even_if_cleanup_times_out(self):
        home = replace(self.pos, window=(312, 160, 2248, 1279), client=(320, 191, 1920, 1080),
                       cursor=(2159, 12))
        moved = replace(home, window=(955, -91, 2891, 1028), client=(963, -60, 1920, 1080))
        self.c.cached_image = np.full_like(self.image, 105)
        self.ctx.run_action = Mock(return_value=NS(success=True))
        for delayed, job_done, should_stop in ((0, True, False), (4, True, False), (9, True, False),
                                               (10, True, True), (7, False, True)):
            self.now = 0
            self.c.reset_mock()
            self.ctx.run_action.reset_mock()
            self.ctx.tasker.post_stop.reset_mock()
            self.c.post_inactive.return_value = NS(done=job_done, succeeded=job_done)
            answers = iter([True] + [False] * delayed + [True])

            def wm_null(hwnd):
                reply = next(answers)
                if not reply:
                    self.advance(.35)
                return reply

            positions = [home, moved, moved, moved] + ([moved] if delayed else []) + [home]
            with self.subTest(delayed=delayed, job_done=job_done), \
                    patch.object(g, "_window_responsive", side_effect=wm_null) as probe, \
                    patch.object(g, "_game_window_placement", side_effect=positions):
                self.assertTrue(g.run_guarded_click(self.ctx, "CheckinLobbyActivity0Tap", 797, 48))
            self.assertEqual(probe.call_count, 1 + min(delayed + 1, 10))
            self.assertAlmostEqual(self.now, .075 + delayed * .35 + (0 if job_done else 1))
            self.assertEqual(self.ctx.tasker.post_stop.call_count, int(should_stop))
            self.ctx.run_action.assert_called_once()
            self.assertEqual(self.c.post_inactive.call_count, int(delayed < 10))

    def test_build96_long_probe_must_not_authorize_a_changed_or_cancelled_target(self):
        for what in ("controller", "method", "tasker", "pid", "client", "monitor", "pointer", "drag", "cancel", "gone"):
            self.c.info = dict(self.info)
            self.ctx.tasker = NS(controller=self.c, stopping=False, post_stop=Mock())
            current = {
                "pid": replace(self.pos, pid=111), "client": replace(self.pos, client=(-84, -564, 1920, 1080)),
                "monitor": replace(self.pos, monitor=(2560, 0, 5120, 1440)),
                "pointer": replace(self.pos, cursor=(149, 449)), "gone": None,
            }.get(what, self.pos)
            failed = iter([False] * 5 + [True])

            def probe(hwnd):
                if not next(failed):
                    return False
                if what == "controller":
                    self.c.info["hwnd"] = 654
                elif what == "method":
                    self.c.info["mouse_method"] = 128
                elif what == "tasker":
                    self.ctx.tasker = NS(controller=self.c, stopping=False)
                elif what == "cancel":
                    self.ctx.tasker.stopping = True
                return True

            with self.subTest(what=what), patch.object(g, "_window_responsive", side_effect=probe), \
                    patch.object(g, "_game_window_placement", side_effect=[self.pos, current]), \
                    patch.object(g, "is_physical_mouse_button_down", side_effect=[False, what == "drag"]):
                self.assertFalse(g._release_window_position(self.c, self.pos, context=self.ctx))
                self.c.post_inactive.assert_not_called()

    def test_build96_clipped_frame_then_slow_release_still_needs_an_independent_fresh_frame(self):
        # Seven probes take 2.1 s before the next frame can even be requested.
        # The next capture still has its own strict 1.8 s stale-frame cutoff.
        fresh = np.full_like(self.image, 120)
        self.c.cached_image = fresh
        self.c.post_inactive.return_value = NS(done=True, succeeded=True)
        for outcome in ("fresh", "lost", "stale", "no_result", "failed"):
            self.now = 0
            self.c.reset_mock()
            self.ctx.tasker.post_stop.reset_mock()
            answers = iter([False] * 6 + [True])

            def probe(hwnd):
                reply = next(answers)
                if not reply:
                    self.advance(.35)
                return reply

            def capture():
                if self.c.post_screencap.call_count == 1:
                    return NS(succeeded=True, get=lambda: self.image)
                if outcome == "stale":
                    self.advance(2.005)
                if outcome == "no_result":
                    return NS(succeeded=True)
                return NS(succeeded=outcome != "failed", get=lambda: None if outcome == "lost" else fresh)

            self.c.post_screencap.return_value.wait.side_effect = capture
            with self.subTest(outcome=outcome), patch.object(g, "_window_responsive", side_effect=probe):
                self.assertIs(g._raw_screencap(self.ctx), fresh if outcome == "fresh" else None)
                self.assertEqual(self.c.post_screencap.call_count, 2)
                self.assertEqual(self.ctx.tasker.post_stop.call_count, int(outcome == "stale"))
                self.c.post_inactive.assert_called_once()

    def test_build96_recovered_pre_input_never_uses_old_image_or_repeats_a_swipe(self):
        self.c.cached_image = np.full_like(self.image, 100)
        self.ctx.run_action = Mock(return_value=NS(success=True))
        for direct in (True, False):
            with patch.object(g, "_window_responsive", side_effect=[False] * 7 + [True]):
                self.assertFalse(g.run_guarded_swipe(
                    self.ctx, "Swipe", (100, 100), (200, 250), use_controller_post_swipe=direct))
        self.c.post_swipe.assert_not_called()
        self.ctx.run_action.assert_not_called()
        self.c.post_inactive.assert_not_called()
        self.ctx.tasker.post_stop.assert_not_called()

    def test_pre_input_late_reply_still_requires_a_fresh_frame(self):
        self.c.cached_image = np.full_like(self.image, 100)
        self.ctx.run_action = Mock(return_value=NS(success=True))
        with patch.object(g, "_window_responsive", side_effect=[False, True]):
            self.assertFalse(g.run_guarded_click(self.ctx, "tap", 155, 675))
        self.ctx.run_action.assert_not_called()
        self.ctx.tasker.post_stop.assert_not_called()

    def test_do_not_queue_release_on_unresponsive_window(self):
        with patch.object(g, "_window_responsive", return_value=False, create=True):
            self.assertFalse(g._release_window_position(self.c, self.pos))
        self.c.post_inactive.assert_not_called()

    def test_async_release_then_fresh_frame(self):
        self.c.post_inactive.return_value = NS(done=True, succeeded=True, wait=Mock(side_effect=AssertionError))
        fresh = self.image.copy()
        fresh[:] = 105
        self.c.post_screencap.return_value.wait.side_effect = [
            NS(succeeded=True, get=lambda: self.image), NS(succeeded=True, get=lambda: fresh)]
        self.assertIs(g._raw_screencap(self.ctx), fresh)
        self.ctx.tasker.post_stop.assert_not_called()

    def test_never_post_window_input_while_dragging_after_timeout(self):
        self.c.cached_image = np.full_like(self.image, 120)
        self.ctx.run_action = Mock(return_value=NS(success=True))
        with patch.object(g, "is_physical_mouse_button_down", return_value=True):
            self.assertFalse(g.run_guarded_click(self.ctx, "click", 155, 675, max_wait_sec=0))
            self.assertFalse(g.run_guarded_swipe(self.ctx, "swipe", (100, 100), (100, 450), max_wait_sec=0))
        self.ctx.run_action.assert_not_called()

    def test_moved_cursor_between_down_and_up_releases_proven_temporary_move(self):
        home = replace(self.pos, window=(312, 160, 2248, 1279), client=(320, 191, 1920, 1080))
        shifted = replace(self.pos, cursor=(225, 467))
        self.ctx.run_action = Mock(return_value=NS(success=True))
        self.c.cached_image = np.full_like(self.image, 100)
        self.c.post_inactive.return_value = NS(done=True, succeeded=True)
        with patch.object(g, "_game_window_placement", side_effect=[home, shifted, shifted] + [shifted] * 4 + [home]):
            self.assertTrue(g.run_guarded_click(self.ctx, "tap", 155, 675))
        self.c.post_inactive.assert_called_once()
        self.ctx.run_action.assert_called_once()
        self.ctx.tasker.post_stop.assert_not_called()

    def test_no_window_probe_in_other_modes(self):
        for method in (1, 64):
            self.c.info = dict(self.info, mouse_method=method)
            self.c.post_screencap.return_value.wait.return_value = NS(succeeded=True, get=lambda: self.image)
            self.assertIsNone(g._raw_screencap(self.ctx))
        self.ctx.tasker.post_stop.assert_not_called()
        self.c.post_inactive.assert_not_called()
