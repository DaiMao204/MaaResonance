"""Temporary Win32 WindowPos displacement, including the 41st build's two-monitor coordinates."""
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent.utils import input_guard as guard


class WindowRestoreTest(unittest.TestCase):
    def setUp(self):
        guard.clear_recorded_controller_info()
        self.addCleanup(guard.clear_recorded_controller_info)
        self.home = guard._WindowPlacement(
            123, 1000, (312, 160, 2248, 1279), (320, 191, 1920, 1080),
            (0, 0, 2560, 1440), (0, 0, 5120, 1440), (3744, 1438),
        )
        self.shift = replace(self.home, window=(3439, 1353, 5375, 2472), client=(3447, 1384, 1920, 1080),
                             monitor=(2560, 0, 5120, 1440))
        self.current = self.home
        self.image = np.full((720, 1280, 3), 120, np.uint8)
        self.info = {"type": "win32", "hwnd": 123, "mouse_method": 256}
        self.controller = Mock(info=self.info, cached_image=self.image)
        self.controller.post_inactive.side_effect = self.release
        self.controller.post_swipe.side_effect = self.shift_game
        self.controller.post_click.side_effect = self.shift_game
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(controller=self.controller, stopping=False),
                                   run_action=Mock(side_effect=self.shift_game))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.placement = stack.enter_context(patch.object(guard, "_game_window_placement",
                                                         side_effect=lambda _: self.current))
        self.held = stack.enter_context(patch.object(guard, "is_physical_mouse_button_down", return_value=False))
        stack.enter_context(patch.object(guard, "_window_geometry", return_value=""))
        stack.enter_context(patch.object(guard.time, "sleep"))
        stack.enter_context(patch.object(guard, "sleep_with_stop", return_value=True))
        self.logs = stack.enter_context(patch("builtins.print"))

    def release(self):
        self.current = self.home
        return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True))

    def shift_game(self, *_):
        self.current = self.shift
        return SimpleNamespace(success=True, wait=lambda: SimpleNamespace(succeeded=True))

    def tap(self):
        return guard.run_guarded_click(self.ctx, "Tap", 198, 36, wait_release=False)

    def test_restore_after_each_click_and_swipe_including_direct_controller_paths(self):
        self.assertTrue(self.tap())
        self.assertEqual(self.current, self.home)
        for direct in (False, True):
            self.assertTrue(guard.run_guarded_swipe(self.ctx, "Swipe", (800, 505), (198, 36),
                                                    use_controller_post_swipe=direct, wait_release=False))
            self.assertEqual(self.current, self.home)
        del self.ctx.run_action
        self.assertTrue(guard.run_controller_click_guarded(self.ctx, 198, 36, wait_release=False))
        self.assertEqual(self.current, self.home)
        self.assertEqual(self.controller.post_inactive.call_count, 4)
        log = str(self.logs.call_args_list)
        for marker in ("输入前", "移窗后", "释放后", "虚拟桌面", "显示器", "(3447, 1384, 1920, 1080)"):
            self.assertIn(marker, log)

    def test_release_even_on_failure_without_repeating_the_input(self):
        def fail(*_):
            self.current = self.shift
            raise RuntimeError("action failed after mouse-up")
        self.ctx.run_action.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "mouse-up"):
            self.tap()
        self.assertEqual(self.current, self.home)
        self.controller.post_inactive.assert_called_once()
        self.ctx.run_action.assert_called_once()

    def test_controller_release_error_never_repeats_an_acknowledged_input(self):
        self.controller.post_inactive.side_effect = RuntimeError("disconnected")
        self.assertTrue(self.tap())
        self.ctx.run_action.assert_called_once()
        self.controller.post_inactive.assert_called_once()

    def test_skip_user_drag_reused_window_and_changed_controller(self):
        original = self.shift
        for after in (self.home, replace(original, pid=9001), replace(original, hwnd=456),
                      replace(original, client=(3447, 1384, 1600, 900)),
                      replace(original, cursor=(3500, 1377))):
            self.current, self.shift = self.home, after
            self.assertTrue(self.tap())
        self.current, self.shift = self.home, original
        self.held.return_value = True
        self.tap()
        self.held.return_value = False
        self.current = self.home
        self.controller.info = dict(self.info, hwnd=456)
        guard.record_controller_info(self.info)
        self.tap()
        self.controller.post_inactive.assert_not_called()

    def test_native_input_residue_requires_a_new_complete_capture(self):
        self.current = self.shift
        clipped = self.image.copy()
        clipped[180:] = 0
        job = self.controller.post_screencap.return_value.wait.return_value
        job.succeeded = True
        job.get.side_effect = [clipped, self.image]
        self.assertIs(guard._raw_screencap(self.ctx), self.image)
        self.assertEqual(self.current, self.home)
        self.assertEqual(self.controller.post_screencap.call_count, 2)
        self.controller.post_inactive.assert_called_once()
        self.ctx.run_action.assert_not_called()

    def test_build42_cross_monitor_release_does_not_prove_original_position(self):
        self.current = replace(self.home, window=(2744, 340, 4680, 1459), client=(2752, 371, 1920, 1080),
                               monitor=self.shift.monitor, cursor=(3049, 425))
        self.controller.post_inactive.side_effect = None
        self.controller.post_inactive.return_value.wait.return_value.succeeded = True
        after = replace(self.current, window=(2745, 341, 4681, 1460), client=(2753, 372, 1920, 1080))
        self.placement.side_effect = [self.current, after]
        self.assertFalse(guard._release_window_position(self.controller, self.current, before=self.home))
        self.assertIn("未回到输入前位置", str(self.logs.call_args_list))
        self.controller.post_inactive.assert_called_once()

    def test_build42_late_mouse_release_retries_then_reads_a_fresh_frame(self):
        self.current = replace(self.home, window=(2816, -617, 4752, 502), client=(2824, -586, 1920, 1080),
                               monitor=self.shift.monitor, cursor=(3057, 427))
        clipped = self.image.copy()
        clipped[:391] = 0
        job = self.controller.post_screencap.return_value.wait.return_value
        job.succeeded = True
        job.get.side_effect = [clipped] * 5 + [self.image]
        self.held.side_effect = [True] * 4 + [False]
        self.assertIs(guard._raw_screencap(self.ctx), self.image)
        self.controller.post_inactive.assert_called_once()
        self.assertEqual(self.controller.post_screencap.call_count, 6)
        self.assertEqual(self.current, self.home)
        self.ctx.run_action.assert_not_called()

    def test_no_release_on_last_frame_or_after_manual_move(self):
        clipped = self.image.copy()
        clipped[180:] = 0
        job = self.controller.post_screencap.return_value.wait.return_value
        job.succeeded = True
        job.get.return_value = clipped
        self.current = self.shift
        self.held.side_effect = [True] * 5 + [False]
        self.assertIsNone(guard._raw_screencap(self.ctx))
        self.assertEqual(self.held.call_count, 5)
        self.assertEqual(self.controller.post_screencap.call_count, 6)
        self.held.side_effect = None
        self.placement.side_effect = [self.shift] + [self.home] * 5
        self.assertIsNone(guard._raw_screencap(self.ctx))
        self.controller.post_inactive.assert_not_called()
        self.ctx.run_action.assert_not_called()

    def test_cursor_mode_keeps_original_four_frame_budget(self):
        self.controller.info = dict(self.info, mouse_method=64)
        clipped = self.image.copy()
        clipped[180:] = 0
        job = self.controller.post_screencap.return_value.wait.return_value
        job.succeeded = True
        job.get.return_value = clipped
        self.assertIsNone(guard._raw_screencap(self.ctx))
        self.assertEqual(self.controller.post_screencap.call_count, 4)
        self.controller.post_inactive.assert_not_called()

    def test_cached_image_cannot_substitute_for_new_capture_after_release(self):
        self.current = self.shift
        clipped = self.image.copy()
        clipped[180:] = 0
        self.controller.post_screencap.return_value.wait.side_effect = [
            SimpleNamespace(succeeded=True, get=lambda: clipped),
            SimpleNamespace(succeeded=True),
        ]
        self.assertIsNone(guard._raw_screencap(self.ctx))
        self.controller.post_inactive.assert_called_once()
        self.assertEqual(self.controller.post_screencap.call_count, 2)

    def test_no_release_for_other_controller_modes_or_non_game_windows(self):
        self.placement.side_effect = None
        self.placement.return_value = None
        for info in ({"type": "adb"}, dict(self.info, mouse_method=64, hwnd=0),
                     dict(self.info, mouse_method=1), self.info):
            self.controller.info = info
            self.assertTrue(self.tap())
        self.controller.post_inactive.assert_not_called()


class GameWindowIdentityTest(unittest.TestCase):
    def test_filter_controller_mode_minimized_windows_and_other_titles(self):
        api = Mock()
        info = {"type": "win32", "hwnd": 777, "mouse_method": 256}
        with patch.object(guard, "_USER32", api, create=True):
            for meta in (None, {"type": "adb"}, dict(info, mouse_method=64), dict(info, hwnd=0)):
                self.assertIsNone(guard._game_window_placement(meta))
            api.IsWindow.assert_not_called()
            api.IsWindow.return_value = True
            api.IsIconic.return_value = True
            self.assertIsNone(guard._game_window_placement(info))
            api.IsIconic.return_value = False
            api.IsWindowVisible.return_value = True
            api.GetWindowTextW.side_effect = lambda _, buf, n: setattr(buf, "value", "Other")
            api.GetClassNameW.side_effect = lambda _, buf, n: setattr(buf, "value", "UnityWndClass")
            self.assertIsNone(guard._game_window_placement(info))
            api.GetWindowRect.assert_not_called()
            api.SetCursorPos.assert_not_called()
            api.SetWindowPos.assert_not_called()
