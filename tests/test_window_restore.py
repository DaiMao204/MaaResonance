"""Temporary Win32 WindowPos displacement, including the 41st build's two-monitor coordinates."""
from contextlib import ExitStack
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent.utils import input_guard as guard
from tests.offline_agent import offline_agent_import
from tools.generate_city_unlock_pipeline import PIPELINE_PATH, generate_pipeline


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
        stack.enter_context(patch.object(guard, "_window_responsive", return_value=True))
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

    def test_city_unlock_releases_window_before_checking_map_controls(self):
        # PC 2027-01-02 12:24. Actual OCR box and clipped client origin.
        # Simulate the cursor alignment and a responsive controller release.
        with offline_agent_import():
            from agent.guarded_click_action import GuardedClickAction
        name = "AccountProfileCityUnlockStart"
        node = json.loads(PIPELINE_PATH.read_text(encoding="utf8"))[name]
        self.assertEqual(node, generate_pipeline()[name])
        self.assertEqual(node["next"], "AccountProfileCityUnlockMapReady")
        self.assertEqual(node["action"], {"type": "Custom", "param": {"custom_action": "guarded_click"}})
        self.home = replace(self.home, window=(17, 26, 1313, 785), client=(25, 57, 1280, 720),
                            monitor=(0, 0, 2560, 1080), desktop=(0, 0, 4000, 1080), cursor=(2295, 444))
        self.current = self.home
        self.shift = replace(self.home, window=(1097, -249, 2393, 510), client=(1105, -218, 1280, 720))
        argv = SimpleNamespace(node_name=name, box=[1172, 652, 37, 20], custom_action_param={})
        action = GuardedClickAction()
        self.assertTrue(action.run(self.ctx, argv))
        self.assertEqual(self.current, self.home)
        self.controller.post_inactive.assert_called_once()
        self.ctx.run_action.assert_called_once()
        self.assertEqual(self.ctx.run_action.call_args.args[1], (1190, 662, 1, 1))
        self.ctx.tasker.stopping = True
        self.assertFalse(action.run(self.ctx, argv))
        self.ctx.run_action.assert_called_once()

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

    def test_build81_remote_tasker_replaces_proxy_on_every_controller_access(self):
        # MaaAgentServer 5.12.1 RemoteTasker::controller() replaces a unique_ptr.
        # The host controller remains the same, but a second lookup invalidates
        # every previous proxy, including one borrowed for direct input.
        host = self.controller

        class RemoteTasker:
            stopping = False
            generation = 0

            @property
            def controller(self):
                self.generation += 1
                owner = self

                class Proxy:
                    _handle = owner.generation

                    def __getattr__(self, name):
                        if self._handle != owner.generation:
                            raise AssertionError("stale controller proxy used for " + name)
                        return getattr(host, name)

                return Proxy()

        self.ctx.tasker = RemoteTasker()
        guard.record_controller_info(self.info)
        self.assertTrue(self.tap())
        self.assertEqual(self.current, self.home)
        self.held.side_effect = [True, False, False, False, False]
        self.assertTrue(guard.run_guarded_swipe(self.ctx, "Swipe", (800, 505), (198, 36),
                                                use_controller_post_swipe=True, wait_release=False))
        self.assertEqual(self.current, self.home)
        self.held.side_effect = None
        del self.ctx.run_action
        self.assertTrue(guard.run_controller_click_guarded(self.ctx, 198, 36, wait_release=False))
        self.assertEqual(self.current, self.home)
        self.assertEqual(host.post_inactive.call_count, 3)
        host.post_swipe.assert_called_once()
        host.post_click.assert_called_once()
        host.post_screencap.assert_not_called()

    def test_build81_rebound_tasker_or_changed_window_method_does_not_release(self):
        guard.record_controller_info(self.info)
        self.controller.info = dict(self.info, mouse_method=128)
        self.assertTrue(self.tap())
        self.controller.info = self.info
        self.current = self.home

        def rebind(*args):
            self.ctx.tasker = SimpleNamespace(controller=self.controller, stopping=False)
            return self.shift_game(*args)

        self.ctx.run_action.side_effect = rebind
        self.assertTrue(self.tap())
        self.controller.post_inactive.assert_not_called()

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

    def test_build79_cursor_left_after_verified_button_up(self):
        moved = replace(self.home, window=(-700, 677, 1236, 1796), client=(-692, 708, 1920, 1080),
                        cursor=(508, 1170))
        away = replace(moved, cursor=(2750, 540))
        # 800,308 in 720p maps exactly to the observed cursor at button-up.
        self.placement.side_effect = [self.home, moved, away, away, away, away, away, self.home]
        self.assertTrue(guard.run_guarded_click(self.ctx, "Tap", 800, 308, wait_release=False))
        self.controller.post_inactive.assert_called_once()
        self.ctx.run_action.assert_called_once()
        self.assertIn("已回到输入前位置", str(self.logs.call_args_list))

    def test_build79_held_then_released_requires_multiple_idle_samples(self):
        self.shift = replace(self.home, window=(307, -590, 2243, 529), client=(315, -559, 1920, 1080),
                             cursor=(612, 344))
        self.held.side_effect = [True, True, False, True, False, False, False, False]
        self.assertTrue(guard.run_guarded_click(self.ctx, "Tap", 198, 602, wait_release=False))
        self.controller.post_inactive.assert_called_once()
        self.assertEqual(self.held.call_count, 8)
        self.assertEqual(self.current, self.home)

    def test_build79_never_release_on_drag_repress_or_unconfirmed_offset(self):
        away = replace(self.shift, cursor=(2711, 420))
        for change in (self.home, replace(away, pid=111), replace(away, client=(3446, 1384, 1920, 1080)),
                       replace(away, monitor=self.home.monitor), replace(away, window=(3438, 1353, 5374, 2472)), None):
            with self.subTest(change=change):
                self.placement.side_effect = [self.home, self.shift, away, away, change]
                self.assertTrue(self.tap())
        for invalid in (replace(away, cursor=(3444, 1365)), away):
            # Never aligned in either observation, despite stable geometry.
            self.placement.side_effect = [self.home, invalid, invalid]
            self.assertTrue(self.tap())
        self.placement.side_effect = [self.home, self.shift] + [replace(away, cursor=(3460, 1366))] * 5
        self.assertTrue(self.tap())  # title bar after an initially aligned press
        self.placement.side_effect = [self.home, self.shift] + [away] * 5
        self.held.side_effect = [False, False, False, True]
        self.assertTrue(self.tap())  # pressed again between idle confirmation and post_inactive
        self.controller.post_inactive.assert_not_called()

    def test_build79_deadline_or_stop_never_authorizes_release(self):
        self.held.return_value = True
        with patch.object(guard, "sleep_with_stop", return_value=True) as delay:
            self.assertTrue(self.tap())
            self.assertLessEqual(sum(call.args[1] for call in delay.call_args_list), 1.21)
        self.current = self.home
        with patch.object(guard, "sleep_with_stop", return_value=False) as delay:
            self.assertTrue(self.tap())
            delay.assert_called_once()
        self.controller.post_inactive.assert_not_called()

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
