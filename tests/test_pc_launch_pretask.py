from contextlib import nullcontext
import json
from unittest import TestCase
from unittest.mock import Mock, call, patch

from agent import pc_launch_game as launch


class PcLaunchPretaskTest(TestCase):
    def setUp(self):
        self.native_slot = launch.launch_slot
        self.slot = self.enterContext(patch.object(launch, "launch_slot", return_value=nullcontext(True)))
        self.read_window = launch.game_window_state
        self.window = self.enterContext(patch.object(launch, "game_window_state"))
        self.find = self.enterContext(patch.object(launch, "find_game_shortcut"))
        self.start = self.enterContext(patch.object(launch, "start_game_shortcut"))
        self.sleep = self.enterContext(patch.object(launch.time, "sleep"))

    def test_only_the_restored_visible_game_window_is_ready(self):
        user32 = Mock()
        self.enterContext(patch.object(launch.ctypes, "WinDLL", return_value=user32, create=True))
        user32.FindWindowW.side_effect = [None, 42, 42, 42]
        user32.IsIconic.side_effect = [False, False, True]
        user32.IsWindowVisible.side_effect = [False, True]
        self.assertEqual([self.read_window() for _ in range(3)], ["missing", "opening", "ready"])
        with self.assertRaisesRegex(launch.PcGameLaunchError, "还原"):
            self.read_window()
        self.assertEqual(user32.FindWindowW.call_args_list, [call("UnityWndClass", "雷索纳斯")] * 4)

    def test_existing_window_and_window_which_opens_during_lookup(self):
        for states, lookups in ((["ready"], 0), (["opening", "ready"], 0), (["missing", "opening", "ready"], 1)):
            with self.subTest(states=states):
                self.find.reset_mock()
                self.window.side_effect = states
                launch.ensure_game_window("")
                self.assertEqual(self.find.call_count, lookups)
                self.start.assert_not_called()

    def test_overlapping_requests_start_once_and_wait_for_the_visible_window(self):
        kernel = Mock()
        kernel.CreateMutexW.side_effect = [100, 101]
        self.enterContext(patch.object(launch.ctypes, "WinDLL", return_value=kernel, create=True))
        self.enterContext(patch.object(launch.ctypes, "set_last_error", create=True))
        self.enterContext(patch.object(launch.ctypes, "get_last_error", side_effect=[0, 183], create=True))
        self.slot.side_effect = self.native_slot
        self.window.side_effect = ["missing", "missing", "missing", "opening", "ready", "ready"]
        self.start.side_effect = lambda _: launch.ensure_game_window("second.lnk")
        launch.ensure_game_window("first.lnk")
        self.find.assert_called_once_with("first.lnk")
        self.start.assert_called_once_with(self.find.return_value)
        self.sleep.assert_called_once_with(0.5)
        self.assertEqual(kernel.CreateMutexW.call_args_list[0], kernel.CreateMutexW.call_args_list[1])
        self.assertEqual(kernel.CloseHandle.call_args_list, [call(101), call(100)])

    def test_wait_times_out_without_another_launch(self):
        self.window.return_value = "missing"
        with patch.object(launch.time, "monotonic", side_effect=[5, 5, 5.5, 6]):
            with self.assertRaisesRegex(launch.PcGameLaunchError, "等待 1 秒"):
                launch.ensure_game_window("", timeout=1)
        self.start.assert_called_once_with(self.find.return_value)
        self.assertEqual(self.sleep.call_args_list, [call(0.5), call(0.5)])

    def test_discovery_failure_explains_where_to_enter_the_shortcut(self):
        self.find.side_effect = launch.PcGameLaunchError("未找到快捷方式")
        self.window.return_value = "missing"
        with self.assertRaisesRegex(launch.PcGameLaunchError, "打开 PC 游戏（连接前）.*[.]lnk") as error:
            launch.ensure_game_window("")
        self.assertIn("未找到快捷方式", str(error.exception))
        self.start.assert_not_called()

    def test_mxu_input_json_preserves_windows_paths_and_rejects_invalid_shapes(self):
        path = r"C:\Users\Public\Desktop\雷索纳斯 测试.lnk"
        launch_window = self.enterContext(patch.object(launch, "ensure_game_window"))
        popup = Mock()
        self.enterContext(patch.object(launch.ctypes, "windll", popup, create=True))
        self.enterContext(patch.object(launch.sys, "platform", "win32"))
        self.enterContext(patch("builtins.print"))
        for args, expected in (([], ""), (['{}'], ""), ([json.dumps({"PcGameShortcut": {"path": path}})], path)):
            with self.subTest(args=args):
                self.assertEqual(launch.main(args), 0)
                launch_window.assert_called_once_with(expected)
                launch_window.reset_mock()
        for raw in ('{', '[]', '{"PcGameShortcut":null}', '{"PcGameShortcut":{"path":42}}'):
            with self.subTest(raw=raw):
                self.assertEqual(launch.main([raw]), 1)
                launch_window.assert_not_called()
                popup.user32.MessageBoxW.assert_called_once()
                popup.reset_mock()
