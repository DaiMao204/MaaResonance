import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from maa_resonance.logic import pc_game_launch as launch


class PcGameShortcutTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.game = self.file("安装目录/雷索纳斯.exe")

    def file(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_auto_uses_only_exact_game_link_and_continues_past_broken_or_other_targets(self):
        broken = self.file("桌面/雷索纳斯.lnk")
        self.file("桌面/卸载雷索纳斯.lnk")
        self.file("桌面/雷索纳斯更新器.lnk")
        self.file("桌面/不搜索桌面子目录/雷索纳斯.lnk")
        unrelated = self.file("公共桌面/雷索纳斯.lnk")
        self.file("开始菜单/雷索纳斯/卸载雷索纳斯.lnk")
        valid = self.file("开始菜单/雷索纳斯/雷索纳斯.lnk")
        other = self.file("安装目录/其它程序.exe")
        roots = [(broken.parent, False), (unrelated.parent, False), (self.root / "开始菜单", True)]
        targets = {broken: str(self.root / "丢失.exe"), unrelated: str(other), valid: str(self.game)}
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(launch, "_search_folders", return_value=roots),
            patch.object(launch, "_shortcut_properties", side_effect=lambda path: (targets[path], "", "")) as read,
        ):
            self.assertEqual(launch.find_game_shortcut(), valid)
            self.assertEqual([call.args[0] for call in read.call_args_list], [broken, unrelated, valid])

    def test_manual_link_preserves_its_name_target_arguments_and_working_directory(self):
        link = self.file("自定义/我的启动入口 & (国服).lnk")
        launcher = self.file("自定义/渠道启动器.exe")
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(launch, "_search_folders", side_effect=AssertionError("manual path must not fall back")),
            patch.object(launch, "_shortcut_properties", return_value=(str(launcher), '--game "Resonance"', "")),
            patch.object(os, "startfile", create=True) as start,
        ):
            self.assertEqual(launch.find_game_shortcut(f'"{link}"'), link)
            start.assert_not_called()
            self.assertIsNone(launch.start_game_shortcut(link))
            start.assert_called_once_with(str(link))

    def test_explicit_app_link_may_have_no_executable_path(self):
        link = self.file("入口/应用.lnk")
        for target, app_id in (("", "Vendor.Game_x86!Client"),
                               (r"shell:AppsFolder\Vendor.Game_x86!Client", ""),
                               (r"::{4234d49b-0245-4df3-b780-3893943456e1}\Vendor.Game_x86!Client", "")):
            with (
                self.subTest(target=target, app_id=app_id), patch.object(sys, "platform", "win32"),
                patch.object(launch, "_shortcut_properties", return_value=(target, "", app_id)),
                patch.object(launch, "_installed_shell_app", return_value=True) as installed,
            ):
                self.assertEqual(launch.find_game_shortcut(str(link)), link)
                installed.assert_called_once_with("Vendor.Game_x86!Client")

    def test_unregistered_shell_app_is_rejected_before_launch(self):
        link = self.file("入口/应用.lnk")
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(launch, "_shortcut_properties", return_value=("", "", "Removed.Game!Client")),
            patch.object(launch, "_installed_shell_app", return_value=False),
            patch.object(os, "startfile", create=True) as start,
            self.assertRaisesRegex(launch.PcGameLaunchError, "已经失效"),
        ):
            launch.start_game_shortcut(link)
        start.assert_not_called()

    def test_broken_non_link_maintenance_or_unreadable_selections_never_launch(self):
        link = self.file("桌面/雷索纳斯.lnk")
        uninstall = self.file("安装目录/uninst.exe")
        updater = self.file("安装目录/GameUpdater.exe")
        for selection, target, args in (
            (self.root / "不存在.lnk", self.game, ""), (self.game, self.game, ""), (link, "", ""),
            (link, self.root / "丢失.exe", ""), (link, uninstall, ""), (link, updater, ""),
            (self.file("桌面/卸载雷索纳斯.lnk"), self.game, ""), (link, self.game, "/uninstall"),
            (link, self.file("安装目录/msiexec.exe"), "/x{1234}"),
        ):
            with (
                self.subTest(selection=selection, target=target, args=args), patch.object(sys, "platform", "win32"),
                patch.object(launch, "_shortcut_properties", return_value=(str(target), args, "")),
                patch.object(os, "startfile", create=True) as start,
            ):
                with self.assertRaises(launch.PcGameLaunchError):
                    launch.start_game_shortcut(selection)
                start.assert_not_called()
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(launch, "_shortcut_properties", side_effect=OSError("无法读取")),
            self.assertRaises(launch.PcGameLaunchError),
        ):
            launch.find_game_shortcut(str(link))

    def test_shell_failure_is_reported_without_retry(self):
        link = self.file("桌面/雷索纳斯.lnk")
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(launch, "_shortcut_properties", return_value=(str(self.game), "", "")),
            patch.object(os, "startfile", create=True, side_effect=OSError("打开失败")) as start,
            self.assertRaisesRegex(launch.PcGameLaunchError, "Windows 无法打开"),
        ):
            launch.start_game_shortcut(link)
        start.assert_called_once_with(str(link))

    @unittest.skipUnless(sys.platform == "win32", "Windows Shell property store")
    def test_windows_reads_real_shortcut_with_unicode_path_and_arguments_without_launching(self):
        # Write a genuine Shell Link to a temporary inert file; only metadata is read.
        link = self.root / "雷索纳斯.lnk"
        script = ("$ErrorActionPreference='Stop';$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK_TEST_PATH);"
                  "$s.TargetPath=$env:LINK_TEST_TARGET;$s.WorkingDirectory=$env:LINK_TEST_DIR;"
                  "$s.Arguments='-screen-fullscreen 0';$s.Save()")
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-Command", script], check=True, timeout=20,
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       env={**os.environ, "LINK_TEST_PATH": str(link), "LINK_TEST_TARGET": str(self.game),
                            "LINK_TEST_DIR": str(self.root)})
        target, arguments, _ = launch._shortcut_properties(link)
        self.assertTrue(self.game.samefile(target))  # The Shell expands 8.3 directory aliases.
        self.assertEqual(arguments, "-screen-fullscreen 0")
        with patch.object(os, "startfile") as start:
            self.assertEqual(launch.find_game_shortcut(str(link)), link)
            self.assertFalse(launch._installed_shell_app("MaaResonance.TestNonexistentApp!Client"))
            start.assert_not_called()
