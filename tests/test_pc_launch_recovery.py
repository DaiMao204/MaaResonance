from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


class Frame:
    def __init__(self, entries=(), *, ready_node=None, black=False, shape=(720, 1280)):
        self.entries = entries
        self.ready_node = ready_node
        self.black = black
        self.shape = shape

    def any(self):
        return not self.black


def label(text, x=640, y=560):
    return {"text": text, "center_x": x, "center_y": y}


class PcLaunchRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent_path = str(Path(__file__).resolve().parents[1] / "agent")
        with patch.object(sys, "path", [agent_path, *sys.path]):
            import profile_prestige_action
        cls.agent = profile_prestige_action

    def replay(self, frames, click_result=True):
        clock = 0.0
        pending = iter(frames)
        context = Mock()
        context.run_recognition.side_effect = lambda name, img: Mock(hit=(name == img.ready_node))

        def wait(_context, seconds):
            nonlocal clock
            clock += seconds
            return True

        with ExitStack() as mocks:
            def replace(name, **kwargs):
                return mocks.enter_context(patch.object(self.agent, name, **kwargs))

            mocks.enter_context(patch.object(self.agent.time, "monotonic", side_effect=lambda: clock))
            replace("sleep_with_stop", side_effect=wait)
            capture = replace("_raw_screencap", side_effect=lambda _context: next(pending, frames[-1]))
            ocr = replace("ocr_roi", side_effect=lambda _context, image, *_: image.entries)
            click = replace("run_guarded_click", return_value=click_result)
            log = replace("_append_user_log")
            ok = self.agent.PcLaunchGameRecoverAction().run(context, Mock())
        points = [call.args[2:] for call in click.call_args_list]
        events = [call.kwargs["event"] for call in log.call_args_list]
        return ok, points, events, capture.call_count, ocr.call_count

    def test_auth_always_precedes_title_dialog_and_visible_lobby(self):
        title = Frame([label("点击屏幕进入游戏", 638, 557)])
        for text in ("账号登录", "请 输 入 密 码", "短信登录", "实名认证", "获取验证码", "手机号码", "帳號登入"):
            login = Frame([label(text), label("确认"), *title.entries], ready_node="StateRecoveryMainMapReadyByOcr")
            for frames, expected_points in (([login], []), ([title, login], [(638, 557)])):
                with self.subTest(label=text, frames=len(frames)):
                    ok, clicks, events, _, _ = self.replay(frames)
                    self.assertFalse(ok)
                    self.assertEqual(clicks, expected_points)
                    self.assertEqual(events, ["pc_launch_game_manual_login"])

    def test_only_matching_title_and_download_buttons_get_guarded_clicks(self):
        dialog = Frame([label("需要下载资源包", 522, 310), label("确定", 642, 479)])
        completed = Frame([label("下载已经完成，点击任意位置进入游戏", 636, 562)])
        title = Frame([label("点击屏幕进入游戏", 639, 557)])
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByTemplate")
        ok, clicks, *_ = self.replay([dialog, completed, title, lobby])
        self.assertTrue(ok)
        self.assertEqual(clicks, [(642, 479), (636, 562), (639, 557)])
        ok, clicks, *_ = self.replay([title, lobby], click_result=False)
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 1)

    def test_unknown_partial_dialog_and_stale_title_have_bounded_input(self):
        title = label("点击屏幕进入游戏")
        for entries in ([label("确认")], [label("未知选项")], [title, label("取消")],
                        [label("需要下载资源包"), title], [label("下载已经完成")],
                        [label("需要下载资源包"), label("确认", 13, 10)]):
            with self.subTest(entries=entries):
                ok, clicks, events, attempts, _ = self.replay([Frame(entries)])
                self.assertFalse(ok)
                self.assertEqual(clicks, [])
                self.assertEqual(events, ["pc_launch_game_unrecognized"])
                self.assertLessEqual(attempts, 60)
        ok, clicks, *_ = self.replay([Frame([title])])
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 3)

    def test_native_resource_ocr_glyph_variants_still_require_confirm_in_the_button_area(self):
        text = label("需要下载資源包", 580, 324)
        size = label("资源大小12.5 MB", 580, 370)
        confirm = label("確定", 641, 493)
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        title = Frame([label("點擊螢幕進入遊戲", 640, 556)])
        ok, clicks, *_ = self.replay([Frame([text, size, confirm]), title, lobby])
        self.assertTrue(ok)
        self.assertEqual(clicks, [(641, 493), (640, 556)])
        ok, clicks, *_ = self.replay([Frame([text, label("確認", 41, 494)])])
        self.assertFalse(ok)
        self.assertEqual(clicks, [])

    def test_lobby_travel_and_fight_are_accepted_without_input(self):
        for node in ("StateRecoveryMainMapReadyByOcr", "StateRecoveryMainMapReadyByTemplate",
                     "LaunchGameAlreadyRunningTravelEvent", "LaunchGameAlreadyRunningTravelHud",
                     "LaunchGameAlreadyRunningFightActive"):
            with self.subTest(node=node):
                ok, clicks, *_ = self.replay([Frame(ready_node=node)])
                self.assertTrue(ok)
                self.assertEqual(clicks, [])

    def test_cold_start_waits_through_missing_and_black_frames_but_rejects_wrong_ratio(self):
        black = Frame(black=True)
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByTemplate")
        self.assertEqual(self.replay([None, black, black, None, black, black, lobby]), (True, [], [], 7, 1))
        self.assertEqual(self.replay([black]), (False, [], ["pc_launch_game_frame_failed"], 60, 0))
        self.assertEqual(self.replay([Frame(shape=(720, 1333))]), (False, [], ["pc_launch_game_frame_failed"], 1, 0))
