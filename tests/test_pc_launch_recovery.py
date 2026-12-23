from contextlib import ExitStack
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from tests.offline_agent import offline_agent_import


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
        with patch.object(sys, "path", [agent_path, *sys.path]), offline_agent_import():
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
            ocr = replace("ocr_roi", side_effect=lambda _context, image, *_, **kw: image.entries)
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
                    self.assertEqual(events, (["pc_launch_game_clicked_title"] if expected_points else [])
                                     + ["pc_launch_game_manual_login"])

    def test_exchange_toolbar_is_not_a_password_prompt(self):
        # #73 PC stopcheck opening buy page and #72 MuMu sell page, normalized to 720p.
        for title, point, toolbar in (("预计买入", (921, 103), (339, 36)), ("预计卖出", (921, 104), (326, 36))):
            page = [label("我要买", 118, 668), label("交易所", 225, 564), label("我要卖", 336, 669),
                    label(title, *point), label("载货量", 923, 395), label("财富密码", *toolbar)]
            for entries in (page, page[:-1]):
                self.assertEqual(self.replay([Frame(entries)]), (True, [], [], 1, 1))
            for text in ("密码", "请输入密码", "账号登录", "请输入验证码", "安全验证", "身份验证", "财富密码"):
                with self.subTest(title=title, overlay=text):
                    self.assertEqual(self.replay([Frame([*page, label(text)])])[:3],
                                     (False, [], ["pc_launch_game_manual_login"]))
            for entries in (page[1:], [*page[:-1], label("账户密码", *toolbar)], [page[-1]]):
                self.assertEqual(self.replay([Frame(entries)])[:3], (False, [], ["pc_launch_game_manual_login"]))
            self.assertEqual(self.replay([Frame([*page, label("确认"), label("取消")])])[:2], (False, []))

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

    def test_real_cold_start_splash_and_title_fading_over_loading(self):
        completed = Frame([label("下载已经完成，点击任意位置进入游戏", 636, 562)])
        title = label("点击屏幕进入游戏", 639, 557)
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        frames = [completed, completed, Frame([label("列车调度指令传输中"), label("0%")]),
                  Frame([title]), Frame([label("正在环境中生成猫毛"), title]),
                  Frame([label("正在为列车内的乘宵告成家制巷ta抱atyx请勿惊扰猫咪"), title]),
                  Frame([label("94%", 1208, 667), title]), lobby, lobby]
        ok, clicks, _, captures, _ = self.replay(frames)
        self.assertTrue(ok)
        self.assertEqual(clicks, [(636, 562), (636, 562), (639, 557)])
        self.assertEqual(captures, len(frames))
        for overlay in (frames[4], frames[5], frames[6]):
            self.assertEqual(self.replay([overlay, lobby, lobby])[:2], (True, []))

    def test_real_update_completion_and_partially_read_loading_tip(self):
        # PC 1.7.2, 1920x1080 -> 1280x720, 2026-12-21 17:17:08.
        # Frame 6 offers entry after the download. Frame 9 overlays a cat
        # animation on the title. Native OCR missed 生 and 毛 in the tip.
        path = Path(__file__).parent / "fixtures/launch/pc_update.json"
        samples = json.loads(path.read_text("utf8"))
        frames = []
        for index in ("1", "1", "5", "6", "7", "8", "9"):
            rows = []
            for item in samples[index]:
                x, y, w, h = item["box"]
                rows.append(dict(item, center_x=x + w / 2, center_y=y + h / 2))
            frames.append(Frame(rows))
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        ok, clicks, _, count, _ = self.replay(frames + [lobby, lobby])
        self.assertEqual((ok, count), (True, len(frames) + 2))
        self.assertEqual(clicks, [(665, 505), (637, 558), (40, 360), (640, 558)])
        self.assertEqual(self.replay([frames[-1], lobby, lobby])[:2], (True, []))

    def test_89_activity_left_open_only_uses_visible_home_not_draw_buttons(self):
        page = Frame([label("限时活动", 158, 96), label("经营活动", 186, 682),
                      label("常规活动", 187, 576), label("剧情活动", 186, 628),
                      label("转动10次", 971, 600)])
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        with patch("maa_resonance.logic.daily_routine.is_top_home_button_visible", return_value=True), \
             patch("maa_resonance.logic.daily_routine.is_top_back_button_visible", return_value=True):
            ok, clicks, *_ = self.replay([page, lobby, lobby])
            self.assertTrue(ok)
            self.assertEqual(clicks, [(198, 36)])
            self.assertEqual(self.replay([page])[1], [(198, 36)] * 2)
            for blocker in ("确认", "验证码", "退出游戏"):
                self.assertEqual(self.replay([Frame([*page.entries, label(blocker)])])[1], [])
        with patch("maa_resonance.logic.daily_routine.is_top_home_button_visible", return_value=False):
            self.assertEqual(self.replay([page])[1], [])

    def test_lobby_durability_is_not_a_stale_title_loading_overlay(self):
        lobby = Frame([label("94%", 740, 668)], ready_node="StateRecoveryMainMapReadyByOcr")
        self.assertEqual(self.replay([lobby, lobby])[:2], (True, []))

    def test_spent_input_budget_does_not_end_observation_or_extend_deadline(self):
        title = Frame([label("点击屏幕进入游戏")])
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByTemplate")
        for overlay in (title, Frame([label("获得物品", 640, 199), label("触碰空白区域退出", 640, 673)])):
            ok, clicks, _, count, _ = self.replay([overlay] * 6 + [lobby, lobby])
            self.assertTrue(ok)
            self.assertEqual((len(clicks), count), (3, 8))
            ok, clicks, _, count, _ = self.replay([overlay])
            self.assertFalse(ok)
            self.assertEqual(len(clicks), 3)
            self.assertLessEqual(count, 64)
        ok, clicks, events, *_ = self.replay([title] * 4 + [Frame([label("短信登录")]), lobby])
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 3)
        self.assertEqual(events[-1], "pc_launch_game_manual_login")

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

    def test_update_advances_over_initial_timeout_then_enters_lobby(self):
        # Use the PC download heading location, not label()'s title-screen default.
        dialog = Frame([label("需要下載更新（共23.2MB）", 632, 360), label("確認", 642, 479)])
        early = Frame([label("(12.3%)333/910(5.7MB/23.2MB)0.6MB/s")])
        later = Frame([label("(14.3%)355/910(6.2MB/23.2MB)0.8MB/s")])
        verify = Frame([label("校驗文件完整性...")])
        install = Frame([label("安裝資源")])
        title = Frame([label("下载已经完成，点击任意位置进入游戏", 638, 557)])
        notice = Frame([label("公告", 500, 95), label("资讯", 300, 95), label("触碰空白区域退出", 640, 655)])
        reward = Frame([label("月卡每日领取", 630, 208), label("点击空白处关闭", 640, 650)])
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        frames = [dialog] + [early]*110 + [later]*110 + [verify]*110 + [install]*110 + [title, notice, reward, lobby]
        ok, clicks, events, *_ = self.replay(frames)
        self.assertTrue(ok)
        self.assertEqual(clicks, [(642, 479), (638, 557), (40, 360), (40, 360)])
        for item in ("download", "notice", "title", "reward"):
            self.assertIn("pc_launch_game_clicked_" + item, events)

    def test_first_download_prompt_is_submitted_once_and_only_before_progress(self):
        dialog = Frame([label("需要下载资源包", 522, 310), label("确认", 642, 479)])
        check = Frame([label("正在检测更新", 90, 601)])
        progress = Frame([label("正在下载", 90, 601), label("60%", 1205, 610)])
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        for sequence, points in (([check, dialog, dialog, dialog, progress, dialog], [(642, 479)]),
                                 ([progress, dialog, dialog], []), ([progress, check, dialog], [])):
            ok, taps, _, count, _ = self.replay(sequence + [lobby, lobby])
            self.assertEqual((ok, taps, count), (True, points, len(sequence) + 2))
        ok, taps, events, _, _ = self.replay([dialog])
        self.assertEqual((ok, taps, events[-1]), (False, [(642, 479)], "pc_launch_game_update_timeout"))

    def test_no_download_input_on_ambiguous_button_or_masked_title(self):
        prompt = label("需要下载资源包", 522, 310)
        button = label("确认", 642, 479)
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        for conflict in ([label("需要下載更新（共23.2MB）", 640, 560), button],
                         [prompt, button, label("确认购买", 640, 396)]):
            self.assertEqual(self.replay([Frame(conflict), lobby, lobby])[1], [])
        pages = [[prompt, button, label("确定", 712, 472)], [dict(prompt, score=.01), button],
                 [prompt, dict(button, score=None)], [prompt, button, label("正在下载")],
                 [prompt, button, label("Ver:1.7.947", 81, 670), label("13%", 1192, 610)]]
        for text in ("波克士正在清灰", "形态共振", "正在解压资源", "正在安装资源"):
            pages.append([label("点击屏幕进入游戏"), label(text, 640, 674)])
        for page in pages:
            with self.subTest(page=page):
                self.assertEqual(self.replay([Frame(page)] * 3 + [lobby, lobby])[:2], (True, []))

    def test_verification_and_install_keep_independent_progress_with_version_visible(self):
        def update(stage, percent):
            return Frame([label("Ver:1.7.947", 80, 667), label(stage, 135, 612), label(f"{percent}%", 1210, 610)])

        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        sequence = [update("正在下载", 99.9)]
        for label_text in ("校验文件完整性", "资源解压", "安装资源"):
            sequence.extend(update(label_text, i * .5) for i in range(1, 170))
        ok, taps, _, count, _ = self.replay(sequence + [lobby, lobby])
        self.assertEqual((ok, taps, count), (True, [], len(sequence) + 2))

    def test_stalled_percent_files_and_bytes_never_extend_wait_for_speed_or_animated_dots(self):
        frames = [Frame([label(f"(10%)20/120(5MB/50MB){speed}KB/s")]) for speed in range(1, 201)]
        ok, clicks, events, captures, _ = self.replay(frames)
        self.assertFalse(ok)
        self.assertEqual(clicks, [])
        self.assertIn("pc_launch_game_update_timeout", events)
        self.assertEqual(captures, 150)
        dots = [Frame([label("校验文件完整性" + "."*(i%3+1))]) for i in range(200)]
        self.assertEqual(self.replay(dots)[3], 150)

    def test_new_progress_is_bounded_by_the_whole_session_limit(self):
        frames = [Frame([label(f"(10%){i}/9999(1MB/100MB)20KB/s")]) for i in range(1900)]
        ok, clicks, events, captures, _ = self.replay(frames)
        self.assertFalse(ok)
        self.assertEqual(clicks, [])
        self.assertEqual(captures, 1800)
        self.assertIn("pc_launch_game_update_timeout", events)

    def test_manual_update_prompts_precede_any_background_button_or_lobby(self):
        for text in ("客户端版本过低，请下载最新客户端", "是否清除当前下载内容？", "取消下载，即将退出游戏",
                     "下载失败，是否重试？", "文件校验不通过，下载重试？"):
            with self.subTest(text=text):
                page = Frame([label(text), label("需要下载更新（共12MB）"), label("确认", 640, 480),
                              label("点击屏幕进入游戏")], ready_node="StateRecoveryMainMapReadyByOcr")
                self.assertEqual(self.replay([page])[:3], (False, [], ["pc_launch_game_manual_update"]))

    def test_announcement_requires_a_heading_and_a_separate_dismiss_control(self):
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        close = label("关闭", 1090, 98)
        header = label("更新公告", 600, 105)
        ok, clicks, *_ = self.replay([Frame([close, header]), lobby])
        self.assertTrue(ok)
        self.assertEqual(clicks, [(1090, 98)])
        for content in ([close], [label("更新公告", 600, 460), close],
                        [header, label("关闭", 622, 385)], [header, label("触碰空白区域退出", 600, 350)]):
            with self.subTest(content=content):
                self.assertEqual(self.replay([Frame(content)])[0:2], (False, []))

    def test_visible_lobby_must_stay_uncovered_across_the_delayed_calendar(self):
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        calendar = Frame([label("每日签到奖励", 436, 100), label("本月累计签到", 687, 91),
                          label("今日奖励", 891, 493), label("触碰空白区域退出", 655, 682)],
                         ready_node=lobby.ready_node)
        loading = Frame([label("正在环境中生成貓毛"), label("点击屏幕进入游戏")])
        frames = [lobby, calendar, loading, lobby, Frame(black=True), lobby, lobby]
        ok, clicks, events, captures, _ = self.replay(frames)
        self.assertTrue(ok)
        self.assertEqual(clicks, [(40, 360)])
        self.assertEqual(events, ["pc_launch_game_clicked_reward"])
        self.assertEqual(captures, 7)
        # A readable blank-area prompt without a known heading still obscures the lobby.
        unidentified = Frame([label("触碰空白区域退出", 655, 682)], ready_node=lobby.ready_node)
        self.assertEqual(self.replay([lobby, unidentified])[:2], (False, []))

    def test_promotion_after_login_rewards_rechecks_lobby_without_opening_event(self):
        lobby = Frame(ready_node="StateRecoveryMainMapReadyByOcr")
        reward = Frame([label("获得物品", 630, 130), label("触碰空白区域退出", 640, 684)])
        cta = label("前往活动", 940, 612)
        for controls, point in (([cta], (40, 360)), ([cta, label("关闭", 1090, 98)], (1090, 98))):
            promo = Frame(controls, ready_node=lobby.ready_node)
            ok, clicks, events, captures, _ = self.replay([reward, lobby, promo, lobby, lobby])
            self.assertTrue(ok)
            self.assertEqual(clicks, [(40, 360), point])
            self.assertEqual(captures, 5)
            self.assertIn("pc_launch_game_clicked_promotion", events)
        for controls in ([cta, label("购买")], [cta, label("确认")],
                         [cta, label("账号登录")], [label("前往活动", 625, 95)]):
            with self.subTest(controls=controls):
                self.assertEqual(self.replay([Frame(controls, ready_node=lobby.ready_node)])[:2], (False, []))
        self.assertEqual(self.replay([Frame([cta])])[:2], (False, [(40, 360)]*3))

    def test_weak_promotion_cannot_block_or_prove_a_lobby(self):
        for score in (.18, None, True):
            with self.subTest(score=score):
                weak = dict(label("前往活动", 940, 612), score=score)
                self.assertEqual(self.replay([Frame([weak])])[:2], (False, []))
                lobby = Frame([weak], ready_node="StateRecoveryMainMapReadyByOcr")
                ok, clicks, _, captures, _ = self.replay([lobby])
                self.assertTrue(ok)
                self.assertEqual((clicks, captures), ([], 2))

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
        self.assertEqual(self.replay([None, black, black, None, black, black, lobby]), (True, [], [], 8, 2))
        self.assertEqual(self.replay([black]), (False, [], ["pc_launch_game_frame_failed"], 60, 0))
        self.assertEqual(self.replay([Frame(shape=(720, 1333))]), (False, [], ["pc_launch_game_frame_failed"], 1, 0))
