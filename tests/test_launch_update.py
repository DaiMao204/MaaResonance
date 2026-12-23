"""MuMu 1, game 1.7.2, 1920x1080 -> 1280x720. Redacted native OCR from
2026-12-21. Subsequent frames and clock intervals are synthetic, independent of taps.
"""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.offline_agent import offline_agent_import


ROOT = Path(__file__).resolve().parents[1]
PIPE = json.loads((ROOT / "assets/resource/base/pipeline/business/common/state_recovery.json").read_text("utf8"))
SAMPLES = json.loads((ROOT / "tests/fixtures/launch/mumu_update.json").read_text("utf8"))


def entries(frame):
    result = []
    for item in frame["readings"]:
        x, y, w, h = item["box"]
        result.append(dict(item, center_x=x + w / 2, center_y=y + h / 2))
    return result


DOWNLOAD, RETRY, OVERLAY = map(entries, SAMPLES)
TITLE = OVERLAY[1:]
CHECK, PROMPT = map(entries, json.loads((ROOT / "tests/fixtures/launch/mumu_update_check.json").read_text("utf8")))


def stage_frame(label, value):
    return [dict(CHECK[0], text=label), CHECK[1], dict(CHECK[2], text=f"{value}%")]


def matches(name, readings):
    rec = PIPE[name]["recognition"]
    param = rec["param"]
    if rec["type"] == "Or":
        return any(matches(node, readings) for node in param["any_of"])
    if rec["type"] == "And":
        return all(matches(node, readings) for node in param["all_of"])
    x, y, w, h = param.get("roi", (0, 0, 1280, 720))
    return any(x <= e["box"][0] and e["box"][0] + e["box"][2] <= x + w
               and y <= e["box"][1] and e["box"][1] + e["box"][3] <= y + h
               and e["score"] >= param.get("threshold", 0)
               and any(re.search(pattern, e["text"]) for pattern in param["expected"])
               for e in readings)


class RecoveryUpdateTests(unittest.TestCase):
    def test_animated_card_and_faded_title_never_reach_generic_navigation(self):
        for name, node in PIPE.items():
            chain = node.get("next", [])
            if "StateRecoveryTapStartScreen" not in chain:
                continue
            for sample in (DOWNLOAD, RETRY, OVERLAY):
                with self.subTest(name=name, text=sample[0]["text"]):
                    self.assertIn("StateRecoveryWaitUpdate", chain)
                    self.assertTrue(matches("StateRecoveryWaitUpdate", sample))
                    self.assertLess(chain.index("StateRecoveryWaitUpdate"),
                                    min(i for i, n in enumerate(chain) if n.startswith(("StateRecoveryTap", "StateRecoveryClose"))))
        self.assertFalse(matches("StateRecoveryCloseCityPageByOcr", DOWNLOAD))
        for text in ("38.3%", "商会", "5.0%", "点击屏幕进入游戏", "载货量", "交易所"):
            self.assertFalse(matches("StateRecoveryWaitUpdate", [dict(TITLE[0], text=text)]))

    def test_update_expiry_cannot_fall_through_to_another_force_stop(self):
        self.assertEqual(PIPE["StateRecoveryCloseCityPageByOcr"].get("max_hit"), 2)
        self.assertEqual(PIPE["StateRecoveryRestartGameOnce"].get("max_hit"), 1)
        self.assertEqual(PIPE["StateRecoveryTapResourceDownloadConfirm"]["next"], "StateRecoveryWatchDownload")
        for name in ("StateRecoveryWatchDownload", "StateRecoveryWaitUpdate", "StateRecoveryTapStartScreen"):
            self.assertEqual(PIPE[name]["on_error"], "StateRecoveryFailed")
        self.assertEqual(PIPE["StateRecoveryBeforeRestart"]["next"][-2:],
                         ["StateRecoveryRestartGameOnce", "StateRecoveryFailed"])

    def replay(self, sequence, stop_at=None, click=False, attempts=0, *, node="StateRecoveryWaitUpdate",
               trigger=None):
        with offline_agent_import():
            from agent import launch_update_action as launch
        ctx = Mock()
        ctx.tasker.stopping = False
        ctx.get_hit_count.return_value = attempts
        ctx.run_recognition.return_value.hit = False
        pending = iter(sequence)
        now = 0
        seen = []

        def capture(_):
            current = next(pending, sequence[-1])
            seen.append(current)
            return SimpleNamespace(entries=current, shape=(720, 1280), any=lambda: bool(current))

        def wait(_, seconds):
            nonlocal now
            now += seconds
            return stop_at is None or now < stop_at

        with (patch.object(launch, "_raw_screencap", side_effect=capture),
              patch.object(launch, "ocr_roi", side_effect=lambda _, im, *a, **k: im.entries),
              patch.object(launch.time, "monotonic", side_effect=lambda: now),
              patch.object(launch, "sleep_with_stop", side_effect=wait),
              patch.object(launch, "tap_point", return_value=True) as tap):
            if click:
                node = "StateRecoveryTapStartScreen"
            if node == "StateRecoveryTapResourceDownloadConfirm":
                action = launch.RecoveryDownloadAction()
            else:
                action = launch.RecoveryTitleAction() if click else launch.WaitForUpdateAction()
            sub = SimpleNamespace(hit=True, best_result=SimpleNamespace(text=trigger))
            detail = SimpleNamespace(best_result=SimpleNamespace(sub_results=[sub] if trigger else []))
            ok = action.run(ctx, SimpleNamespace(node_name=node, reco_detail=detail))
            return ok, [c.args[2] for c in tap.call_args_list], len(seen), now

    def test_initial_check_hands_off_only_a_stable_first_prompt(self):
        # MuMu frames 5 and 6. The check can end before the agent's first capture.
        self.assertTrue(matches("StateRecoveryWaitUpdate", CHECK))
        self.assertFalse(matches("StateRecoveryWaitUpdate", PROMPT))
        self.assertTrue(matches("StateRecoveryConfirmResourceDownload", PROMPT))
        self.assertEqual(self.replay([PROMPT], trigger=CHECK[0]["text"]), (True, [], 2, 1))
        seq = [CHECK, PROMPT, [], PROMPT, PROMPT]
        self.assertEqual(self.replay(seq)[:3], (True, [], len(seq)))
        self.assertEqual(self.replay(seq, stop_at=3)[:3], (False, [], 2))
        for node in ("StateRecoveryObserveAfterStep001", "StateRecoveryBeforeRestart"):
            chain = PIPE[node]["next"]
            self.assertIn("StateRecoveryConfirmResourceDownload", chain)
            if "StateRecoveryRestartGameOnce" in chain:
                self.assertLess(chain.index("StateRecoveryConfirmResourceDownload"),
                                chain.index("StateRecoveryRestartGameOnce"))

    def test_no_second_handoff_after_submission_or_progress(self):
        for sequence, kwargs in (([CHECK, PROMPT], dict(node="StateRecoveryWatchDownload")),
                                 ([CHECK, PROMPT], dict(attempts=1)),
                                 ([PROMPT], dict(trigger=DOWNLOAD[0]["text"])),
                                 ([CHECK, DOWNLOAD, PROMPT], {}),
                                 ([DOWNLOAD, CHECK, PROMPT], {})):
            with self.subTest(kwargs=kwargs, frame_count=len(sequence)):
                ok, taps, _, elapsed = self.replay(sequence, **kwargs)
                self.assertEqual((ok, taps), (False, []))
                self.assertLessEqual(elapsed, 304)
        seq = [PROMPT, PROMPT, DOWNLOAD, TITLE, TITLE]
        self.assertEqual(self.replay(seq, node="StateRecoveryWatchDownload")[:3], (True, [], len(seq)))

    def test_progress_replaces_confirmation_before_or_during_button_recheck(self):
        chain = PIPE["StateRecoveryConfirmResourceDownload"]["next"]
        self.assertEqual(chain, ["StateRecoveryWaitUpdate", "StateRecoveryTapResourceDownloadConfirm"])
        for frame, destination in ((PROMPT, chain[1]), (DOWNLOAD, chain[0]), (RETRY, chain[0])):
            self.assertEqual(next(n for n in chain if matches(n, frame)), destination)
        self.assertEqual(self.replay([DOWNLOAD], node=chain[1])[:2], (True, []))
        self.assertEqual(self.replay([DOWNLOAD, TITLE, TITLE], node=PIPE[chain[1]]["next"])[:3], (True, [], 3))

    def test_download_input_requires_fresh_unambiguous_evidence(self):
        node = "StateRecoveryTapResourceDownloadConfirm"
        self.assertEqual(PIPE[node]["action"]["param"]["custom_action"], "state_recovery_recheck_download")
        for name in (node, "StateRecoveryConfirmResourceDownload"):
            self.assertEqual(PIPE[name]["on_error"], "StateRecoveryFailed")
        self.assertEqual(self.replay([PROMPT], node=node)[:2], (True, [(665, 505)]))
        self.assertEqual(self.replay([PROMPT], node=node, attempts=1)[:2], (False, []))
        for page in ([], TITLE, DOWNLOAD, PROMPT + DOWNLOAD, PROMPT + [PROMPT[2]],
                     PROMPT + [dict(PROMPT[2], text="验证码")], PROMPT + [dict(PROMPT[2], text="校验失败")],
                     [dict(PROMPT[1], score=.12), PROMPT[2]], [PROMPT[1], dict(PROMPT[2], score=None)]):
            with self.subTest(page=page):
                self.assertEqual(self.replay([page], node=node)[1], [])

    def test_download_and_another_modal_cannot_share_a_confirmation(self):
        # MuMu prompt with injected OCR from another modal. PC and ADB use
        # the same classifier. Even one trusted button can belong to the overlay.
        from maa_resonance.logic.pc_launch_recovery import classify_launch_screen
        node = "StateRecoveryTapResourceDownloadConfirm"
        for text in ("取消", "确认购买", "是否支付", "消耗桦石", "删除账号", "确定使用移动网络下载？"):
            with self.subTest(text=text):
                frame = [*PROMPT, dict(PROMPT[1], text=text, center_y=409)]
                self.assertIsNone(classify_launch_screen(frame).point)
                self.assertEqual(self.replay([frame], node=node)[:2], (False, []))
        stray = [PROMPT[0], dict(PROMPT[1], center_y=90), *PROMPT[2:]]
        self.assertEqual(self.replay([stray], node=node)[:2], (False, []))

    def test_progress_recognition_and_timer_agree_on_fullwidth_slashes(self):
        # Same MuMu boxes, with synthetic OCR substitutions and growing progress.
        for sep in ("/", "／"):
            frames = []
            for i in range(170):
                percent = 38.3 + i * .15
                text = f"[{percent:.1f}%] 14{sep}15({percent*.8501:.2f} MB{sep}85.01 MB) 0.13 MB/s"
                frames.append([dict(DOWNLOAD[0], text=text), *DOWNLOAD[1:3],
                               dict(DOWNLOAD[-1], text=f"{percent:.1f}%")])
            with self.subTest(separator=sep):
                self.assertTrue(matches("StateRecoveryWaitUpdate", frames[0]))
                ok, clicks, _, elapsed = self.replay(frames + [TITLE, TITLE], trigger=frames[0][0]["text"])
                self.assertEqual((ok, clicks), (True, []))
                self.assertGreater(elapsed, 300)

    def test_version_corner_does_not_erase_verify_unpack_or_install_progress(self):
        from maa_resonance.logic.pc_launch_recovery import classify_launch_screen
        seq = [stage_frame("正在下载", 99.9)]
        for label, stage in (("校验文件完整性", "verify"), ("正在解压资源", "unpack"), ("正在安装资源", "install")):
            frames = [stage_frame(label, i * .5) for i in range(1, 170)]
            self.assertEqual(classify_launch_screen(frames[0]).stage, stage)
            seq.extend(frames)
        seq.extend([TITLE, TITLE])
        ok, taps, count, elapsed = self.replay(seq)
        self.assertEqual((ok, taps, count), (True, [], len(seq)))
        self.assertGreater(elapsed, 900)

    def test_update_and_loading_labels_veto_title_recheck_without_percent(self):
        for text in ("正在安装资源", "正在解压资源", "波克士正在清灰", "形态共振"):
            page = TITLE + [dict(OVERLAY[0], text=text)]
            with self.subTest(text=text):
                self.assertTrue(matches("StateRecoveryWaitUpdate", page))
                self.assertEqual(self.replay([page], click=True)[1], [])
                self.assertEqual(self.replay([page, page, TITLE, TITLE])[:3], (True, [], 4))

    def test_only_stable_successor_ends_wait_and_new_progress_extends_deadline(self):
        seq = [RETRY] * 110 + [DOWNLOAD] * 110 + [[], TITLE, OVERLAY, TITLE, TITLE]
        ok, inputs, count, elapsed = self.replay(seq)
        self.assertEqual((ok, inputs, count), (True, [], len(seq)))
        self.assertGreater(elapsed, 300)

    def test_stalled_oscillating_or_cancelled_download_cannot_issue_input(self):
        ok, inputs, _, elapsed = self.replay([DOWNLOAD, RETRY] * 200)
        self.assertEqual((ok, inputs), (False, []))
        self.assertLessEqual(elapsed, 304)
        self.assertEqual(self.replay([DOWNLOAD], stop_at=1)[:3], (False, [], 1))
        self.assertEqual(self.replay([[dict(TITLE[0], text="下载失败")]])[:3], (False, [], 1))

    def test_download_handoff_and_fading_title_have_separate_input_and_observation_limits(self):
        # These three hits belong to the same MuMu invocation. No fresh
        # capture was taken at hit 3 in the failing build. Simulate that
        # the last observed frame (or just its loading line) persists.
        sample = json.loads((ROOT / "tests/fixtures/launch/mumu_title_fade.json").read_text("utf8"))
        pages = [entries(frame) for frame in sample["frames"]]
        first, second, fading = pages
        self.assertTrue(matches("StateRecoveryTapStartScreen", fading))
        self.assertFalse(matches("StateRecoveryWaitLoading", fading))
        self.assertEqual(self.replay([first], click=True, attempts=1)[:2], (True, [(642, 558)]))
        self.assertEqual(self.replay([second], click=True, attempts=2)[:2], (True, [(640, 558)]))
        for page in (fading, fading[:1]):
            with self.subTest(page=page):
                self.assertEqual(self.replay([page], click=True, attempts=3)[:3], (True, [], 1))
        self.assertEqual(self.replay([second, fading], click=True, attempts=3)[:3], (True, [], 2))
        self.assertEqual(self.replay([second], click=True, attempts=3)[:3], (False, [], 2))
        self.assertEqual(self.replay([second], click=True, attempts=3, stop_at=.1)[:3], (False, [], 1))
        self.assertEqual(self.replay([fading], click=True, attempts=8)[:3], (False, [], 1))

    def test_exhausted_title_budget_still_checks_destination_and_stop(self):
        with offline_agent_import():
            from agent import launch_update_action as launch
        ctx = Mock()
        ctx.tasker.stopping = False
        ctx.get_hit_count.return_value = 8
        argv = SimpleNamespace(node_name="StateRecoveryTapStartScreen")
        action = launch.RecoveryTitleAction()
        with patch.object(launch, "tap_point") as tap, patch.object(launch, "_observe") as observe:
            for kind in ("lobby", "notice", "reward", "progress", "manual", "auth", "invalid", "observe"):
                with self.subTest(kind=kind):
                    observe.return_value = launch.LaunchScreen(kind)
                    self.assertEqual(action.run(ctx, argv), kind in ("lobby", "notice", "reward", "progress"))
                    observe.assert_called_once_with(ctx)
                    observe.reset_mock()
            ctx.tasker.stopping = True
            self.assertFalse(action.run(ctx, argv))
            observe.assert_not_called()
            tap.assert_not_called()

    def test_title_relocated_on_fresh_image_and_overlay_is_not_clicked(self):
        self.assertEqual(self.replay([TITLE], click=True)[:2], (True, [(639, 558)]))
        self.assertEqual(self.replay([TITLE], click=True, attempts=3)[:2], (False, []))
        for page in (OVERLAY, RETRY, [], [dict(TITLE[0], text="验证码")]):
            self.assertEqual(self.replay([page], click=True)[1], [])

    def test_title_tap_requires_one_trusted_centered_target(self):
        for page in ([dict(TITLE[0], score=.02)], [dict(TITLE[0], score=None)],
                     [dict(TITLE[0], center_x=320, center_y=461)],
                     [dict(TITLE[0], center_x=320, center_y=461, score=.02), *TITLE],
                     [*TITLE, dict(TITLE[0], center_y=525)]):
            with self.subTest(page=page):
                self.assertEqual(self.replay([page], click=True)[1], [])

    def test_damaged_download_totals_still_block_input_and_restart(self):
        # MuMu 17:17:58–17:18:41. Version and percentage survived four
        # corrupt totals, including a file count merged with a city caption.
        from maa_resonance.logic.pc_launch_recovery import classify_launch_screen
        for value, score, height in ((86.7, .999561, 20), (89.7, .999367, 19),
                                     (89.5, .999368, 20), (89.5, .998598, 19)):
            pair = entries({"readings": [
                dict(box=[37, 657, 96, 19], score=.994568, text="Ver:1.7.947"),
                dict(box=[1186, 600, 56, height], score=score, text=f"{value}%"),
            ]})
            self.assertTrue(matches("StateRecoveryWaitUpdate", pair))
            self.assertFalse(matches("StateRecoveryWaitUpdate", pair[1:]))
            self.assertFalse(matches("StateRecoveryWaitUpdate", pair[:1]))
            # The real confirmation dialog also displays Ver and 0%.
            for zero in ("0%", "0.0%"):
                self.assertFalse(matches("StateRecoveryWaitUpdate", [pair[0], dict(pair[1], text=zero)]))
            screen = classify_launch_screen(pair + TITLE)
            self.assertEqual((screen.kind, screen.progress[0]), ("progress", value))

    def test_last_observation_rechecks_destinations_before_restart(self):
        before = PIPE["StateRecoveryBeforeRestart"]["next"]
        for node in ("StateRecoveryMainMapReadyByTemplate", "StateRecoveryMainMapReadyByOcr",
                     "StateRecoveryTravelInProgress", "StateRecoveryFightActive",
                     "StateRecoveryWaitUpdate", "[JumpBack]StateRecoveryWaitLoading"):
            self.assertLess(before.index(node), before.index("StateRecoveryRestartGameOnce"))
