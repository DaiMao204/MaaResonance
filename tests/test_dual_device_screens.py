"""PC FramePool and MuMu ADB captures plus replay of the reported edge cases."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent.utils import input_guard as guard
from agent.utils.recognition import _ocr_entries
from maa_resonance.logic.mainline_quest import mainline_tracking_status, quest_panel_anchor
from maa_resonance.logic.numeric_ocr import accepted_entries
from maa_resonance.logic.story_skip import detect_dialogue_choices, plan_story_skip_step
from tests.offline_agent import offline_agent_import

FIXTURES = Path(__file__).parent / "fixtures/story_choices/dual.npz"


def entry(text, x, y):
    return {"text": text, "box": [x - 30, y - 14, 60, 28]}


class DualScreens(unittest.TestCase):
    def test_real_first_chapter_choices(self):
        # First chapter 考核, both real 1280x720 captures cut to the two dialogue rows.
        with np.load(FIXTURES, allow_pickle=False) as frames:
            for device in ("pc", "mumu"):
                for size in ("short", "long"):
                    with self.subTest(device=device, text=size):
                        image = np.full((720, 1280, 3), 35, np.uint8)
                        image[248:420, 357:922] = frames[f"{device}_{size}"]
                        self.assertEqual(detect_dialogue_choices(image), [(640, 288), (640, 379)])
                        for index, expected_y in [(0, 288), (99, 379)]:
                            step = plan_story_skip_step(image, [entry("跳过", 1190, 32)], choice_index=index)
                            self.assertEqual(step["point"], (640, expected_y))
                        image[270:318, 371:410] = 240
                        self.assertEqual(plan_story_skip_step(image, [entry("跳过", 1190, 32)])["action"], "wait")

    def test_choice_bars_can_slide_independently_but_missing_rows_never_change_the_index(self):
        hud = [entry("跳过", 1190, 32)]
        lines = [entry("事到如今，只能试一试了。反正试一试也不亏。", 640, 288),
                 entry("我相信大家！", 640, 379)]
        with np.load(FIXTURES, allow_pickle=False) as frames:
            for device in ("pc", "mumu"):
                image = np.full((720, 1280, 3), 35, np.uint8)
                image[248:420, 357:922] = frames[f"{device}_long"]
                for first, second in ((10, 0), (-10, 0), (-12, 12), (9, -10)):
                    shifted = image.copy()
                    shifted[248:331] = np.roll(image[248:331], first, axis=1)
                    shifted[331:420] = np.roll(image[331:420], second, axis=1)
                    with self.subTest(device=device, offsets=(first, second)):
                        for index, y in ((0, 288), (99, 379)):
                            step = plan_story_skip_step(shifted, hud, lines, choice_index=index)
                            self.assertEqual((step["choice_count"], step["point"]), (2, (640, y)))
                for start, end in ((248, 331), (331, 420), (248, 420)):
                    clipped = image.copy()
                    clipped[start:end] = 35
                    self.assertEqual(plan_story_skip_step(clipped, hud, lines)["reason"], "partial_choices")
                noisy = lines + [dict(entry("第三行", 639, 461), score=.15)]
                self.assertEqual(plan_story_skip_step(image, hud, noisy)["point"], (640, 288))

    def test_first_sliding_option_with_weak_text_never_reindexes_second(self):
        hud = [entry("跳过", 1190, 32)]
        with np.load(FIXTURES, allow_pickle=False) as frames:
            for device, shift in (("pc", -23), ("mumu", -22)):
                image = np.full((720, 1280, 3), 35, np.uint8)
                image[248:420, 357:922] = frames[f"{device}_short"]
                image[248:331] = np.roll(image[248:331], shift, axis=1)
                for label in ("我相信大家！", "好", "……"):
                    lines = [dict(entry(label, 640 + shift, 288), score=.69), entry("试一试", 640, 379)]
                    step = plan_story_skip_step(image, hud, lines)
                    self.assertEqual((step["choice_count"], step["point"]), (2, (640, 288)))
                    clipped = image.copy()
                    clipped[248:331] = 35
                    self.assertEqual(plan_story_skip_step(clipped, hud, lines)["reason"], "partial_choices")

    def test_visible_choices_with_weak_hud_do_not_authorize_click_or_exit(self):
        with offline_agent_import():
            from agent import story_skip_action as story
        weak = [dict(entry("跳过", 1190, 32), score=.49)]
        lines = [entry("我相信大家！", 640, 288), entry("试一试", 640, 379)]
        with np.load(FIXTURES, allow_pickle=False) as frames:
            for key in frames.files:
                image = np.full((720, 1280, 3), 35, np.uint8)
                image[248:420, 357:922] = frames[key]
                self.assertEqual(plan_story_skip_step(image, [], [])["action"], "wait")
                with (
                    patch.object(story, "safe_screencap", return_value=image),
                    patch.object(story, "sleep_with_stop", return_value=True),
                    patch.object(story, "_ocr_roi", side_effect=[weak, lines] * 4),
                    patch.object(story, "_tap_point") as click,
                ):
                    self.assertFalse(story.StorySkipLoopAction().run(None, SimpleNamespace(node_name="StorySkipStart")))
                    click.assert_not_called()

    def test_untrusted_story_prompt_or_button_does_not_authorize_confirmation(self):
        with offline_agent_import():
            from agent import story_skip_action as story
        prompt = entry("是否跳过本段剧情？", 630, 439)
        confirm = entry("确认", 984, 564)
        for score in (.18, None, True):
            for dialog in ([dict(prompt, score=score), confirm], [prompt, dict(confirm, score=score)],
                           [prompt, confirm, dict(entry("消耗桦石", 622, 400), score=score)]):
                self.assertEqual(plan_story_skip_step(None, [], dialog)["action"], "stop")
        with patch.object(story, "ocr_roi", return_value=[]) as ocr:
            story._ocr_roi(None, object(), "Title", story.STORY_CENTER_OCR_ROI)
        self.assertTrue(ocr.call_args.kwargs["include_score"])

    def test_skip_requires_a_stable_row_and_rejects_payment(self):
        with offline_agent_import():
            from agent import story_skip_action as story
        prompt = entry("是否跳过本段剧情？", 630, 439)
        frames = []
        for y in (550, 564, 565):
            dialog = [prompt, entry("取消", 346, y), entry("确认", 984, y)]
            self.assertEqual(plan_story_skip_step(None, [], dialog)["point"], (984, y))
            for bad in ([*dialog, entry("支付", 820, 390)], [*dialog, entry("确认", 730, y)],
                        [prompt, entry("确认", 984, 564), entry("取消", 346, 450)]):
                self.assertEqual(plan_story_skip_step(None, [], bad)["action"], "stop")
            frames.extend([[], dialog])
        with (
            patch.object(story, "safe_screencap", return_value=object()),
            patch.object(story, "sleep_with_stop", return_value=True),
            patch.object(story, "_ocr_roi", side_effect=frames + [[], []] * 3),
            patch.object(story, "_tap_point", return_value=True) as click,
        ):
            self.assertTrue(story.StorySkipLoopAction().run(None, SimpleNamespace(node_name="StorySkipStart")))
            click.assert_called_once_with(None, "StorySkipStart", 984, 565)

    def test_consistent_score_policy_and_best_duplicate(self):
        entries = [{"text": str(s), "score": s} for s in (None, False, True, -1, 0.49, 0.5, 1, 1.01, "nan", "inf")]
        self.assertEqual([e["score"] for e in accepted_entries(entries)], [0.5, 1])
        self.assertEqual(accepted_entries([{"text": "旧数据"}]), [{"text": "旧数据"}])
        item = entry("25954572", 800, 200)
        info = SimpleNamespace(all_results=[dict(item, score=0.01), entry("2", 700, 250)],
                               filtered_results=[dict(item, score=0.9994)])
        actual = _ocr_entries(SimpleNamespace(reco_detail=info), include_score=True)
        self.assertEqual([(e["text"], e["score"]) for e in actual], [("25954572", .9994), ("2", None)])
        self.assertEqual(accepted_entries(actual), actual[:1])

    def test_mainline_requires_open_category_matching_the_current_button(self):
        title = entry("主线任务", 936, 126)
        tracked = entry("取消追踪", 400, 638)
        self.assertEqual(quest_panel_anchor([entry("任务", 1068, 143)], lobby=True), (1068, 143))
        for text, button, expected in [
            ("未完待续", tracked, "finished"), ("支线任务", tracked, "collapsed"),
            ("8-2 疑影", tracked, "tracked"), ("8-2 疑影", entry("追踪任务", 400, 638), "untracked"),
            ("8-2 疑影", entry("追踪任务", 720, 210), "unknown"),
        ]:
            rows = [title, entry(text, 919, 207), button, entry("8-2疑影", 135, 138)]
            self.assertEqual(mainline_tracking_status(rows), expected)
            self.assertEqual(mainline_tracking_status(rows[1:]), "unknown")

    def test_pc_selected_quest_and_mumu_finished_without_a_title(self):
        # Real PC ROI hits. The old wide crop included part of the target icon.
        category = {"text": "主线任务", "score": 1., "box": [893, 112, 93, 26]}
        side = [category, {"text": "□", "score": .441, "box": [836, 190, 37, 35]},
                {"text": "畅游武林", "score": 1., "box": [81, 116, 141, 40]},
                {"text": "取消追踪", "score": .974, "box": [368, 621, 110, 31]}]
        self.assertEqual(mainline_tracking_status(side + [entry("支线任务", 939, 208)]), "collapsed")
        self.assertEqual(mainline_tracking_status(side), "unknown")
        chapter = {"text": "8-2疑影", "score": .995, "box": [871, 195, 74, 24]}
        self.assertEqual(mainline_tracking_status(side + [chapter]), "unknown")
        selected = {"text": "8-2疑影", "score": .992, "box": [80, 117, 131, 38]}
        rows = [category, chapter, {"text": "7号自由港", "score": .999, "box": [1105, 195, 88, 23]}, selected]
        for button in ({"text": "]追踪任务", "score": .893, "box": [327, 619, 158, 38]},
                       {"text": "追踪任务", "score": .999, "box": [375, 622, 111, 30]}):
            self.assertEqual(mainline_tracking_status([*rows, button]), "untracked")
            self.assertEqual(mainline_tracking_status([*rows, button, side[-1]]), "unknown")
        self.assertEqual(mainline_tracking_status([*rows, side[-1]]), "tracked")
        for score in (.2, None, True):
            self.assertEqual(mainline_tracking_status([*rows, dict(side[-1], score=score)]), "unknown")
            self.assertEqual(mainline_tracking_status([*rows[:-1], dict(selected, score=score), side[-1]]), "unknown")
        self.assertEqual(mainline_tracking_status([category, entry("未完待续", 954, 201)]), "finished")

    def test_unfinished_or_untracked_mainline_does_not_open_map(self):
        with offline_agent_import():
            from agent import mainline_quest_action as main
        frame = np.ones((720, 1280, 3), np.uint8)
        title = entry("主线任务", 936, 126)
        for row, button, proceed in [("未完待续", "取消追踪", False), ("8-2 疑影", "追踪任务", False),
                                     ("8-2 疑影", "取消追踪", True)]:
            ocr = [[entry("任务", 1067, 147)], [title, entry("支线任务", 919, 207)],
                   [title, entry(row, 919, 207)]]
            if row != "未完待续":
                ocr.extend([[entry("8-2疑影", 146, 136)], [entry(button, 423, 638)]])
            if proceed:
                ocr.append([entry("启程", 1170, 658)])
            with (
                patch.object(main, "safe_screencap", return_value=frame),
                patch.object(main, "_ocr_roi", side_effect=ocr) as read,
                patch.object(main, "_matches_scene", return_value=True),
                patch.object(main, "_detect_quest_icon", return_value=None),
                patch.object(main, "sleep_with_stop", return_value=True),
                patch.object(main, "is_top_back_button_visible", return_value=True),
                patch.object(main, "tap_point", return_value=True) as tap,
            ):
                self.assertEqual(main.MainlineLobbyAdvanceAction().run(None, SimpleNamespace(node_name="N")), proceed)
                self.assertEqual([c.args[2] for c in tap.call_args_list],
                                 [(1067, 147), (936, 126), (83, 35)] + ([(1170, 658)] if proceed else []))
                if row != "未完待续":
                    self.assertEqual([c.args[3] for c in read.call_args_list[3:5]],
                                     [[28, 89, 567, 84], [365, 610, 128, 56]])


class CaptureProtection(unittest.TestCase):
    def setUp(self):
        guard.clear_recorded_controller_info()
        self.addCleanup(guard.clear_recorded_controller_info)
        self.image = np.full((720, 1280, 3), 78, np.uint8)
        self.clipped = self.image.copy()
        self.clipped[:, :286] = 0
        self.controller = Mock(info={"type": "win32", "mouse_method": 256}, cached_image=self.clipped)
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(controller=self.controller, stopping=False), run_action=Mock())

    def test_ignore_letterbox_dark_scenes_and_adb(self):
        self.assertEqual(guard.cropped_pc_edge(self.clipped), "左")
        self.assertEqual(guard.cropped_pc_edge(self.clipped[:, ::-1]), "右")
        symmetrical = self.clipped.copy()
        symmetrical[:, -286:] = 0
        self.assertFalse(guard.cropped_pc_edge(symmetrical))
        self.assertFalse(guard.cropped_pc_edge(self.clipped + 4))
        self.controller.info = {"type": "adb"}
        self.controller.post_screencap.return_value.wait.return_value = SimpleNamespace(succeeded=True)
        self.assertIs(guard._raw_screencap(self.ctx), self.clipped)

    def test_reject_click_and_swipe_on_clipped_frame(self):
        self.assertFalse(guard.run_guarded_click(self.ctx, "Click", 10, 20, wait_release=False))
        self.assertFalse(guard.run_guarded_swipe(self.ctx, "Swipe", (10, 20), (140, 20), wait_release=False))
        self.ctx.run_action.assert_not_called()

    def test_window_position_input_requires_a_current_nonblack_720p_frame(self):
        opaque_black = np.zeros((720, 1280, 4), np.uint8)
        opaque_black[:, :, 3] = 255
        for image in (None, np.zeros_like(self.image), opaque_black, self.image[:710],
                      self.image[:, :, :1], self.image[:, :, 0]):
            self.controller.cached_image = image
            self.assertFalse(guard.run_guarded_click(self.ctx, "Click", 10, 20, wait_release=False))
            self.assertFalse(guard.run_guarded_swipe(self.ctx, "Swipe", (10, 20), (140, 20), wait_release=False))
        self.ctx.run_action.assert_not_called()

    def test_retry_and_discard_clipped_frame_without_stale_cache(self):
        for frames, expected in [([self.clipped, self.image], self.image), ([self.clipped] * 4, None), ([None], None)]:
            self.controller.cached_image = self.image
            capture = self.controller.post_screencap.return_value.wait.return_value
            capture.succeeded = True
            capture.get.side_effect = frames
            with patch.object(guard, "sleep_with_stop", return_value=True):
                self.assertIs(guard._raw_screencap(self.ctx), expected)

    def test_first_capture_uses_one_controller_before_asking_for_metadata(self):
        controller = self.controller
        calls = []

        class Tasker:
            stopping = False

            @property
            def controller(self):
                calls.append("controller")
                return controller

        controller.post_screencap.return_value.wait.return_value = SimpleNamespace(
            succeeded=True, get=lambda: calls.append("frame") or self.image)
        self.assertIs(guard._raw_screencap(SimpleNamespace(tasker=Tasker())), self.image)
        self.assertEqual(calls, ["controller", "frame"])

    def test_pc_map_without_icons_is_resampled_once_without_moving(self):
        with offline_agent_import():
            from agent.utils import map_probe as probe
        attempts = [{"step": 1, "candidate_count": 0}]
        with patch.object(probe, "sleep_with_stop", return_value=True) as wait:
            self.assertTrue(probe._recover_sparse_view(self.ctx, self.image, [], attempts, 4))
            attempts.append({"step": 2, "candidate_count": 0})
            self.assertFalse(probe._recover_sparse_view(self.ctx, self.image, [], attempts, 4))
            wait.assert_called_once()
        self.controller.post_swipe.assert_not_called()
        self.controller.post_click.assert_not_called()
