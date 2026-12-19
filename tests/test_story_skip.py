import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tests.offline_agent import offline_agent_import

from maa_resonance.logic.story_skip import (
    detect_dialogue_choices,
    find_story_confirm_point,
    find_story_skip_point,
    has_story_hud,
    plan_story_skip_step,
)


class StorySkipLogicTest(unittest.TestCase):
    def _connected_frames(self, name="connected"):
        with np.load(Path(__file__).parent / "fixtures/story_choices" / f"{name}.npz", allow_pickle=False) as masks:
            for key in masks:
                image = self._make_blank_frame()
                image[150:560, 329:950] = masks[key][:, :, None]
                yield key, image

    def _ordinary_lines(self, key):
        hud = [{"text": "回顾", "box": [80, 23, 46, 26], "score": .999},
               {"text": "隐藏", "box": [224, 23, 46, 26], "score": .999},
               {"text": "自动", "box": [957, 21, 76, 29], "score": .999},
               {"text": "跳过", "box": [1149, 22, 87, 25] if key == "ch10continue" else [1149, 23, 87, 26],
                "score": .999}]
        dialogue = [{"text": "西蒙", "box": [250, 548, 64, 35], "score": .999},
                    {"text": "请", "box": [252, 588, 28, 21], "score": .993} if "last" in key else
                    {"text": "哼，我的体术也不是白练的", "box": [251, 585, 287, 24], "score": .970}]
        return hud, dialogue

    def _pc_scenery(self):
        frames = dict(self._connected_frames("pc_scenery"))
        hud, _ = self._ordinary_lines("pc")
        hud[-1] = {"text": "跳过", "box": [1149, 21, 88, 29], "score": .999671}
        # Keep OCR geometry, ordering and confidence. Neither actual reply is required.
        dialogue = [{"text": "对白", "box": [254, 587, 674, 22], "score": .924852}]
        lines = [{"text": "下方回答", "box": [519, 370, 232, 21], "score": .987622},
                 {"text": "上方回答", "box": [587, 276, 98, 28], "score": .987977}]
        return frames["choices"], frames["ordinary"], hud, dialogue, lines

    def test_pc_scenery_in_gap_keeps_both_choices_and_plain_dialogue(self):
        choices, ordinary, hud, dialogue, lines = self._pc_scenery()
        for index, y in ((0, 288), (99, 378)):
            self.assertEqual(plan_story_skip_step(choices, hud, dialogue + lines, choice_index=index),
                             dict(action="click", reason="select_choice", choice_count=2, point=(640, y)))
        # Simulate the transition back to dialogue with the dark character layer
        # still visible below the former second row.
        transition = ordinary.copy()
        transition[417:] = choices[417:]
        for image in (ordinary, transition):
            self.assertEqual(plan_story_skip_step(image, hud, dialogue),
                             dict(action="click", reason="click_skip", point=(1193, 36)))
        self.assertEqual(plan_story_skip_step(transition, hud, lines)["action"], "wait")

    def test_pc_scenery_never_masks_a_missing_or_partial_choice(self):
        image, _, hud, dialogue, lines = self._pc_scenery()
        self.assertEqual(plan_story_skip_step(image, [], lines)["action"], "wait")
        for ocr in (lines[:1], lines[1:], [lines[0], dict(lines[1], score=.35)],
                    lines + [{"text": "…", "box": [628, 460, 25, 19], "score": .3}],
                    lines + [{"text": "好", "box": [620, 416, 25, 18], "score": .9}]):
            self.assertEqual(plan_story_skip_step(image, hud, dialogue + ocr)["action"], "wait")
        for fragment in ("missing_top", "missing_bottom", "arrow", "border", "third_row", "second_arrow"):
            with self.subTest(fragment=fragment):
                frame = image.copy()
                if fragment == "missing_top":
                    frame[255:322] = 30
                elif fragment == "missing_bottom":
                    frame[346:413] = 30
                elif fragment == "arrow":
                    frame[419:428, 907:920] = 20
                elif fragment == "border":
                    frame[420:426, 357:922] = 240
                elif fragment == "third_row":
                    frame[465:479] = image[417:431]
                else:
                    frame[346:411, 878:913] = 240
                for index in (0, 99):
                    self.assertEqual(plan_story_skip_step(frame, hud, lines, choice_index=index)["action"], "wait")

    def test_first_and_last_choice_resume_skip_then_exit_after_three_empty_frames(self):
        with offline_agent_import():
            from agent import story_skip_action as story
        choice = dict(self._connected_frames())["mainstory2"]
        lines = [{"text": "我也想打。", "box": [587, 369, 92, 24]},
                 {"text": "干得好。", "box": [598, 277, 73, 28]}]
        for key, followup in self._connected_frames("followup"):
            hud, dialogue = self._ordinary_lines(key)
            index, expected = (99, (640, 379)) if "last" in key else (0, (640, 288))
            args = SimpleNamespace(node_name="StorySkipStart", custom_action_param={"choice_index": index})
            with (
                self.subTest(frame=key),
                patch.object(story, "safe_screencap", side_effect=[choice, choice, followup] + [self._make_blank_frame()] * 3),
                patch.object(story, "_ocr_roi", side_effect=[hud, lines] * 2 + [hud, dialogue] + [[], []] * 3),
                patch.object(story, "_tap_point", return_value=True) as tap,
                patch.object(story, "sleep_with_stop", return_value=True),
            ):
                self.assertTrue(story.StorySkipLoopAction().run(None, args))
                self.assertEqual([call.args[-2:] for call in tap.call_args_list],
                                 [expected, (1192, 34 if key == "ch10continue" else 36)])

    def test_costume_patch_cannot_hide_an_option_or_authorize_a_transition(self):
        image = dict(self._connected_frames("followup"))["ch10"]
        hud, dialogue = self._ordinary_lines("ch10")
        for controls, lines in ((hud[-1:], dialogue), (hud[:-1], dialogue), (hud, []),
                                (hud, dialogue + [{"text": "好", "box": [621, 290, 28, 21], "score": .2}])):
            self.assertEqual(plan_story_skip_step(image, controls, lines)["reason"], "partial_choices")
        for fragment in ("arrow", "border", "second_patch", "second_option", "transition"):
            with self.subTest(fragment=fragment):
                frame = image.copy()
                if fragment == "arrow":
                    frame[308:315, 858:881] = 10
                elif fragment == "border":
                    frame[270:276, 357:922] = 240
                elif fragment == "second_patch":
                    frame[418:428] = frame[306:316]
                elif fragment == "second_option":
                    self._draw_choice_bar(frame, 346, 412)
                else:
                    frame[280:320] = image[306:316].repeat(4, axis=0)
                self.assertEqual(plan_story_skip_step(frame, hud, dialogue)["reason"], "partial_choices")

    def test_mumu_white_background_keeps_both_choices_in_visual_order(self):
        hud = [{"text": "跳过", "box": [1148, 22, 89, 28]}]
        lines = [{"text": "我也想打。", "box": [587, 369, 92, 24], "score": .999},
                 {"text": "干得好。", "box": [598, 277, 73, 28], "score": .991}]
        for key, image in self._connected_frames():
            expected = [(640, 289 if key == "mainstory" else 288), (640, 379)]
            for top, bottom in ((0, 0), (10, -10), (-10, 10)):
                with self.subTest(capture=key, shifts=(top, bottom)):
                    shifted = image.copy()
                    shifted[256:322] = np.roll(image[256:322], top, axis=1)
                    shifted[346:412] = np.roll(image[346:412], bottom, axis=1)
                    self.assertEqual(detect_dialogue_choices(shifted), expected)
                    for index, point in zip((0, 99), expected):
                        self.assertEqual(plan_story_skip_step(shifted, hud, lines, choice_index=index),
                                         dict(action="click", reason="select_choice", point=point, choice_count=2))
            self.assertEqual(plan_story_skip_step(image, [], lines)["reason"], "unverified_choice_hud")
            modal = lines + [{"text": "确定", "box": [930, 483, 66, 25]}]
            self.assertEqual(plan_story_skip_step(image, hud, modal)["reason"], "unverified_dialog")

    def test_connected_choice_repair_rejects_incomplete_or_obscured_rows(self):
        hud = [{"text": "跳过", "box": [1148, 22, 89, 28]}]
        lines = [{"text": "我也想打。", "box": [587, 369, 92, 24]},
                 {"text": "干得好。", "box": [598, 277, 73, 28]}]
        for key, image in self._connected_frames():
            for start, end in ((256, 322), (346, 412)):
                for label, left, right, shade in (("missing", 329, 950, 30), ("bubble", 370, 412, 240),
                                                   ("text", 410, 879, 240), ("arrow", 879, 917, 240)):
                    if label == "arrow" and start == 256 and key == "mainstory":
                        continue  # This unconnected row uses the original bubble-only detector.
                    with self.subTest(capture=key, start=start, erased=label):
                        partial = image.copy()
                        partial[start:end, left:right] = shade
                        for index in (0, 99):
                            self.assertEqual(plan_story_skip_step(partial, hud, lines, choice_index=index),
                                             dict(action="wait", reason="partial_choices"))
            # A bright connection between two options must never merge them into one.
            image[320:348, 357:370] = 240
            image[320:348, 910:920] = 240
            self.assertEqual(plan_story_skip_step(image, hud, lines)["reason"], "partial_choices")

    def _make_blank_frame(self, value: int = 30) -> np.ndarray:
        return np.full((720, 1280, 3), value, dtype=np.uint8)

    def _draw_choice_bar(self, image: np.ndarray, y1: int, y2: int) -> None:
        image[y1:y2, 357:922, :] = 240
        # Simulate left speech-bubble icon & centered text dark pixels
        image[y1 + 16 : y2 - 16, 372:406, :] = 20
        image[y1 + 22 : y2 - 22, 520:760, :] = 30

    def test_has_story_hud_and_skip_point(self):
        top_entries = [
            {"text": "回顾", "box": [80, 23, 46, 25]},
            {"text": "隐藏", "box": [225, 23, 45, 25]},
            {"text": "自动", "box": [961, 23, 45, 27]},
            {"text": "】跳过", "box": [1146, 22, 91, 29]},
        ]
        self.assertTrue(has_story_hud(top_entries))
        self.assertEqual(find_story_skip_point(top_entries), (1192, 36))

        non_story = [{"text": "快速编队", "box": [1045, 41, 65, 19]}]
        self.assertFalse(has_story_hud(non_story))
        self.assertIsNone(find_story_skip_point(non_story))

    def test_replay_merged_controls_never_tap_continuous_play(self):
        hud, _ = self._ordinary_lines("replay")
        for text in ("自动 连播跳过", "自动连播跳过", "连播跳过"):
            merged = hud[:2] + [{"text": text, "box": [957, 19, 278, 30], "score": .98}]
            self.assertEqual(find_story_skip_point(merged), (1190, 36))

    def test_costume_rims_require_dialogue_arrow_and_two_consecutive_frames(self):
        with offline_agent_import():
            from agent import story_skip_action as story
        hud, dialogue = self._ordinary_lines("pc")
        dialogue[0] = {"text": "伊卡菈", "box": [251, 550, 64, 32], "score": .99}
        image = self._make_blank_frame()
        image[232:271, 363:372] = 240
        image[232:271, 910:918] = 240
        image[232:271, 885:910] = 160
        self.assertEqual(plan_story_skip_step(image, hud, dialogue)["action"], "wait")
        for n in range(15):
            image[657+n//2:674-(n+1)//2, 1079+n] = 255
        self.assertEqual(plan_story_skip_step(image, hud, dialogue)["reason"], "dialogue_skip")
        for rows in (dialogue[:1], dialogue[1:], dialogue + [
                {"text": "好", "box": [600, 380, 22, 20], "score": .3}]):
            self.assertEqual(plan_story_skip_step(image, hud, rows)["action"], "wait")
        partial = image.copy()
        partial[256:260, 357:922] = 255
        self.assertEqual(plan_story_skip_step(partial, hud, dialogue)["action"], "wait")
        args = SimpleNamespace(node_name="StorySkipStart", custom_action_param={})
        for frames, expected in [([image, image], [(1192, 36)]), ([image, partial, image], [])]:
            with (
                patch.object(story, "safe_screencap", side_effect=frames + [self._make_blank_frame()] * 3),
                patch.object(story, "_ocr_roi", side_effect=[hud, dialogue] * len(frames) + [[], []] * 3),
                patch.object(story, "_tap_point", return_value=True) as tap,
                patch.object(story, "sleep_with_stop", return_value=True),
            ):
                self.assertTrue(story.StorySkipLoopAction().run(None, args))
                self.assertEqual([c.args[-2:] for c in tap.call_args_list], expected)

    def test_detect_dialogue_choices_finds_bars_even_with_text(self):
        frame = self._make_blank_frame(25)
        self._draw_choice_bar(frame, 256, 322)
        self._draw_choice_bar(frame, 346, 412)

        points = detect_dialogue_choices(frame)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0][0], 640)
        self.assertAlmostEqual(points[0][1], 289, delta=2)
        self.assertAlmostEqual(points[1][1], 379, delta=2)

    def test_plan_story_skip_step_prioritizes_confirm_then_choice_then_skip(self):
        frame = self._make_blank_frame(25)
        self._draw_choice_bar(frame, 256, 322)
        top_entries = [{"text": "跳过", "box": [1148, 22, 89, 28]}]

        # Confirmation dialog takes highest priority
        step_confirm = plan_story_skip_step(
            frame,
            top_entries,
            center_entries=[
                {"text": "是否跳过剧情？", "box": [480, 300, 320, 42]},
                {"text": "确认", "box": [740, 440, 120, 44]},
            ],
        )
        self.assertEqual(step_confirm["reason"], "confirm_skip")
        self.assertEqual(step_confirm["point"], (800, 462))

        # Without dialog, choice bars are selected before clicking skip
        step_choice = plan_story_skip_step(frame, top_entries)
        self.assertEqual(step_choice["reason"], "select_choice")
        self.assertEqual(step_choice["choice_count"], 1)

        # Without choice bars, click skip
        plain_frame = self._make_blank_frame(25)
        step_skip = plan_story_skip_step(plain_frame, top_entries)
        self.assertEqual(step_skip["reason"], "click_skip")
        self.assertEqual(step_skip["point"], (1192, 36))

        # Outside story HUD, exit
        step_exit = plan_story_skip_step(plain_frame, [])
        self.assertEqual(step_exit["action"], "exit")
        self.assertIsNone(find_story_confirm_point([]))


if __name__ == "__main__":
    unittest.main()
