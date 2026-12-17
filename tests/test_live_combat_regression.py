"""Replay the combat, activity and dialogue screens from the simulator review."""
from contextlib import ExitStack
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import battle_autoplay_action as autoplay, coop_assault_action as coop
    from agent import event_stage_farm_action as stage, event_story_daily_action as story
    from agent import mainline_quest_action as main, story_skip_action as skip


RES = Path(__file__).resolve().parents[1] / "assets/resource"


def pipeline(path):
    return json.loads((RES / "base/pipeline" / path).read_text(encoding="utf-8"))


def row(text, x, y, w, h, score=0.99):
    return dict(text=text, x=x, y=y, w=w, h=h, score=score)


def boss_map(remaining="5/5"):
    return [
        row("当前剩余讨伐次数", 996, 26, 160, 25), row(remaining, 1170, 25, 60, 25),
        row("已击杀", 201, 194, 61, 32), row("莉耶芙", 198, 270, 68, 26),
        row("玛丽·安", 600, 419, 77, 24), row("100%", 566, 485, 151, 37),
        row("玛丽·苏", 1012, 272, 65, 24), row("100%", 1014, 334, 80, 28),
    ]


class LiveCombatRegressionTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.argv = SimpleNamespace(node_name="Replay", task_detail=SimpleNamespace(task_id=id(self)),
                                    custom_action_param={}, image=object())
        self.mocks = self.enterContext(ExitStack())

    def stub(self, module, **values):
        return {k: self.mocks.enter_context(patch.object(module, k, return_value=v)) for k, v in values.items()}

    def test_boss_lock_beats_full_hp_and_fixed_target_never_substitutes(self):
        image = np.full((720, 1280, 3), 70, dtype=np.uint8)
        image[294:317, 622:656] = 211
        image[299:307, 635:643] = 70
        image[281:284, 630:648] = 211
        slots = coop.parse_coop_boss_slots(boss_map(), image)
        self.assertEqual([slot["locked"] for slot in slots], [False, True, False])
        self.assertEqual(coop.choose_coop_boss_slot(slots)["name"], "玛丽·苏")
        self.assertIsNone(coop.choose_coop_boss_slot(slots, "center"))
        image[299:307, 635:643] = 211
        self.assertFalse(coop.parse_coop_boss_slots(boss_map(), image)[1]["locked"])
        self.assertTrue(coop.parse_coop_boss_slots(boss_map() + [row("未解锁", 610, 300, 60, 20)])[1]["locked"])

    def test_next_boss_requires_auto_preference_and_fresh_map_with_same_quota(self):
        stubs = self.stub(coop, safe_screencap=None, ocr_roi=[], sleep_with_stop=True, tap_point=True,
                          _wait_for_prepare=None, _select_difficulty_and_enter=True)
        stubs["ocr_roi"].side_effect = lambda ctx, image, name, roi: image
        for pref, next_frame, expected in (
            ("alive_first", boss_map(), True), ("alive_first", boss_map("4/5"), False),
            ("alive_first", [], False), ("center", boss_map(), False),
        ):
            with self.subTest(preference=pref, frame=next_frame):
                self.argv.custom_action_param = {"boss_preference": pref}
                stubs["safe_screencap"].side_effect = [boss_map(), next_frame]
                stubs["_wait_for_prepare"].side_effect = [None, object()]
                stubs["tap_point"].reset_mock()
                stubs["_select_difficulty_and_enter"].reset_mock()
                result = coop.CoopAssaultPrepareAndEnterAction().run(self.ctx, self.argv)
                self.assertEqual(result.success, expected)
                taps = [c.args[2][0] for c in stubs["tap_point"].call_args_list]
                self.assertEqual(taps, [638, 1044] if expected else [638])
                self.assertEqual(stubs["_select_difficulty_and_enter"].call_count, int(expected))

    def test_miniscape_preview_opens_hub_then_carousel_and_verifies_result(self):
        stubs = self.stub(stage, safe_screencap=None, ocr_roi=[], tap_point=True, sleep_with_stop=True)
        def read(ctx, image, name, roi, **kwargs):
            if image == "preview" and roi == stage.MINISCAPE_ENTER_ROI:
                return [row("进入活动", 1001, 488, 99, 36)]
            if image == "hub" and roi == stage.MINISCAPE_BREAK_BTN_ROI:
                return [row("BREAK THE MINISCAPE", 1095, 636, 140, 17), row("破坏箱庭", 1115, 613, 87, 24)]
            if image == "list":
                return [row("调查报告1", 200, 345, 130, 33)]
            return [row("奖励预览", 1115, 613, 87, 24)]
        stubs["ocr_roi"].side_effect = read
        for frames, success, taps in (
            (["preview", "hub", "list"], True, [(1050, 506), (1158, 625)]),
            (["preview"] * 6, False, [(1050, 506)]),
            (["hub"] + ["reward"] * 5, False, [(1158, 625)]),
            (["reward"] * 6, False, []),
        ):
            with self.subTest(frames=frames):
                stubs["safe_screencap"].side_effect = frames
                stubs["tap_point"].reset_mock()
                self.assertEqual(stage._open_miniscape_carousel(self.ctx, "hub"), success)
                self.assertEqual([c.args[2] for c in stubs["tap_point"].call_args_list], taps)

    def test_prerequisite_lock_stops_before_or_after_stage_selection(self):
        locked = [row("需解锁前置关卡", 908, 551, 200, 35)]
        challenge = [row("进入挑战", 970, 550, 115, 36)]
        self.assertIsNone(stage.find_stage_enter_button_point(locked + challenge))
        self.assertFalse(stage.is_stage_list_screen_entries(locked + [row("调查报告7", 100, 230, 120, 34)]))
        stubs = self.stub(stage, safe_screencap=object(), ocr_roi=locked, tap_point=True, open_activity_hub=True)
        self.assertFalse(stage.EventStageFarmNavigateAction().run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()
        stubs["open_activity_hub"].assert_not_called()
        nodes = pipeline("daily/event_stage_farm.json")
        order = nodes["EventStageFarmLoop"]["next"]
        self.assertLess(order.index("EventStageFarmPrerequisiteLocked"), order.index("EventStageFarmBattleAuto"))
        guard = nodes["EventStageFarmPrerequisiteLocked"]
        self.assertIn(guard["expected"][0], locked[0]["text"])
        self.assertEqual(guard["custom_action"], "daily_activity_return_to_lobby")
        self.assertNotIn("next", guard)

    def test_six_finished_cards_require_swipe_and_verification_of_seventh(self):
        stubs = self.stub(story, safe_screencap=None, ocr_roi=[], swipe_points=True, sleep_with_stop=True,
                          tap_point=True, return_to_lobby=True)
        for number, text, success, done in (
            ("07", "开始取景", True, False), ("07", "明日登录解锁", True, True),
            ("06", "取景完成", False, False), ("07", "未知", False, False),
        ):
            with self.subTest(number=number, text=text):
                def read(ctx, image, name, roi):
                    if roi == story.FROSTING_LAST_NUMBER_ROI:
                        return [{"text": number if image == "tail" else "06"}]
                    if roi == story.FROSTING_CARDS_ROI:
                        return [row(text if i == 5 and image == "tail" else "取景完成",
                                    130 + 200*i, 555, 94, 30) for i in range(6)]
                    return []
                story._story_state(self.ctx, self.argv).update(steps=6, done=False)
                stubs["safe_screencap"].side_effect = ["first", "first", "tail", "drawer"]
                stubs["ocr_roi"].side_effect = read
                for key in ("swipe_points", "tap_point", "return_to_lobby"):
                    stubs[key].reset_mock()
                self.assertEqual(story.EventStoryDailyCardStepAction().run(self.ctx, self.argv).success, success)
                self.assertEqual(story._story_state(self.ctx, self.argv)["done"], done)
                stubs["swipe_points"].assert_called_once()
                self.assertEqual(stubs["return_to_lobby"].called, done)
                taps = [c.args[2] for c in stubs["tap_point"].call_args_list]
                self.assertEqual(taps, [(1177, 570)] if text == "开始取景" else [])

    def test_available_story_card_opens_drawer_then_waits_for_the_completed_card(self):
        stubs = self.stub(story, safe_screencap=None, ocr_roi=[], sleep_with_stop=True,
                          tap_point=True, return_to_lobby=True, swipe_points=True)
        state = story._story_state(self.ctx, self.argv)
        state.update(steps=0, done=False)

        def read(_ctx, frame, name, roi):
            if roi == story.FROSTING_CARDS_ROI:
                return [row("开始取景" if frame == "cards" and i == 3 else "取景完成",
                            136 + i*200, 562, 106, 36) for i in range(6)]
            if roi == story.FROSTING_DRAWER_BTN_ROI and frame in ("cards", "drawer"):
                return [row("开始取景", 996, 570, 168, 48)]
            if roi == story.FROSTING_DRAWER_INFO_ROI and frame == "drawer":
                return [row("敌人等级", 925, 250, 95, 24)]
            if roi == story.FROSTING_LAST_NUMBER_ROI and frame == "settled":
                return [row("07", 1090, 196, 52, 40)]
            return []

        stubs["ocr_roi"].side_effect = read
        stubs["safe_screencap"].side_effect = ["cards", "drawer", "settled", "settled"]
        step = story.EventStoryDailyCardStepAction()
        self.assertTrue(step.run(self.ctx, self.argv).success)
        self.assertFalse(state["done"])
        stubs["return_to_lobby"].assert_not_called()
        self.assertTrue(step.run(self.ctx, self.argv).success)
        self.assertTrue(state["done"])
        self.assertEqual([c.args[2] for c in stubs["tap_point"].call_args_list], [(789, 580), (1080, 594)])
        stubs["return_to_lobby"].assert_called_once()
        stubs["swipe_points"].assert_not_called()

    def test_wide_story_confirmation_needs_full_label_and_skip_copy(self):
        prompt = row("是否跳过这段剧情", 516, 452, 252, 28)
        cancel = row("取消", 322, 526, 53, 32)
        confirm = row("确认", 957, 525, 53, 33)
        x, y, w, h = skip.STORY_CENTER_OCR_ROI
        self.assertGreaterEqual(x + w, confirm["x"] + confirm["w"])
        self.assertGreaterEqual(y + h, confirm["y"] + confirm["h"])
        action = skip.plan_story_skip_step(None, [], [prompt, cancel, confirm])
        self.assertEqual(action, dict(action="click", reason="confirm_skip", point=(984, 542)))
        for unsafe in ([prompt, dict(confirm, text="确")], [prompt, confirm, dict(confirm, x=630)],
                       [confirm], [prompt, confirm, {"text": "消耗桦石"}]):
            self.assertEqual(skip.plan_story_skip_step(None, [], [cancel, *unsafe])["action"], "stop")

    def test_mainline_only_clicks_one_numbered_chapter_marked_by_active_book(self):
        icon = (1168, 602, 46, 46)
        chapter = row("10-1 混乱", 791, 645, 94, 29)
        stubs = self.stub(main, _detect_quest_icon={"box": icon}, ocr_roi=[chapter])
        self.argv.image = np.ones((720, 1280, 3), dtype=np.uint8)
        recognize = main.MainlineChapterMenuRecognition().analyze
        self.assertEqual(recognize(self.ctx, self.argv), (791, 645, 94, 29))
        for rows in ([dict(chapter, text="悬赏任务")], [dict(chapter, text="10-1 兑换")],
                     [dict(chapter, score=0.5)], [dict(chapter, y=440)], [chapter, dict(chapter, x=930)]):
            stubs["ocr_roi"].return_value = rows
            self.assertIsNone(recognize(self.ctx, self.argv))
        stubs["_detect_quest_icon"].return_value = None
        stubs["ocr_roi"].return_value = [chapter]
        self.assertIsNone(recognize(self.ctx, self.argv))

    def test_manual_story_mode_stops_after_menu_transition_without_selecting_branches(self):
        nodes = pipeline("mainline/mainline_advance.json")
        self.assertIn("MainlineChapterMenu", nodes["MainlineAdvanceLoop"]["next"])
        self.assertEqual(nodes["MainlineChapterMenu"]["next"], ["MainlineWaitChapterOpen"])
        self.assertTrue(nodes["MainlineWaitChapterOpen"]["inverse"])
        self.assertEqual(nodes["MainlineManualStory"]["action"], "DoNothing")
        self.assertNotIn("next", nodes["MainlineManualStory"])
        task = json.loads((RES / "tasks/MainlineAdvance.json").read_text(encoding="utf-8"))
        for case in task["option"]["MainlineStoryChoice"]["cases"]:
            override = case["pipeline_override"]
            self.assertEqual(override["MainlineManualStory"]["enabled"], case["name"] == "Off")
            self.assertEqual(override["MainlineStorySkip"]["enabled"], case["name"] != "Off")

    def test_training_records_are_dismissed_then_result_and_training_return_are_checked(self):
        nodes = pipeline("combat/battle_autoplay.json")
        order = nodes["AutoBattleSettlementPoll01"]["next"]
        self.assertLess(order.index("AutoBattleDismissTrainingRecords"), order.index("AutoBattleSettleNextTapByOcr"))
        modal = nodes["AutoBattleDismissTrainingRecords"]
        self.assertIn("通关记录", modal["expected"])
        self.assertLess(modal["roi"][1], 100)
        self.assertEqual(modal["custom_action_param"]["target"], [1088, 455, 1, 1])
        self.assertEqual(modal["next"], ["AutoBattleSettlementPoll01"])
        self.assertIn("AutoBattleSettleExitedToTraining", order)
        exit_node = nodes["AutoBattleSettleExitedToTraining"]
        for text in ("选择试练场靶机", "试炼场模拟战"):
            self.assertTrue(any(re.search(pattern, text) for pattern in exit_node["expected"]))
        self.assertEqual(exit_node["next"], ["AutoBattleDone"])

    def test_battle_tasks_request_only_their_defined_options(self):
        for path in ("combat/battle_autoplay.json", "combat/security_agency.json", "mainline/mainline_advance.json",
                     "daily/coop_assault.json", "daily/event_stage_farm.json", "daily/event_story_daily.json"):
            with self.subTest(task=path):
                nodes = pipeline(path)
                name = next(n for n, data in nodes.items() if data.get("custom_action") == "battle_autoplay_loop")
                self.argv.node_name = name
                requested = []
                self.ctx.get_node_data = lambda key: requested.append(key) or nodes.get(key)
                autoplay._resolve_action_params(self.ctx, self.argv)
                self.assertCountEqual(requested, [n for n in nodes if n.startswith(name + "Opt")])
