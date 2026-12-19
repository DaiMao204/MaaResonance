"""Offline regressions for daily results and rejection of ambiguous UI states."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from maa_resonance.logic.story_skip import plan_story_skip_step
from maa_resonance.logic.wake_up import choose_wake_up_action
from tests.offline_agent import offline_agent_import

PIPELINE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline"


def entry(text, x=600, y=300):
    return {"text": text, "box": [x, y, 80, 36], "score": 0.99}


class ConfirmationTest(unittest.TestCase):
    def test_weight_and_unit_split_or_unreadable(self):
        for parts, action in [
            (["需要下载资源包", "1.5", "GB"], "stop_large_download"),
            (["需要下载资源包1,024MB"], "stop_large_download"),
            (["需要下载资源包1，024 MB"], "stop_large_download"),
            (["需要下载资源包1,02MB"], "stop_unknown_download"),
            (["需要下载资源包", "MB"], "stop_unknown_download"),
            (["需要下载资源包", "200 MB"], "confirm_download"),
            (["需要下载更新", "100KB"], "confirm_download"),
            (["需要下载资源包，剩余空间 120 MB"], "stop_unknown_download"),
            (["需要下载资源包，下载速度 12 MB/s"], "stop_unknown_download"),
            (["需要下载资源包", "12 MB", "/s"], "stop_unknown_download"),
            (["需要下载资源包", "12MB每秒"], "stop_unknown_download"),
            (["需要下载更新", "1.5 GB", "剩余空间120MB"], "stop_unknown_download"),
            (["需要下载资源包（共", "26.44", "MB）"], "confirm_download"),
        ]:
            with self.subTest(parts=parts):
                result = choose_wake_up_action([entry(t) for t in parts] + [entry("确定", 790, 456)])
                self.assertEqual(result["action"], action)
                if action != "confirm_download":
                    self.assertIsNone(result["point"])

    def test_weak_download_amount_cannot_authorize_confirmation(self):
        weak = dict(entry("12MB"), score=0.12)
        result = choose_wake_up_action([entry("需要下载资源包"), weak, entry("确定")])
        self.assertEqual(result["action"], "stop_unknown_download")

    def test_skip_requires_both_intent_and_a_unique_button(self):
        top = [entry("跳过", 1140, 20)]
        yes = entry("确定", 800, 460)
        message = entry("是否跳过剧情？")
        for rows in [
            [yes], [entry("不确定", 800, 460)], [entry("是否消耗100桦石购买？"), yes],
            [entry("是否跳过当前订单？"), yes],
            [entry("是否消耗道具跳过剧情？"), yes], [message, yes, entry("确认", 520, 460)],
        ]:
            for hud in ([], top):
                with self.subTest(rows=rows, hud=hud):
                    self.assertEqual(plan_story_skip_step(None, hud, rows)["action"], "stop")
        valid = plan_story_skip_step(None, [], [message, entry("取消", 360, 460), yes])
        self.assertEqual(valid["point"], (840, 478))

    def test_story_does_not_confirm_overlay_after_skip(self):
        with offline_agent_import():
            import agent.story_skip_action as story
        argv = SimpleNamespace(node_name="StorySkipStart", custom_action_param={})
        with (
            patch.object(story, "safe_screencap", return_value=object()),
            patch.object(story, "sleep_with_stop", return_value=True),
            patch.object(story, "_tap_point", return_value=True) as tap,
            patch.object(story, "_ocr_roi", side_effect=[
                [entry("跳过", 1140, 20)], [],
                [entry("跳过", 1140, 20)], [entry("消耗100桦石购买"), entry("确定", 800, 460)],
            ]),
        ):
            self.assertFalse(story.StorySkipLoopAction().run(None, argv))
            tap.assert_called_once_with(None, "StorySkipStart", 1180, 38)

    def test_story_does_not_repeat_a_stale_confirmation(self):
        with offline_agent_import():
            import agent.story_skip_action as story
        prompt = [entry("是否跳过当前剧情？"), entry("确定", 800, 460)]
        argv = SimpleNamespace(node_name="StorySkipStart", custom_action_param={"max_steps": 2})
        with (
            patch.object(story, "safe_screencap", return_value=object()),
            patch.object(story, "sleep_with_stop", return_value=True),
            patch.object(story, "_tap_point", return_value=True) as tap,
            patch.object(story, "_ocr_roi", side_effect=[[], prompt, [], prompt]),
        ):
            self.assertFalse(story.StorySkipLoopAction().run(None, argv))
            tap.assert_called_once_with(None, "StorySkipStart", 840, 478)

    def test_story_and_battle_reject_timeouts(self):
        with offline_agent_import():
            import agent.story_skip_action as story
            import agent.battle_autoplay_action as battle
        argv = SimpleNamespace(node_name="Test", custom_action_param={"max_steps": 1})
        with (
            patch.object(story, "safe_screencap", return_value=object()),
            patch.object(story, "sleep_with_stop", return_value=True),
            patch.object(story, "_tap_point", return_value=True),
            patch.object(story, "_ocr_roi", return_value=[entry("跳过", 1140, 20)]),
        ):
            self.assertFalse(story.StorySkipLoopAction().run(None, argv))
        with (
            patch.object(battle, "safe_screencap", return_value=object()),
            patch.object(battle, "sleep_with_stop", return_value=True),
            patch.object(battle, "_check_fight_status", return_value=(True, False)),
            patch.object(battle, "is_hand_bright", return_value=True),
            patch.object(battle, "is_native_auto_enabled", return_value=True),
        ):
            self.assertFalse(battle.BattleAutoplayLoopAction().run(None, argv))


class OutcomeTest(unittest.TestCase):
    def test_dailies_use_only_enabled_steps_from_this_execution(self):
        with offline_agent_import():
            import agent.daily_routine_action as daily
        for task in ("daily_claim", "daily_prep", "daily_routine"):
            pipeline = json.loads((PIPELINE / "daily" / (task + ".json")).read_text(encoding="utf8"))
            start = next(k for k in pipeline if k.endswith("Start"))
            *steps, finish = pipeline[start]["next"]
            self.assertEqual(pipeline[finish]["custom_action"], "daily_check_results")
            ctx = SimpleNamespace(get_node_data=pipeline.get, tasker=SimpleNamespace(stopping=False))
            nodes = [SimpleNamespace(name=name, action=SimpleNamespace(success=True)) for name in steps]
            argv = SimpleNamespace(node_name=finish, task_detail=SimpleNamespace(nodes=nodes))
            action = daily.DailyCheckResultsAction()
            self.assertTrue(action.run(ctx, argv))
            nodes[0].action.success = False
            self.assertFalse(action.run(ctx, argv))
            nodes.pop(0)
            self.assertFalse(action.run(ctx, argv))
            pipeline[steps[0]]["enabled"] = False
            self.assertTrue(action.run(ctx, argv))

    def test_cannot_enter_mail_is_not_success(self):
        with offline_agent_import():
            import agent.daily_routine_action as daily
        with (
            patch.object(daily, "_open_drawer", return_value=(None, [])),
            patch.object(daily, "_return_to_lobby", return_value=True),
            patch.object(daily, "_is_stopping", return_value=False),
        ):
            result = daily.DailyRoutineMailAction().run(None, SimpleNamespace(node_name="Mail"))
            self.assertFalse(result.success)

    def test_failure_routes_cannot_report_success(self):
        def pipeline(name):
            return json.loads((PIPELINE / (name + ".json")).read_text(encoding="utf8"))
        self.assertEqual(pipeline("business/common/state_recovery")["StateRecoveryFailed"]["next"],
                         ["ManualTwoCityBusinessRecoveryFailed", "LaunchGameFailed"])
        nodes = pipeline("combat/battle_autoplay")
        failed, = nodes["AutoBattleSettlementPoll01"]["on_error"]
        self.assertEqual(nodes[failed]["custom_action"], "combat_task_failed")
        for path in ("mainline/mainline_advance", "combat/security_agency",
                     "daily/coop_assault", "daily/event_stage_farm"):
            for name, node in pipeline(path).items():
                if name.endswith(("DefeatStop", "ClarityDisabledStop", "ClarityStopWithAlert")):
                    self.assertEqual(node["custom_action"], "combat_task_failed", name)


class RosterTest(unittest.TestCase):
    def run_selection(self, rows):
        with offline_agent_import():
            import agent.team_formation_action as team
        ctx = SimpleNamespace(get_node_data=lambda name: {})
        argv = SimpleNamespace(node_name="Quick", custom_action_param={"target_roles": "小红帽"})
        with (
            patch.object(team, "sleep_with_stop", return_value=True),
            patch.object(team, "_ocr_quick_team_row", side_effect=rows),
            patch.object(team, "_tap_point", return_value=True) as tap,
            patch.object(team, "_scroll_down_one_row", return_value=True),
            patch.object(team, "_scroll_up_to_top", return_value=True),
        ):
            result = team.TeamFormationQuickSelectAction().run(ctx, argv)
            return result, tap.call_count

    def test_missing_target_cannot_remove_current_role(self):
        current = [entry("那由他", 300, 290), entry("已上阵", 300, 228)]
        self.assertEqual(self.run_selection([current] * 3), (False, 0))
        self.assertEqual(self.run_selection([[]] * 60), (False, 0))

    def test_toggles_are_checked_before_confirming(self):
        available = [entry("小红帽", 440, 290)]
        selected = available + [entry("已上阵", 440, 228)]
        self.assertEqual(self.run_selection([available] * 5), (False, 1))
        self.assertEqual(self.run_selection([available, selected, selected]), (True, 1))
