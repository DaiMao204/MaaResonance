"""Launch and WakeUp must agree on the page returned by regional combat."""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.offline_agent import offline_agent_import


BASE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline"
SELECTOR = "LaunchGameAlreadyRunningBattleSelector"


class LaunchPollutionTests(unittest.TestCase):
    def test_level_text_cannot_prove_a_travel_event_or_a_settlement(self):
        launch = json.loads((BASE / "business/common/launch_game.json").read_text("utf8"))
        combat = json.loads((BASE / "combat/battle_autoplay.json").read_text("utf8"))
        events = launch["LaunchGameAlreadyRunningTravelEvent"]["recognition"]["param"]["expected"]
        for text in ("个敌方等级：21", "▲敌方等级：60", "敌方等级"):
            self.assertFalse(any(re.search(p, text) for p in events))
        for text in ("护卫队迎击", "诱饵气球", "立即返航"):
            self.assertTrue(any(re.search(p, text) for p in events))
        chain = launch["LaunchGameStart"]["next"]
        self.assertLess(chain.index(SELECTOR), chain.index("LaunchGamePrepareStartApp"))
        probe = launch[SELECTOR]
        self.assertEqual(probe["recognition"], "Or")
        self.assertEqual(probe["any_of"], ["LaunchGamePollutionView", "LaunchGameBountyView", "LaunchGameEventStageView"])
        for name in probe["any_of"]:
            self.assertEqual(launch[name]["recognition"], "And")
            self.assertEqual(launch[name]["action"], "DoNothing")
        self.assertEqual(launch["LaunchGamePollutionView"]["all_of"], combat["AutoBattleSettleExitedToPollution"]["all_of"])
        self.assertEqual(launch["LaunchGameBountyView"]["all_of"],
                         ["SecurityAgencyRemoteTabs", "LaunchGameBountyTitle", "LaunchGameBountyCount"])
        self.assertEqual(probe["action"]["param"]["custom_action_param"]["source"], "battle_selector")
        self.assertEqual(probe["next"], "LaunchGameComplete")

    def test_adb_inspects_the_same_frame_before_start_app_and_never_clicks_the_selector(self):
        with offline_agent_import():
            from agent import wake_up_action as wake
        selector = [{"text": text} for text in ("形态污染清理计划", "威胁等级", "个敌方等级：21", "前往作战")]
        bounty = [{"text": text} for text in ("悬赏任务", "城市悬赏任务", "悬赏数量", "敌方等级：40")]
        launcher = [{"text": "系统应用"}, {"text": "应用中心"}]
        # A missed marker or just a level must not be treated as a confirmed selector.
        for entries, hit, start, check in (
            (selector, True, False, True),
            (bounty, True, False, True),
            (bounty[:2], False, True, True),
            (selector[2:3], False, True, True),
            ([], None, True, True),
            (selector + launcher, True, True, False),
            ([{"text": "交易所"}], False, False, False),
        ):
            frame = object()
            result = None if hit is None else SimpleNamespace(hit=hit)
            ctx = SimpleNamespace(run_action=Mock(return_value=SimpleNamespace(success=True)),
                                  run_recognition=Mock(return_value=result))
            with (
                self.subTest(entries=entries, hit=hit),
                patch.object(wake, "_is_adb_controller", return_value=True),
                patch.object(wake, "safe_screencap", side_effect=[frame, object(), object()]),
                patch.object(wake, "is_drawer", return_value=(False, [])),
                patch.object(wake, "is_lobby", side_effect=[False, True, True]),
                patch.object(wake, "ocr_roi", side_effect=[entries, [], []]),
                patch.object(wake, "sleep_with_stop", return_value=True) as wait,
                patch.object(wake, "tap_point") as tap,
            ):
                self.assertTrue(wake.run_wake_up_to_lobby(ctx, max_steps=1))
                if check:
                    ctx.run_recognition.assert_called_once_with(SELECTOR, frame)
                else:
                    ctx.run_recognition.assert_not_called()
                if start:
                    ctx.run_action.assert_called_once_with("WakeUpAdbStartApp", [0, 0, 1280, 720])
                else:
                    ctx.run_action.assert_not_called()
                    wait.assert_called_once_with(ctx, 1.2)
                tap.assert_not_called()

    def test_pc_selector_is_ready_unless_an_authentication_overlay_blocks_it(self):
        from tests import test_pc_launch_recovery as pc
        pc.PcLaunchRecoveryTest.setUpClass()
        replay = pc.PcLaunchRecoveryTest().replay
        stage = pc.Frame([pc.label("个敌方等级：21")], ready_node=SELECTOR)
        self.assertEqual(replay([stage]), (True, [], [], 1, 1))
        login = pc.Frame([pc.label("账号登录"), *stage.entries], ready_node=SELECTOR)
        self.assertEqual(replay([login])[:3], (False, [], ["pc_launch_game_manual_login"]))
        self.assertEqual(replay([pc.Frame(stage.entries)])[:2], (False, []))

    def test_report_title_entry_and_toggle_must_all_be_in_the_detail_pane(self):
        from maa_resonance.logic import event_stage_farm as stage

        launch = json.loads((BASE / "business/common/launch_game.json").read_text("utf8"))
        view = launch["LaunchGameEventStageView"]
        nodes = [launch[key] for key in view["all_of"]]
        self.assertEqual([tuple(n["roi"]) for n in nodes],
                         [stage.STAGE_DETAIL_TITLE_ROI, stage.STAGE_ENTER_BTN_ROI, stage.STAGE_AUTO_TEXT_ROI])
        for title in ("调查报告1", "调查报告07"):
            for node, text in zip(nodes, [title, "破坏箱庭", "自动战斗"]):
                self.assertTrue(any(re.search(p, text) for p in node["expected"]))
        for wrong in ("调查报告", "调查报告0", "前往调查报告1", "关卡列表"):
            self.assertFalse(any(re.search(p, wrong) for p in nodes[0]["expected"]))
