from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from tests.offline_agent import offline_agent_import

from maa_resonance.logic.mainline_quest import (
    compute_city_avatar_target,
    freeport_battle_target,
    is_freeport_battle_task,
    is_in_excluded_hud_zone,
    is_quest_icon_color_valid,
    parse_mainline_task_summary,
    select_best_quest_icon,
    select_lobby_quest_button,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAINLINE_PIPELINE_PATH = REPO_ROOT / "assets" / "resource" / "base" / "pipeline" / "mainline" / "mainline_advance.json"
MAINLINE_TASK_PATH = REPO_ROOT / "assets" / "resource" / "tasks" / "MainlineAdvance.json"


class MainlineQuestLogicTest(unittest.TestCase):
    def test_freeport_quest_uses_the_top_tracked_row_and_never_the_shop_or_side_task(self):
        quest = dict(text="在7号自由港迎战桦树生物", box=[1043, 171, 220, 21], score=.997)
        panel = [dict(text="鸟店", box=[960, 127, 31, 25], score=.782),
                 dict(text="净", box=[1028, 174, 16, 14], score=.074),
                 dict(text="制造100个【金箔】", box=[1043, 229, 160, 21], score=.997), quest]
        self.assertTrue(is_freeport_battle_task(panel))
        self.assertEqual(parse_mainline_task_summary(panel), quest["text"])
        for change in (dict(score=.3), dict(box=[1043, 233, 220, 21]), dict(text="在7号自由港与莉薇娅对话")):
            self.assertFalse(is_freeport_battle_task([dict(quest, **change)]))

    def test_freeport_requires_city_name_single_livia_and_red_ring_at_her_left(self):
        city = dict(text="7号自由港", box=[171, 533, 161, 39], score=1)
        npc = dict(text="莉薇娅", box=[578, 231, 68, 26], score=.999)
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        dy, dx = np.ogrid[-12:13, -12:13]
        patch = img[232:257, 554:579]
        ring = dx ** 2 + dy ** 2
        patch[(ring >= 64) & (ring <= 121)] = (60, 60, 225)
        self.assertEqual(freeport_battle_target(img, [city, npc]), (596, 312))
        shifted = dict(npc, box=[680, 230, 97, 28])
        self.assertEqual(freeport_battle_target(np.roll(img, 130, axis=1), [city, shifted]), (726, 312))
        for labels in ([npc], [city, npc, npc], [city, dict(npc, score=.5)], [city, shifted]):
            self.assertIsNone(freeport_battle_target(img, labels))
        patch[:] = (60, 60, 225)
        self.assertIsNone(freeport_battle_target(img, [city, npc]))

    def test_compute_city_avatar_target_shifts_to_bottom_left_avatar(self) -> None:
        # Icon around (491, 474, 46, 46) -> center (514, 497) -> target (472, 539)
        box = compute_city_avatar_target((491, 474, 46, 46))
        cx = box[0] + box[2] // 2
        cy = box[1] + box[3] // 2
        self.assertEqual((cx, cy), (472, 539))

    def test_compute_city_avatar_target_clamps_to_screen_bounds(self) -> None:
        box = compute_city_avatar_target((4, 680, 30, 30), tap_size=24)
        self.assertGreaterEqual(box[0], 0)
        self.assertLessEqual(box[1] + box[3], 720)

    def test_excluded_hud_zones_block_task_panel_and_dev_bar(self) -> None:
        self.assertTrue(is_in_excluded_hud_zone((1010, 140, 32, 32)))
        self.assertTrue(is_in_excluded_hud_zone((240, 580, 40, 40)))
        self.assertTrue(is_in_excluded_hud_zone((100, 10, 40, 30)))
        # Top-edge NPC quest icon like Simon at [181, 54, 46, 46] must NOT be blocked
        self.assertFalse(is_in_excluded_hud_zone((181, 54, 46, 46)))
        self.assertFalse(is_in_excluded_hud_zone((491, 474, 46, 46)))

        simon_target = compute_city_avatar_target((181, 54, 46, 46))
        self.assertEqual((simon_target[0] + 12, simon_target[1] + 12), (162, 119))

    def test_color_gate_rejects_pure_red_bar_and_accepts_red_white_icon(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Pure red region (BGR: 20, 20, 220) -> missing white book
        img[10:50, 10:50] = (20, 20, 220)
        self.assertFalse(is_quest_icon_color_valid(img, (10, 10, 40, 40)))

        # Red diamond + white center (BGR: 245, 245, 245) -> valid
        img[18:36, 18:38] = (245, 245, 245)
        self.assertTrue(is_quest_icon_color_valid(img, (10, 10, 40, 40)))

    def test_select_best_quest_icon_filters_hud_and_invalid_color(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Valid red+white icon at (491, 474, 46, 46)
        img[474:520, 491:537] = (25, 25, 225)
        img[486:506, 502:526] = (245, 245, 245)
        candidates = [
            {"box": [1010, 140, 46, 46], "score": 0.99},  # HUD task panel -> ignored
            {"box": [600, 300, 46, 46], "score": 0.95},   # Black patch -> color invalid
            {"box": [491, 474, 46, 46], "score": 0.88},   # Valid city target
        ]
        chosen = select_best_quest_icon(candidates, image_bgr=img, min_score=0.70)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen["box"], (491, 474, 46, 46))
        self.assertEqual(chosen["center"], (514, 497))

    def test_select_lobby_quest_button_picks_nearest_ocr_button(self) -> None:
        buttons = [
            {"text": "作战终端", "box": [1060, 355, 190, 60]},
            {"text": "访问城市", "box": [1060, 455, 190, 60]},
            {"text": "启程", "box": [1135, 625, 110, 60]},
        ]
        # Icon pinned at top-left of 访问城市 (around x=1015, y=435)
        picked = select_lobby_quest_button((995, 415, 46, 46), buttons)
        self.assertEqual(picked, (1060, 455, 190, 60))

        # Also accept agent._ocr_entries x/y/w/h schema
        agent_buttons = [
            {"text": "访问城市", "x": 1060, "y": 455, "w": 190, "h": 60, "center_x": 1155.0, "center_y": 485.0},
        ]
        self.assertEqual(select_lobby_quest_button((995, 415, 46, 46), agent_buttons), (1060, 455, 190, 60))

        # Fallback without OCR
        self.assertEqual(select_lobby_quest_button((995, 340, 46, 46), []), (1100, 355, 140, 50))

    def test_parse_mainline_task_summary(self) -> None:
        summary = parse_mainline_task_summary([
            {"text": "任务"},
            {"text": "在贡露城与徐佳心对话。"},
            {"text": "推荐等级：68"},
        ])
        self.assertEqual(summary, "在贡露城与徐佳心对话。 | 推荐等级：68")

    def test_mainline_pipeline_defeat_stop_and_lobby_threshold(self) -> None:
        pipeline = json.loads(MAINLINE_PIPELINE_PATH.read_text(encoding="utf-8"))
        loop_next = pipeline["MainlineAdvanceLoop"]["next"]
        self.assertIn("MainlineBattleDefeatStop", loop_next)
        defeat_idx = loop_next.index("MainlineBattleDefeatStop")
        for settle_node in (
            "MainlineSettleMission",
            "MainlineSettleNextTemplate",
            "MainlineSettleNextOcr",
        ):
            self.assertLess(defeat_idx, loop_next.index(settle_node))

        defeat = pipeline["MainlineBattleDefeatStop"]
        self.assertEqual(defeat["recognition"], "OCR")
        self.assertEqual(defeat["expected"], ["作战失败", "挑战失败", "重新挑战"])
        self.assertEqual(defeat["action"], "Custom")
        self.assertEqual(defeat["custom_action"], "combat_task_failed")
        self.assertEqual(pipeline["MainlineInLobbyCheckByTemplate"]["threshold"], 0.88)
        self.assertNotIn("MainlineBattleAutoOptMinCost", pipeline)

    def test_mainline_no_new_chapter_requires_both_lines_on_a_confirmed_lobby(self):
        nodes = json.loads(MAINLINE_PIPELINE_PATH.read_text(encoding="utf-8"))
        name = "MainlineNoNewChapter"
        for source in ("MainlineAdvanceLoop", "MainlineAgencyHome",
                       "MainlineMapTapGoHome", "MainlineMapTapGoHomeFallback"):
            self.assertEqual(nodes[source]["next"][-3:], [
                name, "MainlineInLobbyCheckByOcr", "MainlineInLobbyCheckByTemplate"])
        node = nodes[name]
        self.assertEqual(node["action"], "DoNothing")
        self.assertNotIn("next", node)
        self.assertEqual(node["recognition"], "And")
        self.assertEqual(node["all_of"], ["MainlineInLobbyCheckByTemplate", "MainlineInLobbyCheckByOcr",
                                          "MainlineNoNewChapterNotice", "MainlineNoNewChapterTail"])
        notice, tail = (nodes[k] for k in node["all_of"][2:])
        self.assertEqual(notice["roi"], [950, 100, 310, 90])
        self.assertEqual(tail["roi"], [1010, 160, 270, 66])
        for first, second, expected in (
            ("主线尚未完结，支线任务等", "您探索。", True),
            ("主线尚未完结,支线任务等", "您探索", True),
            ("主线尚未完结，支线任务等", "前往对话", False),
            ("在7号自由港与伊卡菈对话", "您探索。", False),
            ("主线尚未完结", "您探索。", False),
        ):
            self.assertEqual(bool(re.search(notice["expected"][0], first)
                                  and re.search(tail["expected"][0], second)), expected)

    def test_mainline_task_manifest_exposes_all_controllers_and_options(self) -> None:
        manifest = json.loads(MAINLINE_TASK_PATH.read_text(encoding="utf-8"))
        task = next(item for item in manifest["task"] if item["name"] == "MainlineAdvance")
        self.assertCountEqual(task["controller"], ["ADB", "Win32", "Win32BackgroundWindowPos", "Win32BackgroundCursorPos"])
        self.assertEqual(task["group"], ["experimental"])
        self.assertEqual(
            task["option"],
            [
                "MainlineUseClarityMedicine",
                "MainlineStoryChoice",
                "MainlineFormationMode",
                "MainlinePreferNativeAuto",
                "MainlineLeaderSkill",
            ],
        )
        self.assertEqual(
            set(manifest["option"].keys()),
            {
                "MainlineUseClarityMedicine",
                "MainlineClarityLimits",
                "MainlineStoryChoice",
                "MainlineFormationMode",
                "MainlineFormationRoles",
                "MainlinePreferNativeAuto",
                "MainlineLeaderSkill",
            },
        )


class MainlineNavigationActionTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(offline_agent_import())

    def test_same_lobby_frame_recovers_remote_heading_and_verifies_actual_tracking(self):
        from agent import mainline_quest_action as mainline

        lobby = np.full((720, 1280, 3), 60, dtype=np.uint8)
        panel = lobby.copy()
        panel[15:55, 20:145] = 240
        panel[31:39, 70:95] = 10
        after = lobby.copy()
        missed = [dict(text="出", score=.3734, box=[1046, 142, 32, 15]),
                  dict(text="中", score=.4897, box=[1103, 172, 49, 7]),
                  dict(text="NEW", score=.9945, box=[1104, 140, 35, 10])]
        pc = dict(text="任务", score=.9992, box=[1044, 133, 42, 25])
        mumu = dict(text="任务", score=.9991, box=[1043, 130, 45, 30])
        for narrow, wide, point in (
            (missed, [mumu], (1066, 145)), ([pc], [], (1065, 146)),
            ([dict(pc, box=[1041, 132, 42, 26])], [dict(mumu, score=.4849)], (1062, 145)),
        ):
            def read(_ctx, frame, tag, roi):
                if "TaskTitle" in tag:
                    self.assertIs(frame, lobby)
                    if tag.endswith("Wide"):
                        self.assertEqual(roi, [950, 100, 310, 90])
                        return wide
                    self.assertEqual(roi, [990, 112, 220, 69])
                    return narrow
                self.assertIs(frame, panel)
                return {
                    "TestCategory": [dict(text="主线任务", box=[892, 110, 95, 30], score=.99),
                                     dict(text="10-18副本区", box=[867, 195, 117, 23], score=.99)],
                    "TestSelectedTask": [dict(text="10-18副本区", box=[82, 118, 204, 37], score=.99)],
                    "TestTracking": [dict(text="取消追踪", box=[368, 621, 110, 31], score=.98)],
                }[tag]

            with (self.subTest(point=point), patch.object(mainline, "_ocr_roi", side_effect=read) as ocr,
                  patch.object(mainline, "safe_screencap", side_effect=[panel, after]),
                  patch.object(mainline, "sleep_with_stop", return_value=True),
                  patch.object(mainline, "_matches_scene", return_value=True),
                  patch.object(mainline, "tap_point", return_value=True) as tap):
                self.assertIs(mainline._verify_tracked_mainline(None, "Test", lobby), after)
                self.assertEqual([call.args[-1] for call in tap.call_args_list], [point, (83, 35)])
                self.assertEqual(ocr.call_count, 5 if narrow == missed else 4)

        for narrow, wide, calls in (([pc, mumu], [pc], 1), (missed, [pc, mumu], 2),
                                    (missed, [dict(pc, score=.69)], 2), (missed, missed, 2)):
            with (patch.object(mainline, "_ocr_roi", side_effect=[narrow, wide]) as ocr,
                  patch.object(mainline, "tap_point") as tap):
                self.assertIsNone(mainline._verify_tracked_mainline(None, "Test", lobby))
                self.assertEqual(ocr.call_count, calls)
                tap.assert_not_called()

    def test_travel_continue_rechecks_event_and_avoids_power_dial(self):
        nodes = json.loads(MAINLINE_PIPELINE_PATH.read_text(encoding="utf-8"))
        event = nodes["MainlineTravelRouteEventContinue"]
        self.assertEqual(event["action"], "DoNothing")
        self.assertEqual(event["next"], ["MainlineTravelRouteEventContinueTap", "MainlineAdvanceLoop"])
        tap = nodes[event["next"][0]]
        self.assertEqual(tap["recognition"], "OCR")
        self.assertIn("经过了一番休整之后", tap["expected"])
        self.assertEqual(tap["pre_delay"], 0)
        self.assertEqual(tap["expected"], event["expected"])
        left, top, width, height = tap.get("roi", [0, 0, 1280, 720])
        for x, y, w, h in ((540, 385, 197, 30), (542, 387, 191, 27)):
            self.assertTrue(left <= x and x + w <= left + width and top <= y and y + h <= top + height)
        self.assertEqual(tap["custom_action"], "guarded_click")
        self.assertEqual(tap["custom_action_param"]["target"], [640, 520, 1, 1])
        self.assertEqual(tap["next"], ["MainlineAdvanceLoop"])

    def test_after_10_3_agency_menu_only_returns_to_verified_lobby(self):
        from agent import mainline_quest_action as mainline

        # Replayed from the regular agency menu in 贡露城 after 10-3.
        rows = [
            {"text": label, "box": box, "score": 0.94}
            for label, box in (
                ("铁安局", [901, 150, 128, 56]), ("贡露城", [926, 214, 75, 28]),
                ("驱逐任务", [788, 309, 88, 29]), ("悬赏任务", [788, 391, 90, 33]),
                ("案件处理", [792, 477, 86, 29]), ("赴命奖章兑换", [748, 562, 170, 32]),
                ("交谈", [790, 644, 50, 32]),
            )
        ]
        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        frame[15:55, 20:145] = 240
        frame[31:39, 70:95] = 10
        frame[15:55, 160:235] = 240
        argv = SimpleNamespace(image=frame)
        analyze = mainline.MainlineAgencyHomeRecognition().analyze
        with (patch.object(mainline, "ocr_roi", return_value=rows) as read,
              patch.object(mainline, "_detect_quest_icon", return_value=None) as book):
            self.assertEqual(analyze(None, argv), (196, 34, 4, 4))
            book.return_value = {"box": (1168, 602, 46, 46)}
            self.assertIsNone(analyze(None, argv))
            book.return_value = None
            for alternate in (
                rows[:-1], rows[1:], rows[:-1] + [dict(rows[-1], score=0.4)],
                rows[:-1] + [dict(rows[-1], text="10-3特别代表")],
                rows + [dict(rows[-1], text="10-2谈判")],
                rows + [dict(rows[-1], text="取消")],
                rows[:-1] + [dict(rows[-1], box=[250, 397, 252, 27])],
            ):
                read.return_value = alternate
                self.assertIsNone(analyze(None, argv))
            read.return_value = rows
            frame[:80, 160:235] = 30
            self.assertIsNone(analyze(None, argv))

        nodes = json.loads(MAINLINE_PIPELINE_PATH.read_text(encoding="utf-8"))
        order = nodes["MainlineAdvanceLoop"]["next"]
        self.assertLess(order.index("MainlineChapterMenu"), order.index("MainlineAgencyHome"))
        home = nodes["MainlineAgencyHome"]
        self.assertEqual(home["custom_recognition"], "mainline_agency_home")
        self.assertEqual(home["custom_action"], "guarded_click")
        self.assertEqual(home["next"], ["MainlineNoNewChapter", "MainlineInLobbyCheckByOcr", "MainlineInLobbyCheckByTemplate"])
        self.assertEqual(home["on_error"], ["MainlineAdvanceUnknownStop"])
        self.assertTrue(all(nodes[n]["custom_action"] == "mainline_lobby_advance_action" for n in home["next"][1:]))

    def test_pc_preflight_uses_shared_frame_check(self):
        from agent import mainline_quest_action as mainline

        context = object()
        for ok, reason in ((True, ""), (False, "控制器输出的截图为 1281×720"), (False, "")):
            with (
                self.subTest(ok=ok, reason=reason),
                patch.object(mainline, "check_pc_game_frame", return_value=(ok, reason)) as check,
                patch("builtins.print") as output,
            ):
                self.assertEqual(mainline.PcMainlineCheckFrameAction().run(context, None), ok)
                check.assert_called_once_with(context)
                if reason:
                    self.assertIn(reason, output.call_args.args[0])
                else:
                    output.assert_not_called()

    def test_lobby_and_city_do_not_send_input_after_capture_or_scene_loss(self):
        from agent import mainline_quest_action as mainline

        argv = SimpleNamespace(node_name="MainlineAdvance", custom_action_param={})
        for action in (mainline.MainlineLobbyAdvanceAction(), mainline.MainlineCitySweepAndTapQuestAction()):
            for size, intensity, redispatch in ((None, 0, False), ((720, 1280), 0, False),
                                               ((720, 1281), 30, False), ((720, 1280), 30, True)):
                frame = None if size is None else np.full((*size, 3), intensity, dtype=np.uint8)
                context = Mock()
                context.run_recognition.return_value = SimpleNamespace(hit=False)
                with (
                    self.subTest(action=type(action).__name__, size=size, intensity=intensity),
                    patch.object(mainline, "safe_screencap", return_value=frame),
                    patch.object(mainline, "tap_point") as tap,
                    patch.object(mainline, "swipe_points") as swipe,
                ):
                    self.assertEqual(action.run(context, argv), redispatch)
                    tap.assert_not_called()
                    swipe.assert_not_called()

    def test_current_lobby_still_opens_map_and_preserves_input_failure(self):
        from agent import mainline_quest_action as mainline

        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        context = Mock()
        context.run_recognition.return_value = SimpleNamespace(hit=True)
        argv = SimpleNamespace(node_name="MainlineInLobbyCheckByTemplate", custom_action_param={})
        for sent in (False, True):
            with (
                self.subTest(sent=sent),
                patch.object(mainline, "safe_screencap", return_value=frame),
                patch.object(mainline, "sleep_with_stop", return_value=True),
                patch.object(mainline, "_detect_quest_icon", return_value=None),
                patch.object(mainline, "_verify_tracked_mainline", return_value=frame),
                patch.object(mainline, "_ocr_roi", return_value=[{"text": "启程", "box": [1160, 648, 54, 28]}]),
                patch.object(mainline, "tap_point", return_value=sent) as tap,
            ):
                self.assertEqual(mainline.MainlineLobbyAdvanceAction().run(context, argv), sent)
                tap.assert_called_once_with(context, argv.node_name, (1187, 662))

    def test_city_sweep_returns_to_the_loop_if_a_pan_changes_the_page(self):
        from agent import mainline_quest_action as mainline

        city = np.full((720, 1280, 3), 30, dtype=np.uint8)
        other = np.full_like(city, 55)
        context = Mock()
        context.run_recognition.side_effect = lambda name, img: SimpleNamespace(hit=img is city)
        argv = SimpleNamespace(node_name="MainlineCityQuestSweepTap", custom_action_param={})
        with (
            patch.object(mainline, "safe_screencap", side_effect=[city, city, city, other, other]),
            patch.object(mainline, "sleep_with_stop", return_value=True),
            patch.object(mainline, "_detect_quest_icon", return_value=None),
            patch.object(mainline, "swipe_points", return_value=True) as swipe,
            patch.object(mainline, "tap_point") as tap,
        ):
            self.assertTrue(mainline.MainlineCitySweepAndTapQuestAction().run(context, argv))
            swipe.assert_called_once()
            tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
