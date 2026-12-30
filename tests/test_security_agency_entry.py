"""Replay the delayed lobby and terminal frames seen on PC and MuMu."""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import security_agency_action as agency


RESOURCE = Path(__file__).resolve().parents[1] / "assets/resource"
PIPE = json.loads((RESOURCE / "base/pipeline/combat/security_agency.json").read_text("utf8"))


class SecurityAgencyEntryTest(unittest.TestCase):
    @staticmethod
    def frame_with_controls():
        frame = np.full((720, 1280, 3), 60, np.uint8)
        frame[15:55, 20:145] = 240
        frame[31:39, 70:95] = 10
        frame[15:55, 160:235] = 240
        return frame

    def test_card_is_left_of_the_overlapping_lobby_button(self):
        # Only terminal OCR boxes from the two clients. The lobby button
        # at (1192, 408) would hit the right-hand card after a page change.
        for device, title, go, other, point in (
            ("PC92", [694, 379, 94, 35], [613, 461, 263, 37], [961, 461, 260, 37], [744, 480]),
            ("ADB92", [698, 378, 95, 37], [617, 461, 261, 37], [961, 461, 260, 37], [748, 480]),
            ("ADB94", [684, 378, 94, 37], [604, 461, 261, 37], [958, 461, 260, 37], [734, 480]),
        ):
            rows = [
                dict(text="铁安协同终端", box=[726, 19, 160, 28]),
                dict(text="区域作战中心", box=[997, 379, 181, 36]),
                dict(text=">前往>", box=other),
                dict(text="铁安局", box=title),
                dict(text="前往>", box=go),
            ]
            argv = SimpleNamespace(node_name="SecurityAgencyTerminalEnter", image=self.frame_with_controls())
            recognize = agency.SecurityAgencyTerminalCardRecognition().analyze
            with self.subTest(device=device), patch.object(agency, "_ocr_roi", return_value=rows):
                self.assertEqual(recognize(None, argv).detail["tap_point"], point)
                with patch.object(agency, "_ocr_roi", return_value=rows[1:]):
                    self.assertIsNone(recognize(None, argv).box)
                rows.pop()  # Missing left button must never select the right one.
                self.assertLess(recognize(None, argv).detail["tap_point"][0], 900)
                rows.pop()
                self.assertIsNone(recognize(None, argv).box)

    def test_wait_for_destination_does_not_repeat_source_on_stale_frames(self):
        for clicked, destination, forbidden in (
            ("SecurityAgencyLobbyClickTerminal", "SecurityAgencyTerminalEnter", "SecurityAgencyLobbyEnterTerminal"),
            ("SecurityAgencyTerminalEnter", "SecurityAgencyRemoteReady", "SecurityAgencyTerminalEnter"),
        ):
            with self.subTest(clicked=clicked):
                self.assertEqual(PIPE[clicked]["custom_action"], "guarded_click")
                wait_name, final_name = PIPE[clicked]["next"]
                wait = PIPE[wait_name]
                self.assertEqual(wait["max_hit"], 1)
                self.assertEqual(PIPE[final_name]["next"], wait["next"])
                self.assertFalse(PIPE[final_name].get("on_error"))
                self.assertEqual(wait["action"], "DoNothing")
                self.assertNotIn(forbidden, wait["next"])
                self.assertNotIn("SecurityAgencyLoop", wait["next"])
                self.assertIn(destination, wait["next"])
                self.assertIn("SecurityAgencyWrongAreaBack", wait["next"])
                self.assertIn("[JumpBack]CommonNetworkPoorGuard", wait["next"])
                self.assertGreater(wait["timeout"], 4100)  # #94 second lobby input at +4.03 s.
                self.assertLess(wait["timeout"], 20000)
                retry_name, = wait["on_error"]
                self.assertEqual(PIPE[retry_name]["max_hit"], 1)
                recheck = PIPE[retry_name]["next"]
                self.assertLess(recheck.index(destination), recheck.index(forbidden))
        self.assertEqual(PIPE["SecurityAgencyRemoteReady"]["next"], ["SecurityAgencyLoop"])

    def test_only_a_confirmed_wrong_page_during_entry_can_go_back_once(self):
        action = PIPE["SecurityAgencyWrongAreaBack"]
        self.assertEqual(action["custom_action"], "guarded_click")
        self.assertEqual(action["custom_recognition"], "security_agency_wrong_area")
        self.assertEqual(action["max_hit"], 1)
        self.assertNotIn("SecurityAgencyWrongAreaBack", PIPE["SecurityAgencyLoop"]["next"])
        self.assertEqual(action["next"], ["SecurityAgencyWaitTerminalFinal"])
        frame = self.frame_with_controls()
        argv = SimpleNamespace(node_name="SecurityAgencyWrongAreaBack", image=frame)
        # ADB94 wrong page. One title and two distinct threat columns.
        title = dict(text="形态污染清理计划", box=[1030, 83, 215, 28], score=.999)
        left = dict(text="威胁等级", box=[577, 173, 79, 24], score=.998)
        right = dict(text="威胁等级", x=728, y=174, w=78, h=24, score=.998)
        recognize = agency.SecurityAgencyWrongAreaRecognition().analyze
        with patch.object(agency, "ocr_roi") as read:
            read.return_value = [title, left, right]
            self.assertEqual(recognize(None, argv), (81, 34, 4, 4))
            for rows in (
                [], [title], [left, right], [title, left, left],
                [dict(title, score=.1), left, right], [title, left, dict(right, score=None)],
                [dict(title, box=[225, 400, 215, 28]), left, right],
                [dict(title, text="请选择形态污染清理计划"), left, right],
            ):
                read.return_value = rows
                self.assertIsNone(recognize(None, argv))
            read.return_value = [title, left, right]
            frame[:65, :150] = 0
            self.assertIsNone(recognize(None, argv))

    def test_no_auto_entry_or_foreign_combat_from_main_loop(self):
        tasks = json.loads((RESOURCE / "tasks/SecurityAgency.json").read_text("utf8"))
        no = next(c for c in tasks["option"]["SecurityAutoEnterTerminal"]["cases"] if c["name"] == "No")
        for name in ("SecurityAgencyLobbyEnterTerminal", "SecurityAgencyTerminalEnter", "SecurityAgencyExchangeHome"):
            self.assertFalse(no["pipeline_override"][name]["enabled"])
        fight = PIPE["SecurityAgencyEnterCombat"]
        self.assertEqual(fight["recognition"], "And")
        self.assertEqual(fight["all_of"][fight["box_index"]], "SecurityAgencyFightButton")
        self.assertIn("SecurityAgencyCombatView", fight["all_of"])
        self.assertEqual(PIPE["SecurityAgencyCombatView"]["any_of"],
                         ["SecurityAgencyLocalTitle", "SecurityAgencyRemoteReady"])
        self.assertEqual(PIPE["SecurityAgencyRemoteTabs"]["roi"], list(agency.SECURITY_REMOTE_MARKER_ROI))
        self.assertEqual(PIPE["SecurityAgencyRemoteReward"]["roi"], list(agency.SECURITY_REMOTE_REWARD_ROI))
        self.assertEqual(PIPE["SecurityAgencyLocalTitle"]["roi"], list(agency.SECURITY_TITLE_ROI))

    def test_lobby_terminal_entry_excludes_quest_tracker_text(self):
        node = PIPE["SecurityAgencyLobbyClickTerminal"]
        rx, ry, rw, rh = node["roi"]
        patterns = [re.compile(p) for p in node["expected"]]

        def inside_roi(box):
            x, y, w, h = box
            return x >= rx and y >= ry and (x + w) <= (rx + rw) and (y + h) <= (ry + rh)

        # Real 2026-12-23 PC log: quest tracker line at [1045, 280, 104, 13] sat above the button.
        self.assertFalse(inside_roi([1045, 280, 104, 13]))
        for label in ("前往作战终端", "点击前往作战终端", "任务：前往作战终端"):
            self.assertFalse(any(p.search(label) for p in patterns), label)

        # Real button boxes from 2026-12-23 PC log, plus shifted position without a city visit button.
        for box in ([1149, 394, 86, 27], [1150, 418, 71, 17], [1149, 340, 86, 27]):
            self.assertTrue(inside_roi(box), box)
        for label in ("作战终端", " 作战终端 ", "C.R.B.S.E", "CRBSE"):
            self.assertTrue(any(p.search(label) for p in patterns), label)

    def test_local_reputation_stops_cleanly_when_remote_city_is_cleared(self):
        # Real 2026-12-23 PC Win32 log: LocalReputation run on remote hub finished
        # the last crisis boss in 贡露城, leaving the right side empty.
        cleared_frame = {
            agency.SECURITY_TITLE_ROI: [
                {"text": "中心", "box": [140, 599, 43, 21], "score": 0.998},
                {"text": "LOCK", "box": [248, 550, 58, 29], "score": 0.986},
            ],
            agency.SECURITY_REMOTE_MARKER_ROI: [
                {"text": "驱逐任务", "box": [109, 655, 84, 26], "score": 0.999},
                {"text": "悬赏任务", "box": [316, 652, 80, 26], "score": 0.964},
            ],
            agency.SECURITY_REMOTE_REWARD_ROI: [
                {"text": "查看驱逐进度奖励", "box": [878, 17, 166, 28], "score": 0.999},
            ],
            agency.SECURITY_FIGHT_BTN_ROI: [],
            agency.SECURITY_TABS_ROI: [],
            agency.SECURITY_CITY_LIST_ROI: [
                {"text": "曼德矿场", "box": [117, 236, 95, 25], "score": 0.999},
                {"text": "驱逐进度0%", "box": [338, 241, 113, 26], "score": 0.999},
                {"text": "贡露城", "box": [117, 355, 78, 25], "score": 0.999},
                {"text": "驱逐进度100%", "box": [309, 360, 144, 30], "score": 0.999},
            ],
        }
        loading_frame = {**cleared_frame, agency.SECURITY_CITY_LIST_ROI: []}
        delayed_fight_frame = {
            **cleared_frame,
            agency.SECURITY_FIGHT_BTN_ROI: [{"text": "前往作战", "box": [941, 530, 125, 31], "score": 0.95}],
        }

        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        reco = agency.SecurityAgencyProgressCompleteRecognition()
        action = agency.SecurityAgencySwitchTabAction()
        complete = agency.SecurityAgencyExpulsionCompleteRecognition()

        def fake_ocr(_ctx, img, _name, roi, **_kw):
            return img.get(tuple(roi), [])

        # 1) Cleared remote city triggers progress-complete when stop_when_all_complete=True.
        with patch.object(agency, "_ocr_roi", side_effect=fake_ocr):
            res = reco.analyze(
                ctx,
                SimpleNamespace(
                    node_name="SecurityAgencySwitchTab",
                    image=cleared_frame,
                    custom_recognition_param=json.dumps({"stop_when_all_complete": True}),
                ),
            )
            self.assertIsNotNone(res.box)
            self.assertTrue(res.detail.get("remote_city_cleared"))

            # Counter-example: loading frame without any 100% city card must not stop.
            res_loading = reco.analyze(
                ctx,
                SimpleNamespace(
                    node_name="SecurityAgencySwitchTab",
                    image=loading_frame,
                    custom_recognition_param=json.dumps({"stop_when_all_complete": True}),
                ),
            )
            self.assertIsNone(res_loading.box)

            # Counter-example: stop_when_all_complete=False must not trigger stop.
            res_nostop = reco.analyze(
                ctx,
                SimpleNamespace(
                    node_name="SecurityAgencySwitchTab",
                    image=cleared_frame,
                    custom_recognition_param=json.dumps({"stop_when_all_complete": False}),
                ),
            )
            self.assertIsNone(res_nostop.box)

        # 2) Action double-checks across two captures before recording completion.
        arg = SimpleNamespace(
            node_name="SecurityAgencySwitchTab",
            task_detail=SimpleNamespace(task_id=4242),
            custom_action_param=json.dumps({"stop_when_all_complete": True}),
        )
        frames = iter([cleared_frame, cleared_frame])
        with (
            patch.dict(agency._EXPULSION_COMPLETE_TASKS, clear=True),
            patch.object(agency, "safe_screencap", side_effect=lambda _c: next(frames)),
            patch.object(agency, "_ocr_roi", side_effect=fake_ocr),
            patch.object(agency, "sleep_with_stop", return_value=True),
        ):
            self.assertTrue(action.run(ctx, arg))
            done = complete.analyze(ctx, arg)
            self.assertIsNotNone(done.box)

        # Counter-example: if '前往作战' fades in on the second capture, do NOT mark complete.
        frames_fadein = iter([cleared_frame, delayed_fight_frame])
        with (
            patch.dict(agency._EXPULSION_COMPLETE_TASKS, clear=True),
            patch.object(agency, "safe_screencap", side_effect=lambda _c: next(frames_fadein)),
            patch.object(agency, "_ocr_roi", side_effect=fake_ocr),
            patch.object(agency, "sleep_with_stop", return_value=True),
        ):
            self.assertTrue(action.run(ctx, arg))
            done = complete.analyze(ctx, arg)
            self.assertIsNone(done)
