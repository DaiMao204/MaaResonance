"""Replay both map zoom gates without a game or a controller.

OCR and coordinates are de-identified extracts from local.119. The real
control strips from profile_map.npz are paired with those texts in memory.
Synthetic combinations (e.g. map controls over the lobby) test conflicts.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from tests.offline_agent import offline_agent_import
from tools.generate_city_unlock_pipeline import PIPELINE_PATH


def label(text, box, score):
    return dict(text=text, box=box, score=score)


LOBBY = [
    label("在7号自由港与伊利亚德对", [1040, 168, 230, 26], .998357),
    label("前往7号自由港", [1045, 219, 116, 19], .997806),
    label("远星大桥", [1126, 497, 59, 19], .998347),
    label("整备列车", [934, 694, 42, 15], .999095),
    label("客运管理", [1002, 696, 42, 13], .990946),
]
LEGEND = label("图示", [340, 23, 82, 36], .998707)
NAVIGATION = label("导航至主线任务车站", [962, 636, 186, 28], .999515)
PC = [LEGEND, NAVIGATION]
ADB = [label("图示", [340, 23, 82, 37], .997538)]
ADB_RETURN = [label("三图示", [338, 21, 86, 41], .778301)]
READY = "AccountProfileCityUnlockMapReady"
SCAN = "AccountProfileCityUnlockZoomOut001"
DEPART = "ManualTwoCityBusinessRouteMapZoomOut001"


class RouteMapEntryTest(unittest.TestCase):
    def setUp(self):
        trade = PIPELINE_PATH.parent.parent / "trade/manual_two_city_business.json"
        self.nodes = json.loads(PIPELINE_PATH.read_text("utf8")) | json.loads(trade.read_text("utf8"))
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.context = Mock()
        self.context.tasker.stopping = False

    def screen(self, source):
        image = self.image.copy()
        with np.load(Path(__file__).parent / "fixtures/profile_map.npz", allow_pickle=False) as data:
            image[330:600, 1135:1170] = data[source + "_controls"]
        return image

    def detect(self, node, image, rows):
        reco = self.nodes[node]["recognition"]
        self.assertEqual(reco["type"], "Custom")
        self.assertEqual(reco["param"]["custom_recognition"], "route_map_zoom_ready")
        with offline_agent_import():
            from agent.route_map_action import RouteMapZoomReady

        self.context.run_recognition.return_value = SimpleNamespace(
            hit=bool(rows), all_results=rows, filtered_results=rows,
        )
        argv = SimpleNamespace(node_name=node, image=image)
        return RouteMapZoomReady().analyze(self.context, argv) is not None

    def test_119_lobby_city_mentions_are_not_a_route_map(self):
        clipped = [label("栖羽站", [220, 389, 38, 13], .984), label("岚心城", [620, 387, 40, 15], .998)]
        for node in (READY, SCAN, DEPART):
            with self.subTest(node=node):
                self.assertFalse(self.detect(node, self.image, LOBBY))
                self.assertFalse(self.detect(node, self.screen("pc_default"), LOBBY))
                self.assertFalse(self.detect(node, self.screen("pc_default"), clipped))

    def test_city_scan_and_trade_recheck_the_frame_used_for_zoom(self):
        for key, rows in (("pc_default", PC), ("pc_default", [NAVIGATION]),
                          ("adb_min", ADB), ("adb_pan", ADB_RETURN)):
            image = self.screen(key)
            with self.subTest(key=key, rows=rows):
                for node in (READY, SCAN, DEPART):
                    self.assertTrue(self.detect(node, image, rows))
                    self.assertIs(self.context.run_recognition.call_args.args[1], image)
                    self.assertFalse(self.detect(node, self.image, rows))
        self.assertEqual(self.nodes[READY]["next"], SCAN)
        for node in (SCAN, DEPART):
            zoom = self.nodes[node]
            self.assertEqual(zoom["action"]["param"]["custom_action"], "guarded_click")
            self.assertEqual(zoom["action"]["param"]["custom_action_param"]["target"], [1152, 584])
            self.assertEqual(zoom["pre_delay"], 0)
        self.context.tasker.controller.post_click.assert_not_called()

    def test_no_zoom_with_overlay_wrong_region_or_weak_map_evidence(self):
        image = self.screen("pc_default")
        for rows in ([], [dict(LEGEND, score=.2)], [dict(LEGEND, box=[1060, 145, 82, 36])],
                     PC + LOBBY, PC + [label("近期营收统计", [456, 228, 168, 27], .999)],
                     PC + [label("每日签到奖励", [567, 92, 186, 30], .99)],
                     PC + [label("确定", [892, 486, 62, 26], .99)],
                     PC + [label("前往目的地", [1013, 623, 124, 32], .99),
                           label("发展度：25271669", [737, 167, 182, 22], .99)]):
            with self.subTest(rows=rows):
                self.assertFalse(self.detect(SCAN, image, rows))
        self.context.tasker.stopping = True
        self.assertFalse(self.detect(SCAN, image, PC))

    def test_stop_during_ocr_cancels_zoom(self):
        def stop(*args):
            self.context.tasker.stopping = True
            return SimpleNamespace(filtered_results=PC)

        self.context.run_recognition.side_effect = stop
        self.assertFalse(self.detect(SCAN, self.screen("pc_default"), PC))
        self.context.run_recognition.assert_called_once()

    def test_zoom_requires_both_controls_on_the_current_frame(self):
        for top, bottom in ((338, 353), (577, 592)):
            screen = self.screen("pc_default")
            screen[top:bottom, 1135:1170] = 0
            self.assertFalse(self.detect(SCAN, screen, PC))
        self.assertFalse(self.detect(DEPART, None, ADB))
        self.context.run_recognition.assert_not_called()
