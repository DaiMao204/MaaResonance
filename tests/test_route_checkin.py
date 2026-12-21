"""Route-map calendar gates with OCR records only. No screenshots or device input.

The map boxes come from PC and ADB station frames used in the local.127
reproduction. Counters are replaced. The calendar labels come from a PC
local.119 overlay and the ADB monthly title from test_navigation_evidence.
Isolated labels, low scores, task text and conflicting combinations are synthetic.
"""
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.test_trade_runtime_fix import trade

probe = sys.modules[trade.destination_map_vicinity_probe.__module__]
GRAPH = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
PREFIX = "ManualTwoCityBusinessCloseDailyCheckInFor"
ROI = [120, 40, 1040, 640]
TITLES = [
    ("每日签到奖励", [307, 76, 256, 46], .995740),
    ("DAILY CHECK-IN CALENDAR", [216, 602, 174, 16], .970222),
    ("DAILYCHECK-INCALENDAR", [309, 122, 142, 11], .945267),
    ("本月累计签到", [642, 82, 90, 20], .999734),
    ("本月累计签到", [643, 85, 89, 17], .998996),
]
CLAIM = ("已领取", [1011, 582, 60, 24], .999541)
TODAY = ("今日奖励", [845, 484, 87, 19], .937251)


def recognize(settings, rows):
    # Model the expected regex and threshold only. Native detector, batching
    # and memory are checked separately by verify_ocr_replay.py.
    patterns = settings["expected"]
    all_rows = [dict(text=text, box=box, score=score) for text, box, score in rows]
    hits = [r for r in all_rows if r["score"] >= settings.get("threshold", .3)
            and (not patterns or any(re.search(p, r["text"]) for p in patterns))]
    return SimpleNamespace(hit=bool(hits), all_results=all_rows, filtered_results=hits)


class RouteCheckinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        graph = json.loads(GRAPH.read_text("utf8"))
        cls.nodes = {k.removeprefix(PREFIX): v for k, v in graph.items() if k.startswith(PREFIX)}

    def setUp(self):
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.image = object()
        self.click = self.ctx.tasker.controller.post_click
        self.click.return_value.wait.return_value.succeeded = True
        self.enterContext(patch.object(probe.time, "sleep"))
        self.enterContext(patch.object(probe, "sleep_with_stop", return_value=True))
        guard = probe.run_controller_click_guarded.__module__
        self.enterContext(patch(guard + ".get_effective_controller_info", return_value={}))
        self.enterContext(patch(guard + ".wait_mouse_button_released", return_value=True))

    def check(self, rows, hit):
        def ocr(name, image, graph):
            self.assertIs(image, self.image)
            self.assertEqual(graph[name]["roi"], ROI)
            return recognize(graph[name], rows)

        self.ctx.run_recognition.side_effect = ocr
        for name, node in self.nodes.items():
            rec = node["recognition"]
            if name in ("RouteMapReady", "TapGoDestination"):
                self.assertEqual(rec["type"], "OCR")
                self.assertEqual(rec["param"]["roi"], ROI)
                self.assertEqual(node["action"]["param"]["target"], [640, 705])
                self.assertEqual(recognize(rec["param"], rows).hit, hit, name)
            else:
                self.assertEqual(rec["param"]["custom_recognition"], "manual_two_city_business_daily_checkin_popup")
                arg = SimpleNamespace(node_name=PREFIX + name, image=self.image)
                result = trade.ManualTwoCityBusinessDailyCheckinPopupRecognition().analyze(self.ctx, arg)
                self.assertEqual(result.box, (610, 690, 60, 30) if hit else None, name)
        self.click.assert_not_called()
        for city in (False, True):
            result = probe.close_daily_checkin_popup(self.ctx, self.image, city_unlock_scan=city)
            self.assertEqual(result["closed"], hit)
            if hit:
                self.click.assert_called_once_with(640, 705)
            else:
                self.click.assert_not_called()
            self.click.reset_mock()

    def test_calendar_titles(self):
        self.assertTrue({"RouteMapReady", "TapGoDestination", "StartupTravelRecover", "BuyPageReady",
                         "SellPageReady", "BuyDrinkCheck", "SellDrinkCheck", "TravelMonitor",
                         "FightMonitor"} <= self.nodes.keys())
        for rows in [[title] for title in TITLES] + [TITLES[:2] + [CLAIM, TODAY]]:
            with self.subTest(rows=rows):
                self.check(rows, True)

    def test_loading_other_rewards_and_task_text_do_not_authorize_a_click(self):
        for rows in ([], [CLAIM], [TODAY], [TODAY, CLAIM], [("一今日奖励", *TODAY[1:])],
                     [("任务：查看每日签到奖励", *TODAY[1:])], [("每日签到奖励", TODAY[1], .41)]):
            with self.subTest(rows=rows):
                self.check(rows, False)

    def test_route_map_counters_on_the_ocr_boundary(self):
        for device, box in (("pc", [973, 21, 65, 20]), ("adb", [965, 22, 73, 19])):
            for dy in (-1, 0, 1, 2):
                x, y, w, h = box
                with self.subTest(device=device, dy=dy):
                    self.check([("12/3456", [x, y + dy, w, h], .999)], False)

    def test_stop_during_probe_prevents_input(self):
        def stop(*args):
            self.ctx.tasker.stopping = True
            return SimpleNamespace(hit=True)

        self.ctx.run_recognition.side_effect = stop
        self.assertFalse(probe.close_daily_checkin_popup(self.ctx, self.image)["closed"])
        self.click.assert_not_called()

    def test_failed_dismissal_never_authorizes_navigation(self):
        self.enterContext(patch.object(probe, "station_by_name", return_value=object()))
        self.ctx.run_recognition.return_value = SimpleNamespace(hit=True)
        self.click.return_value.wait.return_value.succeeded = False
        with patch.object(probe, "controller_screencap_image", return_value=self.image):
            for locate in (probe.destination_map_vicinity_probe, probe.destination_map_coordinate_probe):
                with self.subTest(locate=locate.__name__):
                    result = locate(self.ctx, {"destination_city": "7号自由港", "max_steps": 1})
                    self.assertFalse(result["ok"])
                    self.assertEqual(result["reason"], "daily_checkin_click_failed")
                    self.click.assert_called_once_with(640, 705)
                    self.click.reset_mock()
                    self.ctx.tasker.controller.post_swipe.assert_not_called()
