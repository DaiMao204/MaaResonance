"""PC and MuMu station identities and click budgets, based on package 93 observations."""
from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.test_profile_map_zoom import frame, probe, station_motion, trade
from tools.generate_city_unlock_pipeline import CITY_ORDER, PIPELINE_PATH


# Real title/distance/footer OCR from the 21 PC and 21 MuMu PanelOcr events.
PANELS = json.loads(Path(__file__).with_name("fixtures").joinpath("city_panels93.json").read_text("utf8"))
TRADE = json.loads((PIPELINE_PATH.parents[1] / "trade/manual_two_city_business.json").read_text("utf8"))


def detail(rows):
    return SimpleNamespace(hit=True, all_results=[
        {"text": text, "score": score, "box": box} for text, score, box in rows
    ])


class CityPanelIdentityTest(unittest.TestCase):
    def setUp(self):
        self.state = {"city_unlock_probe": {}}
        self.enterContext(patch.object(trade, "_city_unlock_state", return_value=self.state))
        self.enterContext(patch.object(trade, "_save_profile_result", return_value="unused"))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.report = self.enterContext(patch.object(trade, "_json_payload"))

    def read(self, city, rows):
        argv = SimpleNamespace(custom_action_param={"city": city}, reco_detail=detail(rows))
        self.assertTrue(trade.ProfileCityUnlockProbeAction().run(None, argv))
        return self.report.call_args.args[1]

    def test_each_station_accepts_its_own_panel_and_rejects_previous_panel(self):
        for platform, panels in PANELS.items():
            self.assertEqual(len(panels), len(CITY_ORDER))
            for i, row in enumerate(CITY_ORDER):
                city = row["city"]
                with self.subTest(device=platform, city=city):
                    self.state["city_unlock_probe"].clear()
                    wrong = self.read(city, panels[i - 1])
                    self.assertEqual(wrong["raw_status"], "unknown")
                    self.assertEqual(wrong["texts"], [])
                    expected = "unavailable" if platform == "pc" and city == "贡露城" else "available"
                    self.assertEqual(self.read(city, panels[i])["raw_status"], expected)
                    saved = self.state["city_unlock_probe"][city]
                    fallback = self.read(city, panels[i - 1])
                    self.assertEqual((fallback["raw_status"], fallback["status"]), ("unknown", expected))
                    self.assertIs(self.state["city_unlock_probe"][city], saved)

    def test_title_aliases_and_untrusted_ambiguous_or_misplaced_titles(self):
        button = ["前往目的地", .99, [1014, 624, 124, 32]]
        for row in CITY_ORDER:
            for alias in row["aliases"]:
                rows = [[alias, .98, [768, 105, 105, 30]], button]
                self.assertEqual(self.read(row["city"], rows)["raw_status"], "available", alias)
        for rows in ([], [["荒原站", .51, [768, 105, 105, 30]]],
                     [["荒原站", .99, [768, 240, 105, 30]]],
                     [["荒原站", .99, [768, 105, 105, 30]], ["塔图站", .92, [768, 105, 105, 30]]]):
            self.assertEqual(self.read("荒原站", [*rows, button])["raw_status"], "unknown")
        for footer in (["推荐等级：15级", .99, [700, 280, 138, 22]],
                       ["前往目的地", .49, [1014, 624, 124, 32]]):
            rows = [["荒原站", .99, [768, 105, 105, 30]], footer]
            self.assertEqual(self.read("荒原站", rows)["raw_status"], "unknown")

    def test_explicitly_mismatched_old_cache_is_ignored_without_rejecting_legacy_evidence(self):
        cache = {"贡露城": {"status": "available", "texts": ["淘金乐园", "前往目的地"]},
                 "7号自由港": {"status": "available", "texts": ["七号自由港"]},
                 "岚心城": {"status": "unavailable", "texts": ["驭照等级60级开放"]}}
        self.assertEqual(set(trade._city_unlock_probe_map(cache)), {"7号自由港", "岚心城"})

    def test_trade_lock_requires_the_current_destination_and_preserves_ordinary_departure(self):
        node = TRADE["ManualTwoCityBusinessDestinationUnavailable"]
        self.assertEqual(node["on_error"], "ManualTwoCityBusinessDepartFailed")
        expected = node["recognition"]["param"]["expected"]
        move = TRADE["ManualTwoCityBusinessMoveToDestination"]["next"]
        self.assertEqual(move[:2], ["ManualTwoCityBusinessDestinationUnavailable",
                                    "ManualTwoCityBusinessTapGoDestination"])
        for rows, matches in ((PANELS["pc"][8], True), (PANELS["adb"][8], False)):
            self.assertEqual(any(re.search(expr, item[0]) for expr in expected for item in rows), matches)
        state = {"auto_route_enabled": True}
        with (
            patch.object(trade, "_manual_two_city_state", return_value=state),
            patch.object(trade, "_manual_two_city_travel_target_city", return_value="贡露城"),
            patch.object(trade, "_manual_two_city_update_city_unlock_status", return_value={}) as write,
            patch.object(trade, "_sync_auto_two_city_exclude_cities_from_unavailable") as exclude,
            patch.object(trade, "_manual_two_city_replan_after_unavailable_destination", return_value={}) as replan,
        ):
            action = trade.ManualTwoCityBusinessDestinationUnavailableAction()
            for rows in ([["荒原站", .99, [768, 105, 105, 30]], *PANELS["pc"][8][1:]],
                         PANELS["pc"][8][1:], PANELS["adb"][8]):
                self.assertFalse(action.run(None, SimpleNamespace(reco_detail=detail(rows))))
            for spy in (write, exclude, replan):
                spy.assert_not_called()
            self.assertTrue(action.run(None, SimpleNamespace(reco_detail=detail(PANELS["pc"][8]))))
            self.assertEqual(write.call_args.args, ("贡露城", "unavailable"))
            self.assertEqual(exclude.call_args.args, (["贡露城"],))
            replan.assert_called_once_with("贡露城")


class CityFallbackTest(unittest.TestCase):
    def setUp(self):
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.argv = SimpleNamespace(custom_action_param={"city": "荒原站", "click_count": 3},
                                    box=[371, 220, 36, 16])
        self.state = {}
        self.enterContext(patch.object(trade, "_city_unlock_state", return_value=self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.move = self.enterContext(patch.object(trade, "destination_map_vicinity_probe"))
        self.capture = self.enterContext(patch.object(probe, "controller_screencap_image"))
        self.tap = self.enterContext(patch.object(probe, "run_controller_click_guarded", return_value=True))
        self.select = trade.ProfileCityUnlockSelectAction()

    def move_then_select(self, reason, count=0):
        self.move.return_value = {"reason": reason, "clicked_points": [[389, 210]] * count}
        trade.ProfileCityUnlockMoveToCityAction().run(self.ctx, self.argv)
        return self.select.run(self.ctx, self.argv)

    def test_pipeline_has_a_single_guarded_fallback_for_each_target(self):
        for key, node in json.loads(PIPELINE_PATH.read_text("utf8")).items():
            if not key.endswith(("SelectByTemplate", "SelectByText")):
                continue
            self.assertEqual(node["action"]["param"]["custom_action"], "profile_city_unlock_select")
            self.assertTrue(node["on_error"].endswith("PanelUnknown"))

    def test_only_one_fallback_with_remaining_budget_on_a_confirmed_map(self):
        for device in ("pc_default", "adb_pan"):
            self.capture.return_value = frame(device)
            self.assertTrue(self.move_then_select("target_visible_not_verified", 2))
            self.tap.assert_called_once_with(self.ctx, 389, 210, tap_node="ProfileCityUnlockStationTap")
            self.assertFalse(self.select.run(self.ctx, self.argv))
            self.tap.reset_mock()
            for reason in ("screencap_failed", "station_click_failed", "map_not_settled", "stopped",
                           "target_visible_verified"):
                self.assertFalse(self.move_then_select(reason, 1))
            self.assertFalse(self.move_then_select("target_visible_not_verified", 3))
            self.tap.assert_not_called()

    def test_lost_frame_wrong_panel_late_title_stop_or_rejected_click_never_retries(self):
        self.capture.return_value = None
        self.assertFalse(self.move_then_select("locate_map_failed"))
        self.capture.return_value = frame("adb_pan") * 0
        for late in (False, True):
            with patch.object(probe, "destination_panel_title_hit", return_value=late):
                self.assertEqual(self.move_then_select("locate_map_failed"), late)
        self.ctx.tasker.stopping = True
        self.assertFalse(self.move_then_select("locate_map_failed"))
        self.tap.assert_not_called()
        self.ctx.tasker.stopping = False
        self.capture.return_value = frame("adb_pan")
        self.tap.return_value = False
        self.assertFalse(self.move_then_select("locate_map_failed"))
        self.assertFalse(self.select.run(self.ctx, self.argv))
        self.tap.assert_called_once()
        self.ctx.tasker.controller.post_click.assert_not_called()

    def test_route_text_fallback_checks_existing_title_and_stops_on_lost_frame(self):
        self.ctx.run_recognition.return_value = detail([["荒原站", .99, self.argv.box]])
        clear = frame("adb_pan")
        with patch.object(probe, "destination_panel_title_hit", return_value=True):
            self.assertTrue(probe.destination_visible_text_probe(self.ctx, clear * 0, "荒原站")["ok"])
        self.tap.assert_not_called()
        self.capture.return_value = None
        with patch.object(probe, "sleep_with_stop", return_value=True):
            result = probe.destination_visible_text_probe(self.ctx, clear, "荒原站")
        self.assertEqual(result["reason"], "screencap_failed")
        self.tap.assert_called_once()
        self.ctx.tasker.controller.post_click.assert_not_called()

    def test_trade_projection_keeps_one_tap_on_normal_frames_and_stops_after_capture_loss(self):
        for group, count, target in (("pc", 3, [389, 210]), ("vertical", 8, [388, 420])):
            clear = list(station_motion(group, count))[-1]
            for loss in (False, True):
                with (
                    self.subTest(group=group, loss=loss),
                    patch.object(probe, "destination_panel_title_hit", side_effect=[False, True]),
                    patch.object(probe, "destination_detail_panel_hit", return_value=False),
                    patch.object(probe, "close_daily_checkin_popup", return_value={}),
                    patch.object(probe.time, "sleep"),
                ):
                    self.ctx.run_recognition.return_value = detail([])
                    self.capture.side_effect = [clear, None if loss else clear * 0]
                    self.tap.reset_mock()
                    result = probe.destination_map_coordinate_probe(self.ctx, {"destination_city": "荒原站"})
                    self.assertEqual(result["reason"],
                                     "screencap_failed" if loss else "verified_projected_station", result)
                    self.tap.assert_called_once_with(self.ctx, *target, tap_node="DestinationMapTap")
                    self.ctx.tasker.controller.post_click.assert_not_called()
