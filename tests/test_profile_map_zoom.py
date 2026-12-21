"""Replay the route-map controls and station icons from PC and MuMu scans."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from tests.test_trade_runtime_fix import trade

probe = sys.modules[trade.destination_map_vicinity_probe.__module__]
FIXTURE = Path(__file__).parent / "fixtures/profile_map.npz"


def frame(key):
    image = np.zeros((720, 1280, 3), np.uint8)
    with np.load(FIXTURE, allow_pickle=False) as data:
        image[330:600, 1135:1170] = data[key + "_controls"]
        for (x, y), crop in zip(data[key + "_points"], data[key + "_crops"]):
            image[y-22:y+22, x-22:x+22] = crop
    return image


def station_motion(group, count):
    """Real 720p station crops after closing 淘金乐园, in capture order."""
    with np.load(FIXTURE.with_name("profile_map_motion.npz"), allow_pickle=False) as data:
        for index in range(count):
            image = np.zeros((720, 1280, 3), np.uint8)
            image[330:600, 1135:1170] = data[group + "_controls"]
            key = f"{group}_{index}"
            for (x, y), crop in zip(data[key + "_origins"], data[key + "_crops"]):
                image[y:y+32, x:x+32] = crop
            yield image


class ProfileMapZoomTest(unittest.TestCase):
    def setUp(self):
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.legend = dict(text="图示", box=[340, 23, 82, 36], score=.998707)
        self.ctx.run_recognition.return_value.filtered_results = [self.legend]
        self.pc = frame("pc_default")
        self.adb = frame("adb_min")
        self.located = frame("adb_pan")
        self.params = dict(destination_city="7号自由港", city_unlock_scan=True,
                           check_initial_zoom=True, max_steps=1)
        self.capture = self.enterContext(patch.object(probe, "controller_screencap_image"))
        self.click = self.enterContext(patch.object(probe, "run_controller_click_guarded", return_value=True))
        self.wait = self.enterContext(patch.object(probe, "sleep_with_stop", return_value=True))
        self.panel = self.enterContext(patch.object(probe, "destination_detail_panel_hit", return_value=False))
        self.enterContext(patch.object(probe, "close_daily_checkin_popup", return_value={}))
        self.enterContext(patch.object(probe, "destination_panel_title_hit", return_value=True))
        self.enterContext(patch.object(probe, "maa_color_station_candidates", return_value=([], {}, [])))
        self.enterContext(patch.object(probe.time, "sleep"))

    def run_probe(self, *frames):
        self.capture.side_effect = frames
        result = probe.destination_map_vicinity_probe(self.ctx, self.params)
        self.assertNotEqual(result.get("reason"), "exception", result)
        return result

    def test_pc_missing_zoom_rescans_real_candidates_and_preserves_movement_budget(self):
        result = self.run_probe(self.pc, self.pc, self.located, self.located)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["attempts"][0]["candidate_count"], 2)
        self.assertGreaterEqual(result["attempts"][-1]["match_count"], 4)
        self.assertEqual(self.click.call_args_list, [
            call(self.ctx, 1152, 584, tap_node="ProfileCityUnlockRetryZoom"),
            call(self.ctx, *result["verified_click"], tap_node="ProfileCityUnlockStationTap"),
        ])
        self.ctx.tasker.controller.post_swipe.assert_not_called()

    def test_only_city_unlock_scans_guard_station_clicks(self):
        self.params["check_initial_zoom"] = False
        result = self.run_probe(self.located, self.located)
        self.assertTrue(result["ok"], result)
        self.click.assert_called_once_with(self.ctx, *result["verified_click"], tap_node="ProfileCityUnlockStationTap")
        self.ctx.tasker.controller.post_click.assert_not_called()
        self.params.pop("city_unlock_scan")
        ordinary = self.run_probe(self.located, self.located)
        self.assertEqual(ordinary["verified_click"], result["verified_click"])
        self.ctx.tasker.controller.post_click.assert_called_once_with(*ordinary["verified_click"])
        self.click.assert_called_once()

    def test_failed_station_input_never_clicks_a_second_point_or_claims_success(self):
        self.click.return_value = False
        result = self.run_probe(self.located)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "station_click_failed")
        self.assertEqual(result["attempts"][-1]["clicked_points"], [])
        self.click.assert_called_once()
        self.ctx.tasker.controller.post_click.assert_not_called()
        self.assertEqual(self.capture.call_count, 1)

    def test_pc85_qiyu_last_pan_gets_a_fresh_projection_and_title_check(self):
        # Reconstruct the four recorded swipes. The final icon was at
        # [857, 271, 16, 15], beyond the old four-view loop.
        self.params.update(destination_city="栖羽站", max_steps=4, drag_duration=900, click_count=3)
        projections = [(1552, -346), (1552, 100), (1110, 100), (1110, 279), (865, 279)]
        final = self.located.copy()
        with (
            patch.object(probe, "project_station", side_effect=projections),
            patch.object(probe, "destination_panel_title_hit", return_value=True) as verify,
        ):
            result = self.run_probe(*([self.located] * 7), final, final, self.pc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.ctx.tasker.controller.post_swipe.call_args_list, [
            call(640, 220, 640, 640, 1200), call(900, 360, 480, 360, 1200),
            call(640, 220, 640, 390, 900), call(900, 360, 666, 360, 936),
        ])
        self.click.assert_called_once_with(self.ctx, 865, 279, tap_node="ProfileCityUnlockStationTap")
        verify.assert_called_once_with(self.ctx, self.pc, "栖羽站")

    def test_final_view_never_pans_again_or_assumes_the_panel_opened(self):
        self.params.update(destination_city="栖羽站", click_count=1)
        for last, reason, clicks in [
            ((1100, 279), "max_steps_reached", 0),
            ((865, 279), "target_visible_not_verified", 1),
        ]:
            with (
                self.subTest(last=last),
                patch.object(probe, "project_station", side_effect=[(1310, 279), last]),
                patch.object(probe, "destination_panel_title_hit", return_value=False),
                patch.object(probe, "destination_visible_text_probe", return_value={}),
            ):
                self.ctx.tasker.controller.reset_mock()
                self.click.reset_mock()
                # A missed title gets one fresh frame before the text fallback.
                result = self.run_probe(*([self.located] * 6))
                self.assertFalse(result["ok"], result)
                self.assertEqual(result["reason"], reason)
                self.ctx.tasker.controller.post_swipe.assert_called_once()
                self.assertEqual(self.click.call_count, clicks)

    def test_no_second_retry_or_blind_pan_if_still_at_initial_scale(self):
        self.params["max_steps"] = 4
        # These two off-centre icons would normally trigger a large edge pan.
        sparse = self.adb.copy()
        sparse[330:600, 1135:1170] = self.pc[330:600, 1135:1170]
        result = self.run_probe(sparse, sparse, sparse)
        self.assertEqual(result["reason"], "initial_zoom_unconfirmed")
        self.click.assert_called_once()
        self.ctx.tasker.controller.post_swipe.assert_not_called()
        self.assertEqual(self.capture.call_count, 3)

    def test_mumu_sparse_minimum_still_pans_and_valid_zoom_never_retries(self):
        self.params["max_steps"] = 2
        self.ctx.tasker.controller.post_swipe.return_value.wait.return_value.succeeded = True
        result = self.run_probe(self.adb, self.located, self.located, self.located)
        self.assertTrue(result["ok"], result)
        # Both anchors at far left. Recover horizontally without a diagonal fling.
        self.assertEqual(result["attempts"][0]["edge_pan"], [330, 0])
        self.assertTrue(self.run_probe(self.located, self.located)["ok"])
        self.assertEqual([c.kwargs["tap_node"] for c in self.click.call_args_list],
                         ["ProfileCityUnlockStationTap"] * 2)
        self.wait.assert_called_once_with(self.ctx, 0.18)

    def test_89_diagonal_pan_waits_for_station_icons_to_stop_moving(self):
        # Three landmarks in MuMu 89 shifted ~120/77 between consecutive frames.
        moved = np.roll(self.located, (-77, -120), axis=(0, 1))
        moved[:, 1135:1170] = self.located[:, 1135:1170]
        self.params["max_steps"] = 2
        self.ctx.tasker.controller.post_swipe.return_value.wait.return_value.succeeded = True
        result = self.run_probe(self.adb, moved, self.located, self.located, self.pc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.capture.call_count, 5)
        self.click.assert_called_once()
        self.ctx.tasker.controller.post_swipe.assert_called_once()

    def test_89_continuous_motion_or_lost_frame_cannot_authorize_click(self):
        moving = np.roll(self.located, (-77, -120), axis=(0, 1))
        self.params["max_steps"] = 2
        self.ctx.tasker.controller.post_swipe.return_value.wait.return_value.succeeded = True
        for seq in ((self.located, None), (self.located, moving) * 8):
            result = self.run_probe(self.adb, *seq)
            self.assertEqual(result["reason"], "map_not_settled")
            self.click.assert_not_called()

    def test_wilderness_station_mumu_covered_anchors_and_long_coast(self):
        # MuMu parked at 维蒂林场 with the 贡露城 quest marker. Neither
        # covered icon can be counted as an anchor. The seventh post-swipe
        # capture is the first stable one, after y=311,347,370,388,400,417.
        self.params.update(destination_city="荒原站", max_steps=4, click_count=3)
        controller = self.ctx.tasker.controller
        controller.post_swipe.return_value.wait.return_value.succeeded = True
        result = self.run_probe(*station_motion("vertical", 8), self.pc)
        self.assertTrue(result["ok"], result)
        first, last = result["attempts"]
        self.assertEqual((first["candidate_count"], first["match_count"]), (2, 0))
        self.assertEqual(first["edge_pan"], [0, 330])
        controller.post_swipe.assert_called_once_with(600, 195, 600, 525, 1200)
        controller.post_click.assert_not_called()
        self.assertIn("荒原站", last["matches"])
        self.assertEqual(self.capture.call_count, 9)
        self.click.assert_called_once_with(self.ctx, 388, 420, tap_node="ProfileCityUnlockStationTap")

    def test_wilderness_station_mumu_92_moving_red_icon_never_authorizes_tap(self):
        # Original #92 diagonal swipe. The red target passes through the
        # zoom controls at x=1157, then travels as far as x=1247 by frame 5.
        self.params.update(destination_city="荒原站", max_steps=4)
        self.ctx.tasker.controller.post_swipe.return_value.wait.return_value.succeeded = True
        result = self.run_probe(*station_motion("overshoot", 6), None)
        self.assertEqual(result["reason"], "map_not_settled")
        self.click.assert_not_called()

    def test_wilderness_station_pc_normal_pan_and_first_tap_unchanged(self):
        self.params.update(destination_city="荒原站", max_steps=4)
        result = self.run_probe(*station_motion("pc", 3), self.pc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["attempts"][0]["match_count"], 4)
        self.ctx.tasker.controller.post_swipe.assert_called_once_with(640, 220, 640, 533, 1200)
        self.click.assert_called_once_with(self.ctx, 389, 210, tap_node="ProfileCityUnlockStationTap")
        self.wait.assert_called_once_with(self.ctx, 0.18)

    def test_city_title_arriving_late_does_not_get_dismissed_by_second_tap(self):
        self.params.update(destination_city="荒原站", click_count=3)
        with patch.object(probe, "destination_panel_title_hit", side_effect=[False, True]) as title:
            result = self.run_probe(*station_motion("pc", 3), self.located, self.pc)
        self.assertTrue(result["ok"], result)
        self.assertIs(title.call_args.args[1], self.pc)
        self.assertEqual(result["clicked_points"], [[389, 210]])
        self.click.assert_called_once()

    def test_city_title_recheck_lost_or_cancelled_never_taps_again(self):
        with patch.object(probe, "destination_panel_title_hit", return_value=False):
            for images, wait, reason in (
                ([None], True, "screencap_failed"),
                ([self.located, None], True, "screencap_failed"),
                ([self.located], False, "stopped"),
            ):
                with self.subTest(reason=reason, frames=len(images)):
                    self.click.reset_mock()
                    self.wait.return_value = wait
                    result = self.run_probe(self.located, *images)
                    self.assertEqual(result["reason"], reason)
                    self.click.assert_called_once()

    def test_delayed_first_zoom_or_valid_fit_on_recheck_prevents_second_click(self):
        valid = self.located.copy()
        valid[330:600, 1135:1170] = self.pc[330:600, 1135:1170]
        for latest in (self.located, valid):
            with self.subTest(slider=probe._initial_zoom_visible(latest)):
                result = self.run_probe(self.pc, latest, self.located, self.located)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["zoom_retry"], "changed")
        self.assertEqual([c.kwargs["tap_node"] for c in self.click.call_args_list],
                         ["ProfileCityUnlockStationTap"] * 2)

    def test_reject_missing_controls_or_moving_candidates_and_stop(self):
        moved = self.adb.copy()
        moved[330:600, 1135:1170] = self.pc[330:600, 1135:1170]
        self.assertEqual(self.run_probe(self.pc, moved)["zoom_retry"], "unconfirmed")
        self.ctx.run_recognition.return_value.filtered_results = [
            self.legend, dict(text="发展度", box=[737, 167, 182, 22], score=.99),
        ]
        self.assertEqual(self.run_probe(self.pc, self.pc)["zoom_retry"], "unconfirmed")
        self.ctx.run_recognition.return_value.filtered_results = []
        self.assertEqual(self.run_probe(self.pc, self.pc)["zoom_retry"], "unconfirmed")
        self.ctx.run_recognition.return_value.filtered_results = [self.legend]
        self.wait.return_value = False
        self.assertEqual(self.run_probe(self.pc)["zoom_retry"], "stopped")
        self.click.assert_not_called()

    def test_only_full_initial_slider_and_both_glyphs_can_authorize_zoom(self):
        for y1, y2 in ((338, 353), (457, 473), (485, 550), (577, 592)):
            image = self.pc.copy()
            image[y1:y2, 1135:1170] = 0
            with self.subTest(y=y1):
                self.assertFalse(probe._initial_zoom_visible(image))
        for image in (self.adb, self.located, self.pc[:, :-1], None, np.full_like(self.pc, 255)):
            self.assertFalse(probe._initial_zoom_visible(image))
        empty = np.zeros_like(self.pc)
        empty[330:600, 1135:1170] = self.pc[330:600, 1135:1170]
        self.assertFalse(self.run_probe(empty)["ok"])
        self.click.assert_not_called()

    def test_ordinary_routes_and_later_city_probes_never_request_zoom(self):
        self.params["check_initial_zoom"] = False
        self.assertFalse(self.run_probe(self.pc)["ok"])
        self.params.pop("check_initial_zoom")
        self.params.pop("city_unlock_scan")
        self.assertFalse(self.run_probe(self.pc)["ok"])
        self.click.assert_not_called()
        self.wait.assert_not_called()

    def test_smart_scan_can_skip_cached_first_city_and_only_check_first_real_probe(self):
        with (
            patch.object(trade, "_current_profile_uid", return_value="1"),
            patch.object(trade, "_load_account_config", return_value={}),
            patch.object(trade, "_append_user_log"),
            patch.object(trade, "_json_payload"),
            patch.object(trade, "_argv_param", return_value={"city": "修格里城"}),
            patch.object(trade, "destination_map_vicinity_probe", return_value={"ok": True}) as move,
        ):
            for init in (trade._initial_city_unlock_state, trade._initial_city_unlock_state_from_saved):
                state = init()
                state["city_unlock_probe"]["7号自由港"] = {"status": "available"}
                move.reset_mock()
                with patch.object(trade, "_city_unlock_state", return_value=state):
                    for _ in range(2):
                        trade.ProfileCityUnlockMoveToCityAction().run(self.ctx, Mock())
                self.assertEqual([c.args[1]["check_initial_zoom"] for c in move.call_args_list], [True, False])


class CityUnlockMapReadyTest(unittest.TestCase):
    def setUp(self):
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.clear = frame("adb_pan")
        self.blocked = np.zeros_like(self.clear)
        # PC #74: the item tooltip covered the Cape City detail on the way to
        # Far Star Bridge. Keep the original OCR coordinates and confidence.
        self.goods = SimpleNamespace(hit=False, all_results=[
            {"text": "交易品-杂货", "box": [512, 193, 90, 19], "score": 0.972376},
            {"text": "学会书籍", "box": [513, 218, 93, 28], "score": 0.999867},
            {"text": "拥有数量：", "box": [998, 193, 76, 20], "score": 0.978608},
            {"text": "获取途径", "box": [1011, 223, 68, 20], "score": 0.999276},
        ])
        self.station = SimpleNamespace(hit=True, all_results=[
            {"text": "发展度：25271669", "box": [737, 167, 182, 22], "score": 0.99},
            {"text": "巫交易品", "box": [923, 352, 86, 24], "score": 0.98},
            {"text": "前往目的地", "box": [1013, 623, 124, 32], "score": 0.99},
        ])
        self.capture = self.enterContext(patch.object(probe, "controller_screencap_image"))
        self.click = self.enterContext(patch.object(probe, "run_controller_click_guarded", return_value=True))
        self.wait = self.enterContext(patch.object(probe, "sleep_with_stop", return_value=True))
        self.enterContext(patch.object(probe.time, "sleep"))

    def test_first_probe_reuses_ocr_then_closes_both_layers_and_locates_on_new_frame(self):
        self.ctx.run_recognition.side_effect = [self.goods, self.station]
        self.capture.side_effect = [self.blocked, self.blocked, self.clear, self.clear, self.blocked]
        with patch.object(probe, "destination_panel_title_hit", return_value=True):
            result = probe.destination_map_vicinity_probe(self.ctx, {
                "destination_city": "7号自由港", "city_unlock_scan": True, "max_steps": 1,
            })
        self.assertTrue(result["ok"], result)
        self.assertEqual([c.args[0] for c in self.ctx.run_recognition.call_args_list],
                         ["RouteMapDailyCheckinPopup", "ProfileCityUnlockOverlay"])
        self.assertEqual(self.click.call_args_list, [
            call(self.ctx, 100, 100, tap_node="ProfileCityUnlockDismiss"),
            call(self.ctx, 80, 360, tap_node="ProfileCityUnlockDismiss"),
            call(self.ctx, *result["verified_click"], tap_node="ProfileCityUnlockStationTap"),
        ])
        self.ctx.tasker.controller.post_click.assert_not_called()
        self.ctx.tasker.controller.post_swipe.assert_not_called()

    def test_close_action_handles_delayed_goods_without_accepting_a_single_clear_frame(self):
        self.ctx.run_recognition.side_effect = [self.station, self.goods, self.station]
        self.capture.side_effect = [self.blocked, self.clear, self.blocked, self.blocked, self.clear, self.clear]
        self.assertTrue(probe.ensure_city_unlock_map_ready(self.ctx))
        self.assertEqual([c.args[1:] for c in self.click.call_args_list],
                         [(80, 360), (100, 100), (80, 360)])
        self.assertEqual(self.capture.call_count, 6)

    def test_clear_map_needs_no_action_or_extra_ocr(self):
        for key in ("pc_default", "adb_min", "adb_pan"):
            self.assertTrue(probe.ensure_city_unlock_map_ready(self.ctx, frame(key)))
        self.click.assert_not_called()
        self.capture.assert_not_called()
        self.ctx.run_recognition.assert_not_called()

    def test_station_still_visible_after_first_dismissal_on_pc_and_mumu(self):
        # PC #88: two confirmed inputs, but the station stayed open.
        for method in (64, 256, None):
            info = {"type": "win32", "mouse_method": method} if method else {"type": "adb"}
            with (
                self.subTest(info=info),
                patch.object(probe, "get_effective_controller_info", return_value=info),
                patch.object(probe, "run_guarded_click", return_value=True) as longer,
            ):
                self.click.reset_mock()
                self.ctx.run_recognition.return_value = self.station
                self.capture.side_effect = [self.blocked, self.clear, self.clear]
                self.assertTrue(probe.ensure_city_unlock_map_ready(self.ctx, self.blocked))
                self.assertEqual(self.click.call_count, 1 if method else 2)
                if method:
                    longer.assert_called_once_with(self.ctx, "ProfileCityUnlockDismiss", 80, 360, duration_ms=260)
                else:
                    longer.assert_not_called()

    def test_pc_persistent_station_ends_after_two_attempts(self):
        self.ctx.run_recognition.return_value = self.station
        self.capture.return_value = self.blocked
        with (
            patch.object(probe, "get_effective_controller_info", return_value={"type": "win32", "mouse_method": 64}),
            patch.object(probe, "run_guarded_click", return_value=True) as longer,
        ):
            self.assertFalse(probe.ensure_city_unlock_map_ready(self.ctx, self.blocked))
        self.click.assert_called_once()
        longer.assert_called_once()

    def test_uncertain_page_never_triggers_blind_dismissal(self):
        for items in (self.goods.all_results[2:], self.station.all_results[-1:],
                      [dict(self.goods.all_results[0], score=0.3), *self.goods.all_results[1:]],
                      [dict(item, box=[120, 500, 80, 20]) for item in self.goods.all_results]):
            self.ctx.run_recognition.return_value = SimpleNamespace(hit=False, all_results=items)
            self.capture.return_value = None
            self.assertFalse(probe.ensure_city_unlock_map_ready(self.ctx, self.blocked))
        self.click.assert_not_called()

    def test_persistent_description_stops_before_locating_or_panning(self):
        self.ctx.run_recognition.return_value = self.goods
        self.capture.return_value = self.blocked
        with patch.object(probe, "map_station_candidates") as locate:
            result = probe.destination_map_vicinity_probe(
                self.ctx, {"destination_city": "远星大桥", "city_unlock_scan": True},
            )
        self.assertEqual(result["reason"], "city_overlay_unresolved")
        self.assertEqual(self.click.call_args_list, [
            call(self.ctx, 100, 100, tap_node="ProfileCityUnlockDismiss"),
        ] * 2)
        locate.assert_not_called()
        self.ctx.tasker.controller.post_swipe.assert_not_called()

    def test_cancel_or_failed_dismissal_stops_without_input_fallback(self):
        self.ctx.run_recognition.return_value = self.station
        self.ctx.tasker.stopping = True
        self.assertFalse(probe.ensure_city_unlock_map_ready(self.ctx, self.blocked))
        self.click.assert_not_called()
        self.ctx.tasker.stopping = False
        self.click.return_value = False
        self.assertFalse(probe.ensure_city_unlock_map_ready(self.ctx, self.blocked))
        self.click.assert_called_once_with(self.ctx, 80, 360, tap_node="ProfileCityUnlockDismiss")
        self.ctx.tasker.controller.post_click.assert_not_called()
