"""Cross-device page and action evidence; no real controller or network required."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maa_resonance.logic import daily_routine as daily
from maa_resonance.logic.activity_hub import is_activity_hub_entries
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent.utils import lobby_nav
    from agent.utils.navigation import navigate


class PageTest(unittest.TestCase):
    def test_real_device_regions(self):
        root = Path(__file__).parent / "fixtures" / "navigation"
        records = json.loads((root / "ocr.json").read_text("utf8"))
        with np.load(root / "screens.npz", allow_pickle=False) as crops:
            self.assertEqual(set(records), set(crops.files))
            for device in ("pc", "adb"):
                for page, roi in (("lobby", daily.LOBBY_BOTTOM_RIGHT_ROI), ("drawer", daily.DRAWER_GRID_ROI),
                                  ("mall", daily.MALL_TOP_BAR_ROI), ("other", daily.LOBBY_BOTTOM_RIGHT_ROI)):
                    with self.subTest(device=device, page=page):
                        key = f"{device}_{page}"
                        self.assertEqual(crops[key].shape, (roi[3], roi[2], 3))
                        items = records[key]
                        self.assertEqual(daily.is_lobby_entries(items, min_landmarks=2), page == "lobby")
                        self.assertEqual(daily.is_drawer_entries(items), page == "drawer")
                        self.assertEqual(daily.is_mall_top_bar_entries(items, min_landmarks=2), page == "mall")
                        self.assertFalse(is_activity_hub_entries(items))

    def test_drawer_does_not_relocate_to_an_untrusted_or_conflicting_tile(self):
        root = Path(__file__).parent / "fixtures" / "navigation"
        records = json.loads((root / "ocr.json").read_text("utf8"))
        for dev in ("pc", "adb"):
            tiles = records[dev + "_drawer"]
            wrong = dict(next(e for e in tiles if e["text"] == "委托"), text="商城")
            expected = daily.find_drawer_entry_point(tiles, ("商城",))
            self.assertEqual(expected, (269, 546))
            self.assertEqual(daily.find_drawer_entry_point([dict(wrong, score=.11), *tiles], ("商城",)), expected)
            self.assertIsNone(daily.find_drawer_entry_point([wrong, *tiles], ("商城",)))
            self.assertIsNone(daily.find_drawer_entry_point([dict(wrong, center_y=210)], ("商城",)))

    def test_scoped_labels_and_synonyms(self):
        start = [{"text": "START ENGINE"}, {"text": "启程"}]
        self.assertFalse(daily.is_lobby_entries(start * 3, min_landmarks=2))
        self.assertTrue(daily.is_lobby_entries(start, [{"text": "访问城市"}], min_landmarks=2))
        for extra in ({"x": 224, "y": 675, "w": 40, "h": 15}, {"score": 0.3}, {"score": float("nan")},
                      {"box": [100, 632, 26, 20]}, {"box": []}, {"center_x": 1234}, {"x": 200}):
            self.assertFalse(daily.is_lobby_entries(start + [dict(text="客运管理", **extra)], min_landmarks=2))
        self.assertFalse(daily.is_mall_top_bar_entries([{"text": "特惠礼包"}, {"text": "惠礼包"}], min_landmarks=2))
        self.assertFalse(daily.is_drawer_entries([{"text": "运营总览"}, {"text": "营运总览"}]))
        self.assertFalse(is_activity_hub_entries([{"text": "限时活动"}, {"text": "经营活动", "box": [410, 300, 80, 27]}]))


class TransitionTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def follow(self, frames, taps, retry=True):
        return navigate(
            self.ctx, "test", (4, 7),
            send=lambda p, idx: taps.append(p) or True,
            detect=lambda f, a, i: f == "destination",
            retry_point=(lambda f: (6, 9) if f == "source" else None) if retry else None,
            initial_delay=0.2, interval=0.3, max_checks=2,
            screencap_fn=Mock(side_effect=frames), sleep_fn=lambda *_: True,
        )

    def test_late_destination_preempts_retry(self):
        taps = []
        result = self.follow(["source", "source", "destination"], taps)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.frame, "destination")
        self.assertEqual(taps, [(4, 7)])

    def test_relocation_is_bounded(self):
        for frames, state in ((["destination"], "confirmed"), (["source"] * 2, "unverified")):
            taps = []
            result = self.follow(["source"] * 3 + frames, taps)
            self.assertEqual(result.state, state)
            self.assertEqual(taps, [(4, 7), (6, 9)])

    def test_disappearing_entry_blank_or_interruption(self):
        for frame, state in ((None, "aborted"), ("loading", "unverified"), ("overlay", "unverified")):
            taps = []
            self.assertEqual(self.follow(["source", "source", frame], taps).state, state)
            self.assertEqual(len(taps), 1)
        taps = []
        self.assertEqual(self.follow(["source", "source"], taps, retry=False).state, "unverified")
        self.ctx.tasker.stopping = True
        self.assertEqual(self.follow([], taps).state, "aborted")
        self.assertEqual(len(taps), 1)

    def test_reward_must_disappear_including_after_last_click(self):
        for final in (None, "reward", "clear"):
            with (
                patch.object(lobby_nav, "safe_screencap", return_value=final),
                patch.object(lobby_nav, "ocr_roi", side_effect=lambda c, f, *_: [{"text": "获得物品"}] if f == "reward" else []),
                patch.object(lobby_nav, "tap_point", return_value=True) as tap,
                patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            ):
                result = lobby_nav.dismiss_reward_popup_if_present(self.ctx, "test", "reward", max_taps=1)
                self.assertEqual(result, final == "clear")
                self.assertEqual(tap.call_count, 1)

    def test_close_drawer_waits_out_empty_return_frames_without_spending_navigation_steps(self):
        # PC friend support returned an empty transition between the drawer
        # and train management. MuMu may return directly to the lobby.
        for frames, ok, expected in (
            (["drawer", "lobby"], True, ["CloseDrawer"]),
            (["drawer", "blank", "blank", "lobby"], True, ["CloseDrawer"]),
            (["drawer", "blank", "blank", "blank"], False, ["CloseDrawer"]),
            (["drawer", "blank", "train", "drawer", "lobby"], True, ["CloseDrawer", "Nav", "CloseDrawer"]),
        ):
            with (
                self.subTest(frames=frames),
                patch.object(lobby_nav, "safe_screencap", side_effect=frames),
                patch.object(lobby_nav, "ocr_roi", return_value=[]),
                patch.object(lobby_nav, "is_drawer", side_effect=lambda c, p, f: (
                    f == "drawer", [{"text": "列车清洗"}] if f == "train" else [])),
                patch.object(lobby_nav, "is_lobby", side_effect=lambda c, p, f: f == "lobby"),
                patch.object(lobby_nav, "is_top_home_button_visible", return_value=False),
                patch.object(lobby_nav, "tap_point", return_value=True) as tap,
                patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            ):
                self.assertEqual(lobby_nav.return_to_lobby(self.ctx, "", max_steps=3), ok)
                self.assertEqual([c.args[1].rstrip("0123456789") for c in tap.call_args_list], expected)

    def test_obstructed_lobby_cannot_be_accepted_or_tapped(self):
        for text in ("获得物品", "委托报告"):
            with (
                patch.object(lobby_nav, "safe_screencap", return_value=object()),
                patch.object(lobby_nav, "ocr_roi", return_value=[{"text": text}]),
                patch.object(lobby_nav, "is_lobby", return_value=True),
                patch.object(lobby_nav, "tap_point", return_value=True) as tap,
                patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            ):
                self.assertFalse(lobby_nav.can_tap_lobby(self.ctx, "test"))
                self.assertFalse(lobby_nav.return_to_lobby(self.ctx, "test", max_steps=1))
                self.assertEqual(tap.call_count, 1)


class DrawerResetReplay(unittest.TestCase):
    # 05:00 reset, build 57. Retain only title and blank-area hint from each device.
    popup = {
        "adb": {
            "items": ("获得物品", [593, 183, 165, 50], .972915, [603, 675, 107, 14], .986599),
            "calendar": ("本月累计签到", [643, 85, 89, 17], .998996, [603, 675, 106, 14], .981673),
        },
        "pc": {
            "calendar": ("本月累计签到", [642, 82, 89, 19], .999807, [603, 676, 106, 14], .964417),
            "items": ("获得物品", [592, 185, 166, 46], .956245, [603, 675, 106, 14], .986536),
            "updated": ("本月累计签到", [643, 82, 89, 19], .999891, [603, 676, 106, 14], .964671),
        },
    }

    def replay(self, dev, interruption, *, after_retry="drawer", fail_dismiss=False):
        records = json.loads((Path(__file__).parent / "fixtures/navigation/ocr.json").read_text("utf8"))
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        taps = []
        # Initial page, return-to-lobby check, three polls and one fresh source check.
        frames = ["lobby"] * 2 + [interruption[0]] * 16 + interruption + [after_retry] * 16

        def ocr(_ctx, frame, _name, roi, **kwargs):
            if frame == "drawer" and roi == daily.DRAWER_GRID_ROI:
                return records[dev + "_drawer"]
            if frame in ("lobby", "unknown", "report", "purchase") and roi == daily.LOBBY_BOTTOM_RIGHT_ROI:
                return records[dev + "_lobby"]
            if frame == "report" and roi == daily.DISPATCH_REPORT_TITLE_ROI:
                return [{"text": "委托报告"}]
            if frame in ("lobby", "drawer", "other", "report"):
                return []
            title, box, score, hint, hint_score = self.popup[dev].get(frame, self.popup[dev]["items"])
            if roi == daily.REWARD_POPUP_TITLE_ROI:
                if frame == "unknown":
                    title = "活动详情"
                if frame == "purchase":
                    title = "确认购买"
                return [{"text": title, "box": box, "score": .31 if frame == "weak" else score}]
            if roi == daily.REWARD_POPUP_HINT_ROI and frame not in ("no_hint", "purchase"):
                return [{"text": "触碰空白区域退出", "box": hint, "score": None if frame == "bad_hint" else hint_score}]
            return []

        def tap(_ctx, _name, point):
            taps.append(point)
            return not fail_dismiss or point != daily.REWARD_POPUP_DISMISS_POINT

        with (
            patch.object(lobby_nav, "safe_screencap", side_effect=frames),
            patch.object(lobby_nav, "ocr_roi", side_effect=ocr),
            patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            patch.object(lobby_nav, "images_differ_in_roi", return_value=False),
            patch.object(lobby_nav, "tap_point", side_effect=tap),
        ):
            frame, entries = lobby_nav.open_drawer(ctx, "Dispatch")
        self.assertEqual(frame == "drawer", bool(daily.find_drawer_entry_point(entries, ("委托",))))
        return frame, taps

    def test_reset_overlay_sequence_rechecks_drawer_before_retry(self):
        avatar, dismiss = daily.LOBBY_AVATAR_POINT, daily.REWARD_POPUP_DISMISS_POINT
        for dev, layers in (("adb", ["items", "calendar"]), ("pc", ["calendar", "items", "updated"])):
            with self.subTest(device=dev):
                base = [avatar] + [dismiss] * len(layers)
                self.assertEqual(self.replay(dev, layers + ["lobby"]), ("drawer", base + [avatar]))
                self.assertEqual(self.replay(dev, layers + ["drawer"]), ("drawer", base))
                self.assertEqual(self.replay(dev, layers + ["lobby"], after_retry="items"), (None, base + [avatar]))

    def test_no_blind_overlay_or_avatar_tap(self):
        avatar, dismiss = daily.LOBBY_AVATAR_POINT, daily.REWARD_POPUP_DISMISS_POINT
        for dev in ("adb", "pc"):
            for obstruction in ("unknown", "report", "purchase", "weak", "bad_hint", "no_hint", "other", None):
                with self.subTest(device=dev, obstruction=obstruction):
                    self.assertEqual(self.replay(dev, [obstruction]), (None, [avatar]))
                    self.assertEqual(self.replay(dev, ["items", obstruction]), (None, [avatar, dismiss]))
            self.assertEqual(self.replay(dev, ["items", "items"]), (None, [avatar, dismiss]))
            self.assertEqual(self.replay(dev, ["items", "lobby"], fail_dismiss=True), (None, [avatar, dismiss]))
