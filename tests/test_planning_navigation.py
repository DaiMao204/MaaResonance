import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from agent.utils import activity_hub_nav, lobby_nav


class PlanningNavigationTest(unittest.TestCase):
    def test_unknown_black_and_white_frames_never_receive_navigation_input(self):
        for brightness in (0, 255):
            with self.subTest(brightness=brightness), ExitStack() as stack:
                frame = np.full((720, 1280, 3), brightness, dtype=np.uint8)
                for module in (lobby_nav, activity_hub_nav):
                    stack.enter_context(patch.object(module, "safe_screencap", return_value=frame))
                    stack.enter_context(patch.object(module, "ocr_roi", return_value=[]))
                    stack.enter_context(patch.object(module, "tap_point", side_effect=AssertionError("unexpected tap")))
                guard = lambda context, prefix, image: False
                self.assertFalse(lobby_nav.return_to_lobby(None, "planning", back_from=guard))
                self.assertEqual(lobby_nav.open_drawer(None, "planning", back_from=guard), (None, []))
                self.assertFalse(activity_hub_nav.open_activity_hub(None, "planning", back_from=guard))

    def test_verified_subpage_can_return_to_lobby(self):
        before = np.zeros((720, 1280, 3), dtype=np.uint8)
        after = before.copy()
        with (
            patch.object(lobby_nav, "safe_screencap", side_effect=[before, after]),
            patch.object(lobby_nav, "ocr_roi", return_value=[]),
            patch.object(lobby_nav, "is_lobby", side_effect=lambda ctx, prefix, frame: frame is after),
            patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            patch.object(lobby_nav, "tap_point", return_value=True) as tap,
        ):
            self.assertTrue(lobby_nav.return_to_lobby(None, "planning", back_from=lambda ctx, tag, img: img is before))
            self.assertEqual(tap.call_count, 1)
            self.assertEqual(tap.call_args.args[-1], lobby_nav.TOP_BACK_POINT)

    def test_lost_drawer_does_not_return_stale_account_entries(self):
        old = np.zeros((720, 1280, 3), dtype=np.uint8)
        new = np.full_like(old, 255)
        with (
            patch.object(lobby_nav, "safe_screencap", side_effect=[new, new]),
            patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            patch.object(lobby_nav, "is_drawer", return_value=(False, [])),
        ):
            self.assertEqual(lobby_nav._settle_drawer(None, "planning", old, [{"text": "UID:12345678"}]), (None, []))
