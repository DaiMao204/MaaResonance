import unittest
from unittest.mock import patch
from types import SimpleNamespace

from agent.utils import activity_hub_nav as nav


def activity_replay(frames, *, stop_at=None, source=True):
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    it = iter(frames)
    def frame(ctx):
        if snap.call_count == stop_at:
            context.tasker.stopping = True
            return None
        return next(it)
    with (
        patch.object(nav, "safe_screencap", side_effect=frame) as snap,
        patch.object(nav, "ocr_roi", side_effect=lambda ctx, image, *a, **k: image),
        patch.object(nav, "tap_point", return_value=True) as click,
        patch.object(nav, "return_to_lobby", return_value=True),
        patch.object(nav, "unobstructed_lobby", return_value=source),
        patch.object(nav, "open_drawer", return_value=(None, [])) as drawer,
        patch.object(nav, "sleep_with_stop", return_value=True),
    ):
        result = nav.open_activity_hub(context, "Delayed")
        return result, click.call_count, drawer.call_count, snap.call_count


class ActivityHubDelayTest(unittest.TestCase):
    def test_late_destination_does_not_get_sent_back_to_lobby(self):
        hub = [dict(text="常规活动", box=[32, 306, 94, 26], score=.99),
               dict(text="剧情活动", box=[32, 393, 94, 26], score=.99)]
        partial = [hub[0], dict(hub[1], score=.23)]
        for index in (1, 5, 9, 10, 11, 16):
            expected = 1 if index <= 11 else 2
            with self.subTest(index=index):
                self.assertEqual(activity_replay([[]] + [partial] * (index - 1) + [hub]),
                                 (True, expected, 0, index + 1))

    def test_missing_or_conflicting_evidence_and_stop_never_trigger_extra_input(self):
        self.assertEqual(activity_replay([[]] * 10 + [None]), (False, 1, 0, 11))
        self.assertEqual(activity_replay([[]] * 22, stop_at=8), (False, 1, 0, 8))
        self.assertEqual(activity_replay([[]] * 22, source=False), (False, 1, 0, 12))
        self.assertEqual(activity_replay([[]] * 22), (False, 2, 1, 22))
