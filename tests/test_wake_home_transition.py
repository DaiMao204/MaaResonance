"""WakeUp should leave an unchanged subpage alone while Home is in flight."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.offline_agent import offline_agent_import


HOME, BACK = (198, 36), (83, 36)


def page(*texts, shift=0, home=True, score=0.99, lobby=False):
    return SimpleNamespace(
        home=home, lobby=lobby,
        rows=[dict(text=t, score=score, center_x=210 + i * 85 + shift, center_y=240)
              for i, t in enumerate(texts)],
    )


class WakeHomeTransitionTest(unittest.TestCase):
    def replay(self, frames, *, stop_after=None):
        with offline_agent_import():
            from agent import wake_up_action as wake
        ctx = SimpleNamespace()
        taps, delays = [], []

        def sleep(ctx, sec):
            delays.append(sec)
            return len(delays) != stop_after

        with (
            patch.object(wake, "_is_adb_controller", return_value=False),
            patch.object(wake, "safe_screencap", side_effect=[frames[0], *frames]),
            patch.object(wake, "is_drawer", return_value=(False, [])),
            patch.object(wake, "is_lobby", side_effect=lambda c, n, f: f.lobby),
            patch.object(wake, "is_top_back_button_visible", return_value=True),
            patch.object(wake, "is_top_home_button_visible", side_effect=lambda f: f.home),
            patch.object(wake, "ocr_roi", side_effect=lambda c, f, *a, **kw: f.rows),
            patch.object(wake, "sleep_with_stop", side_effect=sleep),
            patch.object(wake, "tap_point", side_effect=lambda c, n, pt: taps.append(pt) or True),
        ):
            ok = wake.run_wake_up_to_lobby(ctx, max_steps=len(frames) - 1)
        return ok, taps, delays

    def test_same_page_waits_only_after_home_and_rechecks_lobby(self):
        lobby = page(lobby=True)
        for repeats, labels in (
            (1, ("荒原站", "形态污染清理计划", "威胁等级", "前往作战")),
            (3, ("荒原站", "样本采集委托1", "敌方等级：21", "前往作战", "自动战斗")),
        ):
            with self.subTest(repeats=repeats):
                old = page(*labels)
                same = page(*labels, shift=1)
                same.rows.append(dict(text="噪声", score=0.1, center_x=10, center_y=5))
                result = self.replay([old, *([same] * repeats), lobby, lobby])
                self.assertEqual(result, (True, [HOME], [1.05] * (1 + repeats) + [1.2]))
                blocked = page("手机号登录", lobby=True)
                self.assertFalse(self.replay([old, same, lobby, blocked])[0])
                self.assertEqual(self.replay([old, same, lobby, lobby], stop_after=2),
                                 (False, [HOME], [1.05, 1.05]))

    def test_changed_page_or_insufficient_evidence_preserves_back(self):
        labels = ("列车电力", "模块供电", "其他模块", "升级配置")
        old, lobby = page(*labels), page(lobby=True)
        for first, after in (
            (old, page(*labels[:-1], "其他设置")), (old, page(*labels, shift=30)),
            (old, page(*labels, home=False)), (old, page(*labels, score=0.5)),
            (page(), page()), (page(*labels[:3]), page(*labels[:3])),
            (page(*(["列车电力"] * 5)), page(*(["列车电力"] * 5))),
        ):
            with self.subTest(after=after):
                self.assertEqual(self.replay([first, after, lobby, lobby]),
                                 (True, [HOME, BACK], [1.05, 1.05, 1.2]))

    def test_unchanged_page_has_a_bounded_fallback_and_does_not_mask_overlays(self):
        labels = ("荒原站", "形态污染清理计划", "威胁等级", "前往作战")
        old, lobby = page(*labels), page(lobby=True)
        self.assertEqual(self.replay([*([old] * 6), lobby, lobby]),
                         (True, [HOME, BACK], [1.05] * 6 + [1.2]))
        self.assertEqual(self.replay([old, page(*labels, "手机号登录"), lobby]),
                         (False, [HOME], [1.05]))
        ok, taps, delays = self.replay([old, page(*labels, "获得物品"), lobby, lobby])
        self.assertTrue(ok)
        self.assertEqual(len(taps), 2)
        self.assertNotIn(taps[1], (HOME, BACK))
        self.assertEqual(delays, [1.05, 1.2, 1.2])
