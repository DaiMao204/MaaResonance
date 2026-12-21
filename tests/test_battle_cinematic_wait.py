"""Long battle cutscene regression. No device or sleep required."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import battle_autoplay_action as battle


class BattleCinematicWaitTest(unittest.TestCase):
    def replay(self, frames, *, native=False, node="MainlineBattleAuto", stop=None):
        now = [0.]
        seen = []
        stream = iter(frames)

        def capture(_):
            frame = next(stream, None)
            seen.append(frame)
            return frame

        def wait(_, _interval, **kwargs):
            now[0] += .7
            return stop != len(seen)

        def status(_, frame, name, *, evidence):
            if frame == "fight":
                return True, False
            if isinstance(frame, str):
                evidence.append(frame)
            return False, bool(battle.battle_result(evidence))

        def header(_, frame, *args, **kwargs):
            return frame if isinstance(frame, list) else []

        argv = SimpleNamespace(node_name=node, custom_action_param={"prefer_native_auto": native})
        action = battle.BattleAutoplayLoopAction()
        with (
            patch.object(battle, "safe_screencap", side_effect=capture),
            patch.object(battle, "sleep_with_stop", side_effect=wait),
            patch.object(battle, "time", SimpleNamespace(monotonic=lambda: now[0])),
            patch.object(battle, "_check_fight_status", side_effect=status),
            patch.object(battle, "ocr_roi", side_effect=header),
            patch.object(battle, "is_native_auto_enabled", return_value=native),
            patch.object(battle, "decide_battle_action", return_value={"action": "wait"}),
            patch.object(battle, "_tap_point", side_effect=AssertionError("unexpected tap")),
            patch.object(battle, "_drag_card", side_effect=AssertionError("unexpected drag")),
        ):
            ok = action.run(None, argv)
        return ok, action.victory_seen, len(seen)

    def test_pc_timing_noise_and_first_confirmed_result(self):
        frames = ["fight", "", "", "「のは", "C", "MNM"] + ["に", "伊卡菈", "载入中", ""] * 4 + ["作战胜利"]
        self.assertEqual(self.replay(frames), (True, True, len(frames)))
        self.assertEqual(self.replay(["fight", "作战胜利", ""]), (True, True, 2))

    def test_native_auto_restored_hud_and_new_gap(self):
        frames = (["fight"] + [""] * 15) * 2 + ["作战胜利"]
        self.assertEqual(self.replay(frames, native=True, node="AutoBattleStart"), (True, True, len(frames)))

    def test_unchanged_short_window_without_fight_or_with_controls(self):
        self.assertEqual(self.replay([""] * 8 + ["作战胜利"]), (False, False, 5))
        for controls in ("确 认", "COST", "00:22", "1/2", [{"text": "跳过"}], [{"text": "战术技"}]):
            with self.subTest(controls=controls):
                self.assertEqual(self.replay(["fight"] + [controls] * 10), (False, False, 6))
                self.assertEqual(self.replay(["fight"] + [controls] * 10, native=True), (False, False, 8))

    def test_resolution_does_not_mask_a_defeat_or_story(self):
        frames = ["fight"] + [""] * 9
        self.assertEqual(self.replay(frames + ["作战失败"], node="AutoBattleStart"), (False, False, 11))
        story = [dict(text=name, center_x=x, center_y=35, score=.99)
                 for name, x in (("跳过", 1193), ("回顾", 103))]
        self.assertEqual(self.replay(frames + [story]), (True, False, 11))

    def test_unknown_screen_stop_lost_frame_and_late_control(self):
        frames = ["fight"] + [""] * 40
        self.assertEqual(self.replay(frames + ["作战胜利"]), (False, False, 24))
        self.assertEqual(self.replay(frames, stop=13), (False, False, 13))
        self.assertEqual(self.replay(frames[:12] + [None, "作战胜利"]), (False, False, 13))
        self.assertEqual(self.replay(frames[:12] + ["取消", "作战胜利"]), (False, False, 13))
