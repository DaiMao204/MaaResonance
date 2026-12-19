"""Regressions for PC encounter clicks and the MuMu recovery timer badge."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maa_resonance.logic.clarity_recovery import choose_clarity_card, parse_clarity_cards
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import guarded_click_action as guarded
    from agent.utils import input_guard


class TravelClickTest(unittest.TestCase):
    def test_encounter_and_next_use_the_detected_center_once(self):
        path = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/business/trade"
        nodes = json.loads((path / "manual_two_city_business.json").read_text("utf8"))
        for suffix, box, point, delay in (
            ("RouteEventAttackTap", [957, 235, 96, 32], [1005, 251], 1500),
            ("FightEndButton", [1138, 572, 78, 76], [1177, 610], 2000),
        ):
            name = "ManualTwoCityBusiness" + suffix
            node = nodes[name]
            self.assertEqual(node["action"], {"type": "Custom", "param": {"custom_action": "guarded_click"}})
            self.assertEqual(node["post_delay"], delay)
            self.assertEqual(node["recognition"]["type"], "OCR" if suffix.endswith("Tap") else "TemplateMatch")
            for device, method, action in (("win32", 64, "LongPress"), ("adb", 0, "Click")):
                controller = SimpleNamespace(info={"type": device, "mouse_method": method},
                                             cached_image=np.full((720, 1280, 3), 80, np.uint8))
                ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=controller),
                                      run_action=Mock(return_value=SimpleNamespace(success=True)))
                args = SimpleNamespace(node_name=name, custom_action_param="{}", box=box)
                with (
                    self.subTest(node=name, device=device),
                    patch.object(guarded, "wait_mouse_button_released", return_value=True),
                    patch.object(input_guard, "_guard_window_position", return_value=nullcontext()),
                    patch.object(input_guard, "pin_cursor_for_win32_click", return_value=nullcontext()),
                ):
                    click = guarded.GuardedClickAction()
                    self.assertTrue(click.run(ctx, args))
                    cfg = ctx.run_action.call_args.args[-1][name + "GuardedTap"]
                    self.assertEqual((cfg["action"], cfg["target"]), (action, point + [1, 1]))
                    ctx.tasker.stopping = True
                    self.assertFalse(click.run(ctx, args))
                    ctx.tasker.stopping = False
                    args.box = [0, 0, 0, 0]
                    self.assertFalse(click.run(ctx, args))
                    ctx.run_action.assert_called_once()


def label(text, x=53, y=513, score=.99):
    return {"text": text, "box": [x, y, 93, 15], "score": score}


class ClarityExpiryTest(unittest.TestCase):
    stock = [
        {"text": "34", "box": [65, 626, 28, 15], "score": .996812},
        {"text": "117", "box": [360, 626, 37, 23], "score": .997639},
        {"text": "69982", "box": [661, 624, 37, 20], "score": .953607},
    ]

    def test_badge_and_stock_are_independent(self):
        for entry in (label("（9刺余时间1天", score=.843952), label("剩余时间6天", 58),
                      label("剩余时间：１２小时"), label("余时间 1 天"), label("3天后过期")):
            with self.subTest(entry=entry):
                cards = parse_clarity_cards([entry, label("剩余时间1天", 355), *self.stock])
                self.assertEqual([c["count"] for c in cards], [34, 117, 69982, None])
                self.assertEqual([c["is_limited"] for c in cards], [True, True, False, False])
                self.assertEqual(choose_clarity_card(cards, require_ready=True)["key"], "lollipop")
                self.assertEqual(choose_clarity_card(cards, excluded_keys={"lollipop"})["key"], "roll")
                missing = parse_clarity_cards([entry, label("剩余时间1天", 355), *self.stock[1:]])
                self.assertIsNone(choose_clarity_card(missing, require_ready=True))

    def test_only_the_same_medicine_badge_can_affect_priority(self):
        for entry in (
            label("剩余时间1天", 355, 559), label("剩余时间1天", 495),
            label("剩余时间1天", 960), label("（9刺余时间1天", 355, score=.79),
            label("剩余时间", 355), label("剩余时间0天", 355), label("购买剩余时间1天", 355),
            label("今天后", 355), label("小时", 355), label("剩余时间1分钟", 355),
        ):
            with self.subTest(entry=entry):
                cards = parse_clarity_cards([*self.stock, entry])
                self.assertFalse(any(c["is_limited"] for c in cards))
                self.assertEqual(choose_clarity_card(cards, require_ready=True)["key"], "lollipop")

    def test_larger_expiring_dose_precedes_permanent_small_dose_but_not_limits(self):
        cards = parse_clarity_cards([*self.stock, label("（9刺余时间3小时", 355, score=.844)])
        self.assertEqual(choose_clarity_card(cards, require_ready=True)["key"], "roll")
        self.assertEqual(choose_clarity_card(cards, limits={"roll": 1, "lollipop": 2},
                                            used_counts={"roll": 1}, require_ready=True)["key"], "lollipop")
