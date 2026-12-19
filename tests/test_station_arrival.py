"""The #89 PC driving HUD, after stopping at 云岫桥基地, plus MuMu variants."""
import unittest

from maa_resonance.logic.wake_up import choose_wake_up_action


def at_station():
    return [
        {"text": "列车已经到站", "box": [592, 66, 94, 18], "score": .99},
        {"text": "进入站点", "box": [833, 338, 108, 36], "score": .99},
        {"text": "更换目的地", "box": [842, 414, 122, 28], "score": .97},
    ]


class ArrivalTest(unittest.TestCase):
    def test_real_arrival_only(self):
        for text in ("进入站点", "進入站點"):
            rows = at_station()
            rows[1]["text"] = text
            result = choose_wake_up_action(rows, unknown_streak=8)
            self.assertEqual(result["action"], "enter_station")
            self.assertEqual(result["point"], (827, 356))

    def test_partial_misplaced_low_confidence_and_dialog(self):
        for index in range(3):
            rows = at_station()
            for changed in (dict(score=.3), dict(box=[1075, 198, 102, 26]), dict(text="")):
                edited = rows.copy()
                edited[index] = dict(edited[index], **changed)
                self.assertNotEqual(choose_wake_up_action(edited)["action"], "enter_station")
        for text in ("取消", "确认", "验证码", "获得物品", "转动10次"):
            self.assertNotEqual(choose_wake_up_action(at_station() + [{"text": text}])["action"], "enter_station")
