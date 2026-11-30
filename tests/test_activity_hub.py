from __future__ import annotations

import unittest
import numpy as np

from maa_resonance.logic.activity_hub import (
    find_activity_card,
    find_activity_cards,
    find_activity_category_point,
    has_activity_card_red_dot,
    is_activity_hub_entries,
    is_category_expanded,
    list_category_card_labels,
)


class ActivityHubLogicTest(unittest.TestCase):
    def test_sidebar_recognition_and_card_lookup(self) -> None:
        sidebar_entries = [
            {"text": "▼限时活动", "box": [114, 83, 115, 28]},
            {"text": "启程签到", "box": [30, 174, 63, 19]},
            {"text": "糖霜记忆", "box": [29, 250, 63, 18]},
            {"text": "箱庭内外", "box": [25, 318, 67, 28]},
            {"text": "众志攻坚", "box": [26, 401, 66, 18]},
            {"text": "常规活动", "box": [140, 559, 94, 33]},
            {"text": "剧情活动", "box": [140, 615, 92, 29]},
            {"text": "经营活动", "box": [141, 669, 91, 29]},
        ]
        self.assertTrue(is_activity_hub_entries(sidebar_entries))
        self.assertTrue(is_category_expanded(sidebar_entries, "限时活动"))
        self.assertFalse(is_category_expanded(sidebar_entries, "常规活动"))
        self.assertEqual(find_activity_category_point(sidebar_entries, "常规活动"), (130, 576))

        card = find_activity_card(sidebar_entries, ("箱庭内外",))
        self.assertIsNotNone(card)
        assert card is not None
        self.assertEqual(card["label_cy"], 332)
        self.assertEqual(card["tap_point"], (108, 314))

        # Should never match category header as an activity card.
        self.assertIsNone(find_activity_card(sidebar_entries, ("限时活动",)))

    def test_find_activity_cards_scoped_to_category_and_label_list(self) -> None:
        sidebar_entries = [
            {"text": "7限时活动", "box": [132, 85, 94, 25]},
            {"text": "启程签到", "box": [30, 175, 60, 18]},
            {"text": "开启箱庭签到", "box": [25, 249, 97, 23]},
            {"text": "箱庭内外", "box": [26, 322, 65, 26]},
            {"text": "众志攻坚", "box": [27, 400, 66, 21]},
            {"text": "2", "box": [26, 430, 45, 31]},
            {"text": "常规活动", "box": [142, 565, 85, 25]},
            {"text": "日常签到", "box": [30, 610, 60, 20]},
            {"text": "剧情活动", "box": [140, 650, 88, 28]},
        ]
        cards = find_activity_cards(sidebar_entries, ("签到",), category="限时活动")
        self.assertEqual([c["text"] for c in cards], ["启程签到", "开启箱庭签到"])
        self.assertEqual(cards[0]["tap_point"], (108, 166))
        self.assertEqual(cards[1]["tap_point"], (108, 242))
        self.assertEqual(
            list_category_card_labels(sidebar_entries, "限时活动"),
            ["启程签到", "开启箱庭签到", "箱庭内外", "众志攻坚"],
        )

        # Even when top category header scrolled off-screen, cards below next category are still excluded.
        scrolled_entries = [
            {"text": "至圣之光", "box": [27, 150, 66, 21]},
            {"text": "回归签到", "box": [27, 230, 66, 21]},
            {"text": "常规活动", "box": [142, 310, 85, 25]},
            {"text": "常驻签到", "box": [27, 390, 66, 21]},
        ]
        scrolled_cards = find_activity_cards(scrolled_entries, ("签到",), category="限时活动")
        self.assertEqual([c["text"] for c in scrolled_cards], ["回归签到"])
        self.assertEqual(
            list_category_card_labels(scrolled_entries, "限时活动"),
            ["至圣之光", "回归签到"],
        )

    def test_red_dot_pixel_classifier(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(has_activity_card_red_dot(img, 259))
        # BGR red dot in [180:212, 191:233]
        img[195:220, 185:208] = (20, 30, 230)
        self.assertTrue(has_activity_card_red_dot(img, 259))


if __name__ == "__main__":
    unittest.main()
