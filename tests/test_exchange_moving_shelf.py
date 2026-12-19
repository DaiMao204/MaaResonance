"""Cross-device evidence for the transient menu and scrolling mileage offers."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from tests.offline_agent import offline_agent_import
from tests import test_manual_chamber_navigation as nav

with offline_agent_import():
    from agent import auto_shop_action as shop
    from agent.utils.mall_nav import _mileage_menu_point


def entry(text, box, score=.99):
    return dict(text=text, box=box, score=score)


def shelf(dy=0, button="EXCHANGE", price="21.6k/150"):
    return [entry("进货采买书×1", [657, 484 + dy, 109, 22]),
            entry(price, [814, 482 + dy, 80, 20]),
            entry("2", [1125, 487 + dy, 10, 8], .150086),
            entry("本月剩余6次", [1142, 486 + dy, 92, 17]),
            entry(button, [1135, 436 + dy, 84, 18])]


def recover(item, records, image):
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    with (patch.object(shop, "ocr_roi", side_effect=records),
          patch.object(shop, "sleep_with_stop", return_value=True),
          patch.object(shop, "safe_screencap", return_value=image),
          patch.object(shop, "tap_point", side_effect=AssertionError("must not send input"))):
        return shop._settled_mileage_row(ctx, "Sample", item)


class MovingShelfTest(unittest.TestCase):
    def test_menu_retry_requires_its_own_row_and_neighbours_on_this_frame(self):
        for dx, text in [(0, "84里点数兑换"), (23, "里點數兌換")]:
            earlier = entry("里程点数兑换", [748, 394, 169, 28])
            target = entry(text, [748 + dx, 392, 168, 30], .88)
            above = entry("运输订单", [788 + dx, 307, 86, 25])
            below = entry("列车家具商店", [787 + dx, 475, 128, 27])
            menu = [above, target, below]
            result = nav.chamber({**nav.NavigationColdLoadTest.city, "ChamberMenu4": [earlier], "ChamberMenuRetry": menu,
                              "ExchR1_0List": [entry("本月剩余6次", [1142, 486, 92, 17])]})
            self.assertTrue(result["ok"])
            self.assertEqual([p for _, p in result["taps"][2:]], [(832, 408), (832 + dx, 407)])
            for bad in ([target], [target, above], [target, below], [above, below],
                        [above, below, dict(target, score=.35)], [above, below, dict(target, text="点数兑换")],
                        [above, below, dict(target, box=above["box"])], menu + [earlier]):
                self.assertIsNone(_mileage_menu_point(bad))

    def test_clock_and_partial_button_wait_for_two_complete_matching_rows(self):
        for scale in (1, 2):
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            image[440:535, 1122:1137] = (220, 120, 255)
            image = image.repeat(scale, 0).repeat(scale, 1)
            initial = shelf(button="NG")
            item, = shop.parse_exchange_shop_rows(initial, image)
            self.assertFalse(item["costs"])
            self.assertTrue(item["pending_button_quote"])
            confirmed = recover(item, [initial, shelf(-12), shelf(-25), shelf(-25)], image)
            self.assertEqual(confirmed["costs"][0]["unit_cost"], 150)
            self.assertTrue(confirmed["require_chamber_quote"])
            self.assertEqual(confirmed["exchange_point"], (1177, 420))
            for broken in ([], shelf(price="21.6k/15"), shelf(price="20.6k/150"),
                           shelf()[1:], [dict(shelf()[0], text="再交涉请求书×1"), *shelf()[1:]],
                           [*shelf()[:3], dict(shelf()[3], text="本周剩余6次"), shelf()[4]],
                           shelf() + [entry("1", [902, 482, 6, 17])]):
                self.assertIsNone(recover(item, [shelf(), broken, shelf(), shelf()], image))
            self.assertIsNone(recover(item, [initial] * 4, image))
            self.assertIsNone(recover(item, [shelf(-d) for d in (4, 10, 15, 22)], image))
            conflict, = shop.parse_exchange_shop_rows(initial + [entry("1", [902, 482, 6, 17])], image)
            self.assertFalse(conflict.get("pending_button_quote"))
