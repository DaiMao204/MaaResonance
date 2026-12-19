"""Top-edge chamber labels and negative controls from the Cape City map."""
import unittest

from tests.test_manual_chamber_navigation import chamber, mall


CITY = {"text": "铁安局", "box": [490, 138, 95, 27], "score": .999}
CAPE = {"text": "商会", "x": 698, "y": 44, "w": 76, "h": 33, "score": .9983}
CLIPPED = {"text": "商云", "box": [729, 60, 40, 9], "score": .365}


def observe(frames, *, menu=True):
    records = {
        "VisitCity": [{"text": "访问城市", "box": [1127, 473, 88, 26]}],
        **{f"City{i}": rows for i, rows in enumerate(frames)},
    }
    if menu:
        records["ChamberMenu0"] = [{"text": "里程点数兑换", "box": [748, 394, 169, 28]}]
        records["Exch0Title"] = [{"text": "里程点数兑换"}]
    return chamber(records)


class ChamberCityFramesTest(unittest.TestCase):
    def test_real_map_positions_include_top_label_and_keep_normal_npc_coordinates(self):
        x, y, width, height = mall.CITY_LANDMARKS_ROI
        self.assertLess(y, 37)
        self.assertEqual((x, width, y + height), (0, 1280, 680))
        for tag, expected in (
            (CAPE, (736, 115)),
            (dict(CAPE, x=34, y=181, w=78, h=28), (73, 250)),
            (dict(CAPE, x=848, y=252, w=61, h=20), (878, 317)),
        ):
            got = observe([[CITY, CLIPPED], [], [CITY, tag]])
            self.assertTrue(got["ok"])
            self.assertEqual(got["taps"][1], ("TapChamberNpc", expected))
            self.assertEqual(len(got["taps"]), 3)

    def test_no_chamber_or_untrusted_quest_or_toolbar_never_supplies_an_npc(self):
        for rows in ([CITY], [CITY, CLIPPED], [CITY, dict(CAPE, text="商")],
                     [CITY, dict(CAPE, text="前往商会")], [CITY, dict(CAPE, text="商会委托")],
                     [CITY, dict(CAPE, score=.365)], [CITY, dict(CAPE, score=None)],
                     [CITY, CAPE, dict(CAPE, x=232)], [CITY, dict(CAPE, x=1500)],
                     [CITY, dict(CAPE, y=-25)]):
            with self.subTest(rows=rows):
                got = observe([rows] * 4)
                self.assertEqual(got["reason"], "no_chamber")
                self.assertEqual(got["taps"], [("TapVisitCity", (1171, 486))])
        for frames in ([[CAPE]] * 4, [[CITY], [CAPE], [], [CAPE]], [[CAPE, dict(CITY, score=.3)]] * 4):
            self.assertEqual(observe(frames)["taps"], [("TapVisitCity", (1171, 486))])

    def test_full_city_uses_its_own_point_and_cannot_bypass_a_missing_menu(self):
        late = dict(CAPE, x=696, y=37, w=81, h=37)
        got = observe([[CAPE], [CITY], [CITY, late]], menu=False)
        self.assertEqual(got["reason"], "exchange_open_failed")
        self.assertEqual(got["taps"], [("TapVisitCity", (1171, 486)), ("TapChamberNpc", (736, 111))])
