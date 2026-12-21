"""Story-only formations must account for every slot before starting."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

FLOW = json.loads((Path(__file__).resolve().parents[1] /
                   "assets/resource/base/pipeline/mainline/mainline_advance.json").read_text("utf8"))
LOCKED = "MainlineLockedFormationStartBattle"
SIZE_STOP = "MainlineLockedFormationSizeStop"
COLUMNS = (253, 446, 640, 834, 1027)


class MainlineLockedRosterTest(unittest.TestCase):
    def test_only_forced_rosters_bypass_editable_team_selection(self):
        for key in ("MainlineAdvanceLoop", "MainlineStageStartBattle"):
            route = FLOW[key]["next"]
            self.assertLess(route.index("MainlineFormationRosterReady"), route.index(SIZE_STOP))
            self.assertLess(route.index(SIZE_STOP), route.index(LOCKED))
        self.assertEqual(FLOW[SIZE_STOP]["all_of"], ["MainlineFormationSizeNotice", "MainlineLockedFormationTitle"])
        self.assertEqual(FLOW[SIZE_STOP]["custom_action"], "mainline_navigation_failed")
        node = FLOW[LOCKED]
        self.assertEqual(node["recognition"], "And")
        self.assertEqual(node["all_of"], ["MainlineFormationStartLabel", "MainlineLockedFormationTitle",
                                          "MainlineLockedFormationSlots"])
        self.assertEqual(node["box_index"], 0)
        self.assertEqual(node["custom_action"], "guarded_click")
        self.assertIn(SIZE_STOP, node["next"])
        self.assertEqual([n for n in node["next"] if n != SIZE_STOP], FLOW["MainlineFormationRetry"]["next"])
        self.assertEqual(node["on_error"], ["MainlineFormationUnconfirmedStop"])
        self.assertNotIn(LOCKED, node["next"])

    def setUp(self):
        with offline_agent_import():
            from agent import team_formation_action as team
        self.team = team
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.probe = team.MainlineLockedRosterRecognition()

    def build(self, count):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.names = []
        self.slots = []
        roster = ["伊卡菈", "列车长", "爱弥儿", "迪妮莎", "露比"]
        dy, dx = np.ogrid[-45:46, -45:46]
        d2 = dx*dx + dy*dy
        for index,x in enumerate(COLUMNS):
            if index < count:
                self.names.append(dict(text=roster[index], x=x-28, y=552, w=56, h=27, score=.99))
                self.image[164:170, x+48:x+53] = 235
                self.image[164:170, x+57:x+62] = 235
                self.image[177:181, x+52:x+58] = 150
            else:
                self.slots.append(dict(text="EMPTY", x=x-20, y=468, w=40, h=18, score=.99))
                icon = self.image[344:435, x-45:x+46, 2]
                icon[((d2 >= 35**2) & (d2 <= 43**2)) | ((abs(dx+dy)<6) & (d2 <= 40**2))] = 160

    def ready(self):
        with (patch.object(self.team, "is_top_back_button_visible", return_value=True),
              patch.object(self.team, "ocr_roi", side_effect=[self.slots, self.names])):
            return self.probe.analyze(self.ctx, SimpleNamespace(image=self.image))

    def test_one_to_five_locked_members_only(self):
        for count in range(6):
            self.build(count)
            self.assertEqual(bool(self.ready()), count > 0)
            if count:
                self.names[0]["score"] = .30
                self.assertIsNone(self.ready())

    def test_each_slot_must_be_disabled_or_have_a_locked_character(self):
        for index,x in enumerate(COLUMNS):
            self.build(5)
            self.image[158:183, x+45:x+65] = 0
            self.assertIsNone(self.ready())
            self.build(5)
            self.names[index]["text"] = self.names[(index+1)%5]["text"]
            self.assertIsNone(self.ready())
        for x in COLUMNS[1:]:
            self.build(1)
            self.image[367:412,x-21:x+22] = 0  # ring without a slash
            self.assertIsNone(self.ready())
            self.build(1)
            self.image[344:435, x-45:x+46, 2] = 160  # solid red
            self.assertIsNone(self.ready())
            self.build(1)
            self.slots.pop()
            self.assertIsNone(self.ready())

    def test_editing_controls_notice_cancel_and_frame_loss(self):
        self.build(2)
        self.image[21:72, 1030:1110] = 120
        self.assertIsNone(self.ready())
        for text in ("添加", "出战人数不得低于5人"):
            self.build(2)
            self.slots.append(dict(text=text, x=600, y=451, w=80, h=20, score=.38))
            self.assertIsNone(self.ready())
        self.build(2)
        self.ctx.tasker.stopping = True
        self.assertIsNone(self.ready())
        self.ctx.tasker.stopping = False
        self.image = None
        self.assertIsNone(self.ready())
