from contextlib import ExitStack
from importlib import import_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class SecurityAgencyRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Other test modules can install a fake maa package during discovery.
        # Load the actual SDK Rect while keeping native action registration offline.
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules))
        for key in list(sys.modules):
            if key == "maa" or key.startswith("maa."):
                sys.modules.pop(key)
        sdk = import_module("maa.agent.agent_server").AgentServer
        cls.Rect = import_module("maa.define").Rect
        for registration in ("custom_action", "custom_recognition", "tasker_sink"):
            stack.enter_context(patch.object(sdk, registration, lambda *_: lambda cls: cls))
        sys.modules.pop("agent.security_agency_action", None)
        cls.recovery = import_module("agent.clarity_recovery_action")
        cls.agent = import_module("agent.security_agency_action")

    def setUp(self):
        a = self.agent
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.argv = SimpleNamespace(node_name="Test", task_detail=SimpleNamespace(task_id=72), image=object())
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(a._BOUNTY_STATE_BY_TASK, clear=True))
        self.stack.enter_context(patch.dict(self.recovery._CLARITY_USED_BY_TASK, clear=True))
        self.stack.enter_context(patch.object(self.recovery, "_PENDING_RECOVERY_TASKS", set()))
        self.options = dict(bounty_run_mode="fixed_count", bounty_run_count=1, return_lobby_on_finish=False)
        self.stub("_read_security_options", return_value=self.options)
        self.stub("is_stopping", return_value=False)
        self.stub("safe_screencap", return_value=self.argv.image)
        self.stub("sleep_with_stop", return_value=True)
        self.tap = self.stub("_tap_point", return_value=True)
        self.city = self.stub("_select_city_in_list", return_value=self.argv.image)
        self.stub("_ensure_bounty_tab", return_value=self.argv.image)
        self.slot = {"text": "保护设备", "box": [1095, 108, 150, 32]}
        self.slots = [self.slot]
        self.fight = [{"text": "前往作战", "box": [704, 584, 120, 40]}]
        self.level = []
        self.victory = []
        def ocr(_context, _image, name, _roi):
            if name.endswith("TargetSlots"):
                return self.slots
            if name.endswith("FightBtn"):
                return self.fight
            if name.endswith("TargetLevel"):
                return self.level
            if name.endswith("Result"):
                return self.victory
            return []
        self.stub("_ocr_roi", side_effect=ocr)
        self.state = a._bounty_state(self.context, self.argv)
        self.state.update(phase="scanned", queue=[{"city": "修格里城", "title": "保护设备", "stars": 4, "has_fuming_medal": True}])
        self.step = a.SecurityAgencyBountyStepAction()

    def stub(self, name, **kwargs):
        return self.stack.enter_context(patch.object(self.agent, name, **kwargs))

    def test_exchange_hub_allows_only_home_and_rejects_cart_or_modal(self):
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frame[15:55, 20:145] = 240
        frame[31:39, 70:95] = 10
        frame[15:55, 160:235] = 240
        self.argv.image = frame
        recognize = self.agent.SecurityAgencyExchangeHomeRecognition().analyze
        with patch.object(self.agent, "ocr_roi") as read:
            for device, buy, sell in (
                ("PC", [788, 308, 66, 30], [789, 393, 65, 26]),
                ("MuMu", [788, 309, 66, 30], [789, 394, 65, 25]),
            ):
                menu = [dict(text="交易所", box=[900, 153, 127, 46], score=.99),
                        dict(text="我要买", x=buy[0], y=buy[1], w=buy[2], h=buy[3], score=.99),
                        dict(text="我要卖", box=sell, score=.99)]
                with self.subTest(device=device):
                    read.return_value = menu
                    self.assertEqual(recognize(self.context, self.argv), (196, 34, 4, 4))
                    for bad in (menu[:-1], menu[1:], menu[:2] + [dict(menu[2], score=.35)],
                                menu[:2] + [dict(menu[2], box=[454, 644, 74, 24])],
                                menu + [dict(text="确认买入", box=[710, 408, 125, 40], score=.99)]):
                        read.return_value = bad
                        self.assertIsNone(recognize(self.context, self.argv))
            read.return_value = menu
            frame[:80, 160:235] = 55
            self.assertIsNone(recognize(self.context, self.argv))
        self.tap.assert_not_called()

    def test_launch_requires_button_and_successful_input(self):
        self.fight.clear()
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot"])
        self.fight.append({"text": "前往作战", "box": [704, 584, 120, 40]})
        self.tap.side_effect = lambda _c, name, _point: not name.endswith("EnterFight")
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertIsNone(self.state["pending_target"])
        self.assertFalse(self.state["attempted"])

    def test_unverified_city_or_lost_queue_target_does_not_count_as_processed(self):
        for city, slots in ((None, [self.slot]), (self.argv.image, []),
                            (self.argv.image, [dict(self.slot, text="低温灾害")])):
            with self.subTest(city=city, slots=slots):
                self.city.return_value = city
                self.slots = slots
                self.assertFalse(self.step.run(self.context, self.argv))
                self.assertFalse(self.state["done"])
                self.assertFalse(self.state["attempted"])
                self.assertEqual(self.state["completed_runs"], 0)
                self.tap.assert_not_called()
        self.state["queue"] = []
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.state["done"])

    def test_unconfirmed_input_never_completes_fixed_run(self):
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertFalse(self.state["done"])
        self.assertEqual(self.state["completed_runs"], 0)
        self.assertEqual(self.tap.call_count, 2)

    def _unchanged_bounty(self, pc, *, gauge=(22, 318)):
        # MuMu #75 tail: two 扬沙尘鸣 rows, the selected one Lv33, the next Lv34.
        # PC uses the #58 slot and button coordinates. Recreate control highlights.
        city, name, level = ("7号自由港", "低温灾害", 42) if pc else ("曼德矿场", "扬沙尘鸣", 33)
        self.options["use_medicine"] = not pc or gauge[0] < 20
        self.state["queue"][0].update(city=city, title=name, enemy_level=level, stars=5)
        self.slots = [dict(text=name, box=[1134, 240, 75, 25] if pc else [1132, 172, 77, 28])]
        if not pc:
            self.slots.append(dict(text=name, box=[1132, 238, 78, 28]))
            self.state["queue"][0].update(slot_y=186, same_title_rows=(186, 252))
            self.state["queue"].append(dict(self.state["queue"][0], slot_y=252, enemy_level=34))
            self.level = [dict(text="敌方等级：33", box=[711, 557, 130, 23])]
        self.fight = [dict(text="前往作战", box=[670, 580, 188 if pc else 186, 63], score=.99)]
        image = np.zeros((720, 1280, 3), np.uint8)
        y = 252 if pc else 186
        image[y-19:y+19, 1089:1091] = 235
        image[y-19:y+19, 1252:1254] = 235
        image[255:274, 433:447] = (0, 220, 245)
        self.agent.safe_screencap.return_value = image
        fields = {
            "City": [dict(text=city, box=[50, 281, 76, 21]), dict(text="驱逐进度100%", box=[311, 283, 141, 26])],
            "Slots": self.slots, "Level": [dict(text=f"▲敌方等级：{level}", box=[711, 557, 130, 23])],
            "Count": [dict(text="3/3", box=[1028, 20, 38, 24], score=.99)],
            "Gauge": [dict(text="%d/%d+" % gauge, box=[1168, 21, 89, 21], score=.99)],
            "Fight": [dict(text="前往作战", box=[741, 593, 104, 36], score=.99)],
        }
        self.stub("ocr_roi", side_effect=lambda _ctx, _im, tag, _roi, **kw:
                  next((v for k, v in fields.items() if tag.endswith(k)), []))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual(self.state["launch_evidence"], ((3, 3), gauge))
        self.tap.reset_mock()
        self.city.reset_mock()
        return fields, image

    def test_pc_missed_low_clarity_prompt_needs_one_receipt_before_same_bounty_can_resume(self):
        fields, _ = self._unchanged_bounty(True, gauge=(17, 366))
        self.assertTrue(self._retry())
        self.assertTrue(self.step.run(self.context, self.argv))
        self.tap.assert_called_once_with(self.context, "TestRetryClarityPrompt", (793, 611))
        self.tap.reset_mock()
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.recovery._CLARITY_USED_BY_TASK[72] = {"lollipop": 1}
        self.level = fields["Level"]
        fields["RestoredClarity"] = [dict(fields["Gauge"][0], text="58/366+")]
        self.state["pending_hub_checks"] = 0
        self.assertTrue(self._retry())
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot", "TestEnterFight"])
        self.tap.reset_mock()
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.assertEqual(self.state["completed_runs"], 0)

    def test_mumu_low_clarity_never_retries_a_different_or_ambiguous_prompt(self):
        fields, _ = self._unchanged_bounty(False, gauge=(12, 318))
        self.assertTrue(self._retry())
        with patch.dict(self.options, use_medicine=False):
            self.assertFalse(self.step.run(self.context, self.argv))
        for text in ("13/318+", "12/366+", "20/318+", "12/18+", ".12/318+"):
            with self.subTest(text=text), patch.dict(fields["Gauge"][0], text=text):
                self.assertFalse(self.step.run(self.context, self.argv))
        for extra in ("1", "2/318+"):
            with self.subTest(fragment=extra), patch.dict(
                fields, Gauge=fields["Gauge"] + [dict(text=extra, box=[1130, 20, 17, 24], score=.3)]
            ):
                self.assertFalse(self.step.run(self.context, self.argv))
        self.recovery._PENDING_RECOVERY_TASKS.add(72)
        self.assertFalse(self.step.run(self.context, self.argv))
        self.recovery._PENDING_RECOVERY_TASKS.clear()
        self.tap.assert_not_called()
        self.assertTrue(self.step.run(self.context, self.argv))
        self.tap.assert_called_once_with(self.context, "TestRetryClarityPrompt", (793, 611))
        self.tap.reset_mock()
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.assertFalse(self.state["attempted"])

    def test_mumu_clarity_line_excludes_background_without_dropping_numeric_conflicts(self):
        self._launch_before_recovery()
        self.uses["lollipop"] = 1
        self.assertTrue(self._retry())
        # #96 agency2: the trailing background produced a separate "." centered
        # at y=47.5. The actual 52/318+ occupies y=19..42 inclusive.
        x, y, w, h = self.read_gauge.call_args.args[3]
        self.assertTrue(x <= 1167 and x + w >= 1258)
        self.assertTrue(y <= 19 and 43 <= y + h <= 47)
        self.assertEqual(self.tap.call_args.args[1], "TestEnterFight")

    def test_city_change_waits_for_highlight_without_retapping_previous_or_next_card(self):
        for city, y in [("修格里城", 175), ("贡露城", 494)]:
            with self.subTest(city=city):
                self.tap.reset_mock()
                cards = [dict(city_name=city, center_y=y, tap_point=(220, y-15)),
                         dict(city_name="其他", center_y=y+120)]
                selected = np.zeros((720, 1280, 3), np.uint8)
                selected[y-40:y-20, 434:448] = (0, 220, 246)
                old = np.roll(selected, 120, axis=0)
                self.agent.safe_screencap.side_effect = [old, old, selected]
                read = self.agent._tap_bounty_city
                self.assertIs(read(self.context, "Select", cards, cards[0]), selected)
                self.tap.assert_called_once_with(self.context, "Select", (220, y-15))
                self.tap.reset_mock()
                self.agent.safe_screencap.side_effect = [old, None, old]
                self.assertIsNone(read(self.context, "Select", cards, cards[0]))
                self.tap.assert_called_once()

    def test_mumu_stale_previous_city_titles_are_refreshed_before_scanning_level_and_priority(self):
        a = self.agent
        page = np.zeros((720, 1280, 3), np.uint8)
        cities = [dict(text="7号自由港", box=[48, 355, 109, 24]),
                  dict(text="贡露城", box=[48, 477, 62, 25])]
        for y in (360, 480):
            cities.append(dict(text="驱逐进度100%", box=[310, y, 142, 28]))
        self.stub("_scroll_cities_to_top", return_value=page)
        self.stub("_swipe_points", return_value=True)
        self.stub("detect_bounty_stars", side_effect=[2, 2, 3, 5, 3, 3])
        self.stub("detect_bounty_has_fuming_medal", side_effect=[False, False, False, True, False, False])
        self.stub("detect_bounty_arrestable", return_value=False)
        self.agent.safe_screencap.return_value = page
        old = ["维护治安", "维护治安", "奇怪的流言"]
        current = ["污染截断委托", "熔断委托", "熔断委托"]

        def press(_context, name, pt):
            if "City" in name:
                page.fill(0)
                page[pt[1]-25:pt[1]-5, 434:448] = (0, 235, 245)
            return True

        def read(_context, _image, name, _roi):
            if "Cities" in name:
                return cities
            if "Slots" in name:
                labels = current if name.endswith("ActiveSlots1") else old
                return [dict(text=s, box=[1133, 107+i*66, 76, 24]) for i, s in enumerate(labels)]
            if "Cnt" in name:
                return [dict(text="3/3", box=[1028, 20, 37, 24])]
            if "Lvl" in name:
                levels = (32, 31, 40) if "Lvl0" in name else (64, 69, 71)
                return [dict(text=f"敌方等级：{levels[int(name[-1])]}", box=[714, 558, 127, 21])]
            self.fail(name)

        self.tap.side_effect = press
        a._ocr_roi.side_effect = read
        queue = a._scan_all_bounties(self.context, "Scan", {"bounty_filter": "all"})
        self.assertEqual((queue[0]["city"], queue[0]["title"], queue[0]["enemy_level"]),
                         ("贡露城", "污染截断委托", 64))
        self.assertEqual([(q["title"], q["enemy_level"]) for q in queue if q["city"] == "贡露城"],
                         [("污染截断委托", 64), ("熔断委托", 69), ("熔断委托", 71)])
        self.assertEqual(self.tap.call_count, 8)

    def test_mumu_unchanged_same_name_bounty_relocates_once_then_waits_for_victory(self):
        self._unchanged_bounty(False)
        self.assertTrue(self._retry())
        self.tap.assert_not_called()
        self.assertTrue(self.step.run(self.context, self.argv))
        self.tap.assert_called_once_with(self.context, "TestRetryEnterFight", (793, 611))
        self.city.assert_not_called()
        self.assertEqual(self.state["completed_runs"], 0)
        self.assertEqual(self.state["pending_target"], ("曼德矿场", "扬沙尘鸣"))
        self.tap.reset_mock()
        self.recovery._CLARITY_USED_BY_TASK[72] = {"lollipop": 1}
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.assertFalse(self.state["done"])

    def test_pc_changed_bounty_or_uncertain_charge_never_retries(self):
        fields, image = self._unchanged_bounty(True)
        self.assertTrue(self._retry())
        for field, text in (("City", "曼德矿场"), ("Slots", "其他悬赏"), ("Level", "敌方等级：41"),
                            ("Count", "2/3"), ("Gauge", "2/318+"), ("Gauge", "23/318+"), ("Fight", "前往")):
            with self.subTest(field=field, text=text), patch.dict(fields[field][0], text=text):
                self.assertFalse(self.step.run(self.context, self.argv))
        with patch.dict(fields["Gauge"][0], score=.3):
            self.assertFalse(self.step.run(self.context, self.argv))
        with patch.dict(fields["Fight"][0], score=None):
            self.assertFalse(self.step.run(self.context, self.argv))
        image[:, 1089:1091] = 0
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        image[233:271, 1089:1091] = 235
        self.tap.return_value = False
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertEqual(self.tap.call_count, 1)
        self.tap.reset_mock()
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()

    def _launch_before_recovery(self, *, pc=False, previous=0):
        # #62 MuMu wakeother. PC uses the #58 tail target and a simulated recovery.
        self.options["use_medicine"] = True
        if pc:
            city, title, level = "7号自由港", "低温灾害", 42
            self.slot.update(text=title, box=[1134, 240, 75, 25], score=.984465)
            self.fight = [dict(text="前往作战", box=[670, 580, 188, 63], score=.982716)]
        else:
            city, title, level = "贡露城", "治安紧急委托", 62
            self.slot.update(text=title, box=[1117, 175, 107, 24], score=.999)
            self.slots.append(dict(text="治安巡逻委托", box=[1118, 109, 103, 21], score=.999))
            self.fight = [dict(text="前往作战", box=[670, 580, 187, 63], score=.990267)]
        self.level = [dict(text=f"▲敌方等级：{level}", box=[712, 558, 130, 21], score=.954)]
        self.state["queue"][0].update(city=city, title=title, enemy_level=level, stars=5)
        self.uses = {"lollipop": previous}
        self.recovery._CLARITY_USED_BY_TASK[72] = self.uses
        self.gauge = [dict(text="52/318+", box=[1168, 21, 89, 21], score=.99496)]
        self.read_gauge = self.stub("ocr_roi", return_value=self.gauge)
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual(self.state["pending_target"], (city, title))
        self.tap.reset_mock()
        self.city.reset_mock()

    def _retry(self):
        self.assertTrue(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()  # First frame may still be the previous hub.
        return self.step.run(self.context, self.argv)

    def test_mumu_recovered_bounty_resumes_same_target_and_waits_for_victory(self):
        self._launch_before_recovery()
        self.uses["lollipop"] = 1
        self.slot.update(box=[1120, 176, 103, 21])
        self.fight = [dict(text="前往作战", box=[741, 591, 104, 38], score=.999)]
        self.state["queue"].insert(0, dict(self.state["queue"][0], city="曼德矿场"))
        self.assertTrue(self._retry())
        self.assertEqual(self.city.call_args.args[2], "贡露城")
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [(1170, 186), (793, 610)])
        self.assertTrue(self.read_gauge.call_args.kwargs["include_score"])
        self.assertEqual(self.state["pending_target"], ("贡露城", "治安紧急委托"))
        self.assertEqual(self.state["completed_runs"], 0)
        self.assertFalse(self.state["attempted"])
        self.victory = [{"text": "作战胜利"}]
        self.assertIsNotNone(self.agent.SecurityAgencyBountyVictoryRecognition().analyze(self.context, self.argv).box)
        receipt = self.agent.SecurityAgencyRecordBountySettlementAction()
        for _ in range(2):
            self.assertTrue(receipt.run(self.context, self.argv))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual(self.state["completed_runs"], 1)
        self.assertTrue(self.state["done"])

    def test_pc_retry_accepts_slot_jitter_but_never_a_third_launch(self):
        self._launch_before_recovery(pc=True, previous=1)
        self.uses["lollipop"] += 1
        self.slot["box"] = [1134, 255, 75, 24]  # rounded center 252 -> 267
        self.gauge[0]["text"] = "20/318＋"
        self.assertTrue(self._retry())
        self.assertEqual(self.city.call_args.args[2], "7号自由港")
        self.assertEqual(self.tap.call_args.args[1], "TestEnterFight")
        self.tap.reset_mock()
        self.uses["lollipop"] += 1
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.assertEqual(self.state["completed_runs"], 0)

    def test_pc_previous_other_or_reserved_quota_never_authorizes_retry(self):
        self._launch_before_recovery(pc=True, previous=1)
        self.recovery._CLARITY_USED_BY_TASK[73] = {"lollipop": 1}
        for count, pending in ((1, False), (2, True), (3, False)):
            with self.subTest(count=count, pending=pending):
                self.state["pending_hub_checks"] = 0
                self.uses["lollipop"] = count
                self.recovery._PENDING_RECOVERY_TASKS.clear()
                if pending:
                    self.recovery._PENDING_RECOVERY_TASKS.add(72)
                self.assertTrue(self._retry())
                self.assertFalse(self.step.run(self.context, self.argv))
                self.tap.assert_not_called()
                self.city.assert_not_called()

    def test_retry_refuses_changed_target_or_uncertain_clarity(self):
        self._launch_before_recovery(pc=True)
        self.uses["lollipop"] = 1
        original = self.slot.copy()
        gauge = self.gauge[0]
        for reason in ("moved", "duplicate", "partial_title", "city_missing", "level_changed", "no_button",
                       "low", "weak", "conflict", "missing"):
            with self.subTest(reason=reason):
                self.tap.reset_mock()
                self.state["pending_hub_checks"] = 0
                self.slots = [dict(original)]
                if reason == "moved":
                    self.slots[0]["box"] = [1134, 224, 75, 25]
                elif reason == "duplicate":
                    self.slots.append(dict(original, box=[1134, 174, 75, 25]))
                elif reason == "partial_title":
                    self.slots[0]["text"] = "低温"
                self.city.return_value = None if reason == "city_missing" else self.argv.image
                self.level[0]["text"] = "敌方等级：41" if reason == "level_changed" else "敌方等级：42"
                self.fight = [] if reason == "no_button" else [dict(text="前往作战", box=[670, 580, 188, 63])]
                self.gauge[:] = {"low": [dict(gauge, text="19/318+")], "weak": [dict(gauge, score=.2)],
                                 "conflict": [gauge, dict(gauge, text="12/318+")], "missing": []}.get(reason, [gauge])
                self.assertFalse(self._retry())
                self.assertNotIn("TestEnterFight", [c.args[1] for c in self.tap.call_args_list])
                self.assertFalse(self.state["attempted"])
                self.assertEqual(self.state["completed_runs"], 0)

    def _same_title(self, *, pc=False, index=0, levels=(25, 23, 22)):
        city, name = ("曼德矿场", "扬沙尘鸣") if pc else ("修格里城", "针对打击")
        self.options.update(use_medicine=True, bounty_run_count=3)
        ys = tuple((121 if pc else 119) + i * 66 for i in range(len(levels)))
        self.slots = [dict(text=name, box=[1133, y-12, 76, 24], score=.99) for y in ys]
        queue = [dict(city=city, title=name, stars=2, has_fuming_medal=False,
                      enemy_level=level, slot_index=i, slot_y=y, same_title_rows=ys)
                 for i, (level, y) in enumerate(zip(levels, ys))]
        self.state["queue"] = [queue[index]] + [q for q in queue if q is not queue[index]]
        self.level = [dict(text=f"敌方等级：{levels[index]}", box=[714, 558, 127, 21])]
        self.uses = {"lollipop": 0}
        self.recovery._CLARITY_USED_BY_TASK[72] = self.uses
        self.gauge = [dict(text="52/318+", box=[1168, 21, 89, 21], score=.99)]
        self.stub("ocr_roi", return_value=self.gauge)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.agent.safe_screencap.return_value = frame
        self.city.return_value = frame
        self._active_bounty_row(ys[index])
        return ys

    def _active_bounty_row(self, y):
        frame = self.agent.safe_screencap.return_value
        frame.fill(0)
        for x in (1088, 1253):
            frame[y-16:y+16, x:x+3] = 245

    def test_selected_slot_ignores_low_score_dash_and_word_before_strong_title(self):
        self._same_title()
        entries = [dict(text="-", box=[1095, 104, 9, 8], score=.142257),
                   dict(text="错名", box=[1096, 105, 30, 20], score=.21), *self.slots]
        rows = self.agent.parse_bounty_slots(entries)
        self.assertEqual([(s["title"], s["center_y"]) for s in rows],
                         [("针对打击", 119), ("针对打击", 185), ("针对打击", 251)])

    def test_mumu_116_same_title_after_medicine_launches_once_at_original_level(self):
        self._same_title()
        self.assertTrue(self.step.run(self.context, self.argv))
        self.tap.reset_mock()
        self.uses["lollipop"] = 1
        self.state["queue"].reverse()
        self.assertTrue(self._retry())
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [(1170, 119), (764, 604)])
        self.tap.reset_mock()
        self.assertTrue(self._retry())
        self.assertFalse(self.step.run(self.context, self.argv))
        self.tap.assert_not_called()
        self.assertEqual(self.state["completed_runs"], 0)

    def test_pc_prioritized_second_duplicate_even_when_first_is_filtered_out(self):
        self._same_title(pc=True, index=1)
        self.state["queue"] = self.state["queue"][:1]
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual(self.tap.call_args_list[0].args[2], (1170, 187))
        self.tap.reset_mock()
        self.uses["lollipop"] = 1
        self.slots[1]["box"][1] += 3
        self.assertTrue(self._retry())
        self.assertEqual(self.tap.call_args_list[0].args[2], (1170, 190))

    def test_mumu_duplicate_settlement_compacts_only_a_confirmed_row(self):
        self._same_title(index=1)
        for level, y, remaining in ((23, 185, 3), (25, 119, 2), (22, 119, 1)):
            self.level[0]["text"] = f"敌方等级：{level}"
            self._active_bounty_row(y)
            self.slots = self.slots[:remaining]
            self.tap.reset_mock()
            self.assertTrue(self.step.run(self.context, self.argv))
            self.assertEqual(self.tap.call_args_list[0].args[2], (1170, y))
            receipt = self.agent.SecurityAgencyRecordBountySettlementAction()
            for _ in range(2):
                self.assertTrue(receipt.run(self.context, self.argv))
            self.assertEqual(self.state["completed_runs"], 4 - remaining)
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.state["done"])

    def test_pc_duplicate_wrong_highlight_and_wrong_level_do_not_launch(self):
        self._same_title(pc=True, index=1)
        for y, level in [(121, 23), (187, 25), (121, 25)]:
            self._active_bounty_row(y)
            self.level[0]["text"] = f"敌方等级：{level}"
            self.assertFalse(self.step.run(self.context, self.argv))
            self.assertFalse(self.state["attempted"])
            self.assertIsNone(self.state["pending_target"])
        self.assertNotIn("TestEnterFight", [c.args[1] for c in self.tap.call_args_list])

    def test_mumu_duplicate_changed_slots_and_conflicting_gauge_after_refill(self):
        self._same_title(index=1)
        self.assertTrue(self.step.run(self.context, self.argv))
        self.uses["lollipop"] = 1
        self.tap.reset_mock()
        slots = self.slots.copy()
        gauge = self.gauge[0]
        for items, counts in [(slots[1:], [gauge]), (slots[:2], [gauge]),
                              (slots, [gauge, dict(gauge, text="12/318")]),
                              (slots[1:], [dict(gauge, score=.1)])]:
            self.slots = items
            self.gauge[:] = counts
            self.state["pending_hub_checks"] = 0
            self.tap.reset_mock()
            self.assertFalse(self._retry())
            self.assertNotIn("TestEnterFight", [c.args[1] for c in self.tap.call_args_list])
        self.assertFalse(self.state["attempted"])

    def test_recognized_settlement_completes_exactly_one_bounty(self):
        self.assertTrue(self.step.run(self.context, self.argv))
        evidence = self.agent.SecurityAgencyBountyVictoryRecognition()
        self.victory = [{"text": "下一步"}, {"text": "获得道具"}]
        self.assertIsNone(evidence.analyze(self.context, self.argv).box)
        self.victory = [{"text": "作战胜利"}]
        self.assertIsNotNone(evidence.analyze(self.context, self.argv).box)
        receipt = self.agent.SecurityAgencyRecordBountySettlementAction()
        self.assertTrue(receipt.run(self.context, self.argv))
        self.assertTrue(receipt.run(self.context, self.argv))
        self.assertIsNone(evidence.analyze(self.context, self.argv).box)
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual(self.state["completed_runs"], 1)
        self.assertTrue(self.state["done"])

    def test_final_enemy_level_must_be_read_when_a_cap_is_set(self):
        self.options["max_enemy_level"] = 60
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot"])
        self.assertFalse(self.state["attempted"])
        self.assertFalse(self.state["done"])
        self.assertEqual(self.state["completed_runs"], 0)

    def test_confirmed_over_limit_level_is_skipped_without_a_fight(self):
        self.options["max_enemy_level"] = 60
        self.level = [dict(text="敌方等级：61", box=[714, 558, 127, 21])]
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot"])
        self.assertTrue(self.state["done"])
        self.assertEqual(self.state["completed_runs"], 0)

    def test_failed_lobby_navigation_leaves_completion_unset(self):
        self.options["return_lobby_on_finish"] = True
        self.state["queue"] = []
        lobby = self.stub("return_to_lobby", return_value=False)
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertFalse(self.state["done"])
        self.assertFalse(self.agent.SecurityAgencyBountyClarityFinishAction().run(self.context, self.argv))
        self.assertFalse(self.state["done"])
        self.assertEqual(lobby.call_count, 2)

    def test_arrest_uses_real_sdk_rect_and_refuses_missing_box(self):
        self.stub("ocr_roi", return_value=[])
        self.argv.reco_detail = SimpleNamespace(box=self.Rect(1000, 350, 100, 40))
        action = self.agent.SecurityAgencySettleArrestAction()
        # An empty first read used to hand the still-open modal to Next.
        self.assertFalse(action.run(self.context, self.argv))
        self.tap.assert_called_once_with(self.context, "TestTapArrest", (1050, 370))
        self.tap.reset_mock()
        self.state["arrest_tried"] = False
        self.argv.reco_detail.box = None
        self.assertFalse(action.run(self.context, self.argv))
        self.tap.assert_not_called()
