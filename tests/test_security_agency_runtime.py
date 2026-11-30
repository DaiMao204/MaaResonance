from contextlib import ExitStack
from importlib import import_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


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
        for registration in ("custom_action", "custom_recognition"):
            stack.enter_context(patch.object(sdk, registration, lambda _name: lambda cls: cls))
        sys.modules.pop("agent.security_agency_action", None)
        cls.agent = import_module("agent.security_agency_action")

    def setUp(self):
        a = self.agent
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.argv = SimpleNamespace(node_name="Test", task_detail=SimpleNamespace(task_id=72), image=object())
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(a._BOUNTY_STATE_BY_TASK, clear=True))
        self.options = dict(bounty_run_mode="fixed_count", bounty_run_count=1, return_lobby_on_finish=False)
        self.stub("_read_security_options", return_value=self.options)
        self.stub("is_stopping", return_value=False)
        self.stub("safe_screencap", return_value=self.argv.image)
        self.stub("sleep_with_stop", return_value=True)
        self.tap = self.stub("_tap_point", return_value=True)
        self.stub("_select_city_in_list", return_value=self.argv.image)
        self.stub("_ensure_bounty_tab", return_value=self.argv.image)
        self.slot = {"text": "保护设备", "box": [1095, 108, 150, 32]}
        self.fight = [{"text": "前往作战", "box": [704, 584, 120, 40]}]
        self.level = []
        self.victory = []
        def ocr(_context, _image, name, _roi):
            if name.endswith("TargetSlots"):
                return [self.slot]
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

    def test_launch_requires_button_and_successful_input(self):
        self.fight.clear()
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot"])
        self.fight.append({"text": "前往作战", "box": [704, 584, 120, 40]})
        self.tap.side_effect = lambda _c, name, _point: not name.endswith("EnterFight")
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertIsNone(self.state["pending_target"])
        self.assertFalse(self.state["attempted"])

    def test_unconfirmed_input_never_completes_fixed_run(self):
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertFalse(self.step.run(self.context, self.argv))
        self.assertFalse(self.state["done"])
        self.assertEqual(self.state["completed_runs"], 0)
        self.assertEqual(self.tap.call_count, 2)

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
        self.assertTrue(self.step.run(self.context, self.argv))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TestTapTargetSlot"])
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
        self.argv.reco_detail = SimpleNamespace(box=self.Rect(1000, 350, 100, 40))
        action = self.agent.SecurityAgencySettleArrestAction()
        self.assertTrue(action.run(self.context, self.argv))
        self.tap.assert_called_once_with(self.context, "TestTapArrest", (1050, 370))
        self.tap.reset_mock()
        self.argv.reco_detail.box = None
        self.assertFalse(action.run(self.context, self.argv))
        self.tap.assert_not_called()
