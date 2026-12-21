import json
import unittest
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PcTradeInterfaceTest(unittest.TestCase):
    def test_legacy_standalone_run_mode_and_saved_overrides_in_each_controller(self):
        try:
            from maa.resource import Resource
        except ModuleNotFoundError:
            self.skipTest("maafw is not installed")

        interface = read_json(ASSETS / "interface.json")
        official = next(r for r in interface["resource"] if r["name"] == "official")
        manual = read_json(ASSETS / "resource/tasks/ManualTwoCityBusiness.json")
        auto = read_json(ASSETS / "resource/tasks/AutoTwoCityBusiness.json")
        cases = {c["name"]: c["pipeline_override"] for c in manual["option"]["ManualTwoCityRunMode"]["cases"]}
        for ctrl in interface["controller"]:
            for task in (manual["task"][0], auto["task"][0]):
                with self.subTest(controller=ctrl["name"], task=task["name"]):
                    resource = Resource()
                    for path in [*official["path"], *ctrl.get("attach_resource_path", [])]:
                        self.assertTrue(resource.post_bundle(ASSETS / path).wait().succeeded)
                    self.assertIn(ctrl["name"], task["controller"])
                    self.assertTrue(resource.override_pipeline(task["pipeline_override"]))
                    for saved in (None, "until_fatigue_exhausted", "one_round"):
                        with self.subTest(saved=saved):
                            if saved:
                                self.assertTrue(resource.override_pipeline(cases[saved]))
                            node = resource.get_node_data("ManualTwoCityBusinessSetRunMode")
                            params = node["action"]["param"]["custom_action_param"]
                            if isinstance(params, str):
                                params = json.loads(params)
                            self.assertEqual(params["run_mode"], saved or "one_round")

    def test_task_visibility_and_trade_presets(self):
        interface = read_json(ASSETS / "interface.json")
        tasks = [task for path in interface["import"] for task in read_json(ASSETS / path)["task"]]
        manual, auto, launch = "ManualTwoCityBusiness", "AutoTwoCityBusiness", "LaunchGame"
        custom_pc_tasks = {
            "WakeUp",
            "DailyPrep",
            "AutoShop",
            "CoopAssault",
            "EventStageFarm",
            "EventStoryDaily",
            "DailyClaim",
            "DailyRoutine",
            "PrisonPlanScan",
            "IslandPlanScan",
            "SecurityAgency",
            "AutoBattle",
            "AutoTeamFormation",
            "StorySkip",
            "MainlineAdvance",
        }
        pc_controllers = ("Win32", "Win32BackgroundWindowPos", "Win32BackgroundCursorPos")
        available = {ctrl: {t["name"] for t in tasks if ctrl in t["controller"]} for ctrl in ("ADB", *pc_controllers)}
        for ctrl in pc_controllers:
            with self.subTest(controller=ctrl):
                self.assertEqual(available[ctrl], {manual, auto, launch, "__MXU_PRETASK__PcLaunchGame"} | custom_pc_tasks)
        self.assertTrue(({manual, auto, launch} | custom_pc_tasks) <= available["ADB"])
        self.assertNotIn("__MXU_PRETASK__PcLaunchGame", available["ADB"])

        presets = {p["name"]: [t for t in p["task"] if t["enabled"]] for p in interface["preset"]}
        self.assertIn("mainline-advance", presets)
        self.assertEqual([t["name"] for t in presets["mainline-advance"]], ["MainlineAdvance"])
        trade_presets = {
            preset["name"]: preset for preset in interface["preset"]
            if any(t["enabled"] and t["name"] in {manual, auto} for t in preset["task"])
        }
        self.assertEqual(set(trade_presets), {"manual-business", "auto-business"})
        for preset, task in (("manual-business", manual), ("auto-business", auto)):
            enabled = presets[preset]
            self.assertEqual(set(trade_presets[preset].get("controller", available)), set(available))
            self.assertEqual([t["name"] for t in enabled], [launch, task])
            self.assertEqual(enabled[1]["option"]["ManualTwoCityRunMode"], "until_fatigue_exhausted")

        all_in_one = next(p for p in interface["preset"] if p["name"] == "daily-all-in-one")
        self.assertEqual(
            [(t["name"], bool(t["enabled"])) for t in all_in_one["task"]],
            [
                ("WakeUp", True),
                ("DailyPrep", True),
                ("AutoShop", True),
                ("CoopAssault", True),
                ("SecurityAgency", False),
                ("EventStageFarm", True),
                ("EventStoryDaily", True),
                ("AutoTwoCityBusiness", False),
                ("PrisonPlanScan", False),
                ("IslandPlanScan", False),
                ("DailyClaim", True),
            ],
        )

        for preset, task in (("prison-plan-scan", "PrisonPlanScan"), ("island-plan-scan", "IslandPlanScan")):
            self.assertEqual([t["name"] for t in presets[preset]], [task])
        daily_options = {t["name"]: t.get("option", {}) for t in all_in_one["task"]}
        self.assertEqual(daily_options[auto]["ManualTwoCityRunMode"], "until_fatigue_exhausted")
        self.assertEqual(daily_options["PrisonPlanScan"]["PrisonPlanExecMode"], "PlanOnly")
        self.assertEqual(daily_options["IslandPlanScan"]["IslandPlanAutoScope"], "DailyFast")

    def test_pc_launch_preset_runs_shortcut_before_connecting_to_the_game(self):
        interface = read_json(ASSETS / "interface.json")
        tasks = {t["name"]: t for t in read_json(ASSETS / "resource/tasks/LaunchGame.json")["task"]}
        pc = {c["name"] for c in interface["controller"] if c["type"] == "Win32"}
        pretask = next(p for p in interface["pretask"] if p["name"] == "PcLaunchGame")
        self.assertEqual(set(pretask["controller"]), pc)
        self.assertEqual(pretask["exec"], "python")
        self.assertEqual(pretask["args"], ["-u", "../agent/pc_launch_game.py"])
        self.assertEqual(pretask["option"], ["PcGameShortcut"])
        field, = interface["option"]["PcGameShortcut"]["inputs"]
        self.assertEqual((field["name"], field["default"]), ("path", ""))

        # MXU v2.3.0 applies only preset.task entries declared in PI task[].
        # Its runner recognizes this same name as a pretask before HWND lookup.
        alias = "__MXU_PRETASK__" + pretask["name"]
        self.assertEqual(tasks[alias]["option"], pretask["option"])
        self.assertEqual(set(tasks[alias]["controller"]), pc)
        preset = next(p for p in interface["preset"] if p["name"] == "pc-launch-game")
        self.assertEqual(set(preset["controller"]), pc)
        self.assertEqual([t["name"] for t in preset["task"] if t["enabled"]], [alias, "LaunchGame"])
        self.assertEqual(set(tasks["LaunchGame"]["controller"]), pc | {"ADB"})

    def test_android_lifecycle_actions_are_overridden_only_on_pc(self):
        interface = read_json(ASSETS / "interface.json")
        controllers = {entry["name"]: entry for entry in interface["controller"]}
        official = next(resource for resource in interface["resource"] if resource["name"] == "official")
        expected_pc_modes = {
            "Win32": ("Seize", "Seize"),
            "Win32BackgroundWindowPos": ("PostMessageWithWindowPos", "PostMessage"),
            "Win32BackgroundCursorPos": ("PostMessageWithCursorPos", "PostMessage"),
        }
        self.assertEqual(set(official["controller"]), {"ADB", *expected_pc_modes.keys()})
        self.assertEqual(official["path"], ["./resource/base"])
        self.assertFalse(controllers["ADB"].get("attach_resource_path"))
        for ctrl_name, (mouse_mode, keyboard_mode) in expected_pc_modes.items():
            with self.subTest(controller=ctrl_name):
                ctrl_cfg = controllers[ctrl_name]
                self.assertEqual(ctrl_cfg["type"], "Win32")
                self.assertEqual(ctrl_cfg["display_short_side"], 720)
                self.assertEqual(ctrl_cfg["attach_resource_path"], ["./resource/pc"])
                self.assertEqual(ctrl_cfg["win32"]["screencap"], "FramePool")
                self.assertEqual(ctrl_cfg["win32"]["mouse"], mouse_mode)
                self.assertEqual(ctrl_cfg["win32"]["keyboard"], keyboard_mode)
        base = {}
        for path in (ASSETS / official["path"][0] / "pipeline").rglob("*.json"):
            base.update(read_json(path))
        pc = read_json(ASSETS / "resource/pc/pipeline/pc_manual_business.json")
        for task, first_setting in (
            ("RunManualTwoCityBusiness", "ManualTwoCityBusinessSetOutboundCity"),
            ("RunAutoTwoCityBusiness", "AutoTwoCityBusinessSetPriorityCities"),
        ):
            with self.subTest(task=task):
                self.assertEqual(base[task]["next"], first_setting)
                self.assertEqual(set(pc[task]), {"next"})  # Keep the entry's reset and task identity.
                guard = pc[pc[task]["next"]]
                self.assertEqual(guard["action"]["param"]["custom_action"], "pc_manual_business_check_frame")
                self.assertEqual(guard["next"], first_setting)
                self.assertNotIn("on_error", guard)
        expected = {
            "LaunchGameStartApp": "StartApp",
            "StateRecoveryRestartGameOnce": "StopApp",
            "StateRecoveryStartGameOnce": "StartApp",
            "ManualTwoCityBusinessTravelStuckRestartStopApp": "StopApp",
            "ManualTwoCityBusinessTravelStuckRestartStartApp": "StartApp",
        }
        for node, action in expected.items():
            with self.subTest(node=node):
                self.assertEqual(base[node]["action"], {"type": action, "param": {"package": "com.hermes.goda"}})
                self.assertEqual(pc[node]["action"], "DoNothing")

    def test_mainline_uses_one_shared_preset_and_checks_the_pc_frame_only_at_entry(self):
        interface = read_json(ASSETS / "interface.json")
        task_config = read_json(ASSETS / "resource/tasks/MainlineAdvance.json")
        task = task_config["task"][0]
        preset = next(preset for preset in interface["preset"] if preset["name"] == "mainline-advance")
        controllers = {controller["name"] for controller in interface["controller"]}
        self.assertEqual(set(task["controller"]), controllers)
        self.assertEqual(set(preset.get("controller", controllers)), controllers)
        self.assertEqual(preset["task"], [{"name": task["name"], "enabled": True}])
        self.assertEqual(task_config["option"]["MainlineUseClarityMedicine"]["default_case"], "No")

        base = read_json(ASSETS / "resource/base/pipeline/mainline/mainline_advance.json")
        pc = read_json(ASSETS / "resource/pc/pipeline/pc_mainline.json")
        entry = task["entry"]
        self.assertEqual(base[entry]["action"], "DoNothing")
        self.assertEqual(base[entry]["next"], "MainlineAdvanceLoop")
        self.assertEqual(pc[entry]["custom_action"], "pc_mainline_check_frame")
        self.assertNotIn("on_error", {**base[entry], **pc[entry]})
        self.assertFalse(any(entry in node.get("next", []) for node in base.values()))
        self.assertEqual(base["MainlineAdvanceLoop"]["on_error"], ["MainlineAdvanceUnknownStop"])
        self.assertIn("[JumpBack]CommonNetworkPoorGuard", base["MainlineAdvanceLoop"]["next"])

        at_station = "MainlineMapAlreadyAtStation"
        self.assertIn("MainlineMapTapGoHomeFallback", base[at_station]["next"])
        self.assertEqual(pc[at_station]["next"], ["MainlineMapTapGoHome"])
        self.assertEqual(pc[at_station]["on_error"], ["MainlineAdvanceUnknownStop"])
        go_home = base["MainlineMapTapGoHome"]
        self.assertEqual(go_home["recognition"], "TemplateMatch")
        self.assertEqual(go_home["next"], ["MainlineNoNewChapter", "MainlineInLobbyCheckByOcr", "MainlineInLobbyCheckByTemplate"])
        self.assertEqual(go_home["on_error"], ["MainlineAdvanceUnknownStop"])
