from __future__ import annotations

import copy
import json
import subprocess
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade
from maa_resonance.logic.manual_trade import _auto_planner_options_from_account


class ConfigurationIsolationTest(unittest.TestCase):
    def test_mode_reset_and_debit_share_the_actual_mxu_snapshot(self):
        for name in (trade.AUTO_TWO_CITY_TASK_ENTRY, trade.MANUAL_TWO_CITY_TASK_ENTRY):
            for case in ("ok", "sibling", "ambiguous", "switched", "changed", "failed", "stale", "offline"):
                with self.subTest(name=name, case=case), TemporaryDirectory() as tmp, ExitStack() as stack:
                    root = Path(tmp) / "current"
                    other = Path(tmp) / "install"
                    root.mkdir()
                    other.mkdir()
                    path = (other if case == "sibling" else root) / "config" / "mxu-MaaResonance.json"
                    path.parent.mkdir()
                    mode = "ManualTwoCityAccountProfileReadMode"
                    limits = "ManualTwoCityMedicineLimits"
                    options = {mode: {"caseName": "full"}, limits: {"values": {"huashi_use_limit": "2"}}}
                    task = {"id": "selected", "taskName": name, "optionValues": options}
                    live = {"instances": [{"id": "a", "tasks": [task]}], "settings": {"webServerPort": 18000}}
                    original = json.dumps(live)
                    path.write_text(original, encoding="utf-8")
                    if case == "ambiguous":
                        live["instances"].append(copy.deepcopy(live["instances"][0]))
                    if case == "switched":
                        live["instances"][0]["id"] = "b"
                    puts, reads = [], []

                    def http(url, *, method="GET", payload=None, **kwargs):
                        if case == "offline" or not url.startswith("http://127.0.0.1:18001/api/"):
                            raise ConnectionRefusedError()
                        if url.endswith("/interface"):
                            return {"interface": {"name": "MaaResonance"}, "basePath": str(root), "dataPath": str(root)}
                        if method == "GET":
                            reads.append(url)
                            if case == "changed" and len(reads) == 2:
                                live["settings"]["theme"] = "dark"
                            return copy.deepcopy(live)
                        puts.append(payload)
                        if case == "failed":
                            raise TimeoutError()
                        if case != "stale":
                            live.update(copy.deepcopy(payload))
                            path.write_text(json.dumps(live), encoding="utf-8")
                        return {"ok": True}

                    stack.enter_context(patch.object(trade, "PROJECT_ROOT", root))
                    stack.enter_context(patch.object(trade, "_mxu_http_json", side_effect=http))
                    stack.enter_context(patch.object(trade, "_manual_two_city_current_task_entry", return_value=name))
                    stack.enter_context(patch.object(trade, "_MXU_CONFIG_API_BASE_URL",
                                                     "http://127.0.0.1:18001/api" if case == "offline" else None))
                    self.assertFalse(trade._mxu_interface_matches_project({
                        "interface": {"name": "MaaResonance"}, "basePath": str(root), "dataPath": str(other),
                    }))
                    reset = trade._manual_two_city_reset_account_read_mode_to_smart()
                    self.assertEqual(reset["updated"], case == "ok")
                    self.assertEqual(len(puts), int(case in ("ok", "failed", "stale")))
                    if case in ("ok", "offline"):
                        debit = trade._fatigue_decrement_option_config_limit(
                            "桦石", "huashi", 1, task_name=name, option_name=limits)
                        self.assertEqual(debit["updated"], case == "ok")
                    if case == "ok":
                        self.assertEqual(live, json.loads(path.read_text(encoding="utf-8")))
                        result = live["instances"][0]["tasks"][0]["optionValues"]
                        self.assertEqual(result[mode]["caseName"], "smart")
                        self.assertEqual(result[limits]["values"]["huashi_use_limit"], "1")
                    else:
                        self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_locked_local_config_does_not_report_a_persisted_debit(self):
        with TemporaryDirectory() as tmp, patch.object(trade, "PROJECT_ROOT", Path(tmp)), (
            patch.object(trade, "_mxu_find_config_api", return_value=(None, {}))
        ), patch.object(trade, "_MXU_CONFIG_API_BASE_URL", None), patch.object(
            trade.os, "replace", side_effect=PermissionError("locked")
        ):
            path, = trade._fatigue_option_config_paths()
            path.parent.mkdir()
            task = {"taskName": "task", "optionValues": {"limit": {"values": {"huashi_use_limit": "2"}}}}
            original = json.dumps({"instances": [{"tasks": [task]}]})
            path.write_text(original, encoding="utf-8")
            result = trade._fatigue_decrement_option_config_limit("桦石", "huashi", 1, task_name="task", option_name="limit")
            self.assertFalse(result["updated"])
            self.assertTrue(result["errors"])
            self.assertEqual(trade._fatigue_config_decrement_note(result), "")
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_full_scan_resets_only_a_successful_unique_unchanged_task(self):
        option = "ManualTwoCityAccountProfileReadMode"
        for name in (trade.AUTO_TWO_CITY_TASK_ENTRY, trade.MANUAL_TWO_CITY_TASK_ENTRY):
            for modes, files, success, expected in (
                (["full"], 1, True, ["smart"]),
                (["full"], 1, False, ["full"]),
                (["full", "none"], 1, True, ["full", "none"]),
                (["full", "full"], 1, True, ["full", "full"]),
                (["full"], 2, True, ["full"]),
                (["none"], 1, True, ["none"]),
            ):
                with self.subTest(name=name, modes=modes, files=files, success=success), TemporaryDirectory() as tmp:
                    state = {"task_entry": name, "account_profile_read_mode": "full"}
                    instances = [{"tasks": [{"taskName": name, "optionValues": {option: {"caseName": mode}}}]}
                                 for mode in modes]
                    paths = [Path(tmp) / f"{i}.json" for i in range(files)]
                    for path in paths:
                        path.write_text(json.dumps({"instances": instances}), encoding="utf-8")
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(trade, "_mxu_find_config_api", return_value=(None, {})))
                        stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", state))
                        stack.enter_context(patch.object(trade, "_fatigue_option_config_paths", return_value=paths))
                        stack.enter_context(patch.object(trade, "_manual_two_city_recalculate_after_account_profile",
                                                         return_value=success))
                        stack.enter_context(patch.object(trade, "_manual_two_city_mark_account_profile_read_completed",
                                                         return_value={}))
                        stack.enter_context(patch.object(trade, "_append_user_log"))
                        stack.enter_context(patch.object(trade, "_json_payload"))
                        result = trade.ManualTwoCityBusinessAccountProfileWarmupDoneAction().run(None, None)
                    self.assertEqual(result, success)
                    self.assertEqual(state["account_profile_read_mode"], "smart" if success else "full")
                    self.assertEqual(state["account_profile_warmup_done"], success)
                    for path in paths:
                        saved = json.loads(path.read_text(encoding="utf-8"))["instances"]
                        self.assertEqual([i["tasks"][0]["optionValues"][option]["caseName"] for i in saved], expected)

    def test_city_observations_never_write_frontend_exclusions(self) -> None:
        with patch.object(trade, "_mxu_http_json") as api, patch.object(
            trade, "_fatigue_option_config_paths"
        ) as files:
            unavailable = trade._sync_auto_two_city_exclude_cities_from_unavailable(["岚心城"])
            unlocked = trade._sync_auto_two_city_exclude_cities_from_unavailable([])
        self.assertEqual(unavailable["case_names"], ["岚心城"])
        self.assertEqual(unlocked["case_names"], [])
        self.assertEqual(unavailable["reason"], "account_scoped_only")
        api.assert_not_called()
        files.assert_not_called()

    def test_unlocking_one_account_does_not_leave_automatic_exclusions(self) -> None:
        account_a = trade._compact_account_profile(
            {"unavailable_cities": ["岚心城"], "city_unlock_probe": {"岚心城": {"status": "unavailable"}}},
            uid="100001",
        )
        account_b = trade._compact_account_profile(
            {"available_cities": ["岚心城"], "city_unlock_probe": {"岚心城": {"status": "available"}}},
            uid="100002",
        )
        before_b = copy.deepcopy(account_b)
        self.assertIn("岚心城", _auto_planner_options_from_account(account_a).exclude_cities)
        self.assertNotIn("岚心城", _auto_planner_options_from_account(account_b).exclude_cities)
        profile_a = trade._profile_result_from_account_config(account_a)
        profile_a.update(available_cities=["岚心城"], unavailable_cities=[], city_unlock_probe={"岚心城": {"status": "available"}})
        account_a = trade._compact_account_profile(profile_a, uid="100001")
        options = _auto_planner_options_from_account(account_a, exclude_cities={"荒原站"})
        self.assertNotIn("岚心城", options.exclude_cities)
        self.assertIn("荒原站", options.exclude_cities)
        self.assertEqual(account_b, before_b)

    def test_account_unavailable_cities_and_manual_exclusions_are_combined(self) -> None:
        account = {"trade": {"unavailable_cities": ["岚心城"]}, "planner": {"exclude_cities": ["荒原站"]}}
        options = _auto_planner_options_from_account(account, exclude_cities={"贡露城"})
        self.assertEqual(options.exclude_cities, {"岚心城", "荒原站", "贡露城"})

    def test_medicine_consumption_and_task_end_do_not_replay_old_limits(self) -> None:
        state = {
            "task_entry": trade.AUTO_TWO_CITY_TASK_ENTRY,
            "auto_route_enabled": True,
            "lollipop_use_limit": 5,
            "run_mode": trade.MANUAL_TWO_CITY_RUN_MODE_ONE_ROUND,
            "terminal_status": trade.MANUAL_TWO_CITY_TERMINAL_ONE_ROUND_COMPLETE,
        }
        recovery = {"used": {}}
        frontend = {"remaining": 5}

        def decrement(_resource, _kind, count, **kwargs):
            frontend["remaining"] -= count
            return {"updated": True}

        with ExitStack() as stack:
            stack.enter_context(patch.object(trade, "_manual_two_city_state", return_value=state))
            stack.enter_context(patch.object(trade, "_manual_two_city_strength_recovery_state", return_value=recovery))
            decrement_call = stack.enter_context(patch.object(trade, "_fatigue_decrement_option_config_limit", side_effect=decrement))
            stack.enter_context(patch.object(trade, "_fatigue_read_option_config_values", side_effect=lambda **_: dict(frontend)))
            snapshot_write = stack.enter_context(patch.object(trade, "_fatigue_write_option_config_values"))
            process = stack.enter_context(patch.object(subprocess, "Popen"))
            stack.enter_context(patch.object(trade, "_append_user_log"))
            stack.enter_context(patch.object(trade, "_json_payload"))
            trade._manual_two_city_resource_used(state, "提神棒棒糖", "medicine")
            self.assertEqual(frontend["remaining"], 4)
            # A newer user setting must survive the next consumption and task end.
            frontend["remaining"] = 2
            trade._manual_two_city_resource_used(state, "提神棒棒糖", "medicine")
            self.assertEqual(frontend["remaining"], 1)
            self.assertTrue(trade.ManualTwoCityBusinessDoneAction().run(None, types.SimpleNamespace()))
        self.assertEqual(frontend["remaining"], 1)
        self.assertEqual(decrement_call.call_count, 2)
        self.assertEqual(recovery["used"]["提神棒棒糖"], 2)
        snapshot_write.assert_not_called()
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
