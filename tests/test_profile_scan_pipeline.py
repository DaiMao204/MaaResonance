"""Account scan coverage, transition timing and shared two-city mode overrides."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade
from tools import generate_city_unlock_pipeline as cities
from tools import generate_role_resonance_pipeline as crew


TASKS = Path(__file__).resolve().parents[1] / "assets/resource/tasks"
CITY = "AccountProfileCityUnlock"
ROLE = "AccountProfileRoleResonance"
MODE = "ManualTwoCityAccountProfileReadMode"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ProfileScanPipelineTest(unittest.TestCase):
    def setUp(self):
        self.city = read(cities.PIPELINE_PATH)
        self.roles = read(crew.PIPELINE_PATH)
        self.profile = read(cities.PIPELINE_PATH.with_name("account_profile_read.json"))
        self.tasks = [read(TASKS / f"{name}TwoCityBusiness.json") for name in ("Manual", "Auto")]
        self.modes = {c["name"]: c["pipeline_override"] for c in self.tasks[0]["option"][MODE]["cases"]}

    def test_each_city_including_last_checks_detail_closed_before_continuing(self):
        for i in range(1, len(cities.CITY_ORDER) + 1):
            node = self.city[f"{CITY}Probe{i:03d}CloseDetail"]
            self.assertEqual(node["action"]["param"]["custom_action"], "profile_city_unlock_close_detail")
            self.assertNotIn("on_error", node)
        for closed in (True, False):
            with patch.object(trade, "ensure_city_unlock_map_ready", return_value=closed) as check, \
                    patch.object(trade, "_append_user_log") as log:
                context = object()
                self.assertIs(trade.ProfileCityUnlockCloseDetailAction().run(context, None), closed)
                check.assert_called_once_with(context)
                self.assertEqual(log.called, not closed)

    def test_generated_profiles_keep_recovery_and_scanning_limits(self):
        self.assertEqual(self.city, cities.generate_pipeline())
        self.assertEqual(self.roles, crew.generate_pipeline())
        self.assertEqual([c["city"] for c in cities.CITY_ORDER], list(trade.CITY_UNLOCK_TARGETS))
        for entry in ("Start", "StartByOcr"):
            self.assertEqual(self.roles[ROLE + entry]["on_error"], ["StateRecoveryStart"])
        self.assertEqual(self.roles[ROLE + "Complete"]["next"], [ROLE + "MainMapReady", ROLE + "ReturnHome"])
        self.assertEqual(self.roles[ROLE + "MainMapReady"]["timeout"], 1000)
        self.assertEqual(self.roles[ROLE + "ReturnHome"]["timeout"], 2000)
        for i in range(1, 25):
            page = self.roles[f"{ROLE}PageOcr{i:03d}"]
            self.assertEqual(page["roi"], [0, 80, 1260, 615])
            self.assertEqual(page["timeout"], 10000)
            if i < 24:
                options = self.roles[f"{ROLE}Continue{i:03d}"]["custom_action_param"]
                self.assertEqual((options["max_pages"], options["stale_limit"]), (24, 2))

    def test_no_default_wait_around_read_only_actions_but_keep_ui_settling(self):
        for key, node in (self.profile | self.city | self.roles).items():
            if not key.startswith((ROLE, CITY)):
                continue
            action = node.get("custom_action", node["action"])
            if isinstance(action, dict):
                action = action.get("param", {}).get("custom_action", action["type"])
            with self.subTest(node=key):
                if action == "profile_city_unlock_move_to_city":
                    params = node["action"]["param"]["custom_action_param"]
                    self.assertEqual((params["panel_settle_delay"], params["drag_delay"]), (400, 200))
                elif action == "Swipe":
                    self.assertEqual((node["duration"], node["post_delay"]), (520, 500))
                elif action in ("Click", "guarded_click", "profile_city_unlock_select"):
                    self.assertGreaterEqual(node["post_delay"], 200)
                elif action == "profile_crew_sort_ready":
                    self.assertEqual(node["post_delay"], 500)
                elif "SortWait" in key:
                    self.assertEqual(node["post_delay"], 700)
                elif key.endswith("PanelTitle") and not key.endswith("ExistingPanelTitle"):
                    self.assertGreater(node.get("post_delay", 200), 0)
                else:
                    self.assertEqual((node["pre_delay"], node["post_delay"]), (0, 0))

    def test_shared_setting_covers_both_tasks_and_does_not_force_a_cached_or_disabled_scan(self):
        self.assertNotIn(MODE, self.tasks[1]["option"])
        self.assertEqual(set(self.modes), {"smart", "full", "none"})
        for task in self.tasks:
            entry = task["task"][0]
            self.assertIn(MODE, entry["option"])
            for mode, due, should_run in (("smart", True, True), ("smart", False, False),
                                           ("full", False, True), ("none", True, False)):
                overrides = self.modes[mode]
                setting = overrides["ManualTwoCityBusinessSetAccountProfileReadMode"]["custom_action_param"]
                self.assertEqual(setting["account_profile_read_mode"], mode)
                state = dict(setting, account_identity_confirmed=True)
                with (
                    self.subTest(task=entry["name"], mode=mode, due=due),
                    patch.object(trade, "_manual_two_city_state", return_value=state),
                    patch.object(trade, "_manual_two_city_smart_scan_status", return_value={"due": due}) as scan,
                    patch.object(trade, "_manual_two_city_recalculate_after_account_profile", return_value=True),
                    patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload"),
                ):
                    start = trade.ManualTwoCityBusinessAccountProfileWarmupStartAction()
                    self.assertIs(start.run(None, SimpleNamespace(custom_action_param={})), should_run)
                    self.assertEqual(scan.called, mode == "smart")
                    if mode != "smart":
                        self.assertFalse(any(key.startswith((CITY, ROLE)) for key in overrides))

    def test_cached_lanxin_does_not_hide_missing_cities_and_full_scan_has_no_gates(self):
        names = [c["city"] for c in cities.CITY_ORDER]
        self.assertEqual(names[-4:], ["岚心城", "黑月游乐城", "维蒂林场", "塔图站"])
        for task in self.tasks:
            for mode in ("smart", "full"):
                updates = task["task"][0]["pipeline_override"] | self.modes[mode]
                nodes = {k: n | updates.get(k, {}) for k, n in (self.city | self.profile).items()}
                current = nodes[CITY + "ZoomOut001"]["next"]
                for i, name in enumerate(names, start=1):
                    prefix = f"{CITY}Probe{i:03d}"
                    following = CITY + "Complete" if i == len(names) else (
                        f"{CITY}Probe{i+1:03d}" + ("MissingGate" if mode == "smart" else "MoveToCity"))
                    if mode == "smart":
                        self.assertEqual(current, prefix + "MissingGate")
                        gate = nodes[current]
                        self.assertEqual(gate["on_error"], following)
                        params = gate["action"]["param"]["custom_action_param"]
                        self.assertEqual((params["city"], params["probe_mode"]), (name, "unavailable_missing"))
                        self.assertEqual(params.get("reset", False), i == 1)
                        current = gate["next"]
                    self.assertEqual(current, prefix + "MoveToCity")
                    self.assertEqual(nodes[current]["action"]["param"]["custom_action_param"]["city"], name)
                    self.assertEqual(nodes[prefix + "Unknown"]["next"], following)
                    current = nodes[prefix + "CloseDetail"]["next"]
                    self.assertEqual(current, following)
                self.assertEqual(current, CITY + "Complete")
