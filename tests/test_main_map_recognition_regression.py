import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _iter_main_map_thresholds(node: object):
    if isinstance(node, dict):
        if node.get("template") == "main_map.png" and "threshold" in node:
            yield float(node["threshold"])
        for value in node.values():
            yield from _iter_main_map_thresholds(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_main_map_thresholds(item)


class MainMapRecognitionRegressionTests(unittest.TestCase):
    def test_all_pipeline_and_task_main_map_thresholds_are_relaxed(self) -> None:
        checked = 0
        for path in sorted((ROOT / "assets" / "resource").rglob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for threshold in _iter_main_map_thresholds(data):
                checked += 1
                self.assertLessEqual(
                    threshold,
                    0.90,
                    msg=f"{path} has overly strict main_map.png threshold={threshold}",
                )
        self.assertGreaterEqual(checked, 10)

    def test_agent_main_map_probe_threshold_is_relaxed(self) -> None:
        source = (ROOT / "agent" / "profile_prestige_action.py").read_text(encoding="utf-8")
        match = re.search(
            r'StateRecoveryNavigationMainMapTemplateProbe[\s\S]{0,200}?threshold=([0-9.]+)',
            source,
        )
        self.assertIsNotNone(match)
        self.assertLessEqual(float(match.group(1)), 0.90)

    def test_profile_entry_nodes_have_ocr_fallbacks(self) -> None:
        read_pipe = json.loads(
            (ROOT / "assets/resource/base/pipeline/business/profile/account_profile_read.json").read_text(
                encoding="utf-8"
            )
        )
        prestige_pipe = json.loads(
            (ROOT / "assets/resource/base/pipeline/business/profile/account_profile_prestige.json").read_text(
                encoding="utf-8"
            )
        )
        role_pipe = json.loads(
            (ROOT / "assets/resource/base/pipeline/business/profile/account_profile_role_resonance.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            read_pipe["AccountProfileReadStart"]["next"],
            ["AccountProfilePrestigeStart", "AccountProfilePrestigeStartByOcr"],
        )
        self.assertEqual(
            read_pipe["AccountProfileUidRead"]["next"],
            ["AccountProfilePrestigeStart", "AccountProfilePrestigeStartByOcr"],
        )
        self.assertIn("AccountProfilePrestigeStartByOcr", prestige_pipe)
        self.assertEqual(
            prestige_pipe["AccountProfilePrestigeStartByOcr"]["action"],
            prestige_pipe["AccountProfilePrestigeStart"]["action"],
        )
        self.assertEqual(
            prestige_pipe["AccountProfilePrestigeStartByOcr"]["next"],
            prestige_pipe["AccountProfilePrestigeStart"]["next"],
        )

        self.assertIn("AccountProfileRoleResonanceStartByOcr", role_pipe)
        self.assertEqual(
            role_pipe["AccountProfileRoleResonanceStartByOcr"]["target"],
            role_pipe["AccountProfileRoleResonanceStart"]["target"],
        )
        self.assertEqual(
            role_pipe["AccountProfileRoleResonanceStartByOcr"]["next"],
            role_pipe["AccountProfileRoleResonanceStart"]["next"],
        )

        for task_name in ("AutoTwoCityBusiness", "ManualTwoCityBusiness"):
            task = json.loads((ROOT / f"assets/resource/tasks/{task_name}.json").read_text(encoding="utf-8"))
            overrides = task["task"][0]["pipeline_override"]
            self.assertEqual(
                overrides["AccountProfileUidRead"]["next"],
                ["AccountProfilePrestigeStart", "AccountProfilePrestigeStartByOcr"],
            )
            self.assertEqual(
                overrides["AccountProfileCityUnlockDone"]["next"],
                ["AccountProfileRoleResonanceStart", "AccountProfileRoleResonanceStartByOcr"],
            )

    def test_pc_profile_clicks_recheck_the_source_twice_before_one_local_retry(self):
        assets = ROOT / "assets/resource"
        pc = json.loads((assets / "pc/pipeline/pc_manual_business.json").read_text("utf8"))
        base = {}
        for name in ("prestige", "role_resonance"):
            path = assets / f"base/pipeline/business/profile/account_profile_{name}.json"
            base.update(json.loads(path.read_text("utf8")))
        cases = (
            ("AccountProfilePrestigeStart", "AccountProfilePrestigePanelReady",
             "PcProfileRetryDrawer", [155, 675], ["AccountProfilePrestigeStart", "PcProfileLobbyControls"]),
            ("AccountProfilePrestigeTapMoreInfo", "AccountProfilePrestigeTapEye",
             "PcProfileRetryMoreInfo", [387, 311], ["PcProfileMoreInfoButton", "PcProfileDrawerControls"]),
            ("AccountProfileRoleResonanceStart", "AccountProfileRoleResonanceWarehouseReady",
             "PcProfileRetryWarehouse", [1225, 58], ["AccountProfileRoleResonanceStart", "PcProfileLobbyControls"]),
        )
        for start, ready, retry, target, markers in cases:
            with self.subTest(start=start):
                # MuMu still uses the original click and destination check.
                action = base[start]["action"]
                self.assertEqual(action["type"] if isinstance(action, dict) else action, "Click")
                self.assertNotIn(ready, pc)
                if start.endswith("Start"):
                    self.assertEqual(pc[start + "ByOcr"], pc[start])
                first = pc[start]
                self.assertEqual(first["next"][0], ready)
                check = pc[first["next"][1]]
                self.assertEqual(check["action"], "DoNothing")
                self.assertGreaterEqual(check["post_delay"], 800)
                self.assertEqual(check["next"], [ready, retry])
                for node in (check, pc[retry]):
                    self.assertEqual(node["recognition"], "And")
                    self.assertEqual(node["all_of"], markers)
                for node in (first, pc[retry]):
                    self.assertEqual(node["custom_action"], "guarded_click")
                    self.assertEqual(node["custom_action_param"]["duration"], 160)
                self.assertEqual(pc[retry]["custom_action_param"]["target"], target)
                self.assertEqual(pc[retry]["next"], ready)
                for node in (first, check, pc[retry]):
                    self.assertEqual(node["on_error"], "PcManualBusinessRecoveryFailed")

    def test_pc_city_unlock_restores_window_before_waiting_for_lobby(self):
        # WindowPos on a dual-monitor desktop left the client mostly off screen
        # for the entire lobby probe. Both exits must use the current match box.
        assets = ROOT / "assets/resource"
        pc = json.loads((assets / "pc/pipeline/pc_manual_business.json").read_text("utf8"))
        base = json.loads(
            (assets / "base/pipeline/business/profile/account_profile_city_unlock.json").read_text("utf8")
        )
        ready = "AccountProfileCityUnlockMainMapReady"
        back = "AccountProfileCityUnlockReturnBack"
        self.assertNotIn(ready, pc)
        self.assertEqual(base[ready]["recognition"]["param"], {"template": "main_map.png", "threshold": 0.88})
        for node, template, fallback in (
            ("AccountProfileCityUnlockReturnHome", "go_home.png", back),
            (back, "page_back.png", "AccountProfileCityUnlockDone"),
        ):
            with self.subTest(node=node):
                self.assertEqual(base[node]["action"], {"type": "Click"})
                self.assertEqual(base[node]["recognition"]["param"]["template"], template)
                self.assertEqual(base[node]["next"], ready)
                self.assertEqual(base[node]["on_error"], fallback)
                self.assertEqual(pc.get(node), {
                    "action": "Custom",
                    "custom_action": "guarded_click",
                    "custom_action_param": {"duration": 160},
                })

    def test_pc88_more_info_unexpanded_frame_requires_both_drawer_regions(self):
        pc = json.loads((ROOT / "assets/resource/pc/pipeline/pc_manual_business.json").read_text("utf8"))

        def hit(name, text, x, y):
            node = pc[name]
            left, top, width, height = node["roi"]
            patterns = node["expected"]
            if isinstance(patterns, str):
                patterns = [patterns]
            return (left <= x < left + width and top <= y < top + height
                    and any(re.search(pattern, text) for pattern in patterns))

        def drawer_matches(entries):
            return all(any(hit(marker, *entry) for entry in entries)
                       for marker in pc["PcProfileRetryMoreInfo"]["all_of"])

        # PC #88, 20:43:59. The drawer never expanded after the first click.
        button = ("查看更多信息", 387, 309)
        controls = ("营运总览", 384, 433)
        self.assertTrue(drawer_matches([button, controls]))
        self.assertTrue(drawer_matches([button, ("导航手册", 496, 433)]))
        self.assertFalse(drawer_matches([button]))
        self.assertFalse(drawer_matches([controls, ("收起信息", 387, 309)]))
        self.assertFalse(drawer_matches([controls, ("查看更多信息", 912, 303)]))
        self.assertFalse(drawer_matches([("整备列车", 965, 699), ("客运管理", 1030, 699)]))
        self.assertTrue(hit("PcProfileLobbyControls", "客运管理", 1030, 699))
        self.assertFalse(hit("PcProfileLobbyControls", "客运管理", 380, 448))


if __name__ == "__main__":
    unittest.main()
