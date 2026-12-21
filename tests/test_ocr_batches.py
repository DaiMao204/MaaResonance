"""Exercise the static audit with small synthetic graphs, without loading native OCR."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.audit_ocr_batches import audit, inspect_graph


def ocr(roi=None, **extra):
    return dict(recognition="OCR", **({"roi": roi} if roi else {}), **extra)


class OCRBatchAuditTest(unittest.TestCase):
    def test_partial_roi_listed_before_full_and_late_fallback_still_batches(self):
        graph = {
            "start": {"next": ["part", "fallback", "[JumpBack]whole"]},
            "part": ocr([120, 40, 1040, 640]),
            "fallback": {"recognition": "DirectHit"},
            "whole": {"recognition": {"type": "OCR", "param": {}}},
        }
        rows = inspect_graph(graph)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "screen_and_region")
        self.assertEqual([r["name"] for r in rows[0]["ocr"]], ["part", "whole"])

    def test_resolves_nested_reference_inline_and_disabled_on_error(self):
        graph = {
            "start": {"on_error": [{"name": "orNode"}, "off"]},
            "orNode": {"recognition": "Or", "any_of": ["ref", "combo"]},
            "combo": {"recognition": {"type": "And", "param": {"all_of": [
                "ref", {"type": "OCR", "sub_name": "inline", "param": {"roi": [50, 30, 34, 40]}},
            ]}}},
            "ref": ocr([0, 0, 60, 60]),
            "off": ocr(enabled=False),
        }
        row, = inspect_graph(graph)
        self.assertEqual(row["kind"], "regions_overlap")
        self.assertEqual(row["field"], "on_error")
        self.assertEqual([r["name"] for r in row["ocr"]], ["ref", "inline"])
        self.assertEqual(row["ocr"][1]["parents"], ("orNode", "combo"))
        row, = inspect_graph(graph, include_disabled=True)
        self.assertEqual(row["kind"], "screen_and_region")

    def test_models_and_ineligible_candidates_are_excluded(self):
        graph = {
            "start": {"next": ["full", "single", "filtered", "other", "dependent"]},
            "full": ocr(),
            "single": ocr([9, 4, 18, 4], only_rec=True),
            "filtered": ocr([9, 4, 18, 4], color_filter="mask"),
            "other": ocr([9, 4, 18, 4], model="different"),
            "dependent": ocr("full"),
        }
        self.assertEqual(inspect_graph(graph), [])
        graph["start"]["next"] = ["full", "full"]
        self.assertEqual(inspect_graph(graph), [])

    def test_identical_disjoint_and_unknown_are_distinct(self):
        graph = {"start": {"next": ["a", "b"]}, "a": ocr([0, 0, 60, 60])}
        for roi, expected in (([0, 0, 60, 60], "same"), ([60, 0, 60, 60], "regions_disjoint"),
                              ("dynamicSource", "unresolved")):
            with self.subTest(roi=roi):
                graph["b"] = ocr(roi)
                self.assertEqual(inspect_graph(graph)[0]["kind"], expected)

    def test_native_export_matches_shorthand_and_flags_geometry_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "assets/base/pipeline"
            folder.mkdir(parents=True)
            interface = {"controller": [{"name": "ADB"}], "resource": [{"path": ["base"]}]}
            (root / "assets/interface.json").write_text(json.dumps(interface), "utf8")
            rect = [120, 40, 1040, 640]
            graph = {"start": {"next": ["full", "part"]}, "full": ocr(),
                     "part": {"recognition": {"type": "OCR", "roi": rect}}}
            (folder / "nodes.json").write_text(json.dumps(graph), "utf8")
            export = root / "ADB-nodes.json"
            graph["part"] = {"recognition": {"type": "OCR", "param": {"roi": rect}}}
            export.write_text(json.dumps(graph), "utf8")
            report = audit(root, native_nodes=root)
            self.assertEqual(report["controllers"]["ADB"]["counts"], {"screen_and_region": 1})
            rect[1] += 1
            export.write_text(json.dumps(graph), "utf8")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                audit(root, native_nodes=root)

    def test_repository_coverage(self):
        report = audit(Path(__file__).resolve().parents[1])
        self.assertEqual(set(report["controllers"]), {
            "ADB", "Win32", "Win32BackgroundCursorPos", "Win32BackgroundWindowPos",
        })
        self.assertTrue(report["python"]["calls"])
        for mode, data in report["controllers"].items():
            with self.subTest(mode=mode):
                self.assertTrue(data["groups"])
                self.assertFalse(data["unsupported_overrides"])
                self.assertFalse(any(x["kind"] == "unresolved" for x in data["groups"]))
