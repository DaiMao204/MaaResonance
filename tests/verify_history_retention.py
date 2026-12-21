"""Offline package regression. Run with install/python/python.exe -B on Windows."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest


PACKAGE = Path(sys.executable).resolve().parents[1]
HISTORY = 128


def color(value=0, **fields):
    return dict(recognition="ColorMatch", method=4, lower=[value] * 3, upper=[value] * 3, count=1, **fields)


class PackagedHistoryTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from maa.controller import CustomController
        from maa.resource import Resource
        from maa.tasker import Tasker

        class BlackScreen(CustomController):
            inputs = 0

            def connect(self):
                return True

            def request_uuid(self):
                return "offline-history"

            def screencap(self):
                return np.zeros((48, 64, 3), dtype=np.uint8)

            def reject_input(self, *args):
                self.inputs += 1
                return False

            start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = reject_input
            click_key = input_text = key_down = key_up = scroll = relative_move = shell = reject_input

        self.ctrl, self.resource, self.tasker = BlackScreen(), Resource(), Tasker()
        self.assertTrue(self.ctrl.post_connection().wait().succeeded)
        self.assertTrue(self.ctrl.set_screenshot_target_short_side(48))
        self.assertTrue(self.resource.post_bundle(PACKAGE / "resource/base").wait().succeeded)
        self.assertTrue(self.tasker.bind(self.resource, self.ctrl))
        self.addCleanup(lambda: self.assertEqual(self.ctrl.inputs, 0))

    def configure(self, nodes, callback=None):
        if callback is not None:
            self.assertTrue(self.resource.register_custom_action("history_probe", callback))
        graph = {name: {"recognition": "DirectHit", "action": "DoNothing",
                        "pre_delay": 0, "post_delay": 0, **params} for name, params in nodes.items()}
        self.assertTrue(self.resource.override_pipeline(graph))

    def configure_compounds(self):
        # PC build 130 lost the earlier ImpactDrillLabel and anonymous children
        # when later hits reused their names. Use black frames in place of OCR.
        children = [
            color(sub_name="ImpactDrillLabel"), color(),
            dict(recognition="Or", any_of=[
                color(255),
                dict(recognition="And", all_of=[color(sub_name="NestedLabel"), color()]),
            ]),
        ]
        self.configure({
            "HistoryWarmup": dict(max_hit=125, next=["HistoryWarmup", "HistoryA"]),
            "HistoryA": dict(recognition="And", all_of=children, next=["HistoryB"]),
            "HistoryB": dict(recognition="And", all_of=children, next=["HistoryPressure"]),
            "HistoryPressure": dict(max_hit=1, next=["HistoryPressure", "HistoryDone"]),
            "HistoryDone": {},
        })

    def check_children(self, parent):
        # Python reconstructs sub_results by ID and silently skips missing
        # entries. Validate it against the original tree embedded by the DLL.
        expected = parent.raw_detail
        actual = parent.best_result.sub_results
        self.assertEqual(len(actual), len(expected), f"partial sub_results for {parent.name} #{parent.reco_id}")
        ids = []
        for raw, child in zip(expected, actual):
            self.assertEqual(child.reco_id, raw["reco_id"])
            self.assertEqual(child.name, raw["name"])
            self.assertEqual(child.algorithm.value, raw["algorithm"])
            self.assertEqual(child.hit, raw.get("box") is not None)
            self.assertEqual(list(child.box) if child.hit else None, raw.get("box"))
            self.assertEqual(child.raw_detail, raw["detail"])
            ids.append(child.reco_id)
            if raw["algorithm"] in ("And", "Or"):
                ids.extend(self.check_children(child))
        return ids

    def check_compounds(self, parents):
        self.assertEqual([node.name for node in parents], ["HistoryA", "HistoryB"])
        ids = []
        for node in parents:
            self.assertTrue(node.completed and node.action.success and node.recognition.hit)
            children = self.check_children(node.recognition)
            self.assertEqual(len(children), 7)
            ids.extend([node.recognition.reco_id, *children])
        self.assertEqual(len(set(ids)), 16)
        latest = self.tasker.get_latest_node("ImpactDrillLabel")
        self.assertEqual(latest.recognition.reco_id, parents[1].recognition.raw_detail[0]["reco_id"])
        return ids

    def test_compound_children_survive_delayed_read_then_expire_with_task(self):
        self.configure_compounds()
        control = self.tasker.post_task("HistoryA").wait()
        self.assertTrue(control.succeeded)
        self.check_compounds(control.get().nodes[:2])
        job = self.tasker.post_task("HistoryA", {"HistoryPressure": {"max_hit": 1100}}).wait()
        self.assertTrue(job.succeeded)
        # First lazy read only after the long task completes, as in the live runner.
        nodes = job.get().nodes
        self.assertEqual(len(nodes), 1103)
        self.assertTrue(all(n.completed and n.action.success and n.recognition.hit for n in nodes))
        ids = self.check_compounds(nodes[:2])
        for _ in range(HISTORY - 1):
            self.assertTrue(self.tasker.post_task("HistoryDone").wait().succeeded)
        self.assertIsNone(self.tasker.get_task_detail(control.job_id))
        self.assertIsNotNone(self.tasker.get_task_detail(job.job_id))
        for key in ids:
            self.assertIsNotNone(self.tasker.get_recognition_detail(key))
        self.assertTrue(self.tasker.post_task("HistoryDone").wait().succeeded)
        self.assertIsNone(self.tasker.get_task_detail(job.job_id))
        for key in ids:
            self.assertIsNone(self.tasker.get_recognition_detail(key))

    def test_compound_reclamation_between_siblings(self):
        # 125 direct nodes write 250 records. The next 256-write collection
        # occurs while the first And is still assembling its nested results.
        self.configure_compounds()
        job = self.tasker.post_task("HistoryWarmup").wait()
        self.assertTrue(job.succeeded)
        nodes = job.get().nodes
        self.assertEqual(len(nodes), 129)
        self.check_compounds(nodes[125:127])

    def test_or_preserves_misses_before_parent_is_published(self):
        # Cross the recent-result window before the first hit completes the Or.
        self.configure({"HistoryWide": dict(recognition="Or", any_of=[color(255) for _ in range(1024)] + [color()])})
        job = self.tasker.post_task("HistoryWide").wait()
        self.assertTrue(job.succeeded)
        node, = job.get().nodes
        self.assertTrue(node.completed and node.action.success and node.recognition.hit)
        ids = self.check_children(node.recognition)
        self.assertEqual(len(set(ids)), 1025)
        results = node.recognition.best_result.sub_results
        self.assertFalse(any(r.hit for r in results[:-1]))
        self.assertTrue(results[-1].hit)

    def test_long_callback_preserves_parent_and_latest_but_releases_old_probes(self):
        from maa.custom_action import CustomAction
        from maa.pipeline import JDirectHit

        case = self

        class Stress(CustomAction):
            error = None

            def run(self, ctx, argv):
                # Propagate failures across the native callback boundary.
                try:
                    self.check_history(ctx, argv)
                except Exception as exc:
                    self.error = exc
                    return False
                return True

            def check_history(self, ctx, argv):
                frame = case.ctrl.screencap()
                cache = ctx.tasker
                anchor = cache.get_latest_node("HistoryAnchor")
                case.assertIn(anchor.node_id, argv.task_detail.node_id_list)
                self.parent = argv.reco_detail.reco_id
                self.branch = ctx.run_task("HistoryBranch").task_id
                saved = ctx.run_recognition("HistoryStandalone", frame)
                case.assertTrue(saved.hit)
                anonymous = ctx.run_recognition_direct("DirectHit", JDirectHit(), frame)
                case.assertTrue(anonymous.hit)
                self.anon_id = anonymous.reco_id
                first = ctx.run_recognition("HistoryMiss", frame)
                case.assertFalse(first.hit)
                self.old_id = first.reco_id
                self.old_node = cache.get_latest_node("HistoryMiss").node_id
                self.old_action = ctx.run_action("HistoryNoop").action_id
                for i in range(2048):
                    last = ctx.run_recognition("HistoryMiss", frame)
                    case.assertFalse(last.hit)
                    action = ctx.run_action("HistoryNoop")
                    case.assertTrue(action.success)
                    if i == 2048 - 192:
                        recent = last.reco_id, action.action_id
                case.assertFalse(cache.get_recognition_detail(recent[0]).hit)
                case.assertTrue(cache.get_action_detail(recent[1]).success)
                latest = cache.get_latest_node("HistoryMiss")
                case.assertNotEqual(latest.node_id, self.old_node)
                case.assertEqual(latest.recognition.reco_id, last.reco_id)
                case.assertFalse(latest.recognition.hit)
                case.assertTrue(cache.get_recognition_detail(self.parent).hit)
                case.assertTrue(cache.get_task_detail(argv.task_detail.task_id).nodes[0].action.success)
                case.assertTrue(cache.get_task_detail(self.branch).nodes[0].action.success)
                case.assertEqual(cache.get_latest_node("HistoryAnchor").node_id, anchor.node_id)
                case.assertTrue(cache.get_recognition_detail(anchor.recognition.reco_id).hit)
                case.assertEqual(cache.get_latest_node("HistoryStandalone").recognition.reco_id, saved.reco_id)
                self.released = cache.get_recognition_detail(self.old_id) is None

        black = dict(recognition="ColorMatch", method=4, lower=[0] * 3, upper=[0] * 3, count=1)
        stress = Stress()
        self.configure({
            "HistoryAnchor": dict(**black, roi=[10, 10, 15, 12], next=["HistoryParent"]),
            "HistoryParent": dict(action="Custom", custom_action="history_probe", next=["HistoryDone"]),
            "HistoryBranch": {},
            "HistoryStandalone": dict(**black, roi=[21, 12, 17, 8]),
            "HistoryMiss": dict(recognition="ColorMatch", method=4, lower=[255] * 3, upper=[255] * 3, count=1),
            "HistoryNoop": {},
            "HistoryDone": dict(**black, roi="HistoryStandalone"),
        }, stress)
        job = self.tasker.post_task("HistoryAnchor").wait()
        if stress.error is not None:
            raise stress.error
        self.assertTrue(job.succeeded)
        nodes = job.get().nodes
        self.assertEqual([n.name for n in nodes], ["HistoryAnchor", "HistoryParent", "HistoryDone"])
        self.assertEqual(nodes[1].recognition.reco_id, stress.parent)
        self.assertEqual(list(nodes[-1].recognition.box), [21, 12, 17, 8])
        self.assertTrue(all(n.completed and n.action.success and n.recognition.hit for n in nodes))
        with self.subTest("temporary children while parent is running"):
            self.assertTrue(stress.released, "old nested recognition survived thousands of probes")
            self.assertIsNone(self.tasker.get_node_detail(stress.old_node))
            self.assertIsNone(self.tasker.get_action_detail(stress.old_action))
            self.assertIsNone(self.tasker.get_recognition_detail(stress.anon_id))
        for _ in range(HISTORY - 1):
            self.assertTrue(self.tasker.post_task("HistoryNoop").wait().succeeded)
        self.assertTrue(self.tasker.get_task_detail(job.job_id).nodes[1].recognition.hit)
        self.assertTrue(self.tasker.get_task_detail(stress.branch).nodes[0].action.success)
        self.assertTrue(self.tasker.post_task("HistoryNoop").wait().succeeded)
        self.assertIsNone(self.tasker.get_task_detail(stress.branch))

    def test_unreferenced_misses_expire_inside_a_single_task(self):
        from maa.event_sink import EventSink

        misses = []

        class Watch(EventSink):
            def _on_raw_notification(self, handle, msg, details):
                if msg == "Node.Recognition.Failed" and details["name"].startswith("HistoryCandidate"):
                    misses.append(details["reco_id"])

        sink = Watch()
        self.assertIsNotNone(self.tasker.add_context_sink(sink))
        # The same task must keep more real nodes than the transient lookup window.
        repeats = 1100
        candidates = {f"HistoryCandidate{i}": dict(recognition="ColorMatch", method=4,
                                                  lower=[255] * 3, upper=[255] * 3, count=1)
                      for i in range(2)}
        self.configure({
            **candidates,
            "HistoryTick": dict(max_hit=repeats, next=[*candidates, "HistoryTick", "HistoryEnd"]),
            "HistoryEnd": {},
        })
        job = self.tasker.post_task("HistoryTick").wait()
        self.assertTrue(job.succeeded)
        self.assertEqual(len(misses), repeats * len(candidates))
        nodes = job.get().nodes
        self.assertEqual(len(nodes), repeats + 1)
        self.assertTrue(all(n.completed and n.recognition.hit and n.action.success for n in nodes))
        self.assertEqual(self.tasker.get_latest_node("HistoryTick").node_id, nodes[-2].node_id)
        self.assertFalse(self.tasker.get_recognition_detail(misses[-1]).hit)
        self.assertFalse(self.tasker.get_recognition_detail(misses[-320]).hit)
        self.assertIsNone(self.tasker.get_recognition_detail(misses[0]))

    def hold_action(self, *extra_gates):
        from maa.custom_action import CustomAction

        class Hold(CustomAction):
            def run(self, ctx, argv):
                ready, resume = next(gates)
                ready.set()
                return resume.wait(60)

        entered, release = Event(), Event()
        gates = iter([(entered, release), *extra_gates])
        self.configure({
            "HistoryHold": dict(action="Custom", custom_action="history_probe", next=["HistoryAfter"]),
            "HistoryAfter": {},
            "HistorySmall": {},
        }, Hold())
        self.addCleanup(release.set)
        held = self.tasker.post_task("HistoryHold")
        self.assertTrue(entered.wait(15))
        return held, release

    def test_completed_window_does_not_evict_pending_or_running_tasks(self):
        held, release = self.hold_action()
        try:
            jobs = [self.tasker.post_task("HistorySmall") for _ in range(HISTORY + 4)]
            self.assertTrue(held.running)
            self.assertTrue(all(j.pending and self.tasker.get_task_detail(j.job_id) for j in jobs))
        finally:
            release.set()
        for job in [held, *jobs]:
            self.assertTrue(job.wait().succeeded)
        for job in jobs[-HISTORY:]:
            node, = job.get().nodes
            self.assertTrue(node.completed and node.action.success and node.recognition.hit)
        self.assertEqual(self.tasker.get_latest_node("HistorySmall").node_id, node.node_id)
        self.assertIsNone(self.tasker.get_task_detail(held.job_id))
        self.assertIsNone(self.tasker.get_task_detail(jobs[-HISTORY - 1].job_id))

    def test_pending_backlog_does_not_consume_completed_status_window(self):
        # Two jobs finish while a third blocks. Cancel the backlog without executing it.
        entered, resume = Event(), Event()
        first, release = self.hold_action((entered, resume))
        try:
            second = self.tasker.post_task("HistorySmall")
            third = self.tasker.post_task("HistoryHold")
            backlog = [self.tasker.post_task("HistorySmall") for _ in range(8194)]
            self.assertTrue(first.running and second.pending)
            release.set()
            self.assertTrue(entered.wait(15))
            self.assertTrue(third.running and backlog[0].pending and backlog[-1].pending)
            self.assertTrue(self.tasker.get_task_detail(first.job_id).nodes[0].action.success)
            self.assertTrue(second.succeeded)
            self.assertTrue(first.succeeded, "pending tasks displaced a just-completed job status")
        finally:
            stop = self.tasker.post_stop()
            release.set()
            resume.set()
            self.assertTrue(stop.wait().succeeded)
        for job in (backlog[0], backlog[-1]):
            self.assertIsNone(self.tasker.get_task_detail(job.job_id))
        self.assertTrue(self.tasker.post_task("HistorySmall").wait().succeeded)

    def test_stop_then_run_again(self):
        held, release = self.hold_action()
        try:
            queued = self.tasker.post_task("HistorySmall")
            stop = self.tasker.post_stop()
        finally:
            release.set()
        self.assertTrue(stop.wait().succeeded)
        self.assertFalse(queued.succeeded)
        self.assertIsNone(self.tasker.get_latest_node("HistoryAfter"))
        self.assertIsNone(self.tasker.get_latest_node("HistorySmall"))
        clean = self.tasker.post_task("HistorySmall").wait()
        self.assertTrue(clean.succeeded)
        self.assertNotEqual(held.job_id, clean.job_id)
        first, = clean.get().nodes
        self.assertTrue(first.action.success)
        for i in range(HISTORY):
            self.assertTrue(self.tasker.post_task("HistorySmall").wait().succeeded)
            if i == 63:
                self.assertTrue(self.tasker.get_task_detail(clean.job_id).nodes[0].recognition.hit)
        self.assertIsNone(self.tasker.get_task_detail(queued.job_id), "cancelled job leaked pending history")
        self.assertIsNone(self.tasker.get_task_detail(clean.job_id))
        self.assertIsNone(self.tasker.get_node_detail(first.node_id))
        self.assertIsNone(self.tasker.get_recognition_detail(first.recognition.reco_id))
        self.assertIsNone(self.tasker.get_action_detail(first.action.action_id))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        from maa.define import LoggingLevelEnum
        from maa.library import Library
        from maa.tasker import Tasker

        if not Tasker.set_log_dir(Path.cwd()) or not Tasker.set_stdout_level(LoggingLevelEnum.Fatal):
            raise RuntimeError("Cannot isolate native logging")
        if Library.framework_libpath.resolve() != PACKAGE / "maafw/MaaFramework.dll":
            raise RuntimeError(f"Unexpected framework: {Library.framework_libpath}")
        print(f"Testing {Library.framework_libpath}", flush=True)
        unittest.main(argv=[sys.argv[0], *sys.argv[2:]], verbosity=2)
    else:
        # Release native handles before removing the scratch directory.
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", *sys.argv[1:]],
                cwd=work, timeout=180,
                env={**os.environ, "MAAFW_BINARY_PATH": str(PACKAGE / "maafw"), "MAA_RESONANCE_DEBUG": "0"},
            )
            sys.exit(result.returncode)
