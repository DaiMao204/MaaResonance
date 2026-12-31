"""Replay sanitized native detections and line reads. Frame pixels and counterexamples are simulated."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from agent.utils.mall_nav import read_drawer_uid


SAMPLE = json.loads((Path(__file__).parent / "fixtures/numeric_ocr/account_uid.json").read_text(encoding="utf-8"))
UID = SAMPLE["drawer"][1]["text"]


def detail(entries, filtered=None):
    filtered = entries if filtered is None else filtered
    return SimpleNamespace(all_results=entries, filtered_results=filtered, hit=bool(filtered),
                           best_result=entries[0] if entries else None)


def line(text, score=.99):
    return {"text": text, "score": score, "box": [106, 11, 133, 23]}


class DrawerUidEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=Mock())
        self.raw = SAMPLE["drawer"]
        self.filtered = [self.raw[i] for i in SAMPLE["drawer_filtered_indices"]]

    def read(self, *responses):
        self.context.run_recognition.reset_mock()
        self.context.run_recognition.side_effect = responses
        return read_drawer_uid(self.context, "Test", self.frame)

    def test_native_pc_and_adb_baselines_and_injected_neighbor(self):
        for replay in SAMPLE["replays"]:
            with self.subTest(device=replay["device"]):
                self.assertEqual(self.read(detail(replay["original"])), UID)
                self.assertEqual(self.context.run_recognition.call_count, 1)
                mixed = detail(self.raw[::-1], self.filtered)
                self.assertEqual(self.read(mixed, detail([replay["line"]])), UID)
                self.assertEqual(self.context.run_recognition.call_count, 2)

    def test_pc_weak_neighbor_requires_whole_line_including_possible_last_digit(self):
        first = detail(self.raw, self.filtered)
        self.assertEqual(self.read(first, detail([line("UID:" + UID)])), UID)
        self.assertEqual(self.context.run_recognition.call_count, 2)
        name, image, override = self.context.run_recognition.call_args.args
        self.assertIs(image, self.frame)
        self.assertTrue(override[name]["only_rec"])
        x, y, w, h = override[name]["roi"]
        for record in self.raw:
            left, top, width, height = record["box"]
            self.assertTrue(x <= left and y <= top and x + w >= left + width and y + h >= top + height)

    def test_no_acceptance_on_unconfirmed_weak_tail_or_changed_number(self):
        self.assertEqual(self.read(detail(self.raw, self.filtered), detail([line("UID:" + UID)], [])), "")
        for result in ([], [line(UID)], [line("UID:" + UID + "7")], [line("UID:9999999999")],
                       [line("UID:" + UID, .6)], [line("UID:" + UID), line("7")],
                       [dict(line("UID:" + UID), box=[108, 13, 111, 19])]):
            with self.subTest(result=result):
                self.assertEqual(self.read(detail(self.raw, self.filtered), detail(result)), "")

    def test_real_fragments_and_conflicting_numbers_are_not_repaired(self):
        label, number, tail = self.raw
        for records in (
            [label, number, dict(tail, score=.99)],
            [label, number, dict(tail, text="7890")],
            [label, number, dict(tail, text="2345678901")],
            [label, number, dict(number, text="0987654321")],
            [dict(line("UID:" + UID), box=[110, 15, 109, 15]),
             dict(line("0987654321"), box=[110, 15, 109, 15])],
            [label, dict(number, score=.2)],
            [label, dict(number, score=None)],
        ):
            with self.subTest(records=records):
                self.assertEqual(self.read(detail(records)), "")
                self.assertEqual(self.context.run_recognition.call_count, 1)

    def test_clean_drawer_stays_single_pass_and_stop_cancels_recheck(self):
        self.assertEqual(self.read(detail(SAMPLE["mumu_drawer"])), UID)
        self.assertEqual(self.context.run_recognition.call_count, 1)
        self.assertEqual(self.read(detail(self.filtered)), UID)
        self.assertEqual(self.context.run_recognition.call_count, 1)
        self.context.run_recognition.reset_mock()

        def stop(*_args):
            self.context.tasker.stopping = True
            return detail(self.raw, self.filtered)

        self.context.run_recognition.side_effect = stop
        self.assertEqual(read_drawer_uid(self.context, "Stop", self.frame), "")
        self.assertEqual(self.context.run_recognition.call_count, 1)
        self.assertEqual(read_drawer_uid(self.context, "Stopped", self.frame), "")
        self.assertEqual(self.context.run_recognition.call_count, 1)
