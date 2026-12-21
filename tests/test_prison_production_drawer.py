"""Production drawer replay with PC #66 and counterexamples for unsafe retries."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.planning import PrisonSnapshot
from maa_resonance.logic.planning.prison_auto_guards import confirmed_empty_picker
from tests.test_prison_auto_guards import _real_maa_agent_env


def entry(text, box, score=.99):
    return dict(text=text, box=box, score=score)


# PC run, third workshop. Only the relevant regions of the OCR output are kept.
TITLE = entry("请先选择生产人员和配方", [926, 623, 186, 22], .993)
LEFT = entry("请先上阵囚犯", [46, 156, 88, 18], .974)
RIGHT = entry("请先上阵囚犯", [248, 156, 88, 18], .993)
CLIPPED = [entry("✔", [1142, 490, 13, 12], .536), entry("键取消", [1173, 482, 60, 24], .999)]
PROMPT = entry("选择生产人员和配方", [960, 621, 152, 25], .973)
PRODUCE = entry("生产", [1203, 669, 48, 28])


class ProductionDrawerTest(unittest.TestCase):
    def replay(self, rows, *, prisoners=0, retry=(PROMPT,), stop_on_retry=False, initial_miss=False):
        with _real_maa_agent_env() as installed:
            if not installed:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            state = ppa._ExecState(0, 0, 0, 0, enabled_modules=frozenset({"ws_start_prod"}), workshop_indices=(3,))
            snapshot = SimpleNamespace(prison=PrisonSnapshot(prisoners_current=prisoners, production_workshop_count=1))
            plan = SimpleNamespace(do_actions=[SimpleNamespace(allowed=True, action_type="produce_good", target="法兰绒")])
            frame = np.zeros((720, 1280, 3), np.uint8)
            stopping = False
            taps, checks = [], []

            def ocr(ctx, image, name, roi, *, include_score=False):
                nonlocal stopping
                checks.append(name)
                if "WsInterior" in name:
                    return [PRODUCE]
                if "ProdSel_" in name:
                    if initial_miss and not any("TapProdRetry_" in n for n, _ in taps):
                        return []
                    return CLIPPED
                if "ProdEmpty_" in name:
                    self.assertTrue(include_score)
                    self.assertIs(image, frame)
                    return rows
                if "ProdRetryChk_" in name:
                    stopping = stop_on_retry
                    return list(retry)
                return []

            with (
                patch.object(ppa, "_pan_and_find_room", return_value=((900, 230), "ok")),
                patch.object(ppa, "_back_to_prison_overview", return_value=True),
                patch.object(ppa, "is_stopping", side_effect=lambda _: stopping),
                patch.object(ppa, "sleep_with_stop", return_value=True),
                patch.object(ppa, "safe_screencap", return_value=frame),
                patch.object(ppa, "ocr_roi", side_effect=ocr),
                patch.object(ppa, "tap_point", side_effect=lambda ctx, n, p: taps.append((n, p)) or True),
            ):
                ppa._exec_start_workshop_production(object(), state, snapshot, plan, "PC_")
        self.assertFalse(state.executed)
        self.assertTrue(all("TapWs_" in n or "TapProd_" in n or "TapProdRetry_" in n for n, _ in taps))
        return [e.detail for e in state.skipped], [p for n, p in taps if "TapProdRetry_" in n], checks

    def test_empty_drawer_returns_without_reopening_or_touching_cancel(self):
        notes, retries, checks = self.replay([LEFT, RIGHT, TITLE])
        self.assertIn("请先上阵囚犯", notes[0])
        self.assertFalse(retries)
        self.assertEqual(sum("ProdSel_" in name for name in checks), 1)

    def test_pc_13_people_in_raw_workshop_but_all_18_production_slots_empty(self):
        # #89 PC，13 人已在缝纫工具原料车间。工位为空不能归因于在监总人数为零。
        slots = [entry("请先上阵囚犯", [x, y, 86, 18])
                 for x in (46, 249, 449, 649, 850, 1050) for y in (156, 277, 397)]
        rows = [TITLE, entry("已选中人数", [825, 487, 116, 18]), entry("0/18", [1010, 485, 42, 20])]
        notes, retries, checks = self.replay(rows + slots, prisoners=13)
        self.assertIn("18 个工位均未配员", notes[0])
        self.assertNotIn("在监人数为 0", notes[0])
        self.assertFalse(retries)
        self.assertEqual(sum("ProdSel_" in name for name in checks), 1)
        for partial in (rows + slots[:-1] + slots[:1], rows[:-1] + slots,
                        rows + [dict(rows[-1], text="1/18")] + slots):
            notes, _, _ = self.replay(partial, prisoners=13)
            self.assertNotIn("均未配员", notes[0])

    def test_pc_mumu_filtered_selection_requires_explicit_zero_and_cancel(self):
        for text, capacity in (("🍲一键取消", 15), ("√ 一键取消", 18)):
            button = [entry(text, [870, 654, 126, 35])]
            count = [entry(f"车间囚犯数量0/{capacity}", [120, 676, 221, 22])]
            self.assertTrue(confirmed_empty_picker(button, count, capacity))
            self.assertFalse(confirmed_empty_picker(button, [], capacity))
            self.assertFalse(confirmed_empty_picker(button, count, 6))
            self.assertFalse(confirmed_empty_picker(button, [dict(count[0], text="车间囚犯数量1/15")], capacity))
            self.assertFalse(confirmed_empty_picker([dict(button[0], text="一键选中")], count, capacity))

    def test_incomplete_evidence_never_authorizes_retry_or_empty_classification(self):
        for rows, prisoners in (
            ([], 0), ([LEFT, RIGHT], 0), ([TITLE, LEFT, LEFT], 0),
            ([TITLE, LEFT, dict(RIGHT, score=.49)], 0), ([TITLE, LEFT, RIGHT], 1),
        ):
            with self.subTest(rows=rows, prisoners=prisoners):
                notes, retries, _ = self.replay(rows, prisoners=prisoners, retry=[PROMPT, PRODUCE])
                self.assertFalse(retries)
                self.assertNotIn("请先上阵囚犯", notes[0])

    def test_only_retry_real_relocated_entry_and_respect_stop(self):
        moved = entry("生产", [1103, 669, 48, 28])
        for retry, stop, expected in (
            ([moved], False, [(1127, 635)]), ([moved], True, []), ([moved, PRODUCE], False, []),
        ):
            with self.subTest(retry=retry, stop=stop):
                _, retries, _ = self.replay([TITLE, LEFT, RIGHT], initial_miss=True,
                                            retry=retry, stop_on_retry=stop)
                self.assertEqual(retries, expected)
