"""Delayed receipts and full-screen worker selection on PC / MuMu."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.planning import PrisonSnapshot
from tests.test_prison_auto_guards import production_receipt
from tests.test_prison_raw_warehouse import action, drive_raw, row, panel, reward, replay_report


class ChangingPanel(dict):
    def tobytes(self):
        return str(id(self)).encode()


class ProductionReceipts(unittest.TestCase):
    def test_late_reward_exit_only_and_two_unobstructed_panels(self):
        for old, new, cap, title in ((5410, 5464, 8500, "製作完成"), (5957, 5994, 6000, "制作完成")):
            before = panel(f"{old}/{cap}")
            after = panel(f"原料仓库容量{new}/{cap}")
            late = {action.PRISON_CLAIM_REWARD_ROI: [row(title, 675, 209)],
                    action.PRISON_TOOLTIP_EXIT_ROI: [row("触碰空白区域退出", 656, 682)]}
            state, snap, taps, _ = drive_raw([{}, before, before, before, before, late, late, after, {}, after, after])
            self.assertEqual([e.action_type for e in state.executed], ["raw_claim"])
            self.assertEqual(sum("ClaimDismiss" in t for t in taps), 1)
            self.assertFalse(any("ClaimBadge" in t or "Confirm" in t for t in taps))
            self.assertEqual(snap.prison.raw_warehouse_used, new)
            self.assertEqual(replay_report((old, cap), state)[0], (new, cap))
            for invalid in (panel("原料仓库容量9999/8500"), panel(f"原料仓库容量{new}/{cap}", .4),
                            panel(f"其他{new}/{cap}"), before, {}, late):
                outcome, _, inputs, _ = drive_raw([{}, before, before, late, late] + [invalid] * 6, start=True)
                self.assertFalse(outcome.executed)
                self.assertIsNone(outcome.observed_raw_warehouse)
                self.assertFalse(any("TapPreBtn" in t or "RawSelPrisoner" in t or "Confirm" in t for t in inputs))
            for text in ("确认", "取消", "购买", "即将达到上限", "丢失", "消耗"):
                overlay = {**late, action.PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: [row(text)]}
                outcome, _, inputs, _ = drive_raw([{}, before, before, overlay, late, late, after, after, after])
                self.assertFalse(outcome.executed)
                self.assertFalse(any("Dismiss" in t or "Badge" in t for t in inputs))

    def test_only_fresh_same_offer_and_space_permit_one_retry(self):
        def make(text):
            f = ChangingPanel(panel("5410/8500"))
            f[action.RAW_PROD_CLAIM_ROI].append(row(text, 255, 350))
            f[(320, 8, 405, 68)] = [row("缝纫工具原料车间Lv10")]
            return f

        before = make("39+15")
        post = panel("5464/8500")
        for changed in (before, make("39+12"), make(""), make("3900+15")):
            state, _, taps, _ = drive_raw([{}, before, before] + [changed] * 6, bid="raw_sewing")
            self.assertFalse(state.executed)
            self.assertFalse(any("Badge" in x for x in taps))
        state, _, taps, _ = drive_raw([{}, before, before] + [make("39+15") for _ in range(4)]
                                     + [reward(), post, post, post], bid="raw_sewing")
        self.assertEqual(sum("ClaimBadge" in t for t in taps), 1)
        self.assertEqual([e.action_type for e in state.executed], ["raw_claim"])
        self.assertEqual(state.observed_raw_warehouse, (5464, 8500))
        full = panel("8500/8500")
        _, _, taps, _ = drive_raw([{}, full], start=True)
        self.assertFalse(any("Claim" in t or "TapPreBtn" in t or "Start" in t for t in taps))

    def test_no_cross_frame_or_truncated_authorization(self):
        for number in (1, 2, 3):
            label = f"{number}号生产车间"
            good = production_receipt(label, "8/18")
            self.assertEqual(action._selected_production_workers(good, label), 8)
            for bad in (good[1:], good[:-1], good[-1:], good[:-2] + good[-1:],
                        good + [row("一键全选")], good + [row("0/18", 1024, 494)],
                        good + [row("确认")], good + [row("2号生产车间")]):
                self.assertIsNone(action._selected_production_workers(bad, label))
            for i, text in ((-2, "8"), (-2, "0/18"), (-2, "19/18"), (-2, ""), (-1, "键取消"),
                            (2, "8500/8500"), (2, "8501/8500"), (2, "0")):
                bad = list(good)
                bad[i] = dict(bad[i], text=text)
                self.assertIsNone(action._selected_production_workers(bad, label))

    def test_actual_workflow_one_confirmation_and_positive_start_proof(self):
        label = "1号生产车间"
        selected = production_receipt(label, "8/18")
        started = production_receipt("ProdAfterChk" + label)
        for after, ok in ((started, True), ([], False), (selected, False),
                          (started + [row("确定")], False), (started[1:], False)):
            state = action._ExecState(0, 0, 0, 0, enabled_modules=frozenset({"ws_start_prod"}), workshop_indices=(1,))
            snap = SimpleNamespace(prison=PrisonSnapshot(prisoners_current=13, production_workshop_count=1))
            plan = SimpleNamespace(do_actions=[SimpleNamespace(allowed=True, action_type="produce_good", target="牛仔布")])
            taps = []
            def read(ctx, img, name, roi, **kw):
                if "WsInterior" in name:
                    return [row("生产", 1229, 671)]
                if "ProdSel_" in name:
                    return [row("一键全选", 1184, 560)]
                if "ProdSelRe_" in name:
                    return selected
                if "ProdCards_" in name:
                    return [row("牛仔布织造法", 195, 665)]
                if "ReadyPanel" in name or "DurChk" in name:
                    return [row("确定", 1180, 672), row("100/80", 900, 580)]
                return after if "ProdAfterChk" in name else []

            with (
                patch.object(action, "_pan_and_find_room", return_value=((900, 230), "ok")),
                patch.object(action, "_back_to_prison_overview", return_value=True),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "safe_screencap", return_value=np.zeros((720, 1280, 3), np.uint8)),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "swipe_points", side_effect=AssertionError("no second attempt")),
                patch.object(action, "tap_point", side_effect=lambda c, n, p: taps.append(n) or True),
            ):
                action._exec_start_workshop_production(None, state, snap, plan, "Test_")
            self.assertEqual(sum("ConfirmProd" in t for t in taps), 1)
            self.assertEqual(bool(state.executed), ok)
            if not ok:
                self.assertIn("未核实车间开工", state.skipped[-1].detail)
