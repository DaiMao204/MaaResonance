"""The latest verified raw-material counter must survive the scan/execute boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_prison_post_action import action, drive_raw, row, snapshot


def panel(text, score=.99):
    return {
        action.RAW_PROD_CLAIM_ROI: [row("可领取", 255, 302)],
        action.RAW_PROD_ACTION_ROI: [row("开始生产")],
        action.RAW_PROD_WORKERS_ROI: [row("工作名单5/15")],
        action.RAW_PROD_WAREHOUSE_ROI: [row("原料仓库容量", 730), row(text, 900, score=score)],
        action.RAW_PREDEPOSIT_BAL_ROI: [row("2456125", 125, 450)],
    }


def reward():
    return {action.PRISON_CLAIM_REWARD_ROI: [row("制作完成")]}


def replay_report(prior, outcomes, *, checkin=False):
    """Drive real execution, persistence, reload, replan and all three report formats."""
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        seed = snapshot()
        seed.prison.raw_warehouse_used, seed.prison.raw_warehouse_cap = prior
        seed.prison.finished_warehouse_used, seed.prison.finished_warehouse_cap = 77, 500
        seed.prison.work_tickets = 4321
        folder = dest / "config/planning"
        saved = folder / f"prison_state_{seed.uid}.json"
        action.save_account_snapshot_sections(
            saved, uid=seed.uid, wallet=seed.wallet.model_dump(), prison=seed.prison.model_dump(),
        )
        def apply(_, state, live, *args):
            assert live.wallet.coins == 0 and live.prison.work_tickets == 0
            # Untrusted single-frame values and unobserved balances must not be copied wholesale.
            live.prison.raw_warehouse_used, live.prison.raw_warehouse_cap = 1, 5
            live.prison.finished_warehouse_used = 888
            state.observed_raw_warehouse = outcomes.observed_raw_warehouse
            state.raw_warehouse_unverified = outcomes.raw_warehouse_unverified
            state.executed.extend(outcomes.executed)
            if checkin:
                state.roster_after_checkin = (84, 216)

        config = dict(exec_mode="execute_safe_auto", auto_scope="custom", mod_pick_raw_predeposit=True,
                      scan_subpages=False, auto_open_report=False)
        with (
            patch.object(action, "ROOT_PATH", dest),
            patch.object(action, "print", create=True),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "tap_point", side_effect=AssertionError("no device input")),
            patch.object(action, "ocr_roi", return_value=[]),
            patch.object(action, "_confirm_overview", return_value=True),
            patch.object(action, "_resolve_plan_params", return_value=config),
            patch.object(action, "_navigate_lobby_to_prison", return_value=(True, seed.uid, {}, "ok_drawer")),
            patch.object(action, "_scan_prison_grid", return_value=({"level": 60}, [], {})),
            patch.object(action, "_ensure_on_prison_overview", return_value=True),
            patch.object(action, "_exec_predeposit_raw_workshops", side_effect=apply) as stage,
            patch.object(action, "_read_exit_power", return_value=None),
            patch.object(action, "_finish_prison_scan", side_effect=lambda *a, **kw: kw["receipt"]),
            patch.object(action, "_push_complete_focus"),
            patch.object(action.PrisonDiagnosticRecorder, "export", return_value={}),
        ):
            result = action.PrisonPlanScanAction._run_scan(None, SimpleNamespace(), SimpleNamespace())
            assert result.success and stage.call_count == 1
        data = json.loads(saved.read_bytes())
        prison = data["prison"]
        assert prison["finished_warehouse_used"] == 77 and prison["finished_warehouse_cap"] == 500
        assert data["wallet"]["coins"] == seed.wallet.coins and prison["work_tickets"] == 4321
        assert not checkin or prison["prisoners_current"] == 84
        json_report = json.loads(next(folder.glob("latest_report_*.json")).read_bytes())
        receipt = json_report["run_receipt"]
        assert receipt["coins_after"] is None and receipt["tickets_after"] is None
        text = [" ".join(json_report["prison"]["warehouse_advice"])]
        text.extend(next(folder.glob("latest_report_*." + ext)).read_text("utf8") for ext in ("html", "md"))
        return (prison["raw_warehouse_used"], prison["raw_warehouse_cap"]), receipt, text


class WarehouseReceiptTests(unittest.TestCase):
    def test_two_fresh_readings_persist_without_any_unrelated_spend(self):
        for prior, after in (((5957, 6000), (5994, 6000)), ((5263, 8500), (5410, 8500))):
            pre, post = panel("%d/%d" % prior), panel("%d/%d" % after)
            state, _, taps, _ = drive_raw([{}, pre, reward(), post, post, post])
            self.assertEqual(state.observed_raw_warehouse, after)
            self.assertFalse(state.raw_warehouse_unverified)
            self.assertEqual(sum("RawPanelClaimIcon" in name for name in taps), 1)
            for checkin in (False, True):
                saved, receipt, text = replay_report(prior, state, checkin=checkin)
                self.assertEqual(saved, after)
                self.assertEqual(receipt["observed_raw_warehouse"], list(after))
                for view in text:
                    self.assertIn("原料仓 %d/%d" % after, view)
                    self.assertIn("最近一次生产页复核", view)
                    self.assertNotIn("原料仓 %d/%d" % prior, view)

    def test_no_projection_of_impossible_weak_or_conflicting_frames(self):
        before, post = panel("5957/6000"), panel("5994/6000")
        conflict = panel("5994/6000")
        conflict[action.RAW_PROD_WAREHOUSE_ROI].append(row("5993/6000"))
        for damaged in [panel("6001/6000"), panel("595/6000"), panel("1/5"),
                        panel("5994/6000", .45), panel(""), conflict]:
            state, _, _, _ = drive_raw([{}, before, reward(), post, damaged, damaged])
            self.assertIsNone(state.observed_raw_warehouse)
            self.assertTrue(state.raw_warehouse_unverified)
        saved, receipt, text = replay_report((5957, 6000), state)
        self.assertEqual(saved, (5957, 6000))
        self.assertIsNone(receipt["observed_raw_warehouse"])
        for view in text:
            self.assertIn("操作前扫描或历史记录", view)

    def test_later_claim_or_cancel_does_not_promote_an_uncertain_counter(self):
        before, first = panel("5957/6000"), panel("5994/6000")
        newer, conflict = panel("5998/6000"), panel("5999/6000")
        modal = {action.PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: [row("取消"), row("确认")]}
        for cancelled in (False, True):
            for scenario, frames in (("conflict", [newer, conflict]), ("obstructed", [modal] * 6),
                                     ("cancel_stuck", []), ("verified", [newer, newer])):
                if scenario == "cancel_stuck" and not cancelled:
                    continue
                with self.subTest(cancelled=cancelled, scenario=scenario):
                    state, _, _, _ = drive_raw([{}, before, reward(), first, first, first])
                    self.assertEqual(state.observed_raw_warehouse, (5994, 6000))
                    sequence = [{}, first] + ([modal] if cancelled else [reward(), newer]) + frames
                    with (
                        patch.object(action, "_ExecState", return_value=state),
                        patch.object(action, "_dismiss_warehouse_overflow_modal_if_present",
                                     return_value=(True, None if scenario == "cancel_stuck" else first)) as dismiss,
                    ):
                        _, _, taps, _ = drive_raw(sequence, bid="raw_plant")
                    self.assertEqual(dismiss.call_count, int(cancelled))
                    self.assertEqual(sum("RawPanelClaimIcon" in name for name in taps), 1)
                    self.assertFalse(any("TapPreBtn" in name for name in taps))
                    verified = scenario == "verified"
                    saved, receipt, text = replay_report((5957, 6000), state, checkin=True)
                    self.assertEqual(saved, (5998 if verified else 5994, 6000))
                    self.assertEqual(receipt["raw_warehouse_unverified"], not verified)
                    for view in text:
                        self.assertIn("原料仓 %d/%d" % saved, view)
                        self.assertEqual("原料仓当前数量未核实" in view, not verified)
                        self.assertEqual("最近一次生产页复核" in view, verified)
                        self.assertNotIn("原料仓 5999/", view)
