"""Exercise the real warrant action with controller OCR responses and no native clicks."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import re
import unittest

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import security_agency_action as agency


ROOT = Path(__file__).resolve().parents[1]


def row(text, x, y, w=44, h=22, score=.99):
    return dict(text=text, box=[x, y, w, h], score=score)


def panel(offset=0, qty="1/5", owned="9805"):
    return [row("最少", 365 + offset, 365), row("最多", 871 + offset, 365),
            row("每消耗1张逮捕令将有概率捕捉1名囚犯", 511 + offset, 440, 291, 20),
            row(qty, 616 + offset, 351), row(owned, 650 + offset, 292)]


VICTORY = [row("作战胜利", 82, 423, 218, 60), row("作战数据", 1022, 653, 78)]


def run_frames(frames, mode="auto_one", *, box=(1095, 350, 86, 33), stop_on=None, fail_click=None):
    it = iter(frames)
    ctx = NS(tasker=NS(stopping=False))
    arg = NS(node_name="SecurityAgencySettleArrest", reco_detail=NS(box=box),
             task_detail=NS(task_id=9899), custom_action_param={"arrest_mode": mode})
    taps, reads = [], []

    def read(name, image, node):
        reads.append(name)
        if len(reads) == stop_on:
            ctx.tasker.stopping = True
        if isinstance(image, dict):
            return NS(all_results=image.get(tuple(node[name]["roi"]), []))
        x, y, w, h = node[name]["roi"]
        return NS(all_results=[r for r in image for a, b, c, d in [r["box"]]
                               if x <= a + c / 2 < x + w and y <= b + d / 2 < y + h])

    def tap(context, name, point):
        taps.append((name.removeprefix(arg.node_name), point))
        return not context.tasker.stopping and fail_click != taps[-1][0]

    ctx.run_recognition = read
    with (
        patch.dict(agency._BOUNTY_STATE_BY_TASK, clear=True),
        patch.object(agency, "safe_screencap", side_effect=lambda c: next(it, [])),
        patch.object(agency, "sleep_with_stop", side_effect=lambda c, _: not c.tasker.stopping),
        patch.object(agency, "_tap_point", side_effect=tap),
    ):
        state = agency._bounty_state(ctx, arg)
        state.update(pending_target=("曼德矿场", "再续前缘"))
        receipt = agency.SecurityAgencyRecordBountySettlementAction()
        assert receipt.run(ctx, arg)
        action = agency.SecurityAgencySettleArrestAction()
        ok = action.run(ctx, arg)
        if ok:
            assert receipt.run(ctx, arg)
        before = len(taps)
        if mode != "skip" and state["arrest_tried"]:
            assert not action.run(ctx, arg)
        assert len(taps) == before and state["completed_runs"] == 1 and state["pending_target"] is None
        return ok, taps, reads


class ArrestActionTests(unittest.TestCase):
    def test_delayed_panel_after_victory_consumes_one_at_most(self):
        for offset in (0, 4):
            choice = panel(offset)
            story = [row("点击此处跳过动画", 595, 645, 107)]
            result = [row("成功逮捕1名囚犯！", 497, 62, 277), row("触碰空白区域退出", 603, 674, 107)]
            ok, taps, reads = run_frames([[], VICTORY, choice, choice + VICTORY, story, story, result, result, [], VICTORY])
            self.assertTrue(ok)
            self.assertEqual([t[0] for t in taps], ["TapArrest", "Confirm", "DismissAnimation", "DismissResult"])
            self.assertEqual(len(reads), 11)
            self.assertEqual(taps[1][1], agency.SECURITY_ARREST_CONFIRM_POINT)
            self.assertFalse(any(t[1] == (1177, 610) for t in taps))

    def test_max_rechecks_count_and_inventory_without_ever_retrying_submission(self):
        for offset in (0, 4):
            before = panel(offset)
            after = panel(offset, "5/5")
            ok, taps, _ = run_frames([before, before, [], after, VICTORY], "auto_max")
            self.assertTrue(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant", "Confirm"])
            for bad in (before, panel(offset, "4/5"), panel(offset, "5/5", "9804"),
                        panel(offset, "6/6"), panel(offset, "6/5"), []):
                ok, taps, _ = run_frames([before] + [bad] * 8, "auto_max")
                self.assertFalse(ok)
                self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant"])
            ok, taps, _ = run_frames([panel(offset, owned="2"), panel(offset, "2/5", "2"), VICTORY], "auto_max")
            self.assertTrue(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant", "Confirm"])

    def test_unknown_or_conflicting_evidence_never_spends(self):
        choice = panel()
        for bad in ([], choice[:-1], choice[:3] + [choice[-1]], choice[2:], panel(qty="5/5"),
                    panel(owned="98O5"), choice + [row("3/5", 615, 352, score=.2)],
                    choice + [row("9", 629, 294, score=.14)], choice[:-1] + [dict(choice[-1], score=None)]):
            ok, taps, _ = run_frames([bad] * 8)
            self.assertFalse(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest"])
        ok, taps, _ = run_frames([choice], stop_on=1)
        self.assertFalse(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest"])
        ok, taps, _ = run_frames([choice, VICTORY], fail_click="Confirm")
        self.assertFalse(ok)
        self.assertEqual(len(taps), 2)

    def test_local_amount_cannot_replace_conflicting_warrant_counts(self):
        # Simulated same-frame OCR. A crop can omit one of two overlapping readings.
        before = panel(qty="1/4", owned="158")
        for mode, initial, local, expected in (
            ("auto_one", [], "1/4", ["TapArrest"]),
            ("auto_max", [], "4/4", ["TapArrest"]),
            ("auto_max", [before], "4/4", ["TapArrest", "MaxWarrant"]),
        ):
            for extra in ("1/4", "3"):
                with self.subTest(mode=mode, after_max=bool(initial), extra=extra):
                    wide = panel(qty="4/4", owned="158") + [row(extra, 615, 352)]
                    crop = [row(local, 621, 355, 39, 18)]
                    frame = {agency.SECURITY_ARREST_PANEL_ROI: wide, agency.SECURITY_ARREST_AMOUNT_ROI: crop}
                    ok, taps, reads = run_frames([*initial, frame, VICTORY], mode)
                    self.assertEqual([name for name, _ in taps], expected)
                    self.assertFalse(ok)
                    self.assertFalse(any("Amount" in name for name in reads))
                    self.assertIsNone(agency.parse_arrest_panel(wide, amount_entries=crop).quantity)

    def test_warrant_amount_recovery_needs_consistent_evidence_on_one_frame(self):
        choice = panel(qty="1/4")
        crop = [choice[3]]
        missing = choice[:3] + choice[4:]
        local = {agency.SECURITY_ARREST_PANEL_ROI: missing, agency.SECURITY_ARREST_AMOUNT_ROI: crop}
        conflict = {agency.SECURITY_ARREST_PANEL_ROI: choice + [row("4/4", 615, 352)],
                    agency.SECURITY_ARREST_AMOUNT_ROI: crop}
        ok, taps, reads = run_frames([conflict, local, VICTORY])
        self.assertTrue(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest", "Confirm"])
        self.assertEqual([r for r in reads if "Amount" in r], ["SecurityAgencySettleArrestAmount1"])
        for bad in ([row("5/4", 616, 351)], [row("4/4", 616, 351, score=.3)],
                    [row("4I4", 616, 351, score=.3)],
                    [row("1", 622, 360, score=.3), row("/5", 638, 356)]):
            with self.subTest(bad=bad):
                frame = {**local, agency.SECURITY_ARREST_PANEL_ROI: missing + bad}
                ok, taps, _ = run_frames([frame, VICTORY])
                self.assertFalse(ok)
                self.assertEqual([name for name, _ in taps], ["TapArrest"])
        for mode in ("auto_one", "auto_max"):
            ok, taps, _ = run_frames([local, VICTORY], mode, stop_on=2)
            self.assertFalse(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest"])

    def test_result_to_hub_can_span_slow_loading_without_more_input(self):
        result = [row("成功逮捕10名囚犯！", 497, 62, 277)]
        animation = [row("点击此处跳过动画", 595, 645, 107)]
        loading = [row("89%", 328, 290), row("充电已完成，请勿切断电源", 479, 620)]
        blocked = panel() + [row("监狱已满", 550, 335)] + VICTORY
        hub = [row("城市悬赏任务", 482, 92, 160)]
        trace = [panel(qty="1/17"), panel(qty="17/17"), animation, result] + [loading] * 12
        for tail, expected in (([hub], True), ([VICTORY], True), ([None, hub], False),
                               ([blocked] * 50, False), ([animation] * 50, False),
                               ([loading] * 50 + [hub], False)):
            ok, taps, reads = run_frames(trace + tail, mode="auto_max")
            self.assertEqual(ok, expected)
            self.assertEqual([name for name, _ in taps],
                             ["TapArrest", "MaxWarrant", "Confirm", "DismissAnimation", "DismissResult"])
            self.assertLessEqual(len(reads), 54)
        self.assertFalse(run_frames(trace + [hub], mode="auto_max", stop_on=14)[0])

    def test_zero_full_and_skip_do_not_consume_warrants(self):
        for reason in (panel(owned="0"), panel() + [row("监狱已满", 550, 335)]):
            ok, taps, _ = run_frames([reason, reason + VICTORY, VICTORY])
            self.assertTrue(ok)
            self.assertEqual([t[0] for t in taps], ["TapArrest", "CancelZero"])
            ok, taps, _ = run_frames([reason] * 11)
            self.assertFalse(ok)
            self.assertEqual(len(taps), 2)
        self.assertEqual(run_frames([], mode="skip"), (True, [], []))

    def test_modal_or_lost_frame_cannot_pass_next_even_over_a_victory(self):
        for residue in (panel(), [row("最多", 870, 368)], [row("1/", 614, 352), row("5", 659, 352)],
                        [row("取消", 286, 533), row("确认", 932, 533)]):
            ok, taps, _ = run_frames([panel()] + [residue + VICTORY] * 10)
            self.assertFalse(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest", "Confirm"])
        ok, taps, _ = run_frames([panel(), None])
        self.assertFalse(ok)
        self.assertEqual(len(taps), 2)

    def test_confirmation_text_and_victory_recheck_use_one_matching_frame(self):
        choice = panel()
        split = {agency.SECURITY_ARREST_PANEL_ROI: choice[:2] + choice[3:],
                 agency.SECURITY_ARREST_MODAL_TEXT_ROI: choice[2:3]}
        dim_victory = {(40, 40, 1200, 665): VICTORY, agency.SECURITY_ARREST_PANEL_ROI: choice}
        for final, expected in (([dim_victory] * 10, False), ([dim_victory, VICTORY], True)):
            ok, taps, _ = run_frames([split, *final])
            self.assertEqual(ok, expected)
            self.assertEqual([name for name, _ in taps], ["TapArrest", "Confirm"])

    def test_residual_warrant_selector_precedes_all_settlement_clicks(self):
        data = json.loads((ROOT / "assets/resource/base/pipeline/combat/security_agency.json").read_text("utf8"))
        nodes = data["SecurityAgencyLoop"]["next"]
        stop = "SecurityAgencyArrestPanelStop"
        for name in ("SecurityAgencyBountyVictoryEvidence", "SecurityAgencySettleArrest", "SecurityAgencySettleNextTemplate",
                     "SecurityAgencySettleNextOcr", "SecurityAgencySettleMission", "SecurityAgencySettleVictoryTap"):
            self.assertLess(nodes.index(stop), nodes.index(name))
        self.assertTrue(any(re.search(pattern, panel()[2]["text"]) for pattern in data[stop]["expected"]))
        self.assertEqual(data[stop]["custom_action"], "combat_task_failed")
        self.assertFalse(data[stop].get("on_error"))
        self.assertFalse(data["SecurityAgencySettleArrest"].get("on_error"))

    def test_max_panel_tolerates_single_char_warrant_typo_and_reads_local_amount_roi(self):
        # Real 2026-12-25 PC Win32 log:
        # 1) MaxPanel0 had valid split '4' + '/4' and '158', but OCR read '逮捕令' as '速捕令'.
        before = [
            row("最少", 365, 366, 42, 24, score=.9999),
            row("1/4", 621, 355, 39, 18, score=.9952),
            row("158", 666, 295, 31, 16, score=.9994),
            row("最多", 871, 366, 42, 24, score=.9999),
            row("每消耗1张逮捕令将有概率捕捉1名囚犯", 515, 447, 284, 17, score=.9684),
        ]
        max_typo_frame = [
            row("最少", 365, 366, 42, 24, score=.9999),
            row("4", 621, 358, 16, 12, score=.9966),
            row("/4", 636, 356, 26, 16, score=.9611),
            row("158", 667, 295, 30, 16, score=.9993),
            row("最多", 872, 367, 41, 23, score=.9998),
            row("每消耗1张速捕令将有概率捕捉1名囚犯", 513, 443, 286, 19, score=.9723),
        ]
        ok, taps, _ = run_frames([before, max_typo_frame, VICTORY], "auto_max")
        self.assertTrue(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant", "Confirm"])

        # Counter-example: unrelated description missing '捕捉'/'囚犯' must stay rejected.
        unrelated_frame = [
            row("最少", 365, 366, 42, 24, score=.9999),
            row("4/4", 621, 355, 39, 18, score=.9952),
            row("158", 667, 295, 30, 16, score=.9993),
            row("最多", 872, 367, 41, 23, score=.9998),
            row("每消耗1张速捕令兑换道具", 513, 443, 286, 19, score=.9723),
        ]
        ok, taps, _ = run_frames([before] + [unrelated_frame] * 8, "auto_max")
        self.assertFalse(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant"])

        # 2) MaxPanel1..7 had degraded wide-crop numerator ('1' score=0.3896),
        #    while same-frame local SECURITY_ARREST_AMOUNT_ROI cleanly reads '4/4'.
        weak_wide_panel = [
            row("最少", 365, 366, 42, 24, score=.9999),
            row("1", 622, 360, 10, 8, score=.3896),
            row("/4", 638, 356, 23, 15, score=.9336),
            row("158", 667, 295, 30, 16, score=.9993),
            row("最多", 871, 366, 42, 24, score=.9998),
            row("每消耗1张逮捕令将有概率捕捉1名囚犯", 515, 447, 284, 17, score=.9946),
        ]
        recovered_frame = {
            agency.SECURITY_ARREST_PANEL_ROI: weak_wide_panel,
            agency.SECURITY_ARREST_AMOUNT_ROI: [row("4/4", 621, 355, 39, 18, score=.995)],
        }
        ok, taps, _ = run_frames([before, recovered_frame, VICTORY], "auto_max")
        self.assertTrue(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant", "Confirm"])

        # Counter-example: if local amount ROI still reads wrong count or weak score, never confirm.
        for bad_local in (
            [row("1/4", 621, 355, 39, 18, score=.995)],
            [row("4", 622, 360, 10, 8, score=.40), row("/4", 638, 356, 23, 15, score=.93)],
            [],
        ):
            bad_frame = {
                agency.SECURITY_ARREST_PANEL_ROI: weak_wide_panel,
                agency.SECURITY_ARREST_AMOUNT_ROI: bad_local,
            }
            ok, taps, _ = run_frames([before] + [bad_frame] * 8, "auto_max")
            self.assertFalse(ok)
            self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant"])
