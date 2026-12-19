"""#69 未提交预览、#89 双端成功单和名册变动，均取自 1280×720 OCR。"""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from maa_resonance.logic.planning.prison_auto_guards import parse_prisoner_checkin_receipt
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import prison_plan_action as action


def row(text, x, y, w, h, score=.99):
    return dict(text=text, box=[x, y, w, h], score=score)


PC = [
    row("成功办理13名囚犯入狱！", 374, 55, 354, 36, .96),
    row("刑期5天", 864, 136, 137, 53),
    row("编号：002875", 882, 199, 118, 24),
]
MUMU = [
    row("成功办理5名囚犯狱！", 376, 55, 336, 36, .95),
    row("刑期21天", 853, 137, 149, 52),
    row("编号：002317", 889, 199, 112, 24),
]
FOOTER = [row("ARREST WARRANT ISSUED BY B.C.R.I.", 267, 691, 185, 13)]
ROSTER = [row("办理囚犯入住", 1074, 674, 162, 24)]


class CheckinReceiptTests(TestCase):
    def replay(self, document, *, waiting=5, active=43, cap=216, after=48, delayed=False, stuck=False):
        page = "overview"
        selection = [row(f"未整顿囚犯数量{waiting}/60", 25, 674, 231, 20),
                     row(f"整顿中囚犯数量{active}/{cap}", 289, 674, 233, 20)]
        state = action._ExecState(0, 0, 0, 0, entry_source="ok_drawer")
        snapshot = SimpleNamespace(prison=SimpleNamespace(prisoners_current=active, prisoners_capacity=cap))

        def tap(_, name, pt, **kwargs):
            nonlocal page
            if name.endswith("TapPrisonerBar"):
                page = "roster"
            elif name.endswith("TapCheckinBtn"):
                page = "checkin"
            elif name.endswith("CheckinSelAll"):
                self.assertEqual(page, "checkin")
            elif name.endswith("CheckinConfirm"):
                page = "document"
            elif name.endswith("ReceiptDismiss"):
                self.assertEqual((pt, kwargs["duration_ms"]), ((1176, 570), 270))
                if not stuck:
                    page = "roster"
            elif "CheckinDoneBack" in name:
                self.assertEqual(page, "roster")
                page = "overview"
            else:
                self.fail(name)
            return True

        def read(_, frame, name, roi, **kwargs):
            if frame == "roster":
                current = active if delayed and name.endswith("CheckinRosterStatus0") else after
                return [*ROSTER, row(f"整顿中囚犯数量 {current} / {cap}", 27, 674, 236, 21)]
            if frame == "checkin":
                return selection
            if frame == "document":
                if delayed and name.endswith("PostStatus0"):
                    return [row("5-5/32 43+5/216", 25, 674, 486, 20)]
                if roi == action.PRISON_CHECKIN_STATUS_ROI:
                    return FOOTER
                if "CheckinDocument" in name:
                    self.assertEqual(roi, (0, 0, 1280, 720))
                    self.assertTrue(kwargs["include_score"])
                return [*document, *FOOTER]
            if frame == "overview":
                return ([row("Lv60", 429, 7, 63, 38), row(f"{after}/{cap}", 932, 27, 58, 21)]
                        if "Top" in name else [row("仓库", 45, 595, 60, 25), row("订单站", 143, 595, 60, 25)])
            return []

        with (
            patch.object(action, "safe_screencap", side_effect=lambda _: page),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "tap_point", side_effect=tap) as clicks,
            patch.object(action, "ocr_roi", side_effect=read),
        ):
            action._exec_checkin_prisoners(None, state, snapshot, "Exec")
            names = [c.args[1] for c in clicks.call_args_list]
            self.assertEqual(names.count("ExecCheckinConfirm"), 1)
            self.assertEqual(names.count("ExecCheckinSelAll"), 1)
            self.assertEqual(names.count("ExecCheckinReceiptDismiss"), 1)
        self.assertEqual(page, "document" if stuck else "overview")
        return state

    def test_device_receipts_counted_once_and_roster_reconciled_before_back(self):
        for rows, waiting, active, after, delayed in ((PC, 13, 0, 13, False), (MUMU, 5, 43, 48, True)):
            with self.subTest(waiting=waiting):
                state = self.replay(rows, waiting=waiting, active=active, after=after, delayed=delayed)
                self.assertEqual(state.prisoners_checked_in, waiting)
                self.assertEqual(state.roster_after_checkin, (after, 216))
                self.assertEqual(len(state.executed), 1)
                self.assertIn(f"{active} → {after}", state.executed[0].detail)
                self.assertFalse(state.skipped or state.interrupted_reason)

    def test_release_before_intake_and_late_roster_replace_stale_overview_once(self):
        for doc, before, waiting in ((MUMU, 47, 5), (PC, 0, 13)):
            with self.subTest(waiting=waiting):
                state = self.replay(doc, waiting=waiting, active=before, after=before + waiting, delayed=True)
                for initial in (before + 1, before, before + waiting):
                    snapshot = SimpleNamespace(prison=SimpleNamespace(prisoners_current=initial))
                    self.assertEqual(state.current_prisoners(snapshot), before + waiting)
                self.assertEqual(state.roster_after_checkin, (before + waiting, 216))

    def test_receipt_stuck_after_confirm_preserves_result_and_reports_return_failure(self):
        state = self.replay(MUMU, stuck=True)
        self.assertEqual(state.prisoners_checked_in, 5)
        self.assertIn("名册人数未核实", state.executed[0].detail)
        self.assertIn("未能返回", state.interrupted_reason)

    def test_mismatched_roster_capacity_or_waiting_never_counts_as_executed(self):
        for case in (dict(after=47), dict(cap=46), dict(waiting=4)):
            with self.subTest(case=case):
                state = self.replay(MUMU, **case)
                self.assertFalse(state.prisoners_checked_in or state.executed)
                self.assertIsNone(state.roster_after_checkin)
                self.assertIn("待核实", state.skipped[0].detail)
                self.assertNotIn("异地", state.skipped[0].detail)

    def test_success_requires_specific_title_and_document_body(self):
        for bad in (
            FOOTER + PC[1:], PC[:1], PC + MUMU[:1], MUMU + [row("确认消耗", 300, 400, 80, 30)],
            [dict(PC[0], score=.32), *PC[1:]], [dict(PC[0], box=[400, 208, 355, 34]), *PC[1:]],
            [dict(PC[0], text="整顿中心刑满释放日报"), *PC[1:]],
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_prisoner_checkin_receipt(bad))
        self.assertEqual(parse_prisoner_checkin_receipt(PC[:2]), 13)
        self.assertEqual(parse_prisoner_checkin_receipt([MUMU[0], MUMU[2]]), 5)

    def test_unsubmitted_previews_unknown_and_direct_counts(self):
        for rows, waiting, active, expected, hint in (
            (["未整顿囚犯数量5-5/32", "整顿中囚犯数量48+5/216"], 5, 48, 0, "预览"),
            (["未整顿囚犯数量13-13/60 整顿中囚犯数量0+13/216"], 13, 0, 0, "预览"),
            ([], 5, 43, 0, "未核实"),
            (["未整顿囚犯数量0/32 整顿中囚犯数量47/216"], 5, 43, 0, "未核实"),
            (["未整顿囚犯数量0/32 整顿中囚犯数量48/216"], 5, 43, 5, "人数变化"),
        ):
            with (
                self.subTest(rows=rows),
                patch.object(action, "ocr_roi", return_value=[{"text": text} for text in rows]),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "tap_point") as clicks,
            ):
                count, detail = action._verify_checkin_result(None, "", waiting, active, 216)
                self.assertEqual(count, expected)
                self.assertIn(hint, detail)
                self.assertNotIn("异地入口", detail)
                clicks.assert_not_called()
