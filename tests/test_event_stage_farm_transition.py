"""Keep a verified challenge across a detail -> formation transition, and bound starts per round."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import event_stage_farm_action as farm


TITLE = farm.STAGE_DETAIL_TITLE_ROI
ENTER = farm.STAGE_ENTER_BTN_ROI
AUTO = farm.STAGE_AUTO_TEXT_ROI
HEADER = (1000, 15, 270, 90)
START = (1100, 230, 180, 360)


def word(text, box, score=.99):
    return dict(text=text, box=box, score=score)


def detail():
    return {tuple(TITLE): [word("调查报告1", [839,104,193,46])],
            tuple(ENTER): [word("破坏箱庭", [984,555,122,35])],
            tuple(AUTO): [word("自动战斗", [966,651,84,28])]}


def formation():
    return {HEADER: [word("快速编队", [1044,42,68,21]), word("清空编队", [1164,41,70,21])],
            START: [word("作战", [1156,362,90,52]), word("START BATTLE", [1165,411,70,11])]}


@contextmanager
def harness(task_id=102, image=None):
    if image is None:
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[15:57, 14:151] = 255
        image[31:41, 65:101] = 0
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    args = SimpleNamespace(task_detail=SimpleNamespace(task_id=task_id),
                           custom_action_param=dict(target_stage_name="调查报告1", run_mode="fixed_count", run_count=2),
                           box=[1155, 327, 90, 46], node_name="EventStageFarmDetailStep")
    view = SimpleNamespace(image=image, screen=detail())

    def read(_, frame, name, roi, *, include_score=False):
        assert include_score
        return view.screen.get(tuple(roi), [])

    with (
        patch.object(farm, "_STAGE_STATE_BY_TASK", {}),
        patch.object(farm, "safe_screencap", side_effect=lambda _: view.image),
        patch.object(farm, "ocr_roi", side_effect=read),
        patch.object(farm, "tap_point", return_value=True) as tap,
        patch.object(farm, "run_guarded_click", return_value=True) as guard,
        patch.object(farm, "sleep_with_stop", return_value=True),
        patch.object(farm, "print", create=True),
    ):
        view.state = farm._stage_state(ctx, args)
        view.ctx, view.args, view.tap, view.guard = ctx, args, tap, guard
        yield view


def act(run, kind):
    if kind == "detail":
        node, action = "DetailStep", farm.EventStageFarmDetailStepAction()
    elif kind == "settle":
        node, action = "SettleNextTemplate", farm.EventStageFarmSettleNextAction()
    elif kind == "start":
        node, action = "FormationStartBattle", farm.EventStageFarmStartBattleAction()
    else:
        raise ValueError(kind)
    run.args.node_name = "EventStageFarm" + node
    return action.run(run.ctx, run.args).success


class StageTransitionTest(unittest.TestCase):
    def test_restart_before_settlement_never_reopens_unconfirmed_fight(self):
        for attempts in (1, 2):
            with self.subTest(attempts=attempts), harness() as run:
                run.args.custom_action_param.update(run_count=1, target="miniscape_break")
                self.assertTrue(act(run, "detail"))
                run.screen = formation()
                for _ in range(attempts):
                    self.assertTrue(act(run, "start"))
                # EventStageFarmAfterRestartReenter routes to EventStageFarmStart.
                run.args.node_name = "EventStageFarmStart"
                run.screen = {}
                with patch.object(farm, "open_activity_hub") as reopen:
                    result = farm.EventStageFarmNavigateAction().run(run.ctx, run.args)
                    self.assertFalse(result.success)
                    reopen.assert_not_called()
                self.assertFalse(run.state["done"])
                self.assertEqual(run.state["completed_runs"], 0)
                self.assertEqual(run.guard.call_count, attempts)

    def test_restart_after_receipt_preserves_count_and_allows_next_round(self):
        with harness() as run:
            self.assertTrue(act(run, "detail"))
            run.screen = formation()
            self.assertTrue(act(run, "start"))
            self.assertTrue(act(run, "settle"))
            run.args.node_name = "EventStageFarmStart"
            run.screen = detail()
            self.assertTrue(farm.EventStageFarmNavigateAction().run(run.ctx, run.args).success)
            self.assertEqual(run.state["completed_runs"], 1)
            self.assertTrue(act(run, "detail"))
            run.screen = formation()
            self.assertTrue(act(run, "start"))

    def test_detail_can_yield_once_to_same_round_formation_without_input(self):
        for scale in (1, 2):
            with self.subTest(scale=scale), harness() as run:
                run.image = run.image.repeat(scale, 0).repeat(scale, 1)
                run.state["completed_runs"] = 1
                self.assertTrue(act(run, "detail"))
                run.screen = formation()
                self.assertTrue(act(run, "detail"))
                self.assertFalse(act(run, "detail"))
                self.assertEqual(run.tap.call_count, 1)
                run.guard.assert_not_called()
                self.assertEqual(run.state["completed_runs"], 1)

    def test_no_transfer_of_prior_authority_or_acceptance_of_weak_controls(self):
        for fault in ("no_click", "target", "round", "occluded", "toolbar", "button", "stop", "absent"):
            with self.subTest(fault=fault), harness() as run:
                if fault != "no_click":
                    self.assertTrue(act(run, "detail"))
                run.tap.reset_mock()
                run.screen = formation()
                if fault == "target":
                    run.args.custom_action_param["target_stage_name"] = "调查报告2"
                elif fault == "round":
                    run.state["completed_runs"] = 1
                elif fault == "occluded":
                    run.image[:] = 0
                elif fault == "toolbar":
                    run.screen[HEADER][0]["score"] = .2
                elif fault == "button":
                    run.screen[START][1]["score"] = .2
                elif fault == "stop":
                    run.ctx.tasker.stopping = True
                elif fault == "absent":
                    run.image = None
                self.assertFalse(act(run, "detail"))
                run.tap.assert_not_called()
                run.guard.assert_not_called()

    def test_retry_cap_resets_only_on_counted_settlement_not_duplicate_or_detail(self):
        with harness() as run:
            for round_no in (1, 2):
                run.screen = detail()
                self.assertTrue(act(run, "detail"))
                run.screen = formation()
                run.guard.reset_mock()
                self.assertTrue(act(run, "start"))
                self.assertTrue(act(run, "start"))
                run.screen = detail()
                self.assertTrue(act(run, "detail"))
                run.screen = formation()
                self.assertFalse(act(run, "start"))
                self.assertEqual(run.guard.call_count, 2)
                self.assertTrue(act(run, "settle"))
                self.assertTrue(act(run, "settle"))
                self.assertEqual(run.state["completed_runs"], round_no)
            run.guard.reset_mock()
            self.assertFalse(act(run, "start"))
            run.guard.assert_not_called()

    def test_missed_or_stopped_retry_never_dispatches_or_rearms(self):
        with harness() as run:
            self.assertTrue(act(run, "detail"))
            self.assertTrue(act(run, "start"))
            run.screen = {}
            self.assertTrue(act(run, "start"))
            self.assertFalse(act(run, "start"))
            run.guard.assert_called_once()
            run.screen = formation()
            run.ctx.tasker.stopping = True
            self.assertFalse(act(run, "start"))
            run.guard.assert_called_once()
            run.ctx.tasker.stopping = False
            run.guard.return_value = False
            self.assertFalse(act(run, "start"))
            self.assertFalse(act(run, "settle"))
            self.assertEqual(run.state["completed_runs"], 0)
            run.guard.reset_mock()
            self.assertFalse(act(run, "start"))
            run.guard.assert_not_called()
