"""Replay the first MuMu drawer transition and the two successful #90 runs."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily
    from agent.utils import lobby_nav as lobby


def row(text, box, score=.99):
    return {"text": text, "box": box, "score": score}


# #90 prep2 and window, excluding account information.
DRAWER = {
    "MuMu": [row("查看更多信息", [345, 300, 82, 18]), row("委托", [250, 422, 39, 22])],
    "PC": [row("查看更多信息", [344, 298, 83, 21]), row("委托", [250, 421, 39, 22])],
}
LOBBY = [row("整备列车", [935, 695, 42, 14]), row("客运管理", [1003, 697, 39, 11])]
LOADING = [row("4", [467, 400, 26, 27], .17), row("0", [641, 417, 12, 15], .16)]


class DrawerTransitionTests(TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    def replay(self, device, frames, *, stop=None, mail=None):
        self.ctx.tasker.stopping = False
        taps, sleeps = [], []

        def read(ctx, frame, name, roi, **kwargs):
            if frame == "lobby" and roi == lobby.LOBBY_BOTTOM_RIGHT_ROI:
                return LOBBY
            if frame in ("drawer", "blocked"):
                if roi == lobby.DRAWER_IDENT_ROI:
                    return DRAWER[device][:1]
                if roi == lobby.DRAWER_GRID_ROI:
                    return DRAWER[device][1:]
                if frame == "blocked" and roi == lobby.REWARD_POPUP_TITLE_ROI:
                    return [{"text": "获得物品"}]
            if frame == "purchase" and roi == lobby.REWARD_POPUP_TITLE_ROI:
                return [{"text": "确认购买"}]
            if frame == "transition":
                if roi == lobby.DRAWER_GRID_ROI:
                    return LOADING
                if name.endswith("BeforeAvatar1LobbyMid"):
                    ctx.tasker.stopping = stop == "before"
                    return [row("福", [1080, 382, 5, 5], .08)]
            return []

        def capture(ctx):
            frame = next(sequence)
            if stop == "during" and frame == "drawer":
                ctx.tasker.stopping = True
            return frame

        sequence = iter(["lobby", "lobby", *frames])
        with (
            patch.object(lobby, "safe_screencap", side_effect=capture) as cap,
            patch.object(lobby, "sleep_with_stop", side_effect=lambda _, s: sleeps.append(s) or True),
            patch.object(lobby, "images_differ_in_roi", return_value=False),
            patch.object(lobby, "ocr_roi", side_effect=read),
            patch.object(lobby, "tap_point", side_effect=lambda c, n, p: taps.append(p) or True),
        ):
            ok = mail() if mail else lobby.open_drawer(self.ctx, "DailyPrepMailStep_Mail")[0] == "drawer"
        self.assertEqual(taps, [(155, 675)])
        self.assertEqual(cap.call_count, len(frames) + 2)
        return ok, sleeps

    def test_normal_pc_and_mumu_take_one_poll_and_one_settle_frame(self):
        for device in DRAWER:
            with self.subTest(device=device):
                self.assertEqual(self.replay(device, ["drawer", "drawer"]), (True, [.95, .25]))

    def test_delayed_drawer_waits_for_a_real_frame_without_tapping_again(self):
        # MuMu #90 was visible after four transitional frames. In #102 the
        # menu was first visible on return, after five weak reads and a blank.
        for device in DRAWER:
            for count in (4, 6, 12, 16):
                with self.subTest(device=device, count=count):
                    frames = ["transition"] * count + ["drawer", "drawer"]
                    self.assertEqual(self.replay(device, frames),
                                     (True, [.95] + [.45] * min(count, 15) + [.25]))

    def test_abort_and_unknown_stop_without_additional_input(self):
        for frames, stop in (
            (["transition"] * 17, None),
            (["transition"] * 17, "before"),
            (["transition"] * 4 + ["drawer"], "during"),
            (["transition"] * 4 + [None], None),
            (["transition"] * 4 + ["purchase"] * 13, None),
            (["transition"] * 4 + ["blocked"] * 13, None),
            (["transition"] * 4 + ["lobby", "transition", None], None),
        ):
            with self.subTest(frames=frames, stop=stop):
                self.assertFalse(self.replay("PC", frames, stop=stop)[0])

    def test_late_drawer_keeps_mail_claim_single_shot(self):
        for pending, confirmed in ((False, True), (True, False), (True, True)):
            def read(ctx, frame, tag, roi):
                if roi == daily.MAIL_BOTTOM_ROI:
                    return [row("删除已读", [771, 656, 84, 25]), row("一键领取", [1025, 655, 83, 27])]
                if roi == daily.MAIL_STATUS_ROI:
                    return [row("待领取" if pending else "已领取", [1097, y, 66, 25]) for y in (128, 270, 410, 548)]
                return []

            action = daily.DailyRoutineMailAction()
            with (
                self.subTest(pending=pending, confirmed=confirmed),
                patch.object(daily, "drawer_mail_badge", return_value=pending),
                patch.object(daily, "_ocr_roi", side_effect=read),
                patch.object(daily, "safe_screencap", return_value=object()),
                patch.object(daily, "_return_to_lobby", return_value=True),
                patch.object(daily, "sleep_with_stop", return_value=True),
                patch.object(daily, "_tap_point", return_value=True) as click,
                patch.object(action, "_check_claim", return_value=confirmed) as check,
            ):
                ok, _ = self.replay("MuMu", ["transition"] * 4 + ["drawer", "drawer"],
                                    mail=lambda: action.run(self.ctx, SimpleNamespace(node_name="DailyPrepMailStep")).success)
                self.assertEqual(ok, confirmed)
                self.assertEqual(check.call_count, int(pending))
                self.assertEqual([c.args[1].split("_Mail")[-1] for c in click.call_args_list],
                                 ["RailMail0", "ClaimAll"] if pending else ["RailMail0"])
