"""Read-only recovery during resource updates and title fades."""
from __future__ import annotations

import time

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.utils.action_helpers import ocr_roi, sleep_with_stop, tap_point
from agent.utils.input_guard import _raw_screencap
from maa_resonance.logic.pc_launch_recovery import LaunchScreen, classify_launch_screen


def _observe(context: Context) -> LaunchScreen:
    # The network guard on safe_screencap may issue input. A download must
    # not be interrupted by any retry or restart while we observe it.
    image = _raw_screencap(context)
    if image is None or image.shape[:2] != (720, 1280):
        return LaunchScreen("invalid")
    if not image.any():
        return LaunchScreen("wait")
    entries = ocr_roi(context, image, "RecoveryUpdateOcr", [0, 0, 1280, 720], include_score=True)
    screen = classify_launch_screen(entries)
    if screen.kind in ("title", "download") and getattr(
        context.run_recognition("StateRecoveryLoadingTip", image), "hit", False
    ):
        return LaunchScreen("wait")
    if screen.kind == "observe" and any(
        getattr(context.run_recognition(name, image), "hit", False)
        for name in ("StateRecoveryMainMapReadyByTemplate", "StateRecoveryMainMapReadyByOcr")
    ):
        return LaunchScreen("lobby")
    return screen


@AgentServer.custom_action("state_recovery_wait_update")
class WaitForUpdateAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # The check can finish between the pipeline's Or recognition and
        # our first capture. Only that pre-download stage may hand a new
        # prompt back to the pipeline. A submitted/active download never can.
        triggers = getattr(argv.reco_detail.best_result, "sub_results", ())
        checking = any(result.hit and "正在检测更新" in getattr(result.best_result, "text", "")
                       for result in triggers)
        download_started = (argv.node_name == "StateRecoveryWatchDownload"
                            or context.get_hit_count("StateRecoveryTapResourceDownloadConfirm") > 0
                            or (bool(triggers) and not checking))
        started = time.monotonic()
        deadline = started + 300
        high_water = {}
        previous = None
        print("[StateRecovery] 等待资源更新或启动遮罩消失，期间不操作游戏。", flush=True)
        while time.monotonic() < min(deadline, started + 3600):
            if context.tasker.stopping:
                return False
            screen = _observe(context)
            if screen.kind in ("auth", "manual", "invalid"):
                print(f"[StateRecovery] 更新期间需要手动检查，停止恢复（{screen.kind}）。", flush=True)
                return False
            if screen.kind == "progress":
                checking |= screen.stage == "check"
                download_started |= screen.past_download_prompt
                old = high_water.get(screen.stage)
                if old is None or any(a > b for a, b in zip(screen.progress, old)):
                    high_water[screen.stage] = (
                        screen.progress if old is None else tuple(max(a, b) for a, b in zip(screen.progress, old))
                    )
                    deadline = time.monotonic() + 300
            # Missing OCR, repeated download prompts and the animation's
            # city labels do not demonstrate that the download finished.
            first_prompt = screen.kind == "download" and checking and not download_started
            ready = first_prompt or screen.kind in ("title", "notice", "reward", "promotion", "lobby")
            if ready and screen.kind == previous:
                return not context.tasker.stopping
            previous = screen.kind if ready else None
            if not sleep_with_stop(context, 2 if screen.kind == "progress" else 1):
                return False
        print("[StateRecovery] 更新进度停滞或等待超时，保留游戏现场，请手动检查。", flush=True)
        return False


@AgentServer.custom_action("state_recovery_recheck_download")
class RecoveryDownloadAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if context.tasker.stopping or context.get_hit_count("StateRecoveryWatchDownload") > 0:
            return False
        # A button on the next frame may belong to a different dialog.
        screen = _observe(context)
        if context.tasker.stopping:
            return False
        if screen.kind == "progress":
            return True  # The next node only observes the update.
        if screen.kind != "download" or not screen.point:
            print("[StateRecovery] 无法复核资源下载确认框，停止输入。", flush=True)
            return False
        return tap_point(context, argv.node_name, screen.point)


@AgentServer.custom_action("state_recovery_recheck_title")
class RecoveryTitleAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if context.tasker.stopping:
            return False
        # The download handoff and normal title share this node. A third
        # match may be the old title underneath the loading animation.
        hits = context.get_hit_count(argv.node_name)
        screen = _observe(context)
        if hits >= 3 and screen.kind == "title":
            if context.tasker.stopping or not sleep_with_stop(context, .6) or context.tasker.stopping:
                return False
            screen = _observe(context)
        if screen.kind in ("auth", "manual", "invalid") or context.tasker.stopping:
            return False
        if hits >= 3:
            # No more input. Allow at most five more observation passes
            # (2 s post_delay each), checking the destination even on expiry.
            if screen.kind == "lobby":
                return True
            if (screen.kind == "title" or hits > 8
                    or (hits == 8 and screen.kind in ("wait", "observe"))):
                print(f"[StateRecovery] 标题页未能继续，复核 {screen.kind}，命中 {hits} 次，停止输入。", flush=True)
                return False
            return True
        if screen.kind != "title" or not screen.point:
            return True  # Page changed. Return to observation without input.
        return tap_point(context, argv.node_name, screen.point)
