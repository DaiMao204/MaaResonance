from __future__ import annotations

from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.utils.action_helpers import ocr_roi, parse_action_param, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.network_guard import exit_on_network_restart
from maa_resonance.logic.story_skip import plan_story_skip_step

STORY_TOP_OCR_ROI = [0, 0, 1280, 90]
# The wide summary dialog puts the two button captions at x=346 and x=984.
# Keep both glyphs inside the crop, excluding the persistent preference below.
STORY_CENTER_OCR_ROI = [246, 220, 816, 390]
DEFAULT_CHOICE_INDEX = 0
EXIT_MISS_STREAK_LIMIT = 3


def _parse_action_param(argv: CustomAction.RunArg) -> dict[str, Any]:
    return parse_action_param(getattr(argv, "custom_action_param", None))


def _ocr_roi(context: Context, image: Any, node_name: str, roi: list[int]) -> list[dict[str, Any]]:
    return ocr_roi(context, image, node_name, roi, include_score=True)


def _tap_point(context: Context, node_name: str, x: int, y: int) -> bool:
    return tap_point(context, node_name, (int(x), int(y)))


@AgentServer.custom_action("story_skip_loop")
class StorySkipLoopAction(CustomAction):
    """Loop through dialogue choices and skip prompts until exiting story mode."""

    @exit_on_network_restart(return_value=True)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _parse_action_param(argv)
        choice_index = int(params.get("choice_index", DEFAULT_CHOICE_INDEX) or 0)
        max_steps = int(params.get("max_steps", 120) or 120)
        exit_streak_limit = int(params.get("exit_streak_limit", EXIT_MISS_STREAK_LIMIT) or 3)

        miss_streak = 0
        prev_reason = ""
        pending = None
        partial = 0
        previous_choice = None
        for _ in range(max_steps):
            image = safe_screencap(context)
            if image is None:
                return False

            top_entries = _ocr_roi(context, image, f"{argv.node_name}TopOCR", STORY_TOP_OCR_ROI)
            # The game's story controls may remain visible underneath a dialog.
            center_entries = _ocr_roi(context, image, f"{argv.node_name}CenterOCR", STORY_CENTER_OCR_ROI)

            step = plan_story_skip_step(
                image,
                top_entries,
                center_entries,
                choice_index=choice_index,
            )
            action = step["action"]

            reason = step["reason"]
            if action != "exit":
                miss_streak = 0
            if reason in ("partial_choices", "unverified_choice_hud"):
                partial += 1
                if partial >= (8 if previous_choice is not None else 4):
                    print("[StorySkip] 未能完整确认剧情界面和对白选项，已暂停，未代选。", flush=True)
                    return False
            else:
                partial = 0

            if action == "stop":
                print("[StorySkip] 无法确认当前弹窗是跳过剧情，已停止。", flush=True)
                return False
            if reason in ("confirm_skip", "select_choice", "dialogue_skip"):
                # The dialog/choice rows slide in. Validate count and position on a second frame.
                px, py = step["point"]
                previous, pending = pending, (reason, step.get("choice_count"), px, py)
                if (not previous or previous[:2] != pending[:2]
                        or abs(previous[2] - px) > 8 or abs(previous[3] - py) > 6):
                    if not sleep_with_stop(context, 0.18):
                        return False
                    continue
            else:
                pending = None
            if action == "exit":
                miss_streak += 1
                if miss_streak >= exit_streak_limit:
                    print("[StorySkip] Exited story dialogue.", flush=True)
                    return True
                if not sleep_with_stop(context, 0.45):
                    return False
                continue

            if reason == "select_choice":
                signature = (step["choice_count"], tuple(str(e.get("text")) for e in center_entries))
                if signature == previous_choice:
                    if not sleep_with_stop(context, 0.35):
                        return False
                    continue
                previous_choice = signature
            elif action == "click":
                previous_choice = None
            if prev_reason == "confirm_skip" and step.get("reason") == prev_reason:
                # Wait for the previous confirmation to disappear without clicking twice.
                if not sleep_with_stop(context, 0.35):
                    return False
                continue
            if action == "click":
                prev_reason = reason
                pending = None
                px, py = step["point"]
                print(f"[StorySkip] {step['reason']} @ ({px}, {py})", flush=True)
                if not _tap_point(context, argv.node_name, int(px), int(py)):
                    return False
                if not sleep_with_stop(context, 0.55):
                    return False
            else:
                if not sleep_with_stop(context, 0.35):
                    return False

        print("[StorySkip] 超过步数上限，未确认已退出剧情。", flush=True)
        return False
