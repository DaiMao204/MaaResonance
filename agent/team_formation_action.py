from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from agent.utils.action_helpers import ocr_roi, parse_action_param, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.network_guard import exit_on_network_restart
from agent.utils.recognition import _box_center_point, _ocr_entries
from maa_resonance.logic.daily_routine import images_differ_in_roi, is_top_back_button_visible
from maa_resonance.logic.numeric_ocr import trusted_entry
from maa_resonance.logic.team_formation import (
    DEFAULT_TEAM_ROLES,
    choose_next_quick_team_step,
    extract_quick_team_cards,
    is_main_formation_needs_update,
    match_formation_role,
    parse_target_roles,
    quick_team_page_signature,
    resolve_desired_roles,
)

QUICK_TEAM_ROW_OCR_ROI = [0, 140, 1280, 220]
SCROLL_ROW_START_Y = 480
SCROLL_ROW_END_Y = 185
SCROLL_TOP_START_Y = 200
SCROLL_TOP_END_Y = 620
MAX_SCROLL_STEPS = 20
STALE_PAGE_LIMIT = 2


def _parse_action_param(argv: CustomAction.RunArg) -> dict[str, Any]:
    return parse_action_param(getattr(argv, "custom_action_param", None))


def _ocr_quick_team_row(context: Context, node_name: str) -> list[dict[str, Any]] | None:
    image = safe_screencap(context)
    if image is None:
        return None
    return ocr_roi(context, image, f"{node_name}RowOCR", QUICK_TEAM_ROW_OCR_ROI, include_score=True)


def _formation_stopping(context: Context) -> bool:
    return getattr(getattr(context, "tasker", None), "stopping", False) is True


def _formation_badge(entries: list[dict[str, Any]], x: int) -> str:
    """Classify the badge in one card. A partial badge cannot prove a vacancy."""
    states = set()
    numbered = False
    for row in entries:
        cx, cy = _box_center_point(row.get("box", row))
        if abs(cx - x) > 70 or not 175 <= cy <= 270:
            continue
        text = "".join(str(row.get("text") or "").split())
        if text in {"1", "2", "3", "4", "5"} and abs(cx - x) <= 24 and 204 <= cy <= 235:
            numbered = numbered or trusted_entry(row, min_score=.8)
        elif text in ("已上阵", "上阵", "剧情") and trusted_entry(row, min_score=.7):
            states.add("story_locked" if text == "剧情" else "selected")
        elif any(word in text for word in ("已上", "上阵", "剧情", "已阵")):
            states.add("unknown")
    if len(states) > 1:
        return "unknown"
    return next(iter(states), "unknown" if numbered else "unselected")


def _verify_formation_toggle(
    context: Context, name: str, targets: list[str], role: str, x: int, selecting: bool,
) -> bool:
    # Read-only after a toggle. Do not combine a name from one frame with a
    # badge from another. Removing a member needs two clean observations.
    vacant = 0
    for delay in (.30, .30, .40, .50):
        if not sleep_with_stop(context, delay):
            return False
        entries = _ocr_quick_team_row(context, f"{name}Verify")
        if entries is None or _formation_stopping(context):
            return False
        cards = extract_quick_team_cards(
            [e for e in entries if trusted_entry(e, min_score=.7)], target_roles=targets,
        )
        relevant = [c for c in cards if c["role"] == role or c["center"][0] == x]
        if any(c["role"] != role or c["center"][0] != x for c in relevant):
            return False
        badge = _formation_badge(entries, x)
        if badge == "story_locked":
            return False
        if len(relevant) != 1 or badge != relevant[0]["state"]:
            vacant = 0
            continue
        if selecting and badge == "selected":
            return True
        vacant = vacant + 1 if badge == "unselected" else 0
        if not selecting and vacant >= 2:
            return True
    return False


def _tap_point(context: Context, node_name: str, x: int, y: int) -> bool:
    return tap_point(context, node_name, (int(x), int(y)))


def _formation_page(context: Context, name: str, frame: Any) -> tuple[str, tuple[int, int]] | None:
    """Identify one unobscured page and its navigation button on this frame."""
    if not is_top_back_button_visible(frame):
        return None
    header = ocr_roi(context, frame, f"{name}Header", [1000, 15, 270, 90], include_score=True)

    def points(rows, labels, left, top, right, bottom):
        result = set()
        for row in rows:
            if not trusted_entry(row, min_score=.7) or "".join(row["text"].split()) not in labels:
                continue
            x, y = _box_center_point(row.get("box", row))
            if left <= x <= right and top <= y <= bottom:
                result.add((x, y))
        return result

    quick = points(header, {"快速编队", "快速编"}, 1020, 26, 1130, 82)
    clear = points(header, {"清空编队"}, 1140, 26, 1265, 82)
    sort = points(header, {"稀有度", "希有度", "获取时间"}, 1010, 16, 1260, 64)
    if quick or clear:
        if len(quick) == 1 and clear and not sort:
            return "formation", next(iter(quick))
        # A story captain cannot be cleared. In this layout Quick Team is
        # still usable, but require both the lock banner and the start label.
        if len(quick) == 1 and not clear and not sort:
            lock = ocr_roi(context, frame, f"{name}StoryLock", [460, 10, 360, 60], include_score=True)
            if points(lock, {"剧情固定阵容"}, 540, 15, 750, 62):
                start = ocr_roi(context, frame, f"{name}StoryStart", [1110, 240, 170, 340], include_score=True)
                if points(start, {"STARTBATTLE", "开始作战"}, 1140, 310, 1250, 428):
                    return "formation", next(iter(quick))
        return None
    if sort:
        footer = ocr_roi(context, frame, f"{name}Footer", [960, 610, 260, 90], include_score=True)
        confirm = points(footer, {"确认"}, 1030, 624, 1190, 686)
        if len(confirm) == 1:
            return "selector", next(iter(confirm))
    return None



def _story_badge(image: Any, x: int) -> bool:
    # The two white pages, lower padlock and dark top of a story-only card.
    icon = image[158:183, x + 45:x + 65].min(axis=2)
    return (icon[6:12, 3:8].mean() > 195 and icon[6:12, 12:17].mean() > 195
            and icon[19:23, 7:13].mean() > 110 and icon[1:5, 7:13].mean() < 100)


def _forbidden_slot(image: Any, x: int) -> bool:
    # EMPTY is also printed under a usable plus. Require the red ring AND slash.
    icon = image[344:435, x - 45:x + 46]
    red = (icon[:, :, 2] > 100) & (icon[:, :, 1] < 70) & (icon[:, :, 0] < 70)
    dy, dx = np.ogrid[-45:46, -45:46]
    radius2 = dx * dx + dy * dy
    return (red[(36 ** 2 <= radius2) & (radius2 <= 42 ** 2)].mean() >= .78
            and red[(abs(dx + dy) < 4) & (abs(dx) < 21)].mean() >= .80
            and red[(abs(dx - dy) < 4) & (abs(dx) < 21)].mean() < .38)


@AgentServer.custom_recognition("mainline_locked_roster")
class MainlineLockedRosterRecognition(CustomRecognition):
    """The pipeline separately checks the fixed-story title and start label on this frame."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg):
        image = argv.image
        if (_formation_stopping(context) or getattr(image, "shape", None) != (720, 1280, 3)
                or not is_top_back_button_visible(image)):
            return None
        # A missed Quick Team OCR alone must not turn a configurable page into
        # a forced lineup. Even the grey version of that button has bright ink.
        if np.count_nonzero(image[14:85, 1015:1240].max(axis=2) > 94) > 90:
            return None
        slots = ocr_roi(context, image, "MainlineLockedSlots", [140, 313, 974, 180], include_score=True)
        if any("添加" in row["text"] or "人数" in row["text"] for row in slots):
            return None
        names = ocr_roi(context, image, "MainlineLockedNames", [140, 530, 970, 65], include_score=True)
        found = set()
        for x in (253, 446, 640, 834, 1027):
            empty = any(row["text"].strip().upper() == "EMPTY" and trusted_entry(row, min_score=.75)
                        and abs(_box_center_point(row.get("box", row))[0] - x) < 60 for row in slots)
            here = {role for row in names if trusted_entry(row, min_score=.80)
                    and abs(_box_center_point(row.get("box", row))[0] - x) <= 85
                    and (role := match_formation_role(row["text"], ("列车长",)))}
            if _forbidden_slot(image, x):
                if here or not empty or _story_badge(image, x):
                    return None
            elif empty or len(here) != 1 or here & found or not _story_badge(image, x):
                return None
            else:
                found.update(here)
        if found and not _formation_stopping(context):
            return [140, 130, 974, 500]
        return None


def _retry_lineup(context: Context, image: Any) -> tuple[str, ...] | None:
    """A complete, unobstructed team on a single frame, independent of configuration."""
    page = _formation_page(context, "MainlineRetry", image)
    if not page or page[0] != "formation":
        return None
    if any(trusted_entry(row, min_score=.55) for row in
           ocr_roi(context, image, "MainlineRetryNotice", [360, 314, 560, 90], include_score=True)):
        return None
    names = {}
    for row in ocr_roi(context, image, "MainlineRetryNames", [140, 530, 960, 65], include_score=True):
        if not trusted_entry(row, min_score=.8):
            continue
        name = match_formation_role(row["text"])
        if not name:
            continue
        x, _ = _box_center_point(row.get("box", row))
        for index, center in enumerate((251, 445, 639, 833, 1027)):
            if abs(x - center) <= 85 and names.setdefault(index, name) != name:
                return None
    if len(set(names.values())) != 5:
        return None
    return tuple(names[i] for i in range(5))


def _same_start_screen(before: Any, image: Any) -> bool:
    # The red button pulses. Keep the portraits, central notices and controls
    # stable throughout the wait. A transition even for one poll rules out retry.
    return (getattr(image, "shape", None) == (720, 1280, 3)
            and is_top_back_button_visible(image)
            and not images_differ_in_roi(before, image, (0, 0, 1280, 720), threshold=1.5)
            and not images_differ_in_roi(before, image, (140, 110, 975, 490), threshold=.6)
            and not images_differ_in_roi(before, image, (350, 310, 580, 100), threshold=.5)
            and not images_differ_in_roi(before, image, (1140, 130, 120, 480), threshold=9.0))


@AgentServer.custom_recognition("mainline_battle_launch")
class MainlineBattleLaunchRecognition(CustomRecognition):
    """Keep one task-scoped pre-tap frame. All normal battle outcomes have priority."""

    _watch = None

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg):
        task = getattr(getattr(argv, "task_detail", None), "task_id", None)
        image = argv.image
        watch, self._watch = self._watch, None
        if _formation_stopping(context) or image is None:
            return None
        if argv.node_name == "MainlineFormationStartBattle":
            label = context.run_recognition("MainlineFormationStartLabel", image)
            if not label or not label.hit or _formation_stopping(context):
                return None
            if task and getattr(image, "shape", None) == (720, 1280, 3):
                now = time.monotonic()
                self._watch = (task, image.copy(), now, now, 0)
            return label.box
        if argv.node_name != "MainlineFormationRetry" or not watch or watch[0] != task:
            return None
        _, before, started, previous, polls = watch
        now = time.monotonic()
        if now - previous > 3 or not _same_start_screen(before, image):
            return None
        if now - started < 8 or polls < 4:
            self._watch = (task, before, started, now, polls + 1)
            return None
        # Consume the opportunity before any further OCR. Neither a frozen
        # screenshot nor a second timeout may produce another input.
        lineup = _retry_lineup(context, before)
        if not lineup or _formation_stopping(context) or _retry_lineup(context, image) != lineup:
            return None
        if not sleep_with_stop(context, .35):
            return None
        fresh = safe_screencap(context)
        if (not _same_start_screen(before, fresh)
                or not images_differ_in_roi(image, fresh, (1140, 130, 120, 480), threshold=.2)
                or _retry_lineup(context, fresh) != lineup or _formation_stopping(context)):
            return None
        label = context.run_recognition("MainlineFormationStartLabel", fresh)
        if not label or not label.hit or _formation_stopping(context):
            return None
        print("[MainlineAdvance] 长时间仍在同一完整编队，复核后仅补点一次开始作战。", flush=True)
        return label.box


def _change_formation_page(context: Context, name: str, source: str) -> bool:
    """Retry only the same navigation button. Never replay selection or battle actions."""
    first = safe_screencap(context)
    page = _formation_page(context, f"{name}Before", first)
    if not page or page[0] != source:
        return False
    point = page[1]
    for attempt in range(2):
        if not tap_point(context, f"{name}Move{attempt}", point):
            return False
        unchanged = True
        # MuMu can keep the source header for over 2.5 s after the last tap.
        # Extend observation only after the retry. Never send a third tap.
        delays = (.75, .4, .4, .4)
        if attempt:
            delays += (.5, .5, .5)
        for idx, delay in enumerate(delays):
            if not sleep_with_stop(context, delay):
                return False
            frame = safe_screencap(context)
            if frame is None:
                return False
            current = _formation_page(context, f"{name}After{attempt}_{idx}", frame)
            if current and current[0] != source:
                return True
            # Even a temporary overlay or a changed lineup cancels the retry.
            if (not current or max(abs(a - b) for a, b in zip(page[1], current[1])) > 8
                    or images_differ_in_roi(first, frame, (140, 110, 975, 480), threshold=5.0)):
                unchanged = False
        if not unchanged or not current:
            break
        point = current[1]
    print("[AutoTeamFormation] 未确认编队页面切换，已停止。", flush=True)
    return False


@AgentServer.custom_action("team_formation_open")
class TeamFormationOpenAction(CustomAction):
    @exit_on_network_restart(return_value=True)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return _change_formation_page(context, argv.node_name, "formation")


@AgentServer.custom_action("team_formation_confirm")
class TeamFormationConfirmAction(CustomAction):
    @exit_on_network_restart(return_value=True)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return _change_formation_page(context, argv.node_name, "selector")


def _swipe_points(
    context: Context,
    node_name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration: int = 550,
    end_hold: int = 150,
) -> bool:
    return swipe_points(
        context,
        node_name,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        duration=duration,
        end_hold=end_hold,
    )


def _scroll_down_one_row(context: Context, node_name: str) -> bool:
    if not _swipe_points(
        context,
        node_name,
        640,
        SCROLL_ROW_START_Y,
        640,
        SCROLL_ROW_END_Y,
        duration=550,
        end_hold=180,
    ):
        return False
    return sleep_with_stop(context, 0.35)


def _scroll_up_to_top(context: Context, node_name: str, *, swipes: int = 4) -> bool:
    for idx in range(swipes):
        if not _swipe_points(
            context,
            f"{node_name}Top{idx}",
            640,
            SCROLL_TOP_START_Y,
            640,
            SCROLL_TOP_END_Y,
            duration=220,
            end_hold=0,
        ):
            return False
        if not sleep_with_stop(context, 0.25):
            return False
    return sleep_with_stop(context, 0.35)


@AgentServer.custom_recognition("mainline_formation_lineup_ready")
class MainlineFormationLineupReadyRecognition(CustomRecognition):
    """The header can arrive before the last vacancy in a story lineup."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg):
        node = context.get_node_data("MainlineFormationEmpty")
        if not node or _formation_stopping(context):
            return None
        params = node.get("recognition", {}).get("param", {}).get("custom_recognition_param")
        targets = parse_target_roles(parse_action_param(params).get("target_roles"))
        box = [140, 530, 960, 65]
        if not node.get("enabled") or not targets:
            return box
        # In EmptyOnly mode the previous recognizer opens Quick Team when
        # it can account for the occupied and vacant slots. A miss is not
        # proof of a full team. Let the scheduler take a fresh frame unless
        # five named columns independently show that no filling is needed.
        rows = ocr_roi(context, argv.image, f"{argv.node_name}Names", box, include_score=True)
        names = {}
        for row in rows:
            if not trusted_entry(row, min_score=.7):
                continue
            x, _ = _box_center_point(row.get("box", row))
            role = match_formation_role(row["text"], targets)
            if not role:
                continue
            for index, center in enumerate((251, 445, 639, 833, 1027)):
                if abs(x - center) <= 85:
                    if names.setdefault(index, role) != role:
                        return None
                    break
        if len(set(names.values())) != 5 or _formation_stopping(context):
            return None
        return box


@AgentServer.custom_recognition("team_formation_needs_update")
class TeamFormationNeedsUpdateRecognition(CustomRecognition):
    """Detect whether the current formation screen requires quick-team selection."""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        params = parse_action_param(getattr(argv, "custom_recognition_param", None))

        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        targets = parse_target_roles(params.get("target_roles")) or list(DEFAULT_TEAM_ROLES)
        if not targets:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "empty_target_roles"})

        quick_detail = context.run_recognition(
            f"{argv.node_name}QuickBtn",
            image,
            {
                f"{argv.node_name}QuickBtn": {
                    "recognition": "OCR",
                    "expected": ["快速编队", "快速编"],
                    "roi": [1000, 15, 270, 90],
                    "action": "DoNothing",
                }
            },
        )
        if not (quick_detail and getattr(quick_detail, "hit", False)):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_formation"})

        strict_match = bool(params.get("strict_match", False))

        empty_detail = context.run_recognition(
            f"{argv.node_name}EmptyCheck",
            image,
            {
                f"{argv.node_name}EmptyCheck": {
                    "recognition": "OCR",
                    "roi": [140, 260, 1000, 220],
                    "action": "DoNothing",
                }
            },
        )
        name_detail = context.run_recognition(
            f"{argv.node_name}NameCheck",
            image,
            {
                f"{argv.node_name}NameCheck": {
                    "recognition": "OCR",
                    "roi": [140, 530, 960, 65],
                    "action": "DoNothing",
                }
            },
        )
        banner_detail = context.run_recognition(
            f"{argv.node_name}StoryLockBanner",
            image,
            {
                f"{argv.node_name}StoryLockBanner": {
                    "recognition": "OCR",
                    "expected": ["剧情固定阵容"],
                    "roi": [460, 10, 360, 60],
                    "action": "DoNothing",
                }
            },
        )
        empty_entries = _ocr_entries(SimpleNamespace(reco_detail=empty_detail))
        name_entries = _ocr_entries(SimpleNamespace(reco_detail=name_detail))
        has_story_lock = bool(banner_detail and getattr(banner_detail, "hit", False))

        needs_update = is_main_formation_needs_update(
            name_entries,
            empty_entries,
            targets,
            strict_match=strict_match,
            has_story_lock=has_story_lock,
        )
        if not needs_update:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "already_satisfied"})

        detail = {"ok": True, "reason": "needs_update", "has_story_lock": has_story_lock}
        if not strict_match:
            # Carry the lineup from the formation screen. Some members may be off-screen in quick select.
            selected = {match_formation_role(entry["text"], targets) for entry in name_entries}
            selected.discard(None)
            # "添加" and "EMPTY" can describe the same slot. Group their centers by column.
            empty_centers = sorted(
                entry["x"] + entry["w"] / 2
                for entry in empty_entries
                if "添加" in entry["text"] or "EMPTY" in entry["text"].upper()
            )
            vacancies = sum(
                index == 0 or x - empty_centers[index - 1] > 80
                for index, x in enumerate(empty_centers)
            )
            if len(selected) + vacancies != 5:
                return CustomRecognition.AnalyzeResult(box=None, detail={"reason": "incomplete_lineup"})
            detail["selected_roles"] = sorted(selected)
        quick_box = getattr(getattr(quick_detail, "best_result", None), "box", None) or [1045, 36, 70, 35]
        return CustomRecognition.AnalyzeResult(
            box=quick_box,
            detail=detail,
        )


@AgentServer.custom_action("team_formation_quick_select")
class TeamFormationQuickSelectAction(CustomAction):
    """Fill vacancies or replace the lineup with the configured roles."""

    @exit_on_network_restart(return_value=True)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _parse_action_param(argv)
        targets = parse_target_roles(params.get("target_roles")) or list(DEFAULT_TEAM_ROLES)
        if not targets:
            print("[AutoTeamFormation] 未配置目标角色名单，保持现有阵容并直接确认。", flush=True)
            return True
        max_team_size = int(params.get("max_team_size") or 5)
        node = context.get_node_data(argv.node_name)
        if node is None:
            return False
        known_story_roles: set[str] = set()
        confirmed_selected: set[str] = set()
        toggled: set[str] = set()
        fill_from = node.get("attach", {}).get("fill_empty_from")
        if fill_from:
            formation = context.tasker.get_latest_node(fill_from)
            if formation is None or formation.node_id not in argv.task_detail.node_id_list:
                return False
            previous = getattr(formation.recognition, "best_result", None)
            lineup = getattr(previous, "detail", None)
            if not isinstance(lineup, dict) or not isinstance(lineup.get("selected_roles"), list):
                return False
            confirmed_selected.update(lineup["selected_roles"])
        # Before replacing anyone, locate all targets without changing the lineup.
        # Empty-only mode already has an independently verified initial roster.
        found: set[str] = set()
        checking_targets = not fill_from
        last_signature: tuple[str, ...] | None = None
        stale_count = 0
        ambiguous_count = 0
        scroll_count = 0
        returned_to_top = False

        for _ in range(60):
            if _formation_stopping(context):
                return False
            entries = _ocr_quick_team_row(context, argv.node_name)
            if entries is None or _formation_stopping(context):
                return False
            cards = extract_quick_team_cards(entries, target_roles=targets)
            if not cards:
                if not sleep_with_stop(context, 0.3):
                    return False
                continue

            # An unreadable label can belong to an already selected teammate.
            # Re-read before acting or confirming, never toggle to test it.
            if any(_formation_badge(entries, c["center"][0]) == "unknown" for c in cards):
                ambiguous_count += 1
                if ambiguous_count >= 4 or not sleep_with_stop(context, .3):
                    return False
                continue
            ambiguous_count = 0
            for card in cards:
                # One missed badge after selecting a teammate must not make
                # the locked captain a selectable or removable role.
                if card["role"] in known_story_roles:
                    card["state"] = "story_locked"
                if card["state"] == "story_locked":
                    known_story_roles.add(card["role"])
                    confirmed_selected.add(card["role"])
                elif card["state"] == "selected":
                    confirmed_selected.add(card["role"])
                elif card["state"] == "unselected" and not fill_from:
                    confirmed_selected.discard(card["role"])

            if checking_targets:
                found.update(card["role"] for card in cards)
                needed = resolve_desired_roles(targets, known_story_roles, max_team_size=max_team_size)
                if not set(needed).issubset(found):
                    sig = quick_team_page_signature(cards)
                    stale_count = stale_count + 1 if sig == last_signature else 0
                    last_signature = sig
                    if stale_count >= STALE_PAGE_LIMIT or scroll_count >= MAX_SCROLL_STEPS:
                        missing = "、".join(role for role in needed if role not in found)
                        print(f"[AutoTeamFormation] 未找到目标角色 {missing}，保留原阵容。", flush=True)
                        return False
                    if not _scroll_down_one_row(context, argv.node_name):
                        return False
                    scroll_count += 1
                    continue
                checking_targets = False
                if scroll_count:
                    if not _scroll_up_to_top(context, argv.node_name, swipes=max(4, scroll_count)):
                        return False
                    stale_count, scroll_count, last_signature = 0, 0, None
                    continue

            step = choose_next_quick_team_step(
                cards,
                targets,
                known_story_roles=known_story_roles,
                confirmed_selected=confirmed_selected,
                max_team_size=max_team_size,
                fill_empty_only=bool(fill_from),
            )

            action = step["action"]
            if action == "confirm":
                return True

            if action == "click":
                px, py = step["point"]
                reason = step.get("reason")
                role = str(step.get("role") or "")
                selecting = reason == "select_target"
                if (role in toggled or _formation_stopping(context)
                        or _formation_badge(entries, px) != ("unselected" if selecting else "selected")):
                    print(f"[AutoTeamFormation] 「{role}」当前状态不明确，已停止调整。", flush=True)
                    return False
                print(
                    f"[AutoTeamFormation] {reason}: {role} @ ({px}, {py})",
                    flush=True,
                )
                if not _tap_point(context, argv.node_name, int(px), int(py)):
                    return False
                if not _verify_formation_toggle(context, argv.node_name, targets, role, int(px), selecting):
                    print(f"[AutoTeamFormation] 未能核实「{role}」的上阵状态，不再调整或确认。", flush=True)
                    return False
                toggled.add(role)
                if selecting:
                    confirmed_selected.add(role)
                else:
                    confirmed_selected.discard(role)
                continue

            if action == "scroll":
                sig = quick_team_page_signature(cards)
                stale_count = stale_count + 1 if sig == last_signature else 0
                last_signature = sig
                if stale_count >= STALE_PAGE_LIMIT or scroll_count >= MAX_SCROLL_STEPS:
                    if returned_to_top:
                        print("[AutoTeamFormation] 无法完成目标阵容，已停止。", flush=True)
                        return False
                    returned_to_top = True
                    if not _scroll_up_to_top(context, argv.node_name, swipes=max(4, scroll_count)):
                        return False
                    stale_count, scroll_count, last_signature = 0, 0, None
                    continue

                scroll_count += 1
                if not _scroll_down_one_row(context, argv.node_name):
                    return False

        print("[AutoTeamFormation] 操作超时，未确认目标阵容。", flush=True)
        return False
