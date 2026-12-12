from __future__ import annotations

from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from agent.utils.action_helpers import ocr_roi, parse_action_param, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import is_stopping, return_to_lobby
from agent.utils.recognition import _box_xywh
from maa_resonance.logic.daily_routine import REWARD_POPUP_TOP_SAFE_POINT
from maa_resonance.logic.security_agency import (
    SECURITY_ARREST_CANCEL_POINT,
    SECURITY_ARREST_CONFIRM_POINT,
    SECURITY_ARREST_DISMISS_POINT,
    SECURITY_ARREST_MAX_POINT,
    SECURITY_ARREST_MODAL_OWNED_ROI,
    SECURITY_ARREST_MODAL_TEXT_ROI,
    SECURITY_BOUNTY_CLARITY_ROI,
    SECURITY_BOUNTY_COUNT_ROI,
    SECURITY_BOUNTY_ENEMY_LEVEL_ROI,
    SECURITY_BOUNTY_FIGHT_BTN_ROI,
    SECURITY_BOUNTY_HEADER_ROI,
    SECURITY_BOUNTY_SLOTS_ROI,
    SECURITY_BOUNTY_TAB_POINT,
    SECURITY_CITY_LIST_ROI,
    SECURITY_CITY_SWIPE_DOWN,
    SECURITY_CITY_SWIPE_UP,
    SECURITY_FIGHT_BTN_ROI,
    SECURITY_PROGRESS_ROI,
    SECURITY_REMOTE_MARKER_ROI,
    SECURITY_REMOTE_REWARD_ROI,
    SECURITY_REPUTATION_ROI,
    SECURITY_SETTLE_ARREST_BTN_ROI,
    SECURITY_SETTLE_NEXT_ROI,
    SECURITY_SETTLE_VICTORY_ROI,
    SECURITY_TABS_ROI,
    SECURITY_TAB_SWIPE,
    SECURITY_TITLE_ROI,
    bounty_priority_key,
    canonicalize_bounty_city_name,
    detect_bounty_arrestable,
    detect_bounty_has_fuming_medal,
    detect_bounty_stars,
    find_start_combat_box,
    find_terminal_security_agency_go_point,
    has_remote_security_hub,
    has_security_agency_title,
    is_bounty_tab_active,
    matches_bounty_filter,
    parse_arrest_owned_count,
    parse_bounty_count,
    parse_bounty_enemy_level,
    parse_bounty_slots,
    parse_clarity_current,
    parse_expulsion_progress,
    parse_remote_city_cards,
    parse_reputation_level,
    parse_reputation_progress,
    parse_tab_progress_candidates,
    resolve_bounty_city_allowlist,
    select_unfinished_remote_cities,
    select_unfinished_tab_candidates,
    should_stop_for_reputation,
)

_ALL_100_VERIFIED_TASKS: set[int] = set()
_EXPULSION_COMPLETE_TASKS: set[int] = set()
_EXCLUDED_CITIES_BY_TASK: dict[int, set[str]] = {}
_BOUNTY_STATE_BY_TASK: dict[int, dict[str, Any]] = {}

_SECURITY_ATTACH_NODES: tuple[str, ...] = (
    "SecurityAgencyOptRunMode",
    "SecurityAgencyOptBountyFilter",
    "SecurityAgencyOptBountyCities",
    "SecurityAgencyOptBountyMaxLevel",
    "SecurityAgencyOptBountyRunMode",
    "SecurityAgencyOptBountyRunCount",
    "SecurityAgencyOptBountyArrest",
    "SecurityAgencyOptReturnLobby",
    "SecurityAgencyOptUseMedicine",
)


def _task_key(context: Context, argv: Any) -> int:
    task_detail = getattr(argv, "task_detail", None)
    task_id = getattr(task_detail, "task_id", None)
    key = int(task_id) if task_id is not None else id(context.tasker)
    if key not in _ALL_100_VERIFIED_TASKS and len(_ALL_100_VERIFIED_TASKS) > 64:
        _ALL_100_VERIFIED_TASKS.clear()
    if key not in _EXCLUDED_CITIES_BY_TASK and len(_EXCLUDED_CITIES_BY_TASK) > 64:
        _EXCLUDED_CITIES_BY_TASK.pop(next(iter(_EXCLUDED_CITIES_BY_TASK)))
    if key not in _BOUNTY_STATE_BY_TASK and len(_BOUNTY_STATE_BY_TASK) > 64:
        _BOUNTY_STATE_BY_TASK.pop(next(iter(_BOUNTY_STATE_BY_TASK)))
    return key


def _bounty_state(context: Context, argv: Any) -> dict[str, Any]:
    key = _task_key(context, argv)
    return _BOUNTY_STATE_BY_TASK.setdefault(
        key,
        {
            "phase": "init",
            "queue": [],
            "attempted": set(),
            "completed_runs": 0,
            "pending_target": None,
            "pending_hub_checks": 0,
            "arrest_tried": False,
            "done": False,
        },
    )


def _read_security_options(context: Context, argv: Any, *, param_attr: str = "custom_action_param") -> dict[str, Any]:
    merged = dict(_parse_param(getattr(argv, param_attr, None)))
    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for node_name in _SECURITY_ATTACH_NODES:
            try:
                node_data = get_node_data(node_name)
            except Exception:
                node_data = None
            if isinstance(node_data, dict) and isinstance(node_data.get("attach"), dict):
                merged.update(node_data["attach"])
    return merged


def _parse_param(raw: Any) -> dict[str, Any]:
    return parse_action_param(raw)


def _ocr_roi(context: Context, image: Any, node_name: str, roi: tuple[int, int, int, int]) -> list[dict[str, Any]]:
    return ocr_roi(context, image, node_name, roi)


def _tap_point(context: Context, node_name: str, point: tuple[int, int]) -> bool:
    return tap_point(context, node_name, point)


def _swipe_points(
    context: Context,
    node_name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration: int = 420,
) -> bool:
    return swipe_points(
        context,
        node_name,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        duration=duration,
        end_hold=150,
    )


def _try_switch_unfinished_tab(context: Context, node_name: str, image: Any, *, allow_swipe: bool = True) -> bool | None:
    """True means switched, False means all observed tabs complete, None means unverifiable."""
    def _try_visible(cur_img: Any, prefix: str) -> bool | None:
        tab_entries = _ocr_roi(context, cur_img, f"{prefix}ScanTabs", SECURITY_TABS_ROI)
        excluded_x: set[int] = set()
        for idx in range(4):
            candidates = select_unfinished_tab_candidates(tab_entries, excluded_x_centers=excluded_x)
            if not candidates:
                tabs = parse_tab_progress_candidates(tab_entries)
                return False if tabs and all(tab["percent"] == 100 for tab in tabs) else None
            chosen = candidates[0]
            tx, ty = chosen["tap_point"]
            print(
                f"[SecurityAgency] 当前关卡驱逐进度已满 100%，尝试切换至下排关卡 "
                f"(x={chosen['center_x']}, 原进度={chosen['percent']}% -> tap=({tx}, {ty}))。",
                flush=True,
            )
            new_img = None
            for retry in range(2):
                if not _tap_point(context, f"{prefix}Tab{idx}_{retry}", (tx, ty)):
                    return None
                if not sleep_with_stop(context, 0.65):
                    return None
                new_img = safe_screencap(context)
                if new_img is None:
                    return None
                new_prog = parse_expulsion_progress(
                    _ocr_roi(context, new_img, f"{prefix}Prog{idx}_{retry}", SECURITY_PROGRESS_ROI)
                )
                if new_prog is not None and new_prog < 100:
                    print(f"[SecurityAgency] 切换关卡成功，当前驱逐进度 {new_prog}%。", flush=True)
                    return True
            excluded_x.add(int(chosen["center_x"]))
            tab_entries = _ocr_roi(context, new_img, f"{prefix}Rescan{idx}", SECURITY_TABS_ROI)
        return None

    switched = _try_visible(image, node_name)
    if switched is not False:
        return switched
    if not allow_swipe:
        return False

    x1, y1, x2, y2 = SECURITY_TAB_SWIPE
    if not _swipe_points(context, f"{node_name}TabBar", x1, y1, x2, y2):
        return None
    if not sleep_with_stop(context, 0.55):
        return None
    swiped_img = safe_screencap(context)
    if swiped_img is None:
        return None
    return _try_visible(swiped_img, f"{node_name}Swiped")


@AgentServer.custom_recognition("security_agency_reputation_reached")
class SecurityAgencyReputationReachedRecognition(CustomRecognition):
    """Stop Security Agency farming once bottom-left city reputation reaches target_level."""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        params = _parse_param(getattr(argv, "custom_recognition_param", None))
        raw_target = params.get("target_level", 1)
        try:
            target_level = int(raw_target)
        except (TypeError, ValueError):
            target_level = 1

        if target_level <= 0:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "unlimited"})

        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        title_entries = _ocr_roi(context, image, f"{argv.node_name}Title", SECURITY_TITLE_ROI)
        if not has_security_agency_title(title_entries):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_security_page"})

        fight_entries = _ocr_roi(context, image, f"{argv.node_name}FightBtn", SECURITY_FIGHT_BTN_ROI)
        if find_start_combat_box(fight_entries) is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "fight_btn_hidden"})

        rep_entries = _ocr_roi(context, image, f"{argv.node_name}Reputation", SECURITY_REPUTATION_ROI)
        level = parse_reputation_level(rep_entries)
        progress = parse_reputation_progress(rep_entries)
        if should_stop_for_reputation(level, target_level):
            progress_str = f"{progress[0]}/{progress[1]}" if progress else "unknown"
            print(
                f"[SecurityAgency] 城市声望已达 {level} 级（目标 {target_level} 级，进度 {progress_str}），停止刷取。",
                flush=True,
            )
            return CustomRecognition.AnalyzeResult(
                box=(94, 656, 116, 22),
                detail={
                    "ok": True,
                    "level": level,
                    "target_level": target_level,
                    "progress": list(progress) if progress else None,
                },
            )

        return CustomRecognition.AnalyzeResult(
            box=None,
            detail={
                "ok": False,
                "level": level,
                "target_level": target_level,
                "progress": list(progress) if progress else None,
            },
        )


@AgentServer.custom_recognition("security_agency_progress_complete")
class SecurityAgencyProgressCompleteRecognition(CustomRecognition):
    """Detect when local Security Agency top-right expulsion progress reaches 100%."""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        params = _parse_param(getattr(argv, "custom_recognition_param", None))
        stop_when_all_complete = bool(params.get("stop_when_all_complete", False))
        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        title_entries = _ocr_roi(context, image, f"{argv.node_name}Title", SECURITY_TITLE_ROI)
        if not has_security_agency_title(title_entries):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_local_security_page"})

        fight_entries = _ocr_roi(context, image, f"{argv.node_name}FightBtn", SECURITY_FIGHT_BTN_ROI)
        if find_start_combat_box(fight_entries) is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "fight_btn_hidden"})

        prog_entries = _ocr_roi(context, image, f"{argv.node_name}Progress", SECURITY_PROGRESS_ROI)
        progress_pct = parse_expulsion_progress(prog_entries)
        if progress_pct is None or progress_pct < 100:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "progress_pct": progress_pct},
            )

        tab_entries = _ocr_roi(context, image, f"{argv.node_name}Tabs", SECURITY_TABS_ROI)
        unfinished = select_unfinished_tab_candidates(tab_entries)
        tkey = _task_key(context, argv)
        if unfinished:
            _ALL_100_VERIFIED_TASKS.discard(tkey)
            return CustomRecognition.AnalyzeResult(
                box=(1128, 189, 109, 59),
                detail={
                    "ok": True,
                    "progress_pct": progress_pct,
                    "unfinished_count": len(unfinished),
                },
            )

        if not stop_when_all_complete and tkey in _ALL_100_VERIFIED_TASKS:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "all_100_already_verified"},
            )

        return CustomRecognition.AnalyzeResult(
            box=(1128, 189, 109, 59),
            detail={
                "ok": True,
                "progress_pct": progress_pct,
                "unfinished_count": 0,
            },
        )


@AgentServer.custom_action("security_agency_switch_tab")
class SecurityAgencySwitchTabAction(CustomAction):
    """Switch to a bottom mission tab with <100% expulsion progress on the local Security Agency page."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _parse_param(getattr(argv, "custom_action_param", None))
        stop_when_all_complete = bool(params.get("stop_when_all_complete", False))
        tkey = _task_key(context, argv)

        image = safe_screencap(context)
        if image is None:
            return False
        switched = _try_switch_unfinished_tab(context, argv.node_name, image, allow_swipe=True)
        if switched is None:
            return False
        if switched:
            _ALL_100_VERIFIED_TASKS.discard(tkey)
            return True
        if context.tasker.stopping:
            return False

        _ALL_100_VERIFIED_TASKS.add(tkey)
        if stop_when_all_complete:
            print("[SecurityAgency] 所有可切换关卡驱逐进度均已达 100%，按配置停止刷取。", flush=True)
            _EXPULSION_COMPLETE_TASKS.add(tkey)
            return True

        print(
            "[SecurityAgency] 所有关卡驱逐进度均已达 100%，继续刷取当前关卡以累计城市声望。",
            flush=True,
        )
        fight_img = safe_screencap(context)
        if fight_img is None:
            return False
        fight_entries = _ocr_roi(context, fight_img, f"{argv.node_name}FightBtn", SECURITY_FIGHT_BTN_ROI)
        fight_box = find_start_combat_box(fight_entries)
        if fight_box is None:
            return False
        fx = int(round(fight_box[0] + fight_box[2] / 2.0))
        fy = int(round(fight_box[1] + fight_box[3] / 2.0))
        return _tap_point(context, f"{argv.node_name}FallbackFight", (fx, fy)) and sleep_with_stop(context, 0.8)


@AgentServer.custom_recognition("security_agency_remote_needs_advance")
class SecurityAgencyRemoteNeedsAdvanceRecognition(CustomRecognition):
    """On the remote Security Agency hub, trigger tab/city switching whenever current target is 100% or locked."""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        marker_entries = _ocr_roi(context, image, f"{argv.node_name}Marker", SECURITY_REMOTE_MARKER_ROI)
        reward_entries = _ocr_roi(context, image, f"{argv.node_name}Reward", SECURITY_REMOTE_REWARD_ROI)
        if not has_remote_security_hub(marker_entries, reward_entries):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_remote_hub"})

        fight_entries = _ocr_roi(context, image, f"{argv.node_name}FightBtn", SECURITY_FIGHT_BTN_ROI)
        fight_box = find_start_combat_box(fight_entries)
        prog_entries = _ocr_roi(context, image, f"{argv.node_name}Progress", SECURITY_PROGRESS_ROI)
        progress_pct = parse_expulsion_progress(prog_entries)

        if fight_box is not None and progress_pct is not None and progress_pct < 100:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"ok": False, "reason": "ready_to_fight", "progress_pct": progress_pct},
            )

        return CustomRecognition.AnalyzeResult(
            box=(116, 659, 76, 23),
            detail={
                "ok": True,
                "has_fight_btn": fight_box is not None,
                "progress_pct": progress_pct,
            },
        )


@AgentServer.custom_action("security_agency_remote_advance")
class SecurityAgencyRemoteAdvanceAction(CustomAction):
    """Switch tabs and scroll/switch cities on the remote Security Agency hub until all cities reach 100%."""

    def _try_switch_visible_cities(
        self,
        context: Context,
        node_name: str,
        image: Any,
        excluded_cities: set[str],
    ) -> tuple[bool | None, tuple[str, ...]]:
        city_entries = _ocr_roi(context, image, f"{node_name}Cities", SECURITY_CITY_LIST_ROI)
        all_cards = parse_remote_city_cards(city_entries)
        signature = tuple(str(c["city_name"]) for c in all_cards)
        if not signature or any(name.startswith("row_") for name in signature):
            return None, signature

        candidates = select_unfinished_remote_cities(city_entries, excluded_cities=excluded_cities)
        for idx, card in enumerate(candidates):
            if context.tasker.stopping:
                return None, signature
            city_name = str(card["city_name"])
            tx, ty = card["tap_point"]
            print(
                f"[SecurityAgency] 切换远程城市「{city_name}」（列表进度 {card['percent']}% -> tap=({tx}, {ty})）。",
                flush=True,
            )
            if not _tap_point(context, f"{node_name}City{idx}", (tx, ty)):
                return None, signature
            if not sleep_with_stop(context, 0.65):
                return None, signature
            cur_img = safe_screencap(context)
            if cur_img is None:
                return None, signature

            fight_box = find_start_combat_box(
                _ocr_roi(context, cur_img, f"{node_name}Fight{idx}", SECURITY_FIGHT_BTN_ROI)
            )
            if fight_box is None:
                lock_entries = _ocr_roi(context, cur_img, f"{node_name}Access{idx}", [380, 110, 890, 500])
                if not any("未解锁" in str(e.get("text", "")) or "尚未开放" in str(e.get("text", "")) for e in lock_entries):
                    return None, signature
                print(
                    f"[SecurityAgency] 城市「{city_name}」未显示「前往作战」（可能尚未解锁远程刷取），跳过。",
                    flush=True,
                )
                excluded_cities.add(city_name)
                continue

            cur_prog = parse_expulsion_progress(
                _ocr_roi(context, cur_img, f"{node_name}CityProg{idx}", SECURITY_PROGRESS_ROI)
            )
            if cur_prog is not None and cur_prog < 100:
                print(f"[SecurityAgency] 已切至「{city_name}」，当前关卡驱逐进度 {cur_prog}%。", flush=True)
                return True, signature

            if cur_prog is None:
                return None, signature
            switched = _try_switch_unfinished_tab(context, f"{node_name}CityTab{idx}", cur_img, allow_swipe=True)
            if switched is None:
                return None, signature
            if switched:
                return True, signature
            if context.tasker.stopping:
                return False, signature

            excluded_cities.add(city_name)

        return False, signature

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        tkey = _task_key(context, argv)
        excluded_cities = _EXCLUDED_CITIES_BY_TASK.setdefault(tkey, set())

        image = safe_screencap(context)
        if image is None:
            return False

        # Ensure the 驱逐任务 tab is active if 前往作战 was hidden because 悬赏任务 was selected.
        fight_box = find_start_combat_box(_ocr_roi(context, image, f"{argv.node_name}Fight0", SECURITY_FIGHT_BTN_ROI))
        if fight_box is None:
            if not _tap_point(context, f"{argv.node_name}ExpulsionTab", (154, 670)):
                return False
            if not sleep_with_stop(context, 0.55):
                return False
            image = safe_screencap(context)
            if image is None:
                return False
            fight_box = find_start_combat_box(
                _ocr_roi(context, image, f"{argv.node_name}Fight1", SECURITY_FIGHT_BTN_ROI)
            )

        if fight_box is not None:
            cur_prog = parse_expulsion_progress(
                _ocr_roi(context, image, f"{argv.node_name}Prog0", SECURITY_PROGRESS_ROI)
            )
            if cur_prog is not None and cur_prog < 100:
                return True
            if cur_prog is None:
                return False
            switched = _try_switch_unfinished_tab(context, f"{argv.node_name}Tab", image, allow_swipe=True)
            if switched is None:
                return False
            if switched:
                return True
            if context.tasker.stopping:
                return False

        # Current city has all tabs at 100% (or is locked); scan current window and scroll down.
        switched, last_sig = self._try_switch_visible_cities(context, f"{argv.node_name}Cur", image, excluded_cities)
        if switched is None:
            return False
        if switched:
            return True
        if context.tasker.stopping:
            return False

        x1, y1, x2, y2 = SECURITY_CITY_SWIPE_DOWN
        for step in range(6):
            if not _swipe_points(context, f"{argv.node_name}Down{step}", x1, y1, x2, y2, duration=450):
                return False
            if not sleep_with_stop(context, 0.55):
                return False
            cur_img = safe_screencap(context)
            if cur_img is None:
                return False
            switched, cur_sig = self._try_switch_visible_cities(
                context, f"{argv.node_name}Down{step}", cur_img, excluded_cities
            )
            if switched is None:
                return False
            if switched:
                return True
            if context.tasker.stopping:
                return False
            if cur_sig and cur_sig == last_sig:
                break
            last_sig = cur_sig
        else:
            return False

        # Also sweep back up once in case the list started partway down.
        ux1, uy1, ux2, uy2 = SECURITY_CITY_SWIPE_UP
        for step in range(5):
            if not _swipe_points(context, f"{argv.node_name}Up{step}", ux1, uy1, ux2, uy2, duration=450):
                return False
            if not sleep_with_stop(context, 0.55):
                return False
            cur_img = safe_screencap(context)
            if cur_img is None:
                return False
            switched, cur_sig = self._try_switch_visible_cities(
                context, f"{argv.node_name}Up{step}", cur_img, excluded_cities
            )
            if switched is None:
                return False
            if switched:
                return True
            if context.tasker.stopping:
                return False
            if cur_sig and cur_sig == last_sig:
                break
            last_sig = cur_sig
        else:
            return False

        print("[SecurityAgency] 所有已解锁城市的驱逐进度均已达到 100%，全自动铁安局任务完成！", flush=True)
        _EXPULSION_COMPLETE_TASKS.add(tkey)
        return True


@AgentServer.custom_recognition("security_agency_expulsion_complete")
class SecurityAgencyExpulsionCompleteRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult | None:
        key = _task_key(context, argv)
        if key in _EXPULSION_COMPLETE_TASKS:
            _EXPULSION_COMPLETE_TASKS.discard(key)
            return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1), detail={"verified": True})
        return None


@AgentServer.custom_recognition("security_agency_terminal_card")
class SecurityAgencyTerminalCardRecognition(CustomRecognition):
    """Detect the 铁安局 card inside the 作战终端 hub screen."""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        entries = _ocr_roi(context, image, f"{argv.node_name}Scan", (0, 0, 1280, 720))
        point = find_terminal_security_agency_go_point(entries)
        if point is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        px, py = point
        return CustomRecognition.AnalyzeResult(
            box=(max(0, px - 40), max(0, py - 20), 80, 40),
            detail={"ok": True, "tap_point": [px, py]},
        )


def _normalize_slot_title(text: str) -> str:
    return "".join(str(text or "").split()).strip()


def _finish_bounty_task(
    context: Context,
    state: dict[str, Any],
    prefix: str,
    *,
    return_lobby: bool,
) -> bool:
    if is_stopping(context):
        return False
    if return_lobby and not return_to_lobby(context, f"{prefix}Lobby", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT):
        print("[SecurityBounty] 未能确认已回到列车大厅，任务停止。", flush=True)
        return False
    state.update(done=True, pending_target=None, arrest_tried=False)
    return True


def _ensure_bounty_tab(context: Context, node_name: str, image: Any) -> Any | None:
    hdr = _ocr_roi(context, image, f"{node_name}Hdr", SECURITY_BOUNTY_HEADER_ROI)
    cnt = _ocr_roi(context, image, f"{node_name}Cnt", SECURITY_BOUNTY_COUNT_ROI)
    if is_bounty_tab_active(image, hdr, cnt):
        return image
    if not _tap_point(context, f"{node_name}BountyTab", SECURITY_BOUNTY_TAB_POINT):
        return None
    if not sleep_with_stop(context, 0.6):
        return None
    return safe_screencap(context)


def _scroll_cities_to_top(context: Context, node_name: str) -> Any | None:
    ux1, uy1, ux2, uy2 = SECURITY_CITY_SWIPE_UP
    for step in range(2):
        if not _swipe_points(context, f"{node_name}TopUp{step}", ux1, uy1, ux2, uy2, duration=420):
            return None
        if not sleep_with_stop(context, 0.5):
            return None
    return safe_screencap(context)


def _scan_all_bounties(
    context: Context,
    node_name: str,
    opts: dict[str, Any],
) -> list[dict[str, Any]] | None:
    filter_mode = str(opts.get("bounty_filter", "boss_only") or "boss_only")
    try:
        max_enemy_level = int(opts.get("max_enemy_level", 0) or 0)
    except (TypeError, ValueError):
        max_enemy_level = 0
    allowed_cities = resolve_bounty_city_allowlist(opts)
    cities_configured = bool(opts.get("bounty_cities_configured", False))
    if cities_configured and not allowed_cities:
        print("[SecurityBounty] 未勾选任何城市，跳过扫描并完成。", flush=True)
        return []

    cur_img = _scroll_cities_to_top(context, node_name)
    if cur_img is None:
        return None

    matched: list[dict[str, Any]] = []
    seen_cities: set[str] = set()
    city_order = 0
    last_sig: tuple[str, ...] = ()
    dx1, dy1, dx2, dy2 = SECURITY_CITY_SWIPE_DOWN

    for page in range(6):
        if context.tasker.stopping:
            return None
        city_entries = _ocr_roi(context, cur_img, f"{node_name}ScanCities{page}", SECURITY_CITY_LIST_ROI)
        cards = parse_remote_city_cards(city_entries)
        if not cards or any(str(card["city_name"]).startswith("row_") for card in cards):
            return None
        sig = tuple(canonicalize_bounty_city_name(str(c["city_name"])) for c in cards)

        for card_idx, card in enumerate(cards):
            canon_city = canonicalize_bounty_city_name(str(card["city_name"]))
            if not canon_city or canon_city in seen_cities:
                continue
            seen_cities.add(canon_city)
            city_idx = city_order
            city_order += 1

            if allowed_cities and canon_city not in allowed_cities:
                continue

            if not _tap_point(context, f"{node_name}City{page}_{card_idx}", card["tap_point"]):
                return None
            if not sleep_with_stop(context, 0.55):
                return None
            city_img = safe_screencap(context)
            if city_img is None:
                return None

            count_pair = parse_bounty_count(_ocr_roi(context, city_img, f"{node_name}Cnt{city_idx}", SECURITY_BOUNTY_COUNT_ROI))
            if count_pair is not None and count_pair[0] <= 0:
                print(f"[SecurityBounty] {canon_city}: 今日悬赏 0/{count_pair[1]}，跳过。", flush=True)
                continue

            slot_entries = _ocr_roi(context, city_img, f"{node_name}Slots{city_idx}", SECURITY_BOUNTY_SLOTS_ROI)
            slots = parse_bounty_slots(slot_entries)
            if not slots:
                return None
            for slot_idx, slot in enumerate(slots):
                if not _tap_point(context, f"{node_name}Slot{city_idx}_{slot_idx}", slot["tap_point"]):
                    return None
                if not sleep_with_stop(context, 0.45):
                    return None
                slot_img = safe_screencap(context)
                if slot_img is None:
                    return None

                stars = detect_bounty_stars(slot_img)
                has_medal = detect_bounty_has_fuming_medal(slot_img)
                arrestable = detect_bounty_arrestable(slot_img)
                enemy_level = parse_bounty_enemy_level(
                    _ocr_roi(context, slot_img, f"{node_name}Lvl{city_idx}_{slot_idx}", SECURITY_BOUNTY_ENEMY_LEVEL_ROI)
                )
                ok = matches_bounty_filter(
                    filter_mode=filter_mode,
                    stars=stars,
                    has_fuming_medal=has_medal,
                    enemy_level=enemy_level,
                    max_enemy_level=max_enemy_level,
                    city_name=canon_city,
                    allowed_cities=allowed_cities or None,
                )
                tag = "强敌" if has_medal else "普通"
                print(
                    f"[SecurityBounty] 扫描 {canon_city} / {slot['title']} | {stars or '?'}★ {tag} "
                    f"Lv.{enemy_level or '?'} {'[可逮捕]' if arrestable else ''} -> {'入选' if ok else '跳过'}",
                    flush=True,
                )
                if ok:
                    matched.append(
                        {
                            "city": canon_city,
                            "title": str(slot["title"]),
                            "stars": int(stars or 0),
                            "has_fuming_medal": bool(has_medal),
                            "arrestable": bool(arrestable),
                            "enemy_level": enemy_level,
                            "city_index": city_idx,
                            "slot_index": slot_idx,
                        }
                    )

        if sig and sig == last_sig:
            break
        last_sig = sig
        if not _swipe_points(context, f"{node_name}Down{page}", dx1, dy1, dx2, dy2, duration=450):
            return None
        if not sleep_with_stop(context, 0.55):
            return None
        cur_img = safe_screencap(context)
        if cur_img is None:
            return None

    matched.sort(key=bounty_priority_key)
    return matched


def _select_city_in_list(context: Context, node_name: str, target_city: str, image: Any) -> Any | None:
    def _try_visible(frame: Any, tag: str) -> Any | None:
        cards = parse_remote_city_cards(_ocr_roi(context, frame, f"{tag}Cities", SECURITY_CITY_LIST_ROI))
        for card in cards:
            if canonicalize_bounty_city_name(str(card["city_name"])) == target_city:
                if not _tap_point(context, f"{tag}TapCity", card["tap_point"]):
                    return None
                if not sleep_with_stop(context, 0.55):
                    return None
                return safe_screencap(context)
        return False

    res = _try_visible(image, f"{node_name}Cur")
    if res is not False:
        return res

    cur_img = _scroll_cities_to_top(context, f"{node_name}Nav")
    if cur_img is None:
        return None
    dx1, dy1, dx2, dy2 = SECURITY_CITY_SWIPE_DOWN
    last_sig: tuple[str, ...] = ()
    for step in range(6):
        res = _try_visible(cur_img, f"{node_name}Nav{step}")
        if res is not False:
            return res
        cards = parse_remote_city_cards(_ocr_roi(context, cur_img, f"{node_name}Sig{step}", SECURITY_CITY_LIST_ROI))
        sig = tuple(canonicalize_bounty_city_name(str(c["city_name"])) for c in cards)
        if sig and sig == last_sig:
            break
        last_sig = sig
        if not _swipe_points(context, f"{node_name}NavDown{step}", dx1, dy1, dx2, dy2, duration=450):
            return None
        if not sleep_with_stop(context, 0.55):
            return None
        cur_img = safe_screencap(context)
        if cur_img is None:
            return None
    return None


def _match_bounty_slot(slots: list[dict[str, Any]], target_title: str) -> dict[str, Any] | None:
    norm_target = _normalize_slot_title(target_title)
    for slot in slots:
        if _normalize_slot_title(slot["title"]) == norm_target:
            return slot
    for slot in slots:
        norm_slot = _normalize_slot_title(slot["title"])
        if norm_target and norm_slot and (norm_target in norm_slot or norm_slot in norm_target):
            return slot
    return None


@AgentServer.custom_recognition("security_agency_bounty_done")
class SecurityAgencyBountyDoneRecognition(CustomRecognition):
    """Trigger clean task exit once the Daily Bounty run is marked complete."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        if _bounty_state(context, argv).get("done"):
            return CustomRecognition.AnalyzeResult(box=(0, 0, 10, 10), detail={"done": True})
        return CustomRecognition.AnalyzeResult(box=None, detail={"done": False})


@AgentServer.custom_recognition("security_agency_bounty_victory")
class SecurityAgencyBountyVictoryRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        if _bounty_state(context, argv)["pending_target"] and argv.image is not None:
            entries = _ocr_roi(context, argv.image, f"{argv.node_name}Result", (40, 140, 1200, 550))
            text = "".join("".join(str(e.get("text") or "").split()) for e in entries).upper()
            if any(label in text for label in ("作战胜利", "战斗胜利", "COMBATSUCCESSFUL", "MISSIONCOMPLETED", "通关记录")):
                return CustomRecognition.AnalyzeResult(box=(40, 140, 1200, 550), detail={"victory": True})
        return CustomRecognition.AnalyzeResult(box=None, detail={})


@AgentServer.custom_action("security_agency_record_bounty_settlement")
class SecurityAgencyRecordBountySettlementAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _bounty_state(context, argv)
        target = state["pending_target"]
        if target is not None:
            state["attempted"].add(target)
            state["completed_runs"] += 1
            state["pending_target"] = None
            print(f"[SecurityBounty] 已确认第 {state['completed_runs']} 场悬赏结算：{target[0]} / {target[1]}。", flush=True)
        return True


@AgentServer.custom_recognition("security_agency_daily_bounty_mode")
class SecurityAgencyDailyBountyModeRecognition(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        opts = _read_security_options(context, argv, param_attr="custom_recognition_param")
        active = opts.get("run_mode", "daily_bounty") == "daily_bounty"
        return CustomRecognition.AnalyzeResult(box=(0, 0, 1, 1) if active else None, detail={})


@AgentServer.custom_recognition("security_agency_bounty_clarity_stop_ready")
class SecurityAgencyBountyClarityStopRecognition(CustomRecognition):
    """In DailyBounty with medicine disabled, catch clarity prompts cleanly before StopTask nodes."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        opts = _read_security_options(context, argv, param_attr="custom_recognition_param")
        if str(opts.get("run_mode", "daily_bounty")) != "daily_bounty":
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_bounty_mode"})
        if bool(opts.get("use_medicine", False)):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "medicine_enabled"})

        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})
        entries = _ocr_roi(context, image, f"{argv.node_name}Clarity", (260, 180, 720, 260))
        for entry in entries:
            text = str(entry.get("text") or "").replace(" ", "")
            if "请选择恢复方式" in text or "澄明度不足" in text:
                return CustomRecognition.AnalyzeResult(box=(300, 220, 300, 60), detail={"ok": True, "text": text})
        return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})


@AgentServer.custom_action("security_agency_bounty_clarity_finish")
class SecurityAgencyBountyClarityFinishAction(CustomAction):
    """Cancel clarity prompt if needed and exit DailyBounty cleanly without StopTask."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        opts = _read_security_options(context, argv)
        if str(opts.get("run_mode", "daily_bounty")) != "daily_bounty":
            return False

        return_lobby = bool(opts.get("return_lobby_on_finish", True))
        state = _bounty_state(context, argv)
        img = safe_screencap(context)
        if img is not None:
            prompt_entries = _ocr_roi(context, img, f"{argv.node_name}Prompt", (280, 180, 700, 220))
            if any("澄明度不足" in str(e.get("text") or "").replace(" ", "") for e in prompt_entries):
                cancel_entries = _ocr_roi(context, img, f"{argv.node_name}CancelBtn", (180, 460, 420, 140))
                cancel_pt = SECURITY_ARREST_CANCEL_POINT
                for entry in cancel_entries:
                    if "取消" in str(entry.get("text") or ""):
                        cx, cy = entry.get("center_x"), entry.get("center_y")
                        if cx is not None and cy is not None:
                            cancel_pt = (int(cx), int(cy))
                        break
                _tap_point(context, f"{argv.node_name}Cancel", cancel_pt)
                sleep_with_stop(context, 0.6)

        print("[SecurityBounty] 澄明度不足或体力药配额已用尽，安全结束悬赏任务。", flush=True)
        return _finish_bounty_task(context, state, argv.node_name, return_lobby=return_lobby)


@AgentServer.custom_recognition("security_agency_bounty_ready")
class SecurityAgencyBountyReadyRecognition(CustomRecognition):
    """Detect the remote Security Agency hub when running in DailyBounty mode."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        opts = _read_security_options(context, argv, param_attr="custom_recognition_param")
        if str(opts.get("run_mode", "daily_bounty")) != "daily_bounty":
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_bounty_mode"})

        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        marker_entries = _ocr_roi(context, image, f"{argv.node_name}Marker", SECURITY_REMOTE_MARKER_ROI)
        reward_entries = _ocr_roi(context, image, f"{argv.node_name}Reward", SECURITY_REMOTE_REWARD_ROI)
        hdr_entries = _ocr_roi(context, image, f"{argv.node_name}Hdr", SECURITY_BOUNTY_HEADER_ROI)
        cnt_entries = _ocr_roi(context, image, f"{argv.node_name}Cnt", SECURITY_BOUNTY_COUNT_ROI)
        if has_remote_security_hub(marker_entries, reward_entries) or is_bounty_tab_active(
            image, hdr_entries, cnt_entries
        ):
            return CustomRecognition.AnalyzeResult(box=(280, 650, 140, 45), detail={"ok": True})
        return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "not_remote_hub"})


@AgentServer.custom_action("security_agency_bounty_step")
class SecurityAgencyBountyStepAction(CustomAction):
    """Scan all cities on 悬赏任务, prioritize matched bounties, and launch combat step-by-step."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        opts = _read_security_options(context, argv)
        state = _bounty_state(context, argv)
        return_lobby = bool(opts.get("return_lobby_on_finish", True))
        use_medicine = bool(opts.get("use_medicine", False))
        run_mode = str(opts.get("bounty_run_mode", "unlimited") or "unlimited")
        try:
            max_runs = int(opts.get("bounty_run_count", 0) or 0)
        except (TypeError, ValueError):
            max_runs = 0

        if state["pending_target"] is not None:
            # The hub can remain visible briefly after a successful input.
            state["pending_hub_checks"] += 1
            if state["pending_hub_checks"] < 3:
                return True
            print("[SecurityBounty] 点击出击后仍在悬赏页，未识别到战斗结算，停止本次任务。", flush=True)
            return False

        if run_mode == "fixed_count" and max_runs > 0 and int(state["completed_runs"]) >= max_runs:
            print(f"[SecurityBounty] 已达到指定刷取次数上限 ({max_runs} 次)，任务完成。", flush=True)
            return _finish_bounty_task(context, state, argv.node_name, return_lobby=return_lobby)

        image = safe_screencap(context)
        if image is None:
            return False

        image = _ensure_bounty_tab(context, argv.node_name, image)
        if image is None:
            return False

        if not use_medicine:
            cur_clarity = parse_clarity_current(
                _ocr_roi(context, image, f"{argv.node_name}Clarity", SECURITY_BOUNTY_CLARITY_ROI)
            )
            if cur_clarity is not None and cur_clarity < 20:
                print(f"[SecurityBounty] 当前澄明度 {cur_clarity} < 20 且未开启体力药，结束悬赏任务。", flush=True)
                return _finish_bounty_task(context, state, argv.node_name, return_lobby=return_lobby)

        if state["phase"] != "scanned":
            queue = _scan_all_bounties(context, argv.node_name, opts)
            if queue is None:
                return False
            state["queue"] = queue
            state["phase"] = "scanned"
            print(f"[SecurityBounty] 全城扫描完成，共筛选出 {len(queue)} 个目标悬赏。", flush=True)

        while True:
            remaining = [
                item
                for item in state["queue"]
                if (item["city"], item["title"]) not in state["attempted"]
            ]
            if not remaining:
                print(f"[SecurityBounty] 已处理当前筛选结果，本次已确认结算 {state['completed_runs']} 场。", flush=True)
                return _finish_bounty_task(context, state, argv.node_name, return_lobby=return_lobby)

            target = remaining[0]
            target_key = (target["city"], target["title"])
            cur_img = safe_screencap(context)
            if cur_img is None:
                return False
            city_img = _select_city_in_list(context, argv.node_name, target["city"], cur_img)
            if city_img is None:
                if context.tasker.stopping:
                    return False
                print(f"[SecurityBounty] 未能在左侧列表定位城市「{target['city']}」，跳过该条。", flush=True)
                state["attempted"].add(target_key)
                continue

            slots = parse_bounty_slots(_ocr_roi(context, city_img, f"{argv.node_name}TargetSlots", SECURITY_BOUNTY_SLOTS_ROI))
            slot = _match_bounty_slot(slots, target["title"])
            if slot is None:
                print(f"[SecurityBounty] {target['city']} 右侧已无「{target['title']}」，跳过。", flush=True)
                state["attempted"].add(target_key)
                continue

            if not _tap_point(context, f"{argv.node_name}TapTargetSlot", slot["tap_point"]):
                return False
            if not sleep_with_stop(context, 0.5):
                return False
            ready_img = safe_screencap(context)
            if ready_img is None:
                return False

            level_cap = int(opts.get("max_enemy_level", 0) or 0)
            if level_cap > 0:
                current_level = parse_bounty_enemy_level(
                    _ocr_roi(context, ready_img, f"{argv.node_name}TargetLevel", SECURITY_BOUNTY_ENEMY_LEVEL_ROI)
                )
                if current_level is None or current_level > level_cap:
                    print(f"[SecurityBounty] 出击前无法确认敌方等级符合上限 {level_cap}，跳过该条。", flush=True)
                    state["attempted"].add(target_key)
                    continue
            fight_box = find_start_combat_box(
                _ocr_roi(context, ready_img, f"{argv.node_name}FightBtn", SECURITY_BOUNTY_FIGHT_BTN_ROI)
            )
            if fight_box is None or fight_box[2] <= 0 or fight_box[3] <= 0:
                print("[SecurityBounty] 未识别到「前往作战」按钮，停止本次任务。", flush=True)
                return False
            fight_pt = (round(fight_box[0] + fight_box[2] / 2), round(fight_box[1] + fight_box[3] / 2))
            print(
                f"[SecurityBounty] 出击：{target['city']} / {target['title']} ({target['stars']}★"
                f"{' 强敌' if target['has_fuming_medal'] else ''})",
                flush=True,
            )
            if not _tap_point(context, f"{argv.node_name}EnterFight", fight_pt):
                return False
            state.update(pending_target=target_key, pending_hub_checks=0, arrest_tried=False)
            return sleep_with_stop(context, 1.0)


@AgentServer.custom_recognition("security_agency_settle_arrest_ready")
class SecurityAgencySettleArrestRecognition(CustomRecognition):
    """Detect the blue 逮捕 button on the post-combat victory screen before Next."""

    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult:
        opts = _read_security_options(context, argv, param_attr="custom_recognition_param")
        if str(opts.get("arrest_mode", "auto_one")) == "skip":
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "skip_mode"})
        if _bounty_state(context, argv).get("arrest_tried"):
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "already_tried"})

        image = getattr(argv, "image", None)
        if image is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False})

        arrest_entries = _ocr_roi(context, image, f"{argv.node_name}ArrestBtn", SECURITY_SETTLE_ARREST_BTN_ROI)
        arrest_box = None
        for entry in arrest_entries:
            if "逮捕" in str(entry.get("text") or "").replace(" ", ""):
                x, y, w, h = entry.get("x"), entry.get("y"), entry.get("w"), entry.get("h")
                if all(v is not None for v in (x, y, w, h)):
                    arrest_box = (int(x), int(y), int(w), int(h))
                    break
        if arrest_box is None:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "no_arrest_btn"})

        victory_entries = _ocr_roi(context, image, f"{argv.node_name}Victory", SECURITY_SETTLE_VICTORY_ROI)
        next_entries = _ocr_roi(context, image, f"{argv.node_name}Next", SECURITY_SETTLE_NEXT_ROI)
        has_victory_ctx = any("作战胜利" in str(e.get("text") or "") for e in victory_entries) or any(
            kw in str(e.get("text") or "") for e in next_entries for kw in ("下一步", "作战数据")
        )
        if not has_victory_ctx:
            return CustomRecognition.AnalyzeResult(box=None, detail={"ok": False, "reason": "no_victory_ctx"})
        return CustomRecognition.AnalyzeResult(box=arrest_box, detail={"ok": True})


@AgentServer.custom_action("security_agency_settle_arrest_action")
class SecurityAgencySettleArrestAction(CustomAction):
    """Execute prisoner arrest on victory screen, skipping smoothly if warrants are empty."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        state = _bounty_state(context, argv)
        state["arrest_tried"] = True

        opts = _read_security_options(context, argv)
        arrest_mode = str(opts.get("arrest_mode", "auto_one") or "auto_one")
        if arrest_mode == "skip":
            return True

        reco = getattr(argv, "reco_detail", None)
        box = _box_xywh(getattr(reco, "box", None))
        if box is None or box[2] <= 0 or box[3] <= 0:
            return False
        btn_pt = (round(box[0] + box[2] / 2), round(box[1] + box[3] / 2))

        if not _tap_point(context, f"{argv.node_name}TapArrest", btn_pt):
            return False
        if not sleep_with_stop(context, 1.0):
            return False
        modal_img = safe_screencap(context)
        if modal_img is None:
            return False

        modal_entries = _ocr_roi(context, modal_img, f"{argv.node_name}Modal", SECURITY_ARREST_MODAL_TEXT_ROI)
        if not any(kw in str(e.get("text") or "") for e in modal_entries for kw in ("逮捕令", "捕捉", "囚犯")):
            print("[SecurityBounty] 点击逮捕未弹出逮捕令确认窗（可能无可用逮捕令），跳过逮捕。", flush=True)
            return True

        owned_entries = _ocr_roi(context, modal_img, f"{argv.node_name}Owned", SECURITY_ARREST_MODAL_OWNED_ROI)
        owned_count = parse_arrest_owned_count(owned_entries)
        if owned_count is not None and owned_count <= 0:
            print("[SecurityBounty] 当前持有 0 张逮捕令，取消逮捕。", flush=True)
            _tap_point(context, f"{argv.node_name}CancelZero", SECURITY_ARREST_CANCEL_POINT)
            return sleep_with_stop(context, 0.5)

        if arrest_mode == "auto_max":
            if not _tap_point(context, f"{argv.node_name}MaxWarrant", SECURITY_ARREST_MAX_POINT):
                return False
            if not sleep_with_stop(context, 0.35):
                return False

        if not _tap_point(context, f"{argv.node_name}Confirm", SECURITY_ARREST_CONFIRM_POINT):
            return False
        if not sleep_with_stop(context, 1.2):
            return False

        post_img = safe_screencap(context)
        if post_img is None:
            return False
        still_modal = _ocr_roi(context, post_img, f"{argv.node_name}StillModal", SECURITY_ARREST_MODAL_TEXT_ROI)
        if any(kw in str(e.get("text") or "") for e in still_modal for kw in ("逮捕令", "捕捉")):
            print("[SecurityBounty] 逮捕确认未关闭（可能监狱已满或道具不足），取消继续结算。", flush=True)
            _tap_point(context, f"{argv.node_name}CancelStuck", SECURITY_ARREST_CANCEL_POINT)
            return sleep_with_stop(context, 0.5)

        for step in range(6):
            cur_img = post_img if step == 0 else safe_screencap(context)
            if cur_img is None:
                return False
            overlay = _ocr_roi(context, cur_img, f"{argv.node_name}Overlay{step}", (120, 60, 1040, 640))
            if any(
                kw in str(e.get("text") or "")
                for e in overlay
                for kw in ("跳过动画", "触碰空白", "点击空白", "成功逮捕", "逮捕失败")
            ):
                if not _tap_point(context, f"{argv.node_name}Dismiss{step}", SECURITY_ARREST_DISMISS_POINT):
                    return False
                if not sleep_with_stop(context, 0.85):
                    return False
                continue
            hub_hdr = _ocr_roi(context, cur_img, f"{argv.node_name}HubHdr{step}", SECURITY_BOUNTY_HEADER_ROI)
            next_btn = _ocr_roi(context, cur_img, f"{argv.node_name}NextChk{step}", SECURITY_SETTLE_NEXT_ROI)
            if any("城市悬赏" in str(e.get("text") or "") for e in hub_hdr) or any(
                "下一步" in str(e.get("text") or "") for e in next_btn
            ):
                break
            if not sleep_with_stop(context, 0.75):
                return False
        return True
