"""整顿中心（监狱）运行时配置解析与专项诊断日志 / Issue 压缩包导出（纯 Python 零外置视觉依赖）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Sequence
import zipfile

from maa_resonance.logic.planning.prison_executor import format_receipt_asset
from maa_resonance.logic.planning.diagnostics_common import (
    DEFAULT_MAX_DIAG_FILES,
    MAX_DIAG_SCREENSHOTS,
    VALID_DIAG_EXPORT_MODES,
    _DIAG_FILENAME_SANITIZE_RE,
    _USER_HOME_RE,
    _dump_model_or_obj,
    _png_chunk,
    _safe_bool,
    _safe_int,
    encode_png_bytes,
    mask_uid,
    prune_old_diagnostic_files,
    sanitize_json_payload,
    sanitize_text_for_export,
)

ALL_PRISON_AUTO_MODULES: tuple[str, ...] = (
    "todo_claim",
    "prisoner_checkin",
    "finance_auto_refill",
    "order_deliver",
    "order_delete_free",
    "building_upgrade",
    "warehouse_coin_expand",
    "shop_recipes",
    "shop_items",
    "raw_predeposit",
    "raw_start",
    "ws_edit_team",
    "ws_machine_upgrade",
    "ws_start_prod",
)

PRISON_MODULE_LABELS: dict[str, str] = {
    "todo_claim": "事项一览自动领奖",
    "prisoner_checkin": "名册未整顿囚犯办理入住",
    "finance_auto_refill": "财务中心保证金 80% 自动补满",
    "order_deliver": "黑月运输订单自动交付",
    "order_delete_free": "黑月低效订单免费删除",
    "building_upgrade": "核心与合规建筑升级/解锁",
    "warehouse_coin_expand": "双仓左侧铁盟币扩容",
    "shop_recipes": "兑换商店冲级配方兑换",
    "shop_items": "兑换商店拉普拉斯协议/胶卷兑换",
    "raw_predeposit": "原料车间铁盟币预存",
    "raw_start": "原料车间配员与启动采集",
    "ws_edit_team": "生产车间快速编队与设组长",
    "ws_machine_upgrade": "生产车间 LV6 缝纫机升级",
    "ws_start_prod": "生产车间高优白名单排产",
}

PRISON_SCOPE_PRESETS: dict[str, frozenset[str]] = {
    "full_safe": frozenset(ALL_PRISON_AUTO_MODULES),
    "orders_and_prod": frozenset(
        {
            "todo_claim",
            "prisoner_checkin",
            "finance_auto_refill",
            "order_deliver",
            "order_delete_free",
            "raw_predeposit",
            "raw_start",
            "ws_edit_team",
            "ws_start_prod",
        }
    ),
    "build_and_buy": frozenset(
        {
            "building_upgrade",
            "warehouse_coin_expand",
            "shop_recipes",
            "shop_items",
        }
    ),
}

VALID_PROD_DURATION_PREFS: tuple[str, ...] = ("8h", "4h", "2h")
VALID_RAW_WORKER_MODES: tuple[str, ...] = ("balanced", "raw_priority", "predeposit_only")


@dataclass(frozen=True)
class PrisonRuntimeConfig:
    """整顿中心任务的解析后运行时配置（支持预设范围与 14 项细粒度模块开关）。"""

    exec_mode: str = "plan_only"
    auto_scope: str = "orders_and_prod"
    enabled_modules: frozenset[str] = field(default_factory=lambda: PRISON_SCOPE_PRESETS["orders_and_prod"])
    reserve_coins: int = 15_000_000
    scan_subpages: bool = True
    allow_huashi_motors: bool = False
    allow_huashi_warehouse: bool = False
    player_level: int = 71
    auto_open_report: bool = True
    prod_duration_pref: str = "8h"
    raw_worker_mode: str = "balanced"
    warehouse_batch_cap: int = 2
    core_upgrade_cap: int = 3
    diag_export_mode: str = "bundle"

    def is_enabled(self, module_key: str) -> bool:
        return str(module_key) in self.enabled_modules

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "exec_mode": self.exec_mode,
            "auto_scope": self.auto_scope,
            "enabled_modules": sorted(self.enabled_modules),
            "reserve_coins": int(self.reserve_coins),
            "scan_subpages": bool(self.scan_subpages),
            "allow_huashi_motors": bool(self.allow_huashi_motors),
            "allow_huashi_warehouse": bool(self.allow_huashi_warehouse),
            "player_level": int(self.player_level),
            "auto_open_report": bool(self.auto_open_report),
            "prod_duration_pref": self.prod_duration_pref,
            "raw_worker_mode": self.raw_worker_mode,
            "warehouse_batch_cap": int(self.warehouse_batch_cap),
            "core_upgrade_cap": int(self.core_upgrade_cap),
            "diag_export_mode": self.diag_export_mode,
        }


def resolve_prison_runtime_config(params: Mapping[str, Any] | None) -> PrisonRuntimeConfig:
    """从 pipeline attach 与 action param 合并字典中安全解析整顿中心完整配置。"""
    raw = params if isinstance(params, Mapping) else {}

    raw_mode = str(raw.get("exec_mode") or "plan_only").strip()
    exec_mode = "execute_safe_auto" if raw_mode == "execute_safe_auto" else "plan_only"

    raw_scope = str(raw.get("auto_scope", "orders_and_prod")).strip()
    auto_scope = raw_scope if raw_scope in PRISON_SCOPE_PRESETS else "custom"

    if auto_scope in PRISON_SCOPE_PRESETS:
        enabled_modules = PRISON_SCOPE_PRESETS[auto_scope]
    elif raw_scope == "custom":
        picked = frozenset(
            key
            for key in ALL_PRISON_AUTO_MODULES
            if _safe_bool(raw.get(f"mod_pick_{key}"), False)
        )
        ui_configured = _safe_bool(raw.get("modules_ui_configured"), False)
        if ui_configured:
            enabled_modules = picked
        elif picked:
            enabled_modules = picked
        elif isinstance(raw.get("enabled_modules"), (list, tuple, set, frozenset)):
            enabled_modules = frozenset(
                str(item).strip()
                for item in raw["enabled_modules"]
                if str(item).strip() in ALL_PRISON_AUTO_MODULES
            )
        else:
            enabled_modules = frozenset()
    else:
        enabled_modules = frozenset()

    base_reserve = _safe_int(raw.get("reserve_coins"), 15_000_000, minimum=0)
    if _safe_bool(raw.get("use_custom_reserve_coins"), False):
        reserve_coins = _safe_int(raw.get("custom_reserve_coins"), base_reserve, minimum=0)
    else:
        reserve_coins = base_reserve

    scan_subpages = _safe_bool(raw.get("scan_subpages"), True)
    allow_huashi_motors = _safe_bool(raw.get("allow_huashi_motors"), False)
    allow_huashi_warehouse = _safe_bool(raw.get("allow_huashi_warehouse"), False)
    player_level = _safe_int(raw.get("player_level"), 71, minimum=1)
    auto_open_report = _safe_bool(raw.get("auto_open_report"), True)

    raw_dur = str(raw.get("prod_duration_pref") or "8h").strip().lower()
    prod_duration_pref = raw_dur if raw_dur in VALID_PROD_DURATION_PREFS else "8h"

    raw_wrk = str(raw.get("raw_worker_mode") or "balanced").strip().lower()
    raw_worker_mode = raw_wrk if raw_wrk in VALID_RAW_WORKER_MODES else "balanced"

    warehouse_batch_cap = min(5, max(1, _safe_int(raw.get("warehouse_batch_cap"), 2, minimum=1)))
    core_upgrade_cap = min(5, max(1, _safe_int(raw.get("core_upgrade_cap"), 3, minimum=1)))

    raw_diag = str(raw.get("diag_export_mode") or "bundle").strip().lower()
    diag_export_mode = raw_diag if raw_diag in VALID_DIAG_EXPORT_MODES else "bundle"

    return PrisonRuntimeConfig(
        exec_mode=exec_mode,
        auto_scope=auto_scope,
        enabled_modules=enabled_modules,
        reserve_coins=reserve_coins,
        scan_subpages=scan_subpages,
        allow_huashi_motors=allow_huashi_motors,
        allow_huashi_warehouse=allow_huashi_warehouse,
        player_level=player_level,
        auto_open_report=auto_open_report,
        prod_duration_pref=prod_duration_pref,
        raw_worker_mode=raw_worker_mode,
        warehouse_batch_cap=warehouse_batch_cap,
        core_upgrade_cap=core_upgrade_cap,
        diag_export_mode=diag_export_mode,
    )


class PrisonDiagnosticRecorder:
    """记录单次整顿中心运行的阶段耗时、决策与异常现场，并打包成便于提交 Issue 的 zip。"""

    def __init__(
        self,
        *,
        export_mode: str = "bundle",
        root_path: Path | None = None,
        raw_uid: str = "unknown",
        options_summary: Mapping[str, Any] | None = None,
    ) -> None:
        raw_mode = str(export_mode or "bundle").strip().lower()
        self.export_mode: str = raw_mode if raw_mode in VALID_DIAG_EXPORT_MODES else "bundle"
        self.root_path: Path | None = root_path
        self.raw_uid: str = str(raw_uid or "unknown").strip() or "unknown"
        self.options_summary: dict[str, Any] = dict(options_summary or {})
        self.started_at: datetime = datetime.now()
        self.started_mono: float = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.exceptions: list[dict[str, str]] = []
        self.screenshots: list[tuple[str, bytes]] = []

    def set_uid(self, uid: str) -> None:
        cleaned = str(uid or "").strip()
        if cleaned and cleaned.lower() != "unknown":
            self.raw_uid = cleaned

    def set_options(self, options_summary: Mapping[str, Any]) -> None:
        self.options_summary = dict(options_summary)

    def _elapsed_ms(self) -> int:
        return max(0, int(round((time.monotonic() - self.started_mono) * 1000)))

    def record(
        self,
        stage: str,
        event: str,
        detail: str = "",
        *,
        data: Mapping[str, Any] | None = None,
        level: str = "INFO",
    ) -> None:
        if self.export_mode == "off":
            return
        entry: dict[str, Any] = {
            "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "elapsed_ms": self._elapsed_ms(),
            "level": str(level or "INFO").upper(),
            "stage": str(stage or "general"),
            "event": str(event or "note"),
            "detail": str(detail or ""),
        }
        if data:
            entry["data"] = dict(data)
        self.events.append(entry)

    def record_exception(self, stage: str, exc: BaseException, tb_text: str = "") -> None:
        if self.export_mode == "off":
            return
        exc_line = f"{type(exc).__name__}: {exc}"
        self.exceptions.append(
            {
                "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "stage": str(stage or "run"),
                "error": exc_line,
                "traceback": str(tb_text or "").strip(),
            }
        )
        self.record(stage, "exception", exc_line, level="ERROR")

    def capture_frame(self, tag: str, image: Any) -> bool:
        """仅在开启 `bundle_screenshots` 且未达数量上限时压缩保留 PNG 现场截图。"""
        if self.export_mode != "bundle_screenshots":
            return False
        if len(self.screenshots) >= MAX_DIAG_SCREENSHOTS or image is None:
            return False
        png_bytes = encode_png_bytes(image, bgr=True, max_width=640)
        if not png_bytes:
            return False
        safe_tag = _DIAG_FILENAME_SANITIZE_RE.sub("_", str(tag or "frame")).strip("_") or "frame"
        filename = f"{len(self.screenshots) + 1:02d}_{safe_tag[:40]}.png"
        self.screenshots.append((filename, png_bytes))
        return True

    def render_text_log(self) -> str:
        sanitized_opts = sanitize_json_payload(
            self.options_summary,
            root_path=self.root_path,
            raw_uid=self.raw_uid,
        )
        lines = [
            "============================================================",
            "MaaResonance 整顿中心（监狱）专项诊断日志",
            f"开始时间: {self.started_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"UID(已脱敏): {mask_uid(self.raw_uid)}",
            f"运行环境: {platform.system()} {platform.release()} | Python {sys.version.split()[0]}",
            f"诊断模式: {self.export_mode}",
            f"运行时配置: {json.dumps(sanitized_opts, ensure_ascii=False, sort_keys=True)}",
            "============================================================",
            "",
        ]
        for ev in self.events:
            sanitized_ev = sanitize_json_payload(ev, root_path=self.root_path, raw_uid=self.raw_uid)
            base = (
                f"[{sanitized_ev['ts']} +{sanitized_ev['elapsed_ms']}ms] "
                f"[{sanitized_ev['level']}] [{sanitized_ev['stage']}/{sanitized_ev['event']}] "
                f"{sanitized_ev['detail']}"
            )
            if "data" in sanitized_ev:
                data_json = json.dumps(sanitized_ev["data"], ensure_ascii=False, sort_keys=True)
                base = f"{base} | data={data_json}"
            lines.append(base)

        if self.exceptions:
            lines.extend(["", "---------------- 异常堆栈记录 ----------------"])
            for exc_item in self.exceptions:
                s_item = sanitize_json_payload(exc_item, root_path=self.root_path, raw_uid=self.raw_uid)
                lines.append(f"[{s_item['ts']}] [{s_item['stage']}] {s_item['error']}")
                if s_item.get("traceback"):
                    lines.append(str(s_item["traceback"]))
                lines.append("")

        return "\n".join(lines) + "\n"

    def render_issue_template(
        self,
        *,
        prison_report: Any = None,
        run_receipt: Any = None,
        bundle_filename: str = "",
    ) -> str:
        masked_uid = mask_uid(self.raw_uid)
        phase_str = str(getattr(prison_report, "phase", "unknown")) if prison_report is not None else "unknown"
        prison_lv = getattr(prison_report, "prison_level", "unknown") if prison_report is not None else "unknown"
        exec_mode = self.options_summary.get("exec_mode", "unknown")
        auto_scope = self.options_summary.get("auto_scope", "unknown")
        reserve_coins = self.options_summary.get("reserve_coins", "unknown")
        enabled_cnt = len(self.options_summary.get("enabled_modules") or ())

        receipt_lines: list[str] = []
        guard_lines: list[str] = []
        if run_receipt is not None:
            executed = list(getattr(run_receipt, "executed", ()) or ())
            skipped = list(getattr(run_receipt, "skipped", ()) or ())
            aborts = list(getattr(run_receipt, "guard_aborts", ()) or ())
            receipt_lines.append(
                f"- 执行统计：完成 `{len(executed)}` 项 / 跳过 `{len(skipped)}` 项 / 护栏拦截 `{len(aborts)}` 项"
            )
            receipt_lines.append(
                f"- 资产变化：铁盟币 `{format_receipt_asset(run_receipt.coins_before)}` -> `{format_receipt_asset(run_receipt.coins_after)}` | "
                f"工票 `{format_receipt_asset(run_receipt.tickets_before)}` -> `{format_receipt_asset(run_receipt.tickets_after)}` | "
                f"桦石 `{format_receipt_asset(run_receipt.huashi_before)}` -> `{format_receipt_asset(run_receipt.huashi_after)}`"
            )
            for item in aborts:
                detail = sanitize_text_for_export(getattr(item, "detail", ""), root_path=self.root_path, raw_uid=self.raw_uid)
                guard_lines.append(f"- [护栏] `{getattr(item, 'target', '')}` ({getattr(item, 'action_type', '')}): {detail}")
            for item in skipped:
                if getattr(item, "status", "") == "failed":
                    detail = sanitize_text_for_export(getattr(item, "detail", ""), root_path=self.root_path, raw_uid=self.raw_uid)
                    guard_lines.append(f"- [异常] `{getattr(item, 'target', '')}` ({getattr(item, 'action_type', '')}): {detail}")

        exc_lines: list[str] = []
        for exc_item in self.exceptions:
            err = sanitize_text_for_export(exc_item.get("error", ""), root_path=self.root_path, raw_uid=self.raw_uid)
            exc_lines.append(f"- `[{exc_item.get('stage', 'run')}]` {err}")

        lines = [
            "# 整顿中心（监狱）自动问题反馈 / Issue 模版",
            "",
            "> 请在 GitHub 仓库 Issues 页面新建 Issue，粘贴下方内容并将整个 `.zip` 诊断包拖入正文上传（包内已自动脱敏 UID 与本机路径）。",
            "",
            "## 1. 现象描述（请用户补充）",
            "- 发生了什么异常 / 卡在哪个页面 / 点偏了哪个按钮：",
            "- 模拟器/客户端与分辨率（例如 MuMu 1280x720 / PC 端）：",
            "",
            "## 2. 自动采集环境与配置",
            f"- 诊断包文件名：`{bundle_filename or 'prison_issue_<timestamp>.zip'}`",
            f"- 时间：`{self.started_at.strftime('%Y-%m-%d %H:%M:%S')}` | 系统：`{platform.system()} {platform.release()}` | Python：`{sys.version.split()[0]}`",
            f"- UID（已脱敏）：`{masked_uid}` | 整顿等级：`LV{prison_lv}`（阶段：`{phase_str}`）",
            f"- 执行模式：`{exec_mode}` | 执行范围：`{auto_scope}`（启用模块数：`{enabled_cnt}`） | 保留底线：`{reserve_coins}`",
            f"- 附带异常截图数量：`{len(self.screenshots)}` 张",
        ]
        if receipt_lines:
            lines.extend(["", "## 3. 本次执行回执摘要", *receipt_lines])
        if guard_lines or exc_lines:
            lines.extend(["", "## 4. 自动检测到的护栏拦截 / 异常", *guard_lines, *exc_lines])
        else:
            lines.extend(["", "## 4. 自动检测到的护栏拦截 / 异常", "- 运行过程未触发程序异常或护栏拦截；如出现识图误判，请补充截图与描述。"])
        return "\n".join(lines) + "\n"

    def _allocate_timestamp_stem(self, output_dir: Path) -> str:
        base = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = base
        seq = 1
        while (output_dir / f"prison_run_{candidate}.log").exists() or (output_dir / f"prison_issue_{candidate}.zip").exists():
            candidate = f"{base}_{seq:02d}"
            seq += 1
        return candidate

    def export(
        self,
        output_dir: Path,
        *,
        snapshot: Any = None,
        prison_report: Any = None,
        execution_plan: Any = None,
        run_receipt: Any = None,
        semi_auto_guides: Sequence[Any] = (),
        max_keep: int = DEFAULT_MAX_DIAG_FILES,
    ) -> dict[str, Path | None]:
        """写入专项 `.log` 与脱敏 `prison_issue_*.zip` 排错包并自动轮转清理旧文件。"""
        if self.export_mode == "off":
            return {"log_path": None, "bundle_path": None, "latest_log_path": None}

        output_dir.mkdir(parents=True, exist_ok=True)
        stem = self._allocate_timestamp_stem(output_dir)
        log_path = output_dir / f"prison_run_{stem}.log"
        latest_log_path = output_dir / "latest_prison_run.log"
        log_text = self.render_text_log()
        log_path.write_text(log_text, encoding="utf-8")
        latest_log_path.write_text(log_text, encoding="utf-8")

        bundle_path: Path | None = None
        if self.export_mode in ("bundle", "bundle_screenshots"):
            bundle_path = output_dir / f"prison_issue_{stem}.zip"
            snapshot_trimmed = None
            if snapshot is not None:
                snapshot_trimmed = {
                    "uid": getattr(snapshot, "uid", "unknown"),
                    "wallet": _dump_model_or_obj(getattr(snapshot, "wallet", None)),
                    "prison": _dump_model_or_obj(getattr(snapshot, "prison", None)),
                }

            sanitized_payload = sanitize_json_payload(
                {
                    "meta": {
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "elapsed_ms": self._elapsed_ms(),
                        "uid": self.raw_uid,
                        "platform": f"{platform.system()} {platform.release()}",
                        "python": sys.version.split()[0],
                        "diag_export_mode": self.export_mode,
                        "screenshot_count": len(self.screenshots),
                    },
                    "options": self.options_summary,
                    "account_snapshot": snapshot_trimmed,
                    "prison_report": _dump_model_or_obj(prison_report),
                    "execution_plan": _dump_model_or_obj(execution_plan),
                    "run_receipt": _dump_model_or_obj(run_receipt),
                    "semi_auto_guides": [_dump_model_or_obj(g) for g in semi_auto_guides],
                    "events": self.events,
                    "exceptions": self.exceptions,
                },
                root_path=self.root_path,
                raw_uid=self.raw_uid,
            )
            issue_md = self.render_issue_template(
                prison_report=prison_report,
                run_receipt=run_receipt,
                bundle_filename=bundle_path.name,
            )
            with zipfile.ZipFile(bundle_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("prison_run.log", log_text.encode("utf-8"))
                zf.writestr("issue_template.md", issue_md.encode("utf-8"))
                zf.writestr(
                    "report_sanitized.json",
                    json.dumps(sanitized_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                )
                for shot_name, shot_bytes in self.screenshots:
                    zf.writestr(f"screenshots/{shot_name}", shot_bytes)

        prune_old_diagnostic_files(output_dir, max_keep=max_keep)
        return {
            "log_path": log_path,
            "bundle_path": bundle_path,
            "latest_log_path": latest_log_path,
        }
