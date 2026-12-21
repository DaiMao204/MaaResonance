"""规划模块公共脱敏、轻量 PNG 编码与诊断日志轮转工具（纯 Python + numpy）。"""
from __future__ import annotations

from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence
import zlib

import numpy as np

VALID_DIAG_EXPORT_MODES: tuple[str, ...] = (
    "off",
    "log_only",
    "bundle",
    "bundle_screenshots",
)

MAX_DIAG_SCREENSHOTS: int = 6
DEFAULT_MAX_DIAG_FILES: int = 10

_USER_HOME_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+")
_DIAG_FILENAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_int(value: Any, default: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        text = str(value).strip()
        if not text or text.startswith("{"):
            return default
        parsed = int(float(text))
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def mask_uid(uid: Any) -> str:
    """对账号 UID 做脱敏处理，仅保留头尾用于定位同时避免泄露完整 UID。"""
    text = str(uid or "").strip()
    if not text or text.lower() == "unknown":
        return "unknown"
    if len(text) >= 6:
        return f"{text[:4]}{'*' * max(2, len(text) - 6)}{text[-2:]}"
    if len(text) >= 2:
        return f"{text[0]}***{text[-1]}"
    return "***"


def sanitize_text_for_export(
    text: Any,
    *,
    root_path: Path | None = None,
    raw_uid: str = "",
) -> str:
    """脱敏导出的文本与路径（隐藏本机盘符目录、Windows 用户名及完整 UID）。"""
    result = str(text if text is not None else "")
    if not result:
        return ""

    if root_path is not None:
        raw_variants = [str(root_path), root_path.as_posix()]
        resolve_fn = getattr(root_path, "resolve", None)
        if callable(resolve_fn):
            try:
                resolved = resolve_fn()
                raw_variants.extend((str(resolved), resolved.as_posix()))
            except OSError:
                pass
        variants: set[str] = set()
        for item in raw_variants:
            if item:
                variants.add(item)
                variants.add(item.replace("\\", "/"))
                variants.add(item.replace("/", "\\"))
        for variant in sorted(variants, key=len, reverse=True):
            result = re.sub(re.escape(variant), "<APP_ROOT>", result, flags=re.IGNORECASE)

    result = _USER_HOME_RE.sub("<USER_HOME>", result)

    uid_clean = str(raw_uid or "").strip()
    if len(uid_clean) >= 4 and uid_clean.lower() != "unknown":
        masked = mask_uid(uid_clean)
        result = result.replace(uid_clean, masked)
    return result


def sanitize_json_payload(
    obj: Any,
    *,
    root_path: Path | None = None,
    raw_uid: str = "",
) -> Any:
    """递归脱敏可序列化对象中的敏感路径与 UID 字段。"""
    if isinstance(obj, Mapping):
        sanitized: dict[str, Any] = {}
        for key, val in obj.items():
            key_str = str(key)
            if key_str == "uid":
                sanitized[key_str] = mask_uid(val)
            else:
                sanitized[key_str] = sanitize_json_payload(val, root_path=root_path, raw_uid=raw_uid)
        return sanitized
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(item, root_path=root_path, raw_uid=raw_uid) for item in obj]
    if isinstance(obj, Path):
        return sanitize_text_for_export(str(obj), root_path=root_path, raw_uid=raw_uid)
    if isinstance(obj, str):
        return sanitize_text_for_export(obj, root_path=root_path, raw_uid=raw_uid)
    return obj


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)


def encode_png_bytes(
    image: Any,
    *,
    bgr: bool = True,
    max_width: int = 640,
) -> bytes | None:
    """纯 Python + numpy 将图像编码为紧凑 PNG 字节流（零 cv2 / PIL 依赖）。"""
    if not isinstance(image, np.ndarray):
        return None
    if image.ndim not in (2, 3) or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None

    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        rgb = np.stack((arr, arr, arr), axis=-1)
    else:
        if arr.shape[2] < 3:
            return None
        channels = arr[:, :, :3]
        rgb = channels[:, :, ::-1] if bgr else channels

    width = int(rgb.shape[1])
    if max_width > 0 and width > max_width:
        step = max(1, (width + max_width - 1) // max_width)
        rgb = rgb[::step, ::step]

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    out_h, out_w = int(rgb.shape[0]), int(rgb.shape[1])
    if out_h <= 0 or out_w <= 0:
        return None

    # 每行前插入 1 字节滤波器类型 0（None），再用 zlib 压缩成标准 IDAT
    flat_rows = rgb.reshape(out_h, out_w * 3)
    with_filter = np.empty((out_h, out_w * 3 + 1), dtype=np.uint8)
    with_filter[:, 0] = 0
    with_filter[:, 1:] = flat_rows
    compressed = zlib.compress(with_filter.tobytes(), level=6)

    ihdr = struct.pack("!IIBBBBB", out_w, out_h, 8, 2, 0, 0, 0)
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", ihdr),
            _png_chunk(b"IDAT", compressed),
            _png_chunk(b"IEND", b""),
        )
    )


def prune_old_diagnostic_files(
    output_dir: Path,
    *,
    max_keep: int = DEFAULT_MAX_DIAG_FILES,
    patterns: Sequence[str] = ("prison_run_*.log", "prison_issue_*.zip"),
) -> int:
    """按文件名时间倒序清理超出保留数量的旧日志与 Issue 压缩包。"""
    if not output_dir.exists() or not output_dir.is_dir():
        return 0
    keep = max(0, int(max_keep))
    removed = 0
    for pattern in patterns:
        matched = sorted(
            (p for p in output_dir.glob(pattern) if p.is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        for stale in matched[keep:]:
            try:
                stale.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def _dump_model_or_obj(value: Any) -> Any:
    if value is None:
        return None
    dump_fn = getattr(value, "model_dump", None)
    if callable(dump_fn):
        return dump_fn(mode="json")
    return value
