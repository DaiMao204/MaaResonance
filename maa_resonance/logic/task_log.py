"""Privacy boundary for human-readable task output. Never mutate live account or order data."""
from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any


def mask_uid(uid: Any) -> str:
    """对账号 UID 做脱敏处理，仅保留头尾用于定位同时避免泄露完整 UID。"""
    text = str(uid or "").strip()
    if not text or text.lower() == "unknown":
        return "unknown"
    if len(text) >= 8:
        return f"{text[:4]}{'*' * max(2, len(text) - 6)}{text[-2:]}"
    if len(text) >= 2:
        return f"{text[0]}***{text[-1]}"
    return "***"


_LABEL = r"(?<![A-Z0-9])(?:U[I1H]D|[VWH]ID|UD|ID)(?:\s*识别(?:完成|失败))?\s*[:：=]?\s*"
_UID_PREFIX = re.compile(_LABEL, re.I)
_UID_IN_TEXT = re.compile(rf"({_LABEL}|accounts[\\/]+)(\d(?:[ ,，]*\d){{3,}})(?![\d*])", re.I)
_NUMBER = re.compile(r"\d{4,}")


def _redact_text(text: str, known: set[str]) -> str:
    if known:
        text = _NUMBER.sub(lambda m: mask_uid(m[0]) if m[0] in known else m[0], text)
    return _UID_IN_TEXT.sub(lambda m: m[1] + mask_uid(re.sub(r"\D", "", m[2])), text)


def redact_task_record(record: dict[str, Any], *uids: str) -> dict[str, Any]:
    """Mask identity fields, drawer OCR, account keys and paths without guessing from price length."""
    known = {str(value) for value in uids if value and str(value).isdecimal()}

    def find_ids(item: Any) -> None:
        if isinstance(item, dict):
            for key, value in item.items():
                field = str(key).lower()
                if (field == "uid" or field.endswith("_uid")) and str(value).isdecimal():
                    known.add(str(value))
                if field == "accounts" and isinstance(value, dict):
                    known.update(str(k) for k in value if str(k).isdecimal())
                if field.endswith("uid_texts") and isinstance(value, (list, tuple)):
                    known.update(str(v) for v in value if str(v).isdecimal())
                find_ids(value)
        elif isinstance(item, (list, tuple)):
            for index, value in enumerate(item):
                if (index and isinstance(item[index - 1], str) and _UID_PREFIX.fullmatch(item[index - 1])
                        and str(value).isdecimal()):
                    known.add(str(value))
                find_ids(value)

    uid_read = "uid" in str(record.get("event", "")).lower() or record.get("uid") == "unknown"

    def clean(item: Any, field: str = "") -> Any:
        if isinstance(item, dict):
            return {_redact_text(str(k), known): clean(v, str(k).lower()) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            if field.endswith("uid_texts") or (uid_read and field == "texts"):
                # Even failed drawer reads can contain several plausible numbers or split digits.
                return [re.sub(r"\d+", "***", str(v)) for v in item]
            return [clean(v, field) for v in item]
        if item is None or isinstance(item, (int, float)):
            # A wallet or transaction total may happen to equal a short account number.
            if (field == "uid" or field.endswith("_uid") or field == "texts") and str(item) in known:
                return mask_uid(item)
            return item
        return _redact_text(str(item), known)

    find_ids(record)
    return clean(record)


def rotate_task_logs(directory: Path) -> None:
    """Keep the public filenames plus three recent runs, including pre-upgrade logs."""
    for suffix in ("jsonl", "txt"):
        current = directory / f"run_log.{suffix}"
        if not current.exists() or not current.stat().st_size:
            current.touch()
            continue
        for age in (2, 1):
            older = directory / f"run_log.{age}.{suffix}"
            if older.is_file():
                older.replace(directory / f"run_log.{age + 1}.{suffix}")
        destination = directory / f"run_log.1.{suffix}"
        # Rewrite legacy records line by line. New runs already cross the
        # privacy boundary at output time and rotate without parsing large logs.
        if suffix == "jsonl":
            with current.open("r", encoding="utf8", errors="replace") as stream:
                try:
                    header = json.loads(stream.readline())
                except ValueError:
                    header = None
            if (isinstance(header, dict) and header.get("event") == "task_started"
                    and header.get("uid_masked") is True):
                current.replace(destination)
                current.touch()
                continue
        temp = None
        try:
            with current.open("r", encoding="utf8", errors="replace") as stream, NamedTemporaryFile(
                "w", encoding="utf8", dir=directory, delete=False,
            ) as output:
                temp = Path(output.name)
                for line in stream:
                    if suffix == "jsonl":
                        try:
                            record = json.loads(line)
                        except ValueError:
                            record = None
                        if not isinstance(record, dict):
                            # An interrupted write may have left a partial identity field.
                            record = {"event": "incomplete_log_line"}
                        line = json.dumps(redact_task_record(record), ensure_ascii=False) + "\n"
                    else:
                        line = _redact_text(line, set())
                    output.write(line)
            temp.replace(destination)
            current.write_text("", encoding="utf8")
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
