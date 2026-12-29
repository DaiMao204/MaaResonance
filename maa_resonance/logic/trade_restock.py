"""Durable, per-account and per-city protection for unfinished restocks.

A book changes the shop's stock before the train buys goods. A confirmed
restock may suppress another use, never supply quantities or authorize payment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from .auto_shop_store import AutoShopStateError, auto_shop_account_lock


class RestockError(RuntimeError):
    """The next irreversible step cannot be authorized."""


class RestockJournal:
    """One checkpoint per origin, shared by manual, automatic and daily runs."""

    def __init__(self, root: Path, uid: str, city: str):
        if not isinstance(uid, str) or not re.fullmatch(r"[0-9]{4,20}", uid) or not isinstance(city, str) or not city:
            raise RestockError("进货书保护无法核实账号或所在城市")
        self.key = hashlib.sha256(f"{uid}/{city}".encode()).hexdigest()
        self.city = city
        self.path = root / "config" / "trade_restock" / (self.key + ".json")

    def _read(self) -> dict[str, Any] | None:
        try:
            record = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise RestockError(f"无法读取进货书记录，请核对 {self.path.name}") from exc
        if (not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1
                or record.get("key") != self.key or record.get("city") != self.city
                or not isinstance(record.get("id"), str) or not re.fullmatch("[a-f0-9]{32}", record["id"])
                or record.get("phase") not in ("confirming", "stocked", "paying", "retrying")
                or any(type(record.get(k)) is not int for k in ("initial", "used", "pending"))
                or not 0 < record["initial"] <= 999999 or record["used"] < 0
                or not 0 <= record["pending"] <= 10
                or not 0 < record["pending"] + record["used"] <= record["initial"]
                or (record["phase"] == "confirming") != bool(record["pending"])):
            raise RestockError(f"进货书记录异常，请核对 {self.path.name}")
        return record

    def check(self) -> dict[str, Any] | None:
        """Called on entering the buy screen, before cancelling a cart or selling."""
        record = self._read()
        if record and record["phase"] != "stocked":
            subject = "进货书扣除" if record["phase"] == "confirming" else "买入付款"
            raise RestockError(
                f"{self.city} 上次{subject}结果待核实，已停止。请检查进货书库存、货仓和订单，"
                f"核实后再移走 config/trade_restock/{self.path.name}"
            )
        return record

    def _replace(self, expected: dict | None, new: dict | None) -> None:
        # Do not hold the file lock across an OCR or input call. Reject a
        # stale writer even if another visit used exactly the same quantity.
        temporary = None
        try:
            with auto_shop_account_lock(self.path.with_name("restock"), self.key):
                if self._read() != expected:
                    raise RestockError("进货书记录已被其他任务更新，停止重复操作")
                if new is None:
                    self.path.unlink()
                    return
                with NamedTemporaryFile(mode="w", encoding="utf8", dir=self.path.parent, delete=False,
                                        prefix=".restock-", suffix=".tmp") as stream:
                    temporary = Path(stream.name)
                    json.dump(new, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(self.path)
                temporary = None
        except (AutoShopStateError, OSError) as exc:
            raise RestockError("进货书记录正在使用或无法保存，已停止操作") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    # The write already failed. A .tmp file is never read as a checkpoint.
                    pass

    def reserve(self, previous: dict | None, before: int, count: int) -> dict:
        """Write before sending 确认, including every additional batch."""
        if (type(before) is not int or type(count) is not int or not 0 < count <= min(10, before)
                or before > 999999):
            raise RestockError("进货书数量无法核实")
        if previous:
            if previous["phase"] != "stocked" or previous["initial"] - previous["used"] != before:
                raise RestockError("进货书库存与上一批扣除结果不一致")
            record = dict(previous, phase="confirming", pending=count)
        else:
            record = dict(version=1, key=self.key, city=self.city, id=uuid4().hex, phase="confirming",
                          initial=before, used=0, pending=count)
        self._replace(previous, record)
        return record

    def verify_reservation(self, reserved: dict) -> None:
        if reserved["phase"] != "confirming" or self._read() != reserved:
            raise RestockError("进货书确认记录发生变化，禁止补点")

    def confirm(self, reserved: dict, remaining: int) -> dict:
        used = reserved["used"] + reserved["pending"]
        if (reserved["phase"] != "confirming" or type(remaining) is not int
                or remaining != reserved["initial"] - used):
            raise RestockError("进货书扣除结果未核实")
        record = dict(reserved, phase="stocked", used=used, pending=0)
        self._replace(reserved, record)
        return record

    def paying(self, stocked: dict, *, retry: bool) -> dict:
        if stocked["phase"] != ("paying" if retry else "stocked"):
            raise RestockError("进货书记录与本次买入阶段不符")
        record = dict(stocked, phase="retrying" if retry else "paying")
        self._replace(stocked, record)
        return record

    def finish(self, paying: dict) -> None:
        if paying["phase"] not in ("paying", "retrying"):
            raise RestockError("缺少进货后的买入记录")
        self._replace(paying, None)
