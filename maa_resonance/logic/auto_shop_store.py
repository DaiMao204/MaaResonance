"""Per-account purchase ownership and short, atomic updates to the shared shop file."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from errno import EACCES, EAGAIN, EDEADLK
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any, Iterator


DEFAULT_AUTO_SHOP_STATE_PATH = Path("config") / "auto_shop_state.json"


class AutoShopStateError(RuntimeError):
    """A previous purchase or its durable record cannot be verified."""


class AutoShopBusy(AutoShopStateError):
    """Another process already owns this shop session."""


class _Snapshot(dict):
    """Preserve the public dict shape and distinguish stale accounts from changed ones."""

    def __init__(self, data: dict[str, Any]):
        super().__init__(data)
        self.original = deepcopy(data["accounts"])


@contextmanager
def _file_lock(lock: Path, *, wait: bool) -> Iterator[None]:
    # Keep the empty sidecar. Unlinking it can give another process a different
    # inode. Closing the handle releases the OS lock even on process exit.
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        stream = lock.open("a+b")
    except OSError as exc:
        raise AutoShopStateError("无法打开采购记录锁") from exc
    with stream:
        for attempt in range(81):
            try:
                if os.name == "nt":
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (EACCES, EAGAIN, EDEADLK):
                    raise AutoShopStateError("无法锁定采购记录") from exc
                if not wait:
                    raise AutoShopBusy("同一账号正在执行采购，本次不重复运行") from exc
                if attempt == 80:
                    raise AutoShopStateError("等待采购记录写入超时") from exc
                time.sleep(.025)
        yield


@contextmanager
def auto_shop_account_lock(path: Path, uid: str) -> Iterator[None]:
    """Claim a verified account before reading its quota. Never queue a second purchase."""
    key = str(uid or "").strip()
    if not key:
        raise AutoShopStateError("未核实采购账号")
    name = hashlib.sha256(key.encode("utf8")).hexdigest()
    with _file_lock(path.with_name(f".{path.name}.{name}.lock"), wait=False):
        yield


def _valid_receipt(receipt: Any, *, hq: bool) -> bool:
    if not isinstance(receipt, dict) or type(receipt.get("quantity")) is not int or receipt["quantity"] <= 0:
        return False
    fields = ("name", "period", "currency") if hq else ("name", "period")
    if any(not isinstance(receipt.get(key), str) or not receipt[key].strip() for key in fields):
        return False
    try:
        datetime.strptime(str(receipt.get("reset_at")), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return False
    return True


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"version": 1, "accounts": {}}
    except (OSError, ValueError) as exc:
        raise AutoShopStateError("无法读取现有采购记录") from exc
    if (not isinstance(data, dict) or not isinstance(data.get("accounts"), dict)
            or not all(isinstance(account, dict) for account in data["accounts"].values())):
        raise AutoShopStateError("采购记录格式异常")
    for account in data["accounts"].values():
        for key in ("black_moon_hq", "chamber_mileage", "fuming"):
            # Older schedules may predate receipts. A corrupt receipt is never an empty quota.
            shop = account.get(key, {})
            receipts = shop.get("receipts", []) if isinstance(shop, dict) else None
            if not isinstance(receipts, list) or not all(
                _valid_receipt(r, hq=key == "black_moon_hq") for r in receipts
            ):
                raise AutoShopStateError("商店回执格式异常，请核实历史购买记录")
    return data


def load_auto_shop_state(path: Path = DEFAULT_AUTO_SHOP_STATE_PATH) -> dict[str, Any]:
    # Windows may prevent replacing a file while another process is reading it.
    with _file_lock(path.with_name(f".{path.name}.lock"), wait=True):
        return _Snapshot(_read(path))


def save_auto_shop_state(path: Path, state: dict[str, Any]) -> None:
    """Merge only modified accounts. Never replace a concurrent receipt from an old snapshot."""
    with _file_lock(path.with_name(f".{path.name}.lock"), wait=True):
        latest = _read(path)
        for uid, account in state["accounts"].items():
            if isinstance(state, _Snapshot):
                old = state.original.get(uid)
                if old == account:
                    continue
                current = latest["accounts"].get(uid)
                if current != old and current != account:
                    raise AutoShopStateError("账号采购记录已发生变化，请核实回执")
            latest["accounts"][uid] = account
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, prefix=f".{path.name}.",
                                    suffix=".tmp", delete=False) as output:
                temporary = Path(output.name)
                json.dump(latest, output, ensure_ascii=False, indent=2)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        except (OSError, ValueError, TypeError) as exc:
            raise AutoShopStateError("采购回执保存失败，请手动核实") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        if isinstance(state, _Snapshot):
            state.original = deepcopy(state["accounts"])
