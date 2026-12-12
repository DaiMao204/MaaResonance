"""Bound the disk use of MaaFramework's debug/on_error screenshots."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime
import os
from pathlib import Path
import re
import stat
import threading
import time


MAX_FILES = 300
MAX_BYTES = 500 * 1024 * 1024
MAX_AGE_SECONDS = 3 * 24 * 60 * 60
SWEEP_INTERVAL_SECONDS = 5 * 60
_FRAME_NAME = re.compile(r"([0-9]{4}\.[0-9]{2}\.[0-9]{2}-[0-9]{2}\.[0-9]{2}\.[0-9]{2}\.[0-9]{3})_[\w.-]+\.png")
_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)


def _is_frame_name(name: str) -> bool:
    match = _FRAME_NAME.fullmatch(name)
    if not match:
        return False
    try:
        datetime.strptime(match[1], "%Y.%m.%d-%H.%M.%S.%f")
    except ValueError:
        return False
    return True


def _is_reparse_point(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


@contextmanager
def _open_directory(directory: Path):
    """Pin each directory component and reject links, including Windows junctions."""
    path = Path(os.path.abspath(directory))
    with ExitStack() as stack:
        if os.name == "nt":
            import _winapi

            # FILE_SHARE_READ | FILE_SHARE_WRITE excludes rename/delete while enumerating.
            # BACKUP_SEMANTICS | OPEN_REPARSE_POINT opens the directory itself.
            component = Path(path.anchor)
            for part in path.parts[1:]:
                component /= part
                handle = _winapi.CreateFile(str(component), 0, 0x3, 0, _winapi.OPEN_EXISTING, 0x02200000, 0)
                stack.callback(_winapi.CloseHandle, handle)
                info = component.lstat()
                if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
                    raise NotADirectoryError(component)
            yield path, None
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(path.anchor, flags)
            stack.callback(os.close, fd)
            for part in path.parts[1:]:
                fd = os.open(part, flags, dir_fd=fd)
                stack.callback(os.close, fd)
            yield fd, fd


def _same_file(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        os.path.samestat(first, second)
        and first.st_mtime_ns == second.st_mtime_ns
        and first.st_size == second.st_size
        and second.st_nlink == 1
        and stat.S_ISREG(second.st_mode)
        and not _is_reparse_point(second)
    )


def prune_error_screenshots(
    log_dir: Path, *, now: float | None = None, stopped: threading.Event | None = None
) -> int:
    """Keep the newest eligible PNGs within the age, count and byte limits."""
    cutoff = (time.time() if now is None else now) - MAX_AGE_SECONDS
    removed = 0
    try:
        with _open_directory(log_dir / "on_error") as (directory, fd):
            frames = []
            with os.scandir(directory) as entries:
                for entry in entries:
                    if stopped is not None and stopped.is_set():
                        return removed
                    if not _is_frame_name(entry.name):
                        continue
                    name = entry.path if fd is None else entry.name
                    try:
                        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or _is_reparse_point(info) or info.st_nlink != 1:
                            continue
                        with os.fdopen(os.open(name, _READ_FLAGS, dir_fd=fd), "rb") as stream:
                            if not _same_file(info, os.fstat(stream.fileno())) or stream.read(8) != _PNG_HEADER:
                                continue
                    except OSError:
                        continue
                    frames.append((info.st_mtime_ns, name, info))

            kept_count = kept_bytes = 0
            for _, name, info in sorted(frames, reverse=True):
                if stopped is not None and stopped.is_set():
                    return removed
                if info.st_mtime >= cutoff and kept_count < MAX_FILES and kept_bytes + info.st_size <= MAX_BYTES:
                    kept_count += 1
                    kept_bytes += info.st_size
                    continue
                try:
                    current = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if _same_file(info, current):
                        os.unlink(name, dir_fd=fd)
                        removed += 1
                except OSError:
                    continue  # Another process may still be writing or exporting this screenshot.
    except OSError:
        pass  # Missing, linked or temporarily inaccessible log directories are left alone.
    return removed


@contextmanager
def maintain_error_screenshots(log_dir: Path):
    stopped = threading.Event()

    def maintain():
        while not stopped.is_set():
            prune_error_screenshots(log_dir, stopped=stopped)
            if stopped.wait(SWEEP_INTERVAL_SECONDS):
                return

    worker = threading.Thread(target=maintain, name="maa-error-screenshot-retention", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join(timeout=1)
