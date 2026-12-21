"""Tie the Windows Agent to the process that started it, even during a blocked IPC join."""
from __future__ import annotations

from contextlib import contextmanager
import os
import threading


@contextmanager
def watch_parent():
    if os.name != "nt":
        yield
        return

    import _winapi

    # MXU starts Python directly. Pin the process once, rather than polling a
    # PID which Windows may later reuse. A missing parent aborts startup.
    synchronize = 0x00100000
    parent = _winapi.OpenProcess(synchronize, False, os.getppid())
    finished = threading.Event()

    def monitor():
        while not finished.is_set():
            if _winapi.WaitForSingleObject(parent, 250) == _winapi.WAIT_OBJECT_0:
                # Let a normal disconnect finish shutdown first. Once the host
                # is gone, join/shut_down can block forever waiting on IPC.
                if not finished.wait(1.0):
                    os._exit(1)
                return

    worker = threading.Thread(target=monitor, name="maa-agent-parent", daemon=True)
    try:
        worker.start()
        try:
            yield
        finally:
            finished.set()
            worker.join()
    finally:
        _winapi.CloseHandle(parent)
