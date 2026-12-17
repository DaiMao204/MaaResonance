"""Windows package regression tests. Run using install/python/python.exe -B."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

PACKAGE = Path(sys.executable).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
os.environ["MAAFW_BINARY_PATH"] = str(PACKAGE / "maafw")


def run_host(mode: str) -> None:
    """Launch the real agent as a direct child, like MXU, without a device."""
    from maa.agent_client import AgentClient
    from maa.resource import Resource
    from maa.tasker import Tasker

    Tasker.set_log_dir(Path.cwd() / "host")
    resource = Resource()
    client = AgentClient()
    assert client.set_timeout(15000) and client.bind(resource)
    with open("agent.log", "wb") as log:
        agent = subprocess.Popen(
            [sys.executable, "-B", "-u", "./agent/main.py", client.identifier],
            cwd=PACKAGE, env={**os.environ, "MAA_RESONANCE_LOG_DIR": str(Path.cwd() / "agent")},
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            print(agent.pid, flush=True)
            assert sys.stdin.readline().strip() == "connect"
            assert client.connect() and "wake_up_to_lobby" in client.custom_action_list
            if mode == "abrupt":
                os._exit(23)
            assert client.disconnect()
            assert agent.wait(timeout=8) == 0
        finally:
            if agent.poll() is None:
                agent.terminate()
                agent.wait(timeout=8)


class PackagedWindowsTests(unittest.TestCase):
    def test_host_retains_only_latest_64_recognition_images(self):
        import numpy as np
        from maa.controller import CustomController
        from maa.pipeline import JDirectHit
        from maa.resource import Resource
        from maa.tasker import Tasker

        class MemoryController(CustomController):
            def connect(self):
                return True

            def request_uuid(self):
                return "cache-test"

            def screencap(self):
                return np.zeros((48, 64, 3), dtype=np.uint8)

            def reject_input(self, *args):
                raise AssertionError("Unexpected controller input")

            start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = reject_input
            click_key = input_text = key_down = key_up = reject_input

        Tasker.set_log_dir(Path.cwd() / "cache-test")
        resource, controller, tasker = Resource(), MemoryController(), Tasker()
        self.assertTrue(resource.post_bundle(PACKAGE / "resource/base").wait().succeeded)
        self.assertTrue(controller.post_connection().wait().succeeded)
        self.assertTrue(tasker.bind(resource, controller))
        ids = []
        for i in range(65):
            frame = np.full((48, 64, 3), i + 1, dtype=np.uint8)
            job = tasker.post_recognition("DirectHit", JDirectHit(), frame).wait()
            self.assertTrue(job.succeeded)
            ids.append(job.get().nodes[0].recognition.reco_id)
        # Eviction must drop image bytes only, keeping the recognition metadata.
        oldest = tasker.get_recognition_detail(ids[0])
        self.assertTrue(oldest.hit)
        self.assertEqual(oldest.raw_image.size, 0)
        if os.environ["MAA_RESONANCE_DEBUG"] == "0":
            self.assertEqual(tasker.get_recognition_detail(ids[-1]).raw_image.size, 0)
            return
        for i, reco_id in enumerate(ids[1:], 2):
            image = tasker.get_recognition_detail(reco_id).raw_image
            self.assertEqual(image.shape, frame.shape)
            self.assertTrue(np.all(image == i), f"wrong image {i}")

    def test_agent_exits_on_disconnect_and_on_host_loss(self):
        import _winapi

        for mode, status in (("disconnect", 0), ("abrupt", 23)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                with subprocess.Popen(
                    [sys.executable, "-B", "-u", str(SCRIPT), "--host", mode], cwd=work,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                ) as host:
                    pid = int(host.stdout.readline())
                    # Hold a handle to this child before asking its parent to exit.
                    handle = _winapi.OpenProcess(0x00100001, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
                    try:
                        host.communicate("connect\n", timeout=35)
                        self.assertEqual(host.returncode, status)
                        started = time.monotonic()
                        self.assertEqual(_winapi.WaitForSingleObject(handle, 8000), _winapi.WAIT_OBJECT_0)
                        print(f"{mode}: agent exited after {time.monotonic() - started:.2f}s")
                    finally:
                        if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                            _winapi.TerminateProcess(handle, 1)
                            _winapi.WaitForSingleObject(handle, 8000)
                        _winapi.CloseHandle(handle)
                log = (Path(work) / "agent.log").read_text("utf-8", errors="replace")
                self.assertNotIn("does not support this option [key=9]", log)
                self.assertNotIn("does not support this option [key=6]", log)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--host"]:
        run_host(sys.argv[2])
    elif sys.argv[1:2] == ["--tests"]:
        unittest.main(argv=[sys.argv[0], *sys.argv[2:]], verbosity=2)
    else:
        # Keep native logs outside the deliverable and release open handles
        # before removing the temporary directory on Windows.
        for debug in ("1", "0"):
            with tempfile.TemporaryDirectory() as output:
                result = subprocess.run(
                    [sys.executable, "-B", str(SCRIPT), "--tests", *sys.argv[1:]],
                    cwd=output, timeout=100, env={**os.environ, "MAA_RESONANCE_DEBUG": debug},
                )
                if result.returncode:
                    sys.exit(result.returncode)
