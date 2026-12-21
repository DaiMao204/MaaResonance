"""Use the native recognition context on memory frames, including rejected OCR boxes."""
from pathlib import Path

import numpy as np


class OfflineOCR:
    """A synchronous Context.run_recognition adapter with no input-capable device.

    Asking Tasker for the first *successful* node loses the all_results set on
    an OCR miss. Production actions can see and veto those same weak candidates.
    """

    def __init__(self, root: Path):
        from maa.controller import CustomController
        from maa.custom_action import CustomAction
        from maa.resource import Resource
        from maa.tasker import Tasker

        class MemoryFrames(CustomController):
            def connect(self):
                return True

            def get_features(self):
                return 0

            def request_uuid(self):
                return "offline-ocr"

            def screencap(self):
                return self.frame

            def deny(self, *args):
                raise AssertionError("No device input during OCR replay")

            start_app = stop_app = click = swipe = touch_down = touch_move = touch_up = deny
            click_key = input_text = key_down = key_up = deny

        class Recognize(CustomAction):
            def run(self, context, argv):
                try:
                    self.result = context.run_recognition(*self.request)
                except Exception as exc:
                    self.error = exc
                    return False
                return True

        self.action = Recognize()
        self.controller = MemoryFrames()
        self.resource = Resource()
        self.tasker = Tasker()
        bundle = Path(root) / "assets/resource/base"
        if not bundle.is_dir():
            bundle = Path(root) / "resource/base"
        self.node = "OfflineRecognizeFrame"
        pipeline = {self.node: dict(action="Custom", custom_action="offline_ocr",
                                    pre_delay=0, post_delay=0)}
        if not (self.controller.post_connection().wait().succeeded
                and self.resource.post_bundle(bundle).wait().succeeded
                and self.resource.register_custom_action("offline_ocr", self.action)
                and self.resource.override_pipeline(pipeline)
                and self.tasker.bind(self.resource, self.controller)):
            raise RuntimeError("Could not initialize offline OCR")

    def run_recognition(self, name, image, override):
        self.controller.frame = np.ascontiguousarray(image)
        self.action.request = (name, self.controller.frame, override)
        self.action.error = None
        self.action.result = None
        job = self.tasker.post_task(self.node).wait()
        if self.action.error is not None:
            raise self.action.error
        if not job.succeeded:
            raise RuntimeError(f"Native context failed to run {name}")
        return self.action.result
