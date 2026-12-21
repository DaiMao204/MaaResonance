"""Check a same-frame OCR hit against a travel prompt's screen region."""

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_recognition import CustomRecognition

from agent.utils.action_helpers import parse_action_param
from agent.utils.recognition import _box_xywh


@AgentServer.custom_recognition("travel_region_ocr")
class TravelRegionOCR(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult | None:
        # In an And recognition the preceding full-screen OCR supplies its
        # selected box via sub_name. A native *OCR* roi would let MaaFramework 5
        # clip cached lines into 1px strips before inference, even on a miss.
        region = _box_xywh(parse_action_param(argv.custom_recognition_param).get("region"))
        box = _box_xywh(argv.roi)
        image = argv.image
        if not box or not region or image is None or image.ndim != 3:
            return None
        x, y, w, h = box
        left, top, width, height = region
        if (0 <= left <= x < x + w <= left + width <= image.shape[1]
                and 0 <= top <= y < y + h <= top + height <= image.shape[0]):
            return self.AnalyzeResult(box=box, detail={"region": region})
        return None


@AgentServer.custom_recognition("travel_battle_error_ocr")
class TravelBattleErrorOCR(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult | None:
        # The short-lived battle error depends on the exact method and code.
        # Full-frame detection can lose the underscore in "start_battle".
        # Submit this region as its own image so the parent batch cannot clip it.
        image = argv.image
        expected = parse_action_param(argv.custom_recognition_param).get("expected")
        x, y, w, h = _box_xywh(argv.roi) or (0, 0, 0, 0)
        if (not expected or image is None or image.ndim != 3
                or not (0 <= x < x + w <= image.shape[1] and 0 <= y < y + h <= image.shape[0])):
            return None
        name = argv.node_name + "Region"
        probe = {"recognition": "OCR", "expected": expected, "action": "DoNothing"}
        try:
            result = context.run_recognition(name, image[y:y + h, x:x + w], {name: probe})
        except RuntimeError:
            return None
        if result is None or not result.hit:
            return None
        left, top, width, height = _box_xywh(result.box) or (0, 0, 0, 0)
        if not (0 <= left < left + width <= w and 0 <= top < top + height <= h):
            return None
        return self.AnalyzeResult(box=(x + left, y + top, width, height), detail={"region": (x, y, w, h)})
