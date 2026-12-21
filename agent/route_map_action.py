"""Recognize the map on the same frame used to authorize a zoom click."""
from __future__ import annotations

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_recognition import CustomRecognition

from agent.utils.map_probe import route_map_zoom_ready


@AgentServer.custom_recognition("route_map_zoom_ready")
class RouteMapZoomReady(CustomRecognition):
    def analyze(self, context: Context, argv: CustomRecognition.AnalyzeArg) -> CustomRecognition.AnalyzeResult | None:
        if not route_map_zoom_ready(context, argv.image):
            return None
        return CustomRecognition.AnalyzeResult(box=(1146, 577, 13, 15), detail={"kind": "route_map_zoom"})
