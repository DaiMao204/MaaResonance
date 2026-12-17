"""Scored OCR for actions that spend currency or consumables."""
from __future__ import annotations

from typing import Any

from agent.utils.action_helpers import ocr_roi as read_ocr


def ocr_roi(context: Any, image: Any, name: str, roi: Any) -> list[dict[str, Any]]:
    # all_results also contains rejected candidates. Keep them for detecting
    # conflicting quantities and split prices, never as positive evidence.
    entries = read_ocr(context, image, name, roi, include_score=True)
    for entry in entries:
        entry.setdefault("score", None)
    return entries
