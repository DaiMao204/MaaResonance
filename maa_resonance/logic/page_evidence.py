"""Count distinct page landmarks, never OCR boxes, synonyms or repeated labels."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def landmarks(
    entries: Iterable[dict[str, Any]],
    roi: tuple[int, int, int, int],
    groups: tuple[tuple[str, ...], ...],
) -> set[int]:
    """Records without boxes are pre-cropped text. Reject malformed supplied geometry."""
    x, y, width, height = roi
    hits = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            if "score" in entry and not 0.65 <= float(entry["score"]) <= 1:
                continue
            if "box" in entry or any(key in entry for key in ("x", "y", "w", "h")):
                box = entry["box"] if "box" in entry else (entry.get(k) for k in ("x", "y", "w", "h"))
                left, top, w, h = map(float, box)
                if not (w > 0 and h > 0 and x <= left + w / 2 < x + width and y <= top + h / 2 < y + height):
                    continue
            elif "center_x" in entry or "center_y" in entry:
                if not (x <= float(entry.get("center_x")) < x + width and y <= float(entry.get("center_y")) < y + height):
                    continue
        except (TypeError, ValueError, OverflowError):
            continue
        text = "".join(str(entry.get("text") or "").split()).upper()
        for i, aliases in enumerate(groups):
            if any(alias in text for alias in aliases):
                hits.add(i)
                break
    return hits
