"""Evidence checks shared by inventory and shop parsers."""
from __future__ import annotations

from typing import Any


def trusted_entry(entry: dict[str, Any]) -> bool:
    # Legacy normalized inputs have no score field. Runtime OCR explicitly
    # passes None for a missing score, which cannot authorize a payment.
    try:
        return 0.5 <= float(entry.get("score", 1)) <= 1
    except (TypeError, ValueError, OverflowError):
        return False
