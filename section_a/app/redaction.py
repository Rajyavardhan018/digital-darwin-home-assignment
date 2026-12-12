"""Redaction helpers to guarantee unmasked 12-digit Aadhaar numbers never appear in any output."""

from __future__ import annotations

import re
from typing import Any

UNMASKED_AADHAAR_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)")


def redact_text(text: str) -> str:
    """Replace any unmasked 12-digit Aadhaar number with XXXX-XXXX-XXXX."""
    return UNMASKED_AADHAAR_RE.sub("XXXX-XXXX-XXXX", text)


def redact_value(val: Any) -> Any:
    """Recursively redact unmasked 12-digit Aadhaar numbers from strings, lists, and dicts."""
    if isinstance(val, str):
        return redact_text(val)
    if isinstance(val, list):
        return [redact_value(v) for v in val]
    if isinstance(val, dict):
        return {k: redact_value(v) for k, v in val.items()}
    return val
