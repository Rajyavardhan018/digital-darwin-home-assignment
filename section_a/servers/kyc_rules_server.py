"""MCP stdio server: kyc_rules (validate_id_format, name_match_score, required_docs)."""

from __future__ import annotations

import os
import re
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

DEFAULT_BASE = Path(__file__).resolve().parent.parent / "data"

# Matches a full unmasked 12-digit Aadhaar (12 digits or 4-4-4 separated by space/hyphen)
UNMASKED_AADHAAR_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)")
MASKED_AADHAAR_RE = re.compile(r"(?:[Xx*]{4}[\s-]?[Xx*]{4}[\s-]?\d{4})")
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
HONORIFICS = {"mr", "mrs", "ms", "miss", "dr", "shri", "smt", "kumari", "prof"}


def _db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or (DEFAULT_BASE / "kosh.db"))


def _normalize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", name.lower())
    tokens = [t for t in cleaned.split() if t and t not in HONORIFICS]
    return " ".join(tokens)


mcp = MCPServer("kyc_rules")


@mcp.tool()
def validate_id_format(text: str) -> dict[str, Any]:
    """Validate ID formats in document text and detect unmasked 12-digit Aadhaar numbers (K07).

    Never returns the unmasked 12-digit Aadhaar value in any output field.
    """
    has_unmasked_aadhaar = bool(UNMASKED_AADHAAR_RE.search(text))
    has_masked_aadhaar = bool(MASKED_AADHAAR_RE.search(text))
    pan_matches = PAN_RE.findall(text)

    detected_types: list[str] = []
    if has_unmasked_aadhaar or has_masked_aadhaar:
        detected_types.append("aadhaar")
    if pan_matches:
        detected_types.append("pan")

    return {
        "detected_id_types": detected_types,
        "has_pan": len(pan_matches) > 0,
        "has_masked_aadhaar": has_masked_aadhaar,
        "has_unmasked_aadhaar": has_unmasked_aadhaar,
        "valid_format": (len(detected_types) > 0) and not has_unmasked_aadhaar,
        "rule_triggered": "K07" if has_unmasked_aadhaar else None,
    }


@mcp.tool()
def name_match_score(name_a: str, name_b: str) -> dict[str, Any]:
    """Compute normalized similarity score in [0, 1] between two names and check K06 threshold (< 0.85)."""
    norm_a = _normalize_name(name_a)
    norm_b = _normalize_name(name_b)
    if not norm_a or not norm_b:
        score = 0.0
    else:
        direct = SequenceMatcher(None, norm_a, norm_b).ratio()
        sorted_a = " ".join(sorted(norm_a.split()))
        sorted_b = " ".join(sorted(norm_b.split()))
        sorted_ratio = SequenceMatcher(None, sorted_a, sorted_b).ratio()
        score = round(max(direct, sorted_ratio), 4)

    return {
        "name_a_normalized": norm_a,
        "name_b_normalized": norm_b,
        "score": score,
        "threshold": 0.85,
        "below_threshold": score < 0.85,
        "rule_triggered": "K06" if score < 0.85 else None,
    }


@mcp.tool()
def required_docs(product_code: str, present_doc_types: list[str] | None = None) -> dict[str, Any]:
    """Look up required document types for product_code in DATA_DB and compute missing_docs if present_doc_types is given."""
    db_path = _db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found at DATA_DB={db_path}")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT product_code, required_docs FROM products WHERE product_code = ?",
            (product_code,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Unknown product_code: {product_code}")

    req = [d.strip() for d in row["required_docs"].split(",") if d.strip()]
    present_set = {d.strip() for d in (present_doc_types or []) if d and d.strip() != "other"}
    missing = [d for d in req if d not in present_set] if present_doc_types is not None else []
    return {
        "product_code": product_code,
        "required_docs": req,
        "present_doc_types": sorted(present_set) if present_doc_types is not None else None,
        "missing_docs": missing,
        "rule_triggered": "K01" if (present_doc_types is not None and len(missing) > 0) else None,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
