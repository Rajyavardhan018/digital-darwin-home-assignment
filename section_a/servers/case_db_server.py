"""MCP stdio server: case_db (applicant_get, case_get, case_history)."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

DEFAULT_BASE = Path(__file__).resolve().parent.parent / "data"
IST = timezone(timedelta(hours=5, minutes=30))


def _db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or (DEFAULT_BASE / "kosh.db"))


def _connect() -> sqlite3.Connection:
    path = _db_path()
    if not path.exists():
        raise FileNotFoundError(f"Database file not found at DATA_DB={path}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt


mcp = MCPServer("case_db")


@mcp.tool()
def applicant_get(applicant_id: str) -> dict[str, Any]:
    """Fetch applicant profile (applicant_id, name, dob) from the SQLite database."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT applicant_id, name, dob FROM applicants WHERE applicant_id = ?",
            (applicant_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Applicant not found: {applicant_id}")
    return dict(row)


@mcp.tool()
def case_get(case_id: str) -> dict[str, Any]:
    """Fetch loan case metadata (case_id, applicant_id, product_code, emi_inr, status, decided_at, reason_codes)."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT case_id, applicant_id, product_code, emi_inr, status, decided_at, reason_codes
            FROM cases
            WHERE case_id = ?
            """,
            (case_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Case not found: {case_id}")
    data = dict(row)
    raw_rc = data.get("reason_codes") or ""
    data["reason_codes_list"] = [c.strip() for c in raw_rc.split(",") if c.strip()]
    return data


@mcp.tool()
def case_history(applicant_id: str, as_of: str | None = None) -> dict[str, Any]:
    """Fetch all historical and current cases for an applicant, computing days since decision relative to as_of."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT case_id, applicant_id, product_code, emi_inr, status, decided_at, reason_codes
            FROM cases
            WHERE applicant_id = ?
            ORDER BY COALESCE(decided_at, '') DESC, case_id DESC
            """,
            (applicant_id,),
        ).fetchall()

    as_of_dt = _parse_iso(as_of) if as_of else datetime.now(IST)
    history: list[dict[str, Any]] = []
    recent_rejections: list[dict[str, Any]] = []

    for r in rows:
        item = dict(r)
        raw_rc = item.get("reason_codes") or ""
        item["reason_codes_list"] = [c.strip() for c in raw_rc.split(",") if c.strip()]
        days_ago: float | None = None
        if item.get("decided_at"):
            try:
                dec_dt = _parse_iso(item["decided_at"])
                days_ago = round((as_of_dt - dec_dt).total_seconds() / 86400.0, 2)
            except ValueError:
                days_ago = None
        item["days_since_decision"] = days_ago
        within_60d = (
            item["status"] == "rejected"
            and days_ago is not None
            and 0.0 <= days_ago <= 60.0
        )
        item["rejected_within_60_days"] = within_60d
        if within_60d:
            recent_rejections.append(
                {
                    "case_id": item["case_id"],
                    "decided_at": item["decided_at"],
                    "days_since_decision": days_ago,
                }
            )
        history.append(item)

    return {
        "applicant_id": applicant_id,
        "as_of": as_of_dt.isoformat(),
        "cases": history,
        "has_rejection_last_60_days": len(recent_rejections) > 0,
        "recent_rejections": recent_rejections,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
