"""MCP stdio server: doc_store (case_docs, doc_get_text, product_get)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

DEFAULT_BASE = Path(__file__).resolve().parent.parent / "data"


def _db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or (DEFAULT_BASE / "kosh.db"))


def _docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or (DEFAULT_BASE / "docs"))


def _connect() -> sqlite3.Connection:
    path = _db_path()
    if not path.exists():
        raise FileNotFoundError(f"Database file not found at DATA_DB={path}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


mcp = MCPServer("doc_store")


@mcp.tool()
def case_docs(case_id: str) -> dict[str, Any]:
    """Return the list of document IDs associated with a loan case_id."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT doc_id, case_id FROM documents WHERE case_id = ? ORDER BY doc_id",
            (case_id,),
        ).fetchall()
    return {
        "case_id": case_id,
        "doc_ids": [r["doc_id"] for r in rows],
        "count": len(rows),
    }


@mcp.tool()
def doc_get_text(doc_id: str) -> dict[str, Any]:
    """Read and return the UTF-8 text contents of <doc_id>.txt from DOCS_DIR."""
    docs_dir = _docs_dir()
    # Prevent path traversal
    safe_name = Path(doc_id).name
    if safe_name != doc_id or ".." in doc_id:
        raise ValueError(f"Invalid doc_id: {doc_id}")
    file_path = docs_dir / f"{safe_name}.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"Document text file missing for doc_id={doc_id} at {file_path}")
    text = file_path.read_text(encoding="utf-8")
    return {
        "doc_id": doc_id,
        "text": text,
    }


@mcp.tool()
def product_get(product_code: str) -> dict[str, Any]:
    """Return product metadata and required document types for product_code (PL, BL, or GL)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT product_code, required_docs FROM products WHERE product_code = ?",
            (product_code,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Unknown product_code: {product_code}")
    req_list = [d.strip() for d in row["required_docs"].split(",") if d.strip()]
    return {
        "product_code": row["product_code"],
        "required_docs_csv": row["required_docs"],
        "required_docs": req_list,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
