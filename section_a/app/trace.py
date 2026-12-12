"""JSONL trace writer for per-case execution steps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.models import TraceStep
from app.redaction import redact_value


class TraceWriter:
    """Writes one JSONL step per line to out/traces/<case_id>.jsonl with Aadhaar redaction."""

    def __init__(self, trace_path: Path) -> None:
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        # Overwrite any prior trace for this case_id
        self.trace_path.write_text("", encoding="utf-8")
        self._step = 0

    def log(
        self,
        agent: str,
        event: str,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        status: str = "ok",
        latency_ms: float = 0.0,
    ) -> TraceStep:
        self._step += 1
        safe_args = redact_value(args) if args is not None else None
        step_obj = TraceStep(
            step=self._step,
            agent=agent,
            event=event,  # type: ignore[arg-type]
            tool=tool,
            args=safe_args,
            status=status,
            latency_ms=round(float(latency_ms), 2),
        )
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(step_obj.model_dump_json() + "\n")
        return step_obj
