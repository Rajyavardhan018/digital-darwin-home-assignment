"""Data models for handoffs, shared case notes, traces, and final outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field


class HandoffMessage(BaseModel):
    """Structured JSON handoff passed between orchestrator and sub-agents."""

    from_agent: str = Field(alias="from")
    to_agent: str = Field(alias="to")
    goal: str
    inputs: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "from": self.from_agent,
            "to": self.to_agent,
            "goal": self.goal,
            "inputs": self.inputs,
        }


class TraceStep(BaseModel):
    step: int
    agent: str
    event: Literal["plan", "delegate", "tool_call", "tool_result", "final", "error"]
    tool: str | None = None
    args: dict[str, Any] | None = None
    status: str
    latency_ms: float


@dataclass
class SharedCaseNotes:
    """Mutable per-case blackboard shared across orchestrator and sub-agents."""

    case_id: str
    request_text: str
    as_of: str
    notes: list[dict[str, Any]] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    doc_texts: dict[str, str] = field(default_factory=dict)
    doc_types: dict[str, str] = field(default_factory=dict)
    extracted: dict[str, Any] = field(default_factory=dict)
    case_record: dict[str, Any] | None = None
    applicant_record: dict[str, Any] | None = None
    history_record: dict[str, Any] | None = None
    verification: dict[str, Any] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    sub_agents_called: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)

    def add_note(self, agent: str, summary: str, data: dict[str, Any] | None = None) -> None:
        self.notes.append({"agent": agent, "summary": summary, "data": data or {}})

    def add_citation(self, citation: str) -> None:
        if citation and citation not in self.citations:
            self.citations.append(citation)

    def add_tool_called(self, tool_name: str) -> None:
        if tool_name and tool_name not in self.tools_called:
            self.tools_called.append(tool_name)

    def add_subagent_called(self, agent_name: str) -> None:
        if agent_name and agent_name not in self.sub_agents_called:
            self.sub_agents_called.append(agent_name)


def trim_words(text: str, max_words: int = 100) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])
