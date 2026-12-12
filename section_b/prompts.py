"""Shared prompt formatting and JSON parsing utilities for Section B."""

from __future__ import annotations

import json
import re
from typing import Any

OUTPUT_KEYS = (
    "role_category",
    "work_mode",
    "company",
    "location",
    "min_experience_years",
    "salary_lpa_max",
)

SYSTEM_PROMPT = (
    "You are an Indian job-post normaliser. Extract a single JSON object with keys: "
    "role_category (software_engineering, data_ai, product, design, sales, marketing, operations, finance_hr), "
    "work_mode (onsite, hybrid, remote, or null), company (string or null), location (city or null), "
    "min_experience_years (number or null), salary_lpa_max (number or null). "
    "Use null for any field not stated in the post. Return ONLY valid JSON."
)


def build_messages(job_text: str, output_obj: dict[str, Any] | None = None) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": job_text},
    ]
    if output_obj is not None:
        msgs.append({"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)})
    return msgs


def parse_prediction_json(raw_text: str) -> tuple[bool, dict[str, Any]]:
    """Parse model output into the 6-key schema; returns (is_valid_json, normalized_dict)."""
    cleaned = raw_text.strip()
    # Strip optional <think>...</think> blocks if a reasoning model emits them
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    obj: Any = None
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        s = cleaned.find("{")
        e = cleaned.rfind("}")
        if s != -1 and e > s:
            try:
                obj = json.loads(cleaned[s : e + 1])
            except json.JSONDecodeError:
                obj = None

    if not isinstance(obj, dict):
        return False, {k: None for k in OUTPUT_KEYS}

    normalized = {k: obj.get(k, None) for k in OUTPUT_KEYS}
    return True, normalized
