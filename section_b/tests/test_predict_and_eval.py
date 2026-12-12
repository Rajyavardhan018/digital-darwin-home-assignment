"""Unit tests for Section B JSON parsing and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

from eval_preds import evaluate
from prompts import parse_prediction_json


def test_parse_prediction_json_handles_fences_and_think() -> None:
    raw = """<think>Analyzing post</think>
```json
{
  "role_category": "data_ai",
  "work_mode": "hybrid",
  "company": "DhruvAI Analytics",
  "location": "Bengaluru",
  "min_experience_years": 3,
  "salary_lpa_max": 24
}
```"""
    ok, parsed = parse_prediction_json(raw)
    assert ok is True
    assert parsed["role_category"] == "data_ai"
    assert parsed["salary_lpa_max"] == 24


def test_evaluate_computes_metrics_and_errors(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "preds.jsonl"

    rows_g = [
        {
            "id": "r1",
            "input": "Sample job post 1",
            "output": {
                "role_category": "software_engineering",
                "work_mode": "remote",
                "company": "FinSetu Technologies",
                "location": None,
                "min_experience_years": 2,
                "salary_lpa_max": 18,
            },
        },
        {
            "id": "r2",
            "input": "Sample job post 2",
            "output": {
                "role_category": "sales",
                "work_mode": "onsite",
                "company": "ZestPay India",
                "location": "Mumbai",
                "min_experience_years": 4,
                "salary_lpa_max": None,
            },
        },
    ]
    rows_p = [
        {"id": "r1", "output": rows_g[0]["output"]},
        {
            "id": "r2",
            "output": {
                "role_category": "sales",
                "work_mode": "hybrid",  # mismatch
                "company": "ZestPay India",
                "location": "Mumbai",
                "min_experience_years": 4,
                "salary_lpa_max": None,
            },
        },
    ]
    gold.write_text("\n".join(json.dumps(r) for r in rows_g) + "\n", encoding="utf-8")
    preds.write_text("\n".join(json.dumps(r) for r in rows_p) + "\n", encoding="utf-8")

    rep = evaluate(gold, preds)
    assert rep["total"] == 2
    assert rep["valid_json_share"] == 1.0
    assert rep["exact_match"] == 0.5
    assert 0.8 <= rep["field_f1"] < 1.0
    assert len(rep["error_examples"]) == 1
