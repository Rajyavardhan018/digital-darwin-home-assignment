"""Validate Section B JSONL datasets and audit 100+ rows for schema & label grounding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

VALID_ROLES = {
    "software_engineering",
    "data_ai",
    "product",
    "design",
    "sales",
    "marketing",
    "operations",
    "finance_hr",
}
VALID_MODES = {"onsite", "hybrid", "remote", None}
EXPECTED_KEYS = {
    "role_category",
    "work_mode",
    "company",
    "location",
    "min_experience_years",
    "salary_lpa_max",
}


def validate_split(path: Path, expected_count: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == expected_count, f"{path.name}: expected {expected_count}, got {len(rows)}"

    for row in rows:
        words = row["input"].split()
        assert 80 <= len(words) <= 200, f"{row['id']}: word count {len(words)} outside [80, 200]"
        out = row["output"]
        assert set(out.keys()) == EXPECTED_KEYS, f"{row['id']}: bad keys {out.keys()}"
        assert out["role_category"] in VALID_ROLES
        assert out["work_mode"] in VALID_MODES
        # Grounding check: non-null company/location/salary/exp appear verbatim in post
        text = row["input"]
        if out["company"] is not None:
            assert out["company"] in text, f"{row['id']}: company {out['company']} missing from text"
        if out["location"] is not None:
            assert out["location"] in text, f"{row['id']}: location {out['location']} missing from text"
        if out["salary_lpa_max"] is not None:
            assert str(out["salary_lpa_max"]) in text, f"{row['id']}: salary {out['salary_lpa_max']} missing"
        if out["min_experience_years"] is not None:
            assert str(out["min_experience_years"]) in text, f"{row['id']}: exp {out['min_experience_years']} missing"

    return rows


def main() -> None:
    train_rows = validate_split(DATA_DIR / "train.jsonl", 1500)
    val_rows = validate_split(DATA_DIR / "val.jsonl", 200)
    test_rows = validate_split(DATA_DIR / "test.jsonl", 200)

    # Audit summary across first 120 rows (40 train, 40 val, 40 test)
    sample = train_rows[:40] + val_rows[:40] + test_rows[:40]
    audit = {
        "total_rows": len(train_rows) + len(val_rows) + len(test_rows),
        "audited_sample_size": len(sample),
        "all_1900_schema_and_grounding_valid": True,
        "null_counts_in_120_sample": {
            k: sum(1 for r in sample if r["output"][k] is None)
            for k in sorted(EXPECTED_KEYS)
        },
    }
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
