"""Evaluate predictions JSONL against ground-truth test JSONL.

Reports:
- Share of valid JSON
- Field F1 (micro across all 6 fields)
- Exact Match (all 6 fields equal)
- Up to 5 error examples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prompts import OUTPUT_KEYS


def _norm_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 3)
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in {"", "null", "none", "n/a"}:
            return None
        try:
            return round(float(s), 3)
        except ValueError:
            return s.lower()
    return str(v).strip().lower()


def evaluate(gold_path: Path, pred_path: Path) -> dict[str, Any]:
    gold_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(gold_rows) == len(pred_rows), f"Length mismatch: {len(gold_rows)} vs {len(pred_rows)}"

    meta_path = pred_path.with_suffix(".meta.jsonl")
    meta_by_id: dict[str, dict[str, Any]] = {}
    if meta_path.exists():
        for l in meta_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                m = json.loads(l)
                meta_by_id[m["id"]] = m

    valid_json = 0
    exact_matches = 0
    tp = fp = fn = 0
    errors: list[dict[str, Any]] = []

    for g, p in zip(gold_rows, pred_rows):
        assert g["id"] == p["id"], f"Order mismatch: {g['id']} vs {p['id']}"
        meta = meta_by_id.get(g["id"], {})
        is_valid = meta.get("_valid_json", isinstance(p.get("output"), dict))
        if is_valid:
            valid_json += 1

        g_out = g["output"]
        p_out = p.get("output") or {}

        row_exact = True
        for k in OUTPUT_KEYS:
            gv = _norm_val(g_out.get(k))
            pv = _norm_val(p_out.get(k))
            if gv == pv:
                if gv is not None:
                    tp += 1
            else:
                row_exact = False
                if pv is not None and gv is None:
                    fp += 1
                elif pv is None and gv is not None:
                    fn += 1
                else:
                    # Predicted wrong non-null value for a non-null gold field
                    fp += 1
                    fn += 1

        if row_exact:
            exact_matches += 1
        elif len(errors) < 5:
            errors.append(
                {
                    "id": g["id"],
                    "input_preview": g["input"][:220] + "...",
                    "expected": g_out,
                    "predicted": p_out,
                    "valid_json": is_valid,
                }
            )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    n = max(1, len(gold_rows))

    return {
        "total": len(gold_rows),
        "valid_json_share": round(valid_json / n, 4),
        "field_f1": round(f1, 4),
        "exact_match": round(exact_matches / n, 4),
        "error_examples": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Section B predictions.")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--preds", required=True, type=Path)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate(args.gold, args.preds)
    if args.save:
        args.save.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
