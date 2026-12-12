"""CLI entry point: python -m app.run --input cases.jsonl --output out/"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from app.agents.orchestrator import process_case
from app.config import Settings, load_settings
from app.mcp_client import MCPToolbox


async def run_batch(
    input_path: Path,
    output_dir: Path,
    settings: Settings | None = None,
    llm_client_override: Any | None = None,
) -> list[dict[str, Any]]:
    cfg = settings or load_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    results: list[dict[str, Any]] = []
    async with MCPToolbox(cfg) as toolbox:
        for idx, entry in enumerate(cases):
            res = await process_case(
                case_entry=entry,
                settings=cfg,
                toolbox=toolbox,
                trace_dir=trace_dir,
                llm_client_override=llm_client_override,
            )
            results.append(res)
            if cfg.case_delay_sec > 0 and idx < len(cases) - 1 and llm_client_override is None:
                await asyncio.sleep(cfg.case_delay_sec)

    results_path = output_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kosh Finance multi-agent KYC pipeline.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL file of cases")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for results.jsonl and traces/")
    args = parser.parse_args()

    results = asyncio.run(run_batch(args.input, args.output))
    print(f"Processed {len(results)} cases -> {args.output / 'results.jsonl'}")


if __name__ == "__main__":
    main()
