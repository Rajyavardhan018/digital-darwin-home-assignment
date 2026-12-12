# Section A: Kosh Finance Multi-Agent Loan KYC System (MCP)

Multi-agent KYC verification system for **Kosh Finance**, built with Python, `mcp>=2,<3` (stdio transport), and an OpenAI-compatible LLM client.

## Architecture

- **Orchestrator Agent** (`app/agents/orchestrator.py`): Triages requests (`answered`, `needs_clarification`, or `abstained`), builds a plan, delegates via structured JSON handoffs (`{"from", "to", "goal", "inputs"}`) while maintaining per-case `SharedCaseNotes`, and synthesizes the final response (max 10 LLM calls per case, <=100-word `officer_note`, strict 12-digit Aadhaar redaction).
- **Sub-Agents**:
  - `classifier_agent` (`app/agents/classifier.py`): Discovers `doc_store` tools and classifies each document into `id_card`, `address_proof`, `salary_slip`, or `other`.
  - `extractor_agent` (`app/agents/extractor.py`): Extracts `name`, `dob` (`YYYY-MM-DD`), `monthly_income_inr`, and document dates from English/Hindi text without guessing.
  - `verifier_agent` (`app/agents/verifier.py`): Dynamically selects `case_db` and `kyc_rules` tools to check rules **K01–K07** relative to `as_of`, deciding `approve`, `reject` (any of K04–K07), or `escalate` (any of K01–K03).
- **Three MCP Stdio Servers** (`servers/`):
  - `doc_store` (`servers/doc_store_server.py`): `case_docs`, `doc_get_text`, `product_get`
  - `case_db` (`servers/case_db_server.py`): `applicant_get`, `case_get`, `case_history`
  - `kyc_rules` (`servers/kyc_rules_server.py`): `validate_id_format`, `name_match_score`, `required_docs`

## Setup

Use Python 3.11+ (tested on 3.11 / 3.12):

```bash
cd section_a
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Configure `.env` with your OpenAI-compatible LLM service (OpenAI, Groq, OpenRouter, Gemini OpenAI endpoint, or local Ollama):

```env
DATA_DB=data/kosh.db
DOCS_DIR=data/docs
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini
```

## Generate Data (Optional — Pre-included in `data/`)

```bash
python scripts/generate_data.py
```

This generates `data/kosh.db` (645 rows across `applicants`, `products`, `cases`, `documents`), 286 document `.txt` files in `data/docs/` (including mixed Hindi/English Devanagari documents), and 20 test cases in `data/test_cases.jsonl`.

## Run on Cases

```bash
python -m app.run --input data/test_cases.jsonl --output out/
```

Outputs:
- `out/results.jsonl`: One JSON object per line (`case_id`, `status`, `final_answer`, `citations`).
- `out/traces/<case_id>.jsonl`: Per-step execution trace (`step`, `agent`, `event`, `tool`, `args`, `status`, `latency_ms`).

## Evaluate & Test

Run the 20-case evaluation against your configured `.env` LLM:

```bash
make eval
# or directly:
python -m eval.run --input data/test_cases.jsonl --output out --report eval/results.json
```

Run the offline unit & end-to-end MCP integration test suite (exercises all 3 stdio MCP servers and all 20 eval cases):

```bash
pytest -v
# or mock eval directly:
python -m eval.run --mock
```
