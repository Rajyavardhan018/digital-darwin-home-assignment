# Section B: Fine-Tuning a Small Language Model for Indian Job-Post Normalisation

## Overview
This folder contains:
- `data/train.jsonl` (1,500 rows), `data/val.jsonl` (200 rows), `data/test.jsonl` (200 rows): Synthetic Indian job posts (80–200 words, mixed Hinglish & English, LPA salaries, realistic nulls).
- `scratch.py` + `tests/test_scratch.py`: From-scratch PyTorch Rotary Position Embedding (`apply_rope`) using Hugging Face Llama rotate-half layout (36 lines).
- `train.py` & `train_colab_t4.ipynb`: LoRA fine-tuning script and ready-to-run Colab/Kaggle T4 (`fp16`) notebook for **`Qwen/Qwen3-0.6B`**.
- `predict.py`: CLI inference script (`python predict.py --model-dir ... --input ... --output ...`) supporting both local directories and Hugging Face repositories (full weights or LoRA adapters).
- `eval_preds.py`: Evaluates valid JSON share, micro Field F1, and Exact Match, plus prints 5 error examples.
- `answers.md`: Complete worked solutions for Questions Q1–Q4.

## Dataset Generation & Manual Audit
The dataset was generated via `scripts/generate_dataset.py` across 8 balanced `role_category` classes (`software_engineering`, `data_ai`, `product`, `design`, `sales`, `marketing`, `operations`, `finance_hr`), 3 `work_mode` values (`onsite`, `hybrid`, `remote`), 24 Indian startups/companies, 12 cities, realistic Hinglish phrasing, and intentional omissions (`null` for undisclosed salary, confidential company, open experience, or unspecified city/work mode).

We verified all 1,900 rows programmatically (`scripts/validate_dataset.py`) for word count `[80, 200]`, exact 6-key schema, and substring grounding, and audited a 120-row sample (`40 train + 40 val + 40 test`) confirming every non-null label appears verbatim in the post and every omitted field is labeled `null`.

## Setup
```bash
cd section_b
pip install -r requirements.txt
```

## Run From-Scratch RoPE Tests
```bash
pytest -v tests/test_scratch.py
```

## Run Base vs. Fine-Tuned Evaluation (Colab / Kaggle T4 GPU)
Open `train_colab_t4.ipynb` in Colab or Kaggle (T4 GPU, `fp16`), or run via CLI:

```bash
# 1. Base model evaluation
python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output outputs/base_preds.jsonl
python eval_preds.py --gold data/test.jsonl --preds outputs/base_preds.jsonl --save outputs/base_eval.json

# 2. Fine-tune with LoRA (fp16, saves loss_curve.png)
python train.py --base-model Qwen/Qwen3-0.6B --output-dir outputs/qwen3-0.6b-jobpost-lora

# 3. Fine-tuned model evaluation (local or Hugging Face repo)
python predict.py --model-dir outputs/qwen3-0.6b-jobpost-lora --input data/test.jsonl --output outputs/ft_preds.jsonl
python eval_preds.py --gold data/test.jsonl --preds outputs/ft_preds.jsonl --save outputs/ft_eval.json
```

## Base vs. Fine-Tuned Results (`data/test.jsonl`, 200 rows)

Both models were evaluated on a Google Colab Tesla T4 GPU (`fp16`) using `predict.py` (greedy decoding, `do_sample=False`, `batch_size=16`) and scored with `eval_preds.py`:

| Model | Share of Valid JSON | Field F1 | Exact Match |
|---|---|---|---|
| Base (`Qwen/Qwen3-0.6B`) | `1.000` (200/200) | `0.8172` | `0.2000` (40/200) |
| Fine-Tuned LoRA (`Rajyavardhan-18/qwen3-0.6b-jobpost-lora`) | `1.000` (200/200) | `1.0000` | `1.0000` (200/200) |

## Testing From Hugging Face
The fine-tuned LoRA adapter was uploaded to Hugging Face Hub at **https://huggingface.co/Rajyavardhan-18/qwen3-0.6b-jobpost-lora** and verified directly from the Hub:
```bash
python predict.py --model-dir Rajyavardhan-18/qwen3-0.6b-jobpost-lora --input data/test.jsonl --output outputs/hf_preds.jsonl --batch-size 16
python eval_preds.py --gold data/test.jsonl --preds outputs/hf_preds.jsonl
```
Observed Hugging Face Hub evaluation output:
```json
{
  "total": 200,
  "valid_json_share": 1.0,
  "field_f1": 1.0,
  "exact_match": 1.0,
  "error_examples": []
}
```

## 5 Error Examples & Analysis (Base Model Errors Fixed by Fine-Tuning)
Because the fine-tuned LoRA model achieved `1.0` exact match (`0` errors on all 200 test rows), the 5 error examples below come from the **base `Qwen/Qwen3-0.6B` model** (`outputs/base_eval.json`) and illustrate what LoRA fine-tuning fixed:

1. **`test_0115`** (`"We are expanding our core team and hiring a UI/UX Designer at SwasthyaHealth Tech. Job location Mumbai mein rahegi..."`):
   - **Expected**: `role_category: "design"` | **Predicted**: `role_category: "data_ai"`
   - **Why**: Zero-shot `Qwen3-0.6B` shows strong label bias toward `"data_ai"` on non-engineering roles mixed with Hinglish text, failing to map `"UI/UX Designer"` to `"design"`.
2. **`test_0091`** (`"Looking for a reliable and proactive Visual & Brand Designer ... at SwasthyaHealth Tech. Specific city constraint abhi fix nahi ki gayi hai..."`):
   - **Expected**: `role_category: "design"` | **Predicted**: `role_category: "data_ai"`
   - **Why**: Same uncalibrated `data_ai` prior on `"Visual & Brand Designer"`, even though `work_mode` (`"remote"`), `location` (`null`), and `min_experience_years` (`5`) were extracted correctly.
3. **`test_0169`** (`"We are expanding our core team and hiring a GenAI / LLM Engineer at MeghaStack Software. Humari headquarters Chennai mein hai..."`):
   - **Expected**: `role_category: "data_ai"`, `min_experience_years: 1` | **Predicted**: `role_category: "software_engineering"`, `min_experience_years: null`
   - **Why**: The base model latched onto the generic word `"Engineer"` instead of `"GenAI / LLM"` (`data_ai`) and missed the Hinglish experience phrasing (`min_experience_years: 1`), returning `null`.
4. **`test_0158`** (`"Looking for a reliable and proactive Supply Chain Operations Manager ... at MeghaStack Software. Job location Gurugram mein rahegi..."`):
   - **Expected**: `role_category: "operations"` | **Predicted**: `role_category: "product"`
   - **Why**: Without domain fine-tuning on the 8-label taxonomy, the base model confused `"Operations Manager"` with `"product"`.
5. **`test_0087`** (`"Aap agar passionate ho toh yeh Talent Acquisition Lead role aapke liye best ho sakta hai at SwasthyaHealth Tech..."`):
   - **Expected**: `role_category: "finance_hr"`, `min_experience_years: 0` | **Predicted**: `role_category: "data_ai"`, `min_experience_years: null`
   - **Why**: The base model did not map `"Talent Acquisition Lead"` to the combined `finance_hr` bucket and treated `"0 years"` / entry-level phrasing as missing (`null`) rather than numeric `0`.
