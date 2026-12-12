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

## Comparison Table (Populate After Running `train_colab_t4.ipynb`)
> Run `train_colab_t4.ipynb` on a Colab/Kaggle T4 GPU to generate `outputs/base_eval.json`, `outputs/ft_eval.json`, `loss_curve.png`, and upload your adapter to Hugging Face, then update the placeholder numbers and 5 error examples below with your exact run output.

| Model | Share of Valid JSON | Field F1 | Exact Match |
|---|---|---|---|
| Base (`Qwen/Qwen3-0.6B`) | *(run `base_eval.json`)* | *(run `base_eval.json`)* | *(run `base_eval.json`)* |
| Fine-Tuned LoRA (`<your-hf-username>/qwen3-0.6b-jobpost-lora`) | *(run `ft_eval.json`)* | *(run `ft_eval.json`)* | *(run `ft_eval.json`)* |

## Testing From Hugging Face
Once uploaded to Hugging Face Hub (`<your-hf-username>/qwen3-0.6b-jobpost-lora`), anyone can run inference directly from the Hub repo:
```bash
python predict.py --model-dir <your-hf-username>/qwen3-0.6b-jobpost-lora --input data/test.jsonl --output preds.jsonl
python eval_preds.py --gold data/test.jsonl --preds preds.jsonl
```

## 5 Error Examples & Analysis
*(Paste the 5 `error_examples` printed by `eval_preds.py` after your Colab/Kaggle T4 run and add 1–2 sentences explaining each error, e.g., numeric `min_experience_years` vs string formatting, Hinglish phrasing around remote headquarters location, or undisclosed salary confusion.)*
