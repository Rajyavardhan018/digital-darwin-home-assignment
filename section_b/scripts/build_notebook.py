"""Generate section_b/train_colab_t4.ipynb for Colab/Kaggle T4 GPU."""

from __future__ import annotations

import json
from pathlib import Path

OUT_NB = Path(__file__).resolve().parent.parent / "train_colab_t4.ipynb"


def _md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


cells = [
    _md(
        "# Section B: Fine-Tune Qwen3-0.6B with LoRA (T4 GPU, fp16)\n\n"
        "Upload the `section_b/` folder (or clone your GitHub repo) into Colab/Kaggle with a **T4 GPU** runtime, then run all cells top-to-bottom."
    ),
    _code(
        "!nvidia-smi\n"
        "!pip install -q transformers==4.51.3 peft==0.15.2 trl==0.17.0 accelerate==1.6.0 datasets==3.5.0 huggingface_hub matplotlib"
    ),
    _code(
        "# Set working directory to section_b/ if needed\n"
        "import os\n"
        "if os.path.exists('section_b'):\n"
        "    os.chdir('section_b')\n"
        "print('CWD:', os.getcwd())"
    ),
    _md("## 1. Evaluate Base Model (`Qwen/Qwen3-0.6B`) on `data/test.jsonl`"),
    _code(
        "!python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output outputs/base_preds.jsonl --batch-size 16\n"
        "!python eval_preds.py --gold data/test.jsonl --preds outputs/base_preds.jsonl --save outputs/base_eval.json"
    ),
    _md("## 2. Fine-Tune with LoRA (`fp16=True`, `bf16=False`) and Save Loss Curve"),
    _code(
        "!python train.py --base-model Qwen/Qwen3-0.6B --train-file data/train.jsonl --val-file data/val.jsonl --output-dir outputs/qwen3-0.6b-jobpost-lora --epochs 2 --batch-size 4 --grad-accum 4 --lr 2e-4"
    ),
    _code(
        "from IPython.display import Image, display\n"
        "display(Image('outputs/qwen3-0.6b-jobpost-lora/loss_curve.png'))"
    ),
    _md("## 3. Evaluate Fine-Tuned Model on `data/test.jsonl`"),
    _code(
        "!python predict.py --model-dir outputs/qwen3-0.6b-jobpost-lora --input data/test.jsonl --output outputs/ft_preds.jsonl --batch-size 16\n"
        "!python eval_preds.py --gold data/test.jsonl --preds outputs/ft_preds.jsonl --save outputs/ft_eval.json"
    ),
    _code(
        "import json\n"
        "base_m = json.load(open('outputs/base_eval.json'))\n"
        "ft_m = json.load(open('outputs/ft_eval.json'))\n"
        "print('| Model | Valid JSON | Field F1 | Exact Match |')\n"
        "print('|---|---|---|---|')\n"
        "print(f\"| Base Qwen3-0.6B | {base_m['valid_json_share']} | {base_m['field_f1']} | {base_m['exact_match']} |\")\n"
        "print(f\"| Fine-Tuned LoRA | {ft_m['valid_json_share']} | {ft_m['field_f1']} | {ft_m['exact_match']} |\")\n"
        "print('\\n--- 5 Error Examples ---')\n"
        "for ex in ft_m['error_examples']:\n"
        "    print(json.dumps(ex, indent=2, ensure_ascii=False))"
    ),
    _md("## 4. Upload Fine-Tuned Adapter to Hugging Face & Verify Hub Inference"),
    _code(
        "from huggingface_hub import HfApi, login\n"
        "# Paste your Hugging Face write token when prompted\n"
        "login()\n"
        "HF_REPO_ID = 'YOUR_HF_USERNAME/qwen3-0.6b-jobpost-lora'\n"
        "api = HfApi()\n"
        "api.create_repo(repo_id=HF_REPO_ID, exist_ok=True)\n"
        "api.upload_folder(\n"
        "    folder_path='outputs/qwen3-0.6b-jobpost-lora',\n"
        "    repo_id=HF_REPO_ID,\n"
        "    repo_type='model',\n"
        ")\n"
        "print('Uploaded to:', f'https://huggingface.co/{HF_REPO_ID}')"
    ),
    _code(
        "# Verify inference directly from Hugging Face Hub repo\n"
        "# !python predict.py --model-dir YOUR_HF_USERNAME/qwen3-0.6b-jobpost-lora --input data/test.jsonl --output outputs/hf_preds.jsonl --batch-size 16\n"
        "# !python eval_preds.py --gold data/test.jsonl --preds outputs/hf_preds.jsonl"
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote", OUT_NB)
