"""Prediction script:
python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import build_messages, parse_prediction_json


def _is_peft_adapter(model_dir: str) -> bool:
    local_cfg = Path(model_dir) / "adapter_config.json"
    if local_cfg.exists():
        return True
    try:
        from huggingface_hub import file_exists

        if not Path(model_dir).exists():
            return file_exists(repo_id=model_dir, filename="adapter_config.json")
    except Exception:
        pass
    return False


def load_model_and_tokenizer(model_dir: str) -> tuple[Any, Any]:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    if _is_peft_adapter(model_dir):
        from peft import AutoPeftModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map=device_map,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map=device_map,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.eval()
    return model, tokenizer


def run_predict(
    model_dir: str,
    input_path: Path,
    output_path: Path,
    batch_size: int = 8,
    max_new_tokens: int = 160,
) -> None:
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, tokenizer = load_model_and_tokenizer(model_dir)
    device = next(model.parameters()).device

    prompts: list[str] = []
    for row in rows:
        msgs = build_messages(row["input"])
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            try:
                text = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text = f"{msgs[0]['content']}\n\nJob Post:\n{msgs[1]['content']}\n\nJSON:\n"
        prompts.append(text)

    predictions: list[dict[str, Any]] = []
    valid_json_count = 0

    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_rows = rows[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
            ).to(device)

            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for i, row in enumerate(batch_rows):
                gen_tokens = gen[i, prompt_len:]
                raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                is_valid, parsed = parse_prediction_json(raw_text)
                if is_valid:
                    valid_json_count += 1
                predictions.append(
                    {
                        "id": row["id"],
                        "output": parsed,
                        "_valid_json": is_valid,
                        "_raw": raw_text,
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps({"id": pred["id"], "output": pred["output"]}, ensure_ascii=False) + "\n")

    # Sidecar debug file with raw text & JSON validity for eval_preds.py
    meta_path = output_path.with_suffix(".meta.jsonl")
    with meta_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(predictions)} predictions to {output_path} "
        f"(valid_json={valid_json_count}/{len(predictions)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run job-post normalisation inference.")
    parser.add_argument("--model-dir", required=True, help="Local folder or Hugging Face repo ID")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL path")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL path")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    run_predict(
        model_dir=args.model_dir,
        input_path=args.input,
        output_path=args.output,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
