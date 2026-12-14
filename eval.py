# eval.py
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from rewards import (
    _canonicalize,
    _extract_text,
    _parse_calls,
    decomposed_reward,
    strict_exact_match_reward,
)


def classify_prediction(pred_text: str, tools_str: str, gt_str: str) -> str:
    """Mutually exclusive error bucket for automated failure analysis."""
    pred = _parse_calls(_extract_text(pred_text))
    if pred is None:
        return "invalid_json"

    gt = json.loads(gt_str)
    if _canonicalize(pred) == _canonicalize(gt):
        return "exact_match"

    tools_by_name = {t["name"] for t in json.loads(tools_str)}
    if not pred or not all(c["name"] in tools_by_name for c in pred):
        return "hallucinated_or_empty_tool"

    pred_names = sorted(c["name"] for c in pred)
    gt_names = sorted(c["name"] for c in gt)
    if pred_names != gt_names:
        return "wrong_tool_selection"

    return "wrong_arguments"


def format_prompts(tokenizer, prompts: list[list[dict]], disable_thinking: bool) -> list[str]:
    formatted = []
    for msgs in prompts:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            text = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            # Fallback for tokenizers (e.g., Qwen2.5) without enable_thinking arg
            kwargs.pop("enable_thinking", None)
            text = tokenizer.apply_chat_template(msgs, **kwargs)
        formatted.append(text)
    return formatted


def load_model_and_tokenizer(model_name: str, adapter_path: str | None):
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)

    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def evaluate_split(
    model,
    tokenizer,
    device: str,
    dataset,
    batch_size: int,
    max_new_tokens: int,
    disable_thinking: bool,
):
    records = []
    error_counts = Counter()

    total = len(dataset)
    for start in tqdm(range(0, total, batch_size), desc="Evaluating"):
        batch = dataset.select(range(start, min(start + batch_size, total)))
        prompt_texts = format_prompts(tokenizer, batch["prompt"], disable_thinking)

        inputs = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        input_len = inputs["input_ids"].shape[1]
        gen_tokens = outputs[:, input_len:]
        pred_texts = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

        strict_scores = strict_exact_match_reward(pred_texts, batch["answers_json"])
        decomp_scores = decomposed_reward(pred_texts, batch["tools_json"], batch["answers_json"])

        for i, pred_text in enumerate(pred_texts):
            category = classify_prediction(pred_text, batch["tools_json"][i], batch["answers_json"][i])
            error_counts[category] += 1
            records.append({
                "prediction": pred_text,
                "ground_truth": batch["answers_json"][i],
                "strict_score": strict_scores[i],
                "decomposed_score": decomp_scores[i],
                "category": category,
            })

    n = len(records)
    summary = {
        "num_examples": n,
        "strict_exact_match": round(sum(r["strict_score"] for r in records) / n, 4),
        "mean_decomposed_reward": round(sum(r["decomposed_score"] for r in records) / n, 4),
        "valid_json_rate": round(1.0 - error_counts["invalid_json"] / n, 4),
        "tool_name_accuracy": round(
            (error_counts["exact_match"] + error_counts["wrong_arguments"]) / n, 4
        ),
        "error_breakdown": {k: round(v / n, 4) for k, v in sorted(error_counts.items())},
    }
    return summary, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./data/xlam_ood_splits")
    parser.add_argument("--run_name", type=str, default="qwen2.5_3b_zeroshot")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None, help="Cap samples for quick local smoke tests")
    parser.add_argument("--disable_thinking", action="store_true", help="Disable <think> mode on Qwen3 models")
    args = parser.parse_args()

    ds = load_from_disk(args.data_dir)
    model, tokenizer, device = load_model_and_tokenizer(args.model_name, args.adapter_path)

    out_dir = Path("./results") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for split_name in ["id_test", "ood_test"]:
        split = ds[split_name]
        if args.max_samples:
            split = split.select(range(min(args.max_samples, len(split))))

        print(f"\n--- Running {split_name} ({len(split)} examples) on {device} ---")
        summary, records = evaluate_split(
            model,
            tokenizer,
            device,
            split,
            args.batch_size,
            args.max_new_tokens,
            args.disable_thinking,
        )
        all_summaries[split_name] = summary
        print(json.dumps(summary, indent=2))

        with open(out_dir / f"{split_name}_predictions.jsonl", "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    with open(out_dir / "summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)

    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()