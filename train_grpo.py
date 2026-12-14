# train_grpo.py
import argparse
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from rewards import decomposed_reward, strict_exact_match_reward

REWARD_REGISTRY = {
    "strict": strict_exact_match_reward,
    "decomposed": decomposed_reward,
}


def format_prompt(tokenizer, msgs: list[dict], disable_thinking: bool) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(msgs, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--sft_adapter_path", type=str, default=None, help="Optional SFT LoRA for SFT->GRPO")
    parser.add_argument("--data_dir", type=str, default="./data/xlam_ood_splits")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/grpo_decomposed_seed42")
    parser.add_argument("--reward_type", type=str, default="decomposed", choices=list(REWARD_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8, help="Must be divisible by num_generations")
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument("--max_completion_length", type=int, default=256)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--use_vllm", action="store_true", help="Enable vLLM acceleration for rollouts")
    parser.add_argument("--disable_thinking", action="store_true")
    parser.add_argument("--report_to", type=str, default="none", choices=["none", "wandb"])
    args = parser.parse_args()

    if args.batch_size % args.num_generations != 0:
        raise ValueError(
            f"batch_size ({args.batch_size}) must be divisible by num_generations ({args.num_generations})"
        )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_train = load_from_disk(args.data_dir)["train"].shuffle(seed=args.seed)

    # Format prompt identically to eval.py and retain tools_json & answers_json for rewards.py
    train_dataset = raw_train.map(
        lambda row: {"prompt": format_prompt(tokenizer, row["prompt"], args.disable_thinking)},
        remove_columns=["completion"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
    )
    if args.sft_adapter_path:
        print(f"Merging SFT adapter from {args.sft_adapter_path} before GRPO...")
        model = PeftModel.from_pretrained(model, args.sft_adapter_path)
        model = model.merge_and_unload()

    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        beta=args.beta,
        temperature=args.temperature,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,  # Required so tools_json and answers_json reach reward_funcs
        use_vllm=args.use_vllm,
        logging_steps=5,
        save_steps=250,
        save_total_limit=2,
        seed=args.seed,
        report_to=args.report_to,
        run_name=Path(args.output_dir).name,
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=[REWARD_REGISTRY[args.reward_type]],
        peft_config=peft_config,
    )

    trainer.train()

    if args.sft_adapter_path:
        # Merge SFT + GRPO into one standalone checkpoint for direct evaluation
        merged_dir = Path(f"{args.output_dir}_merged")
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = trainer.model.merge_and_unload()
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Saved merged SFT->GRPO model to {merged_dir}")
    else:
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Saved GRPO LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()