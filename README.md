# RLVR (GRPO) vs. SFT for Tool Calling

A hands-on, 8-run experiment comparing **Supervised Fine-Tuning (SFT)** against **Reinforcement Learning with Verifiable Rewards (GRPO)** on `Qwen2.5-3B-Instruct` for structured function calling—with a focus on how well models handle **brand-new tools they have never seen before**.

---

## What is this project? (In plain English)

When you ask an AI assistant to book a flight or check the weather, it cannot just reply in English. It has to output a strict JSON snippet calling the right software tool with the right arguments.

There are two very different ways to teach a small 3B-parameter model to do this:

1. **SFT (Supervised Fine-Tuning):** Show the model thousands of examples alongside the exact answer key and train it to copy those answers word for word.
2. **GRPO (Reinforcement Learning with Verifiable Rewards):** Never show the model the answer key. Instead, let it guess multiple times per prompt, check each guess with a simple Python auto-grader, and reward the guesses that beat the group average.

This repo runs both approaches—plus three ways of combining them (`SFT -> GRPO`)—on the exact same data and tests them on two splits from `xlam_function_calling_60k.json`:
* **In-Distribution (ID, 500 examples):** Tools similar to what the model saw during training.
* **Out-of-Distribution (OOD, 500 examples):** Completely unseen tool schemas, to check whether the model actually learned how to use APIs rather than just memorizing training patterns.

---

## The 5 Biggest Takeaways

1. **Pure RL works surprisingly well without ever seeing a single gold answer.** Starting from a 47.8% zero-shot model, pure GRPO climbed to **79.4% ID / 79.2% OOD** (numeric-normalized), coming within 2.4–3.0 points of full SFT and actually **beating SFT at picking the right unseen tool** (`1.0%` vs `1.2%` wrong-tool errors).
2. **Simple pass/fail grading beat our hand-crafted partial-credit reward.** In a strict head-to-head ablation, binary `0/1` grading beat partial credit by **+1.4% on ID and +0.8% on OOD**. Partial credit paid ~0.75 for "almost right" answers, which weakened the push to get the arguments completely right.
3. **Adding GRPO on top of SFT stalled because the training set was already tapped out.** After SFT, the model already solved **91.5%** of training prompts on the first try. Of the 419 prompts it still missed, more than half scored `0/8` even at high temperature—leaving only **174 prompts (3.5% of the dataset)** where RL could actually learn anything.
4. **Training only on hard failures causes shortcut overfitting—mixing in solved prompts fixes it.** Training purely on the 419 SFT failures hit our highest ID score (**82.6%**), but the model learned a blunt habit of dropping optional arguments, which hurt OOD (`81.8%`). Filtering to the 174 learnable frontier prompts and mixing them 50/50 with solved prompts restored OOD to **82.2%** and achieved our lowest OOD argument error rate (**16.2%**).
5. **SFT and GRPO solve different problems.** Even though pure GRPO scored slightly lower overall than SFT, it solved **12–16 examples per split that SFT got wrong**. Combining their answers pushes the oracle ceiling to **85.0% ID / 84.6% OOD**.

---

## Complete 8-Run Results

Every model uses `Qwen2.5-3B-Instruct` with LoRA adapters trained on the same 5,000-example split (4,941 prompts after filtering prompts longer than 1,024 tokens).

Because strict JSON string matching wrongly marks `150.0` as wrong when the answer key says `150`, we report both **Strict Exact Match** and **Numeric-Normalized Exact Match** (`150 == 150.0`, while still keeping strings like `"150"` separate from numbers).

![8-Run Benchmark Overview](assets/01_benchmark_overview.png)

| # | Model / Training Setup | ID Strict | ID Num-Norm | OOD Strict | OOD Num-Norm | OOD Wrong Args |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Zero-Shot Baseline** (no training) | 47.8% | — | 55.6% | — | — |
| 2 | **Cold-Start GRPO v1** (`G=4`, partial credit, 500 steps) | 75.0% | 76.2% | 75.6% | 77.0% | 19.8% |
| 3 | **Cold-Start GRPO Strict** (`G=4`, binary `0/1`, 500 steps) | 76.4% | 77.6% | 76.2% | 77.8% | 19.2% |
| 4 | **Cold-Start GRPO v2** (`G=8`, scaled 4× rollouts, 1,000 steps) | 77.0% | **79.4%** | 76.8% | **79.2%** | 20.0% |
| 5 | **SFT Baseline** (2 epochs) | 81.2% | 81.8% | 81.2% | **82.2%** | 16.6% |
| 6 | **SFT → GRPO v1** (uniform data, partial credit) | 81.4% | 82.0% | **81.4%** | **82.2%** | 16.4% |
| 7 | **SFT → GRPO v2** (419 hard prompts only, binary `0/1`) | **81.6%** | **82.6%** | 80.4% | 81.8% | 17.2% |
| 8 | **SFT → GRPO v3** (174 frontier + 50/50 replay, num-norm `0/1`) | 81.4% | 82.0% | 81.2% | **82.2%** | **16.2%** |

> **Complementarity (Oracle Ceiling):** Counting an example as correct if *either* SFT or Cold-Start GRPO got it right hits **85.0% ID / 84.6% OOD** (with `Cold-Start Strict`) and **84.6% ID / 84.6% OOD** (with `Cold-Start v2`).

---

## The Debugging Story: Why Naive `SFT -> GRPO` Barely Moved

When we merged our SFT weights into the base model and ran a standard GRPO warm-start (`SFT -> GRPO v1`), accuracy barely budged—moving from `81.2%` to `81.4%` (just +1 example out of 500).

Looking closely at the training logs and running offline diagnostics revealed why:

1. **Zero-variance collapse:** GRPO learns by comparing `G` guesses on the same prompt. If all 8 guesses get the exact same score, the learning signal is literally zero (`frac_reward_zero_std` sat at `0.70–0.85`).
2. **Tiny learnable frontier:** We ran SFT across all 4,941 training prompts to find what it still got wrong. It already aced **4,522 prompts (91.5%)**. We then sampled 8 guesses at `T=1.2` on the remaining 419 failures:
   * **235 prompts (4.8%)** scored `0/8` (mostly noisy or ambiguous answer keys).
   * **10 prompts (0.2%)** jumped to `8/8` the moment we treated `150 == 150.0`.
   * Only **174 prompts (3.5%)** had mixed pass/fail guesses (`1/8` to `6/8`) where GRPO could actually learn.
3. **KL leash too tight:** A low learning rate (`5e-6`) plus default `beta=0.04` kept KL divergence near `5e-5`, essentially freezing the model's weights.

![Frontier Saturation and pass@8 Breakdown](assets/03_frontier_saturation.png)

### How we fixed it (and what happened next)
* **Attempt 2 (`SFT -> GRPO v2`):** Trained only on the 419 failed prompts with binary `0/1` reward, `lr=1.5e-5`, and `beta=0.01`. The weights finally moved (`+11 / -9` flips on ID), lifting ID to a project-high **82.6%**—but OOD slipped to **81.8%** because the model picked up a blanket habit of dropping optional arguments.
* **Attempt 3 (`SFT -> GRPO v3`):** Fixed `int/float` grading inside the training reward, dropped the 235 `0/8` prompts to keep only the **174 frontier prompts**, and mixed them 50/50 with randomly sampled solved prompts (`beta=0.02`). That completely removed the OOD drop (**82.2%**, matching SFT) and hit the lowest OOD argument error rate of all 8 runs (**16.2%**), confirming we had hit the benchmark's warm-start ceiling.

---

## Two Surprising Findings

![Reward Ablation and Verifier Brittleness](assets/04_ablation_and_verifier_bias.png)

### 1. Simple `0/1` reward beat partial credit from scratch
Conventional wisdom says you need smooth partial-credit shaping (points for valid JSON + points for tool name + points for argument overlap) so cold-start RL doesn't collapse.

We tested that directly by running two identical 500-step cold-start runs (`G=4`, `T=0.8`, `seed=42`)—changing *only* the reward function. Because the base model already started at 47.8%, binary `0/1` got plenty of mixed pass/fail groups right away and **beat partial credit on both ID (+1.4%) and OOD (+0.8%)**—even outscoring partial credit on the decomposed metric itself.

### 2. Brittle verifiers punish RL models 2–4× harder than SFT
When we inspected why `SFT -> GRPO v2` lost 6 OOD examples compared to SFT, **3 of the 6 "mistakes" weren't mistakes at all**—the model wrote `{"mass": 150.0, "volume": 50.0}` instead of `{"mass": 150, "volume": 50}`.

Because SFT imitates the exact surface characters in the answer key, it mostly outputs integers and only lost `0.6–1.0%` to `int` vs `float` formatting. RL explores freely and naturally outputs equivalent floats, losing **`1.2–1.6%`** in standard runs and **`2.4%`** on both splits once trained with a numeric-normalized reward. In RLVR, a rigid string grader doesn't just skew your test score—it feeds wrong `0.0` gradients back into training.

---

## Where Models Still Fail (And Why ~86–90% Is the Real Ceiling)

Before any training, `Qwen2.5-3B-Instruct` failed **36.2% of ID** and **27.6% of OOD** prompts simply because it couldn't output valid JSON. Both SFT and GRPO virtually erased that problem (`98–100%` valid JSON) and pushed tool-name selection to `97–99%`.

Almost every remaining error sits in **one bucket: `wrong_arguments` (16–20%)**.

![OOD Error Breakdown](assets/02_ood_error_breakdown.png)

Manual inspection of OOD `wrong_arguments` failures showed three distinct buckets:
* **Dataset ambiguity (~25–30% of remaining errors):** Some examples penalize the model for *including* an optional default parameter (`limit`, `lr`), while others penalize it for *omitting* an optional default (`currency`, `country`).
* **Formatting conventions (~45%):** Writing `"Japan"` instead of `"JP"`, `"75 miles"` instead of `"75"`, or `"black_mirror"` instead of `"black-mirror"`.
* **True logic/extraction errors (~25%):** Missing a required parameter, picking the wrong ID, or merging two separate filter objects into one.

---

## How to Reproduce

### 1. Setup & Prepare Data
```bash
git clone [https://github.com/chhavinderjeet-s/RLVR-GRPO-vs-SFT.git](https://github.com/chhavinderjeet-s/RLVR-GRPO-vs-SFT.git)
cd RLVR-GRPO-vs-SFT
pip install -qU trl peft accelerate datasets transformers matplotlib
huggingface-cli login
python prepare_data.py
```

### 2. Train SFT Baseline
```bash
python train_sft.py --output_dir checkpoints/sft_seed42 --seed 42
```

### 3. Train Cold-Start GRPO (Binary `0/1` or Decomposed)
```bash
python train_grpo.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --reward_type strict \
  --output_dir checkpoints/grpo_strict_seed42 \
  --num_generations 4 \
  --temperature 0.8 \
  --max_prompt_length 1024 \
  --max_steps 500 \
  --seed 42
```

### 4. Evaluate on ID & OOD Test Splits
```bash
python eval.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --adapter_path checkpoints/grpo_strict_seed42 \
  --run_name grpo_strict_seed42 \
  --batch_size 16
```

### 5. Regenerate README Charts
```bash
python scripts/generate_charts.py
```

---

## Repository Structure

```text
RLVR-GRPO-vs-SFT/
├── assets/                   # Generated 300-DPI benchmark & diagnostic charts
├── scripts/
│   └── generate_charts.py    # Reproduces all 4 README figures
├── prepare_data.py           # Creates 5k train / 500 ID / 500 unseen-OOD splits
├── rewards.py                # Strict (0/1) & decomposed partial-credit verifiers
├── train_sft.py              # LoRA SFT trainer
├── train_grpo.py             # LoRA GRPO trainer (cold-start & warm-start)
├── eval.py                   # Evaluates ID/OOD exact match & 4-bucket error taxonomy
└── README.md
```

---

## Practical Notes & Limitations

* **Single seed (`seed=42`) & sample size (`n=500` per split):** Standard error at ~81% accuracy is roughly `±1.7%`, so small `0.2–0.6%` differences between the three warm-start variants sit within single-split noise—the core signal is the overall saturation around ~82% rather than micro-differences between v1, v2, and v3.
* **Mixed-precision resume note:** Cold-Start v1 (`grpo_decomposed_seed42`) trained steps 0–250 in `fp16` on a T4 before resuming steps 250–500 in `bf16` on Colab Pro (stripping `scaler.pt`), while Cold-Start Strict ran end-to-end in `bf16` on an A100.
* **Compute efficiency:** All 8 runs used LoRA on `Qwen2.5-3B-Instruct` on single Google Colab GPUs (T4 / L4 / A100) with zero multi-GPU cluster overhead.
