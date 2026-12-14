import json
import re
from typing import Any

def _extract_text(completion: Any) -> str:
    """Extracts assistant text and strips optional <think>...</think> blocks."""
    if isinstance(completion, list) and completion:
        text = completion[-1].get("content", "")
    else:
        text = str(completion)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()

def _parse_calls(text:str)-> list[dict]:
    """ strips accidental markdown fences and validates basic cell structure."""
    if text.startswith("```json"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:]).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, list):
        return None

    for item in parsed:
        if not isinstance(item, dict) or "name" not in item or "arguments" not in item:
            return None
        if not isinstance(item["arguments"], dict):
            return None

    return parsed

def _canonicalize(calls: list[dict]) -> list[str]:
    """ Ordere-independent canonical representation for exact-match comparison."""
    return sorted(
        json.dumps({"name": c["name"], "arguments": c["arguments"]}, sort_keys=True)
        for c in calls
    )

def strict_exact_match_reward(completion,anser_json,**kwargs) -> list[float]:
    rewards = []
    for comp,gt_str in zip(completion, anser_json):
        pred = _parse_calls(_extract_text(comp))
        gt =json.loads(gt_str)
        if pred is not None and gt is not None and _canonicalize(pred) == _canonicalize(gt):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards

def decomposed_reward(completion, tools_json, anser_json,**kwargs) -> list[float]:
    rewards=[]
    for comp, tools_str, gt_str in zip(completion, tools_json, anser_json):
        pred = _parse_calls(_extract_text(comp))
        if pred is None:
            rewards.append(0.0)
            continue
        tools_by_name = {t["name"]: t.get("parameters", {}) for t in json.loads(tools_str)}
        gt = json.loads(gt_str)

        score = 0.15

        valid_names = all(c["name"] in tools_by_name for c in pred)
        if pred and valid_names:
            score += 0.20

        pred_names = sorted(c["name"] for c in pred)
        gt_names = sorted(c["name"] for c in gt)
        if pred_names == gt_names:
            score += 0.25

        if _canonicalize(pred) == _canonicalize(gt):
            score += 0.40
        else:
            extra_calls = max(0, len(pred) - len(gt))
            unknown_keys = sum(
                1 for c in pred if c["name"] in tools_by_name 
                for k in c["arguments"] if k not in tools_by_name[c["name"]]
            )
            score -= 0.10 * (extra_calls + unknown_keys)

        rewards.append(max(0.0, round(score, 3)))

    return rewards