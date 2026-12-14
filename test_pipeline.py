# test_pipeline.py
import json
from datasets import load_from_disk
from rewards import strict_exact_match_reward, decomposed_reward

SAMPLE_TOOLS = json.dumps([
    {
        "name": "get_weather",
        "parameters": {"city": {"type": "string"}, "unit": {"type": "string"}},
    },
    {
        "name": "get_time",
        "parameters": {"timezone": {"type": "string"}},
    },
])

SAMPLE_GT = json.dumps([
    {"name": "get_weather", "arguments": {"city": "Delhi", "unit": "celsius"}},
    {"name": "get_time", "arguments": {"timezone": "IST"}},
])

def test_zero_ood_leakage():
    ds = load_from_disk("./data/xlam_ood_splits")
    assert len(ds["train"]) > 0 and len(ds["id_test"]) > 0 and len(ds["ood_test"]) > 0

    train_tools = {
        t["name"]
        for row in ds["train"]
        for t in json.loads(row["tools_json"])
    }
    ood_answer_tools = {
        a["name"]
        for row in ds["ood_test"]
        for a in json.loads(row["answers_json"])
    }
    # Core research guarantee: zero overlap between training tools and OOD target tools
    assert train_tools.isdisjoint(ood_answer_tools), "Leakage detected between train and ood_test!"

def test_perfect_match_and_order_independence():
    # Swapped parallel call order + conversational format returned by TRL
    swapped = [
        [
            {
                "role": "assistant",
                "content": json.dumps([
                    {"name": "get_time", "arguments": {"timezone": "IST"}},
                    {"name": "get_weather", "arguments": {"unit": "celsius", "city": "Delhi"}},
                ]),
            }
        ]
    ]
    assert strict_exact_match_reward(swapped, [SAMPLE_GT]) == [1.0]
    assert decomposed_reward(swapped, [SAMPLE_TOOLS], [SAMPLE_GT]) == [1.0]

def test_strips_think_tags_and_fences():
    wrapped = [f"<think>Let me pick both tools.</think>\n```json\n{SAMPLE_GT}\n```"]
    assert strict_exact_match_reward(wrapped, [SAMPLE_GT]) == [1.0]
    assert decomposed_reward(wrapped, [SAMPLE_TOOLS], [SAMPLE_GT]) == [1.0]

def test_broken_json_scores_zero():
    bad = ['[{"name": "get_weather", "arguments": {"city": "Delhi"']
    assert strict_exact_match_reward(bad, [SAMPLE_GT]) == [0.0]
    assert decomposed_reward(bad, [SAMPLE_TOOLS], [SAMPLE_GT]) == [0.0]

def test_unknown_argument_key_gets_penalized():
    hallucinated_arg = [
        json.dumps([
            {"name": "get_weather", "arguments": {"city": "Delhi", "country": "India"}},
            {"name": "get_time", "arguments": {"timezone": "IST"}},
        ])
    ]
    assert strict_exact_match_reward(hallucinated_arg, [SAMPLE_GT]) == [0.0]
    # 0.15 (valid JSON) + 0.20 (valid names) + 0.25 (exact name set) - 0.10 (1 unknown key) = 0.50
    assert decomposed_reward(hallucinated_arg, [SAMPLE_TOOLS], [SAMPLE_GT]) == [0.5]