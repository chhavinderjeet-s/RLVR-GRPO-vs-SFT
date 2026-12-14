import json
import random
from datasets import load_dataset, DatasetDict, Dataset

SEED = 42
OOD_tool_ratio = 0.15
TRAIN_SUBSET_SIZE = 5000
TEST_SUBSET_SIZE = 500


SYSTEM_PROMPT = (
    "You are a precise function-calling assistant. Given a user query and a list of "
    "available tools in JSON, respond ONLY with a JSON array of tool calls in the exact "
    'format: [{"name": "<tool_name>", "arguments": {<key>: <value>}}]. '
    "Do not include markdown fences or extra text."
)

def build_prompt(query: str, tools: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"User query: {query}\nAvailable tools: {tools}"},
    ]

def main():
    rng = random.Random(SEED)
    raw = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    raw = raw.shuffle(seed=SEED)

    # collect all unique tools names
    tools = set()
    parsed_rows = []
    for row in raw:
        try:
            tools_list = json.loads(row["tools"])
            answer_list = json.loads(row["answers"])
        except json.JSONDecodeError:
            continue
        if not tools_list or not answer_list:
            continue

        tool_names = {t["name"] for t in tools_list if "name" in t}
        answer_names = {a["name"] for a in answer_list if "name" in a}

        tools.update(tool_names)
        parsed_rows.append((row, tool_names, answer_names))

    # hold out 15% of the tools for OOD evaluation
    sorted_tools = sorted(tools)
    num_ood_tools = int(len(sorted_tools) * OOD_tool_ratio)
    ood_tools = set(rng.sample(sorted_tools, num_ood_tools))

    seen_pool, ood_pool = [], []
    for row, tool_names, answer_names in parsed_rows:
        has_ood_tool = bool(tool_names & ood_tools)
        all_answers_ood = answer_names.issubset(ood_tools)

        record= {
            "prompt": build_prompt(row["query"], row["tools"]),
            "tools_json": row["tools"],
            "answers_json": row["answers"],
            "completion": row["answers"],
        }
        if not has_ood_tool:
            seen_pool.append(record)
        if all_answers_ood:
            ood_pool.append(record)

    id_test = seen_pool[:TEST_SUBSET_SIZE]
    train_data = seen_pool[TEST_SUBSET_SIZE:TEST_SUBSET_SIZE + TRAIN_SUBSET_SIZE]
    ood_test = ood_pool[:TEST_SUBSET_SIZE]

    ds_dict = DatasetDict({
        "train": Dataset.from_list(train_data),
        "id_test": Dataset.from_list(id_test),
        "ood_test": Dataset.from_list(ood_test),
    })

    ds_dict.save_to_disk("./data/xlam_ood_splits")

    print(f"Total unique tools: {len(tools)} | Held-out OOD tools: {len(ood_tools)}")
    print(f"saved_splits: train={len(train_data)}, id_test={len(id_test)}, ood_test={len(ood_test)}")


if __name__ == "__main__":
    main()