import json
import re
from pathlib import Path
from collections import Counter
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "data" / "processed"

SELECTED_POOLS = {
    "behavior",
    "multiturn",
    "codemixed"
}


def clean_text(text):
    if not isinstance(text, str):
        return ""

    return re.sub(r"\s+", " ", text).strip()


def contains_kannada(text):
    return any("\u0c80" <= char <= "\u0cff" for char in text)


def validate_messages(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        return False

    previous_role = None

    for message in messages:
        role = message.get("role")
        content = clean_text(message.get("content", ""))

        if role not in {"user", "assistant"}:
            return False

        if not content:
            return False

        if role == previous_role:
            return False

        previous_role = role

    return (
        messages[0]["role"] == "user"
        and messages[-1]["role"] == "assistant"
    )


def process_split(dataset, split_name):
    processed = []
    seen = set()
    rejected = Counter()

    for example in dataset:

        meta = example["meta"]
        pool = meta["pool"]

        if pool not in SELECTED_POOLS:
            rejected["irrelevant_pool"] += 1
            continue

        messages = example["messages"]

        if not validate_messages(messages):
            rejected["invalid_messages"] += 1
            continue

        cleaned_messages = []

        for message in messages:
            cleaned_messages.append({
                "role": message["role"],
                "content": clean_text(message["content"])
            })

        combined_text = " ".join(
            message["content"] for message in cleaned_messages
        )

        if not contains_kannada(combined_text):
            rejected["no_kannada"] += 1
            continue

        if len(combined_text) > 6000:
            rejected["too_long"] += 1
            continue

        # Remove exact duplicates based on conversation content.
        key = json.dumps(
            cleaned_messages,
            ensure_ascii=False,
            sort_keys=True
        )

        if key in seen:
            rejected["duplicates"] += 1
            continue

        seen.add(key)

        processed.append({
            "messages": cleaned_messages,
            "meta": {
                "task_id": meta["task_id"],
                "pool": pool,
                "kind": meta["kind"],
                "base_id": meta["base_id"]
            }
        })

    output_file = OUTPUT_DIR / f"{split_name}.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for example in processed:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"\n{split_name.upper()} RESULTS")
    print("Accepted:", len(processed))
    print("Rejected:", dict(rejected))
    print("Saved:", output_file)

    return processed


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading/loading Kannada dataset...")

    train_dataset = load_dataset(
        "kumar2235/kannada-sft-instruction-pool",
        split="train"
    )

    validation_dataset = load_dataset(
        "kumar2235/kannada-sft-instruction-pool",
        split="validation"
    )

    train = process_split(train_dataset, "train")
    validation = process_split(validation_dataset, "validation")

    print("\nCATEGORY DISTRIBUTION")

    print("Train:", dict(Counter(
        x["meta"]["pool"] for x in train
    )))

    print("Validation:", dict(Counter(
        x["meta"]["pool"] for x in validation
    )))

    print("\nDATASET PREPROCESSING COMPLETE!")


if __name__ == "__main__":
    main()