import csv
import json
import torch
from pathlib import Path

from model_loader import load_kalike_model
from tokenizer import load_tokenizer


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "kalike_baseline_evaluation_20.csv"


def main():
    print("Loading Kalike...")
    model = load_kalike_model()

    tokenizer = load_tokenizer()

    with open(ROOT / "kalike_tokenizer" / "tokenizer_config.json",
              encoding="utf-8") as f:
        special = json.load(f)["special_tokens"]

    bos = special["<|bos|>"]
    user_start = special["<|user_start|>"]
    user_end = special["<|user_end|>"]
    assistant_start = special["<|assistant_start|>"]
    assistant_end = special["<|assistant_end|>"]

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        columns = list(rows[0].keys())

    print("\nRunning first 5 baseline tests...")

    for row in rows:
        prompt = row["kannada_prompt"]

        tokens = [
            bos,
            user_start,
            *tokenizer.encode(prompt),
            user_end,
            assistant_start
        ]

        generated = []

        print(f"\nTest {row['id']}: {prompt}")

        with torch.inference_mode():
            for token in model.generate(
                tokens=tokens,
                max_tokens=32,
                temperature=0,
                top_k=None
            ):
                if token == assistant_end:
                    break

                generated.append(token)

        response = tokenizer.decode(generated)

        row["baseline_model_response_kannada"] = response

        print("Kalike:", response)

        # Save after every prompt
        with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    print("\nAll tests completed!")
    print("Results saved to:", CSV_PATH)


if __name__ == "__main__":
    main()