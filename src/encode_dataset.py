import sys
import json
from pathlib import Path
from collections import Counter

import torch

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "nanochat"))

#from nanochat.tokenizer import RustBPETokenizer
from tokenizer import load_tokenizer


INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "encoded"

MAX_TOKENS = 2048

class KalikeTokenizerAdapter:

    def __init__(self, encoding):
        self.enc = encoding

    def get_vocab_size(self):
        return self.enc.n_vocab

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def encode_special(self, text):
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.encode_special("<|bos|>")

    def render_conversation(self, conversation, max_tokens=2048):
        # Reuse Nanochat's original conversation rendering logic.
        from copy import deepcopy

        ids, mask = [], []

        def add_tokens(token_ids, mask_val):
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            ids.extend(token_ids)
            mask.extend([mask_val] * len(token_ids))

        messages = deepcopy(conversation["messages"])

        special = {
            token: self.encode_special(token)
            for token in [
                "<|bos|>", "<|user_start|>", "<|user_end|>",
                "<|assistant_start|>", "<|assistant_end|>"
            ]
        }

        add_tokens(special["<|bos|>"], 0)

        for i, message in enumerate(messages):
            expected = "user" if i % 2 == 0 else "assistant"

            if message["role"] != expected:
                raise ValueError("Invalid conversation role order")

            if expected == "user":
                add_tokens(special["<|user_start|>"], 0)
                add_tokens(self.encode(message["content"]), 0)
                add_tokens(special["<|user_end|>"], 0)

            else:
                add_tokens(special["<|assistant_start|>"], 0)
                add_tokens(self.encode(message["content"]), 1)
                add_tokens(special["<|assistant_end|>"], 1)

        return ids[:max_tokens], mask[:max_tokens]


def load_nanochat_tokenizer():
    return KalikeTokenizerAdapter(load_tokenizer())



def encode_file(tokenizer, input_path, output_path):

    total = 0
    accepted = 0
    rejected = Counter()

    encoded_data = []

    with open(input_path, "r", encoding="utf-8") as f:

        for line in f:

            total += 1
            example = json.loads(line)

            try:
                ids, mask = tokenizer.render_conversation(
                    {"messages": example["messages"]},
                    max_tokens=MAX_TOKENS
                )

                if not ids:
                    rejected["empty"] += 1
                    continue

                if not any(mask):
                    rejected["no_assistant_tokens"] += 1
                    continue

                encoded_data.append({
                    "ids": ids,
                    "mask": mask
                })

                accepted += 1

            except Exception as e:
                rejected[str(type(e).__name__)] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(encoded_data, output_path)

    print(f"\nFile: {input_path.name}")
    print("Total:", total)
    print("Accepted:", accepted)
    print("Rejected:", dict(rejected))
    print("Saved:", output_path)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Kalike tokenizer...")

    tokenizer = load_nanochat_tokenizer()

    print("Vocabulary size:", tokenizer.get_vocab_size())

    encode_file(
        tokenizer,
        INPUT_DIR / "train.jsonl",
        OUTPUT_DIR / "train.pt"
    )

    encode_file(
        tokenizer,
        INPUT_DIR / "validation.jsonl",
        OUTPUT_DIR / "validation.pt"
    )

    print("\nTOKENIZATION COMPLETE!")


if __name__ == "__main__":
    main()