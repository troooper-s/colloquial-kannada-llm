import json
import torch
from pathlib import Path

from model_loader import load_kalike_model
from tokenizer import load_tokenizer


def main():
    print("Loading Kalike d16...")
    model = load_kalike_model()

    print("Loading tokenizer...")
    tokenizer = load_tokenizer()

    # Load special token IDs
    project_root = Path(__file__).resolve().parent.parent

    with open(project_root / "kalike_tokenizer" / "tokenizer_config.json",
              "r", encoding="utf-8") as f:
        config = json.load(f)

    special = config["special_tokens"]

    bos = special["<|bos|>"]
    user_start = special["<|user_start|>"]
    user_end = special["<|user_end|>"]
    assistant_start = special["<|assistant_start|>"]
    assistant_end = special["<|assistant_end|>"]

    print("\nKalike Kannada Chatbot")
    print("Type 'exit' to quit.")

    while True:
        prompt = input("\nYou: ").strip()

        if prompt.lower() == "exit":
            break

        if not prompt:
            continue

        # Format conversation exactly like Nanochat
        tokens = [
            bos,
            user_start,
            *tokenizer.encode(prompt),
            user_end,
            assistant_start
        ]

        print("\nKalike: ", end="", flush=True)

        generated_tokens = []

        with torch.inference_mode():
            for token in model.generate(
                tokens=tokens,
                max_tokens=32,
                temperature=0,
                top_k=None
            ):
                if token == assistant_end:
                    break

                generated_tokens.append(token)

        response = tokenizer.decode(generated_tokens)
        print(response)


if __name__ == "__main__":
    main()