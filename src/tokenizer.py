import json
import tiktoken
from pathlib import Path
from tiktoken.load import load_tiktoken_bpe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = PROJECT_ROOT / "kalike_tokenizer"


def load_tokenizer():
    with open(TOKENIZER_DIR / "tokenizer_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    encoding = tiktoken.Encoding(
        name="kalike",
        pat_str=config["pattern"],
        mergeable_ranks=load_tiktoken_bpe(
            str(TOKENIZER_DIR / "tokenizer.tiktoken")
        ),
        special_tokens=config["special_tokens"]
    )

    return encoding


if __name__ == "__main__":
    tokenizer = load_tokenizer()

    text = "ನೀನು ಹೇಗಿದ್ದೀಯ?"
    tokens = tokenizer.encode(text)

    print("Input:", text)
    print("Token IDs:", tokens)
    print("Decoded:", tokenizer.decode(tokens))