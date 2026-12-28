import json
import tiktoken
from tiktoken.load import load_tiktoken_bpe

# Load tokenizer configuration
with open("tokenizer_config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

# Initialize Kalike tokenizer
enc = tiktoken.Encoding(
    name="kalike",
    pat_str=cfg["pattern"],
    mergeable_ranks=load_tiktoken_bpe("tokenizer.tiktoken"),
    special_tokens=cfg["special_tokens"]
)

# Test Kannada sentence
sentence = "ನೀನು ಹೇಗಿದ್ದೀಯ?"

# Convert text into token IDs
tokens = enc.encode(sentence)

print("Original sentence:", sentence)
print("Token IDs:", tokens)
print("Number of tokens:", len(tokens))

# Convert token IDs back into text
decoded = enc.decode(tokens)
print("Decoded sentence:", decoded)