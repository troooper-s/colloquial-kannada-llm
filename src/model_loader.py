import sys
import json
import torch
from pathlib import Path
from safetensors.torch import load_file

# Locate Nanochat source
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NANOCHAT_PATH = PROJECT_ROOT / "nanochat"

sys.path.insert(0, str(NANOCHAT_PATH))

from nanochat.gpt import GPT, GPTConfig


def load_kalike_model():
    model_dir = PROJECT_ROOT / "kalike_model"

    checkpoint_path = model_dir / "model.safetensors"
    metadata_path = model_dir / "meta_000136.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    config = GPTConfig(**metadata["model_config"])

    print("Creating Kalike d16 architecture...")
    print(f"Layers: {config.n_layer}")
    print(f"Embedding size: {config.n_embd}")
    print(f"Vocabulary: {config.vocab_size}")

    model = GPT(config)

    print("Loading checkpoint weights...")

    state_dict = load_file(str(checkpoint_path), device="cpu")

    result = model.load_state_dict(state_dict, strict=False)

    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    model.eval()

    print("Kalike model loaded successfully!")

    return model


if __name__ == "__main__":
    model = load_kalike_model()
    print("Total parameters:", sum(p.numel() for p in model.parameters()))