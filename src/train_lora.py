import argparse
import random
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.optim import AdamW

from model_loader import load_kalike_model
from lora import apply_lora, print_trainable_parameters


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "encoded" / "train.pt"
VAL_PATH = ROOT / "data" / "encoded" / "validation.pt"

OUTPUT_DIR = ROOT / "lora_checkpoints"


def load_data(path):
    print(f"Loading {path.name}...")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print(f"Loaded {len(data)} examples")
    return data


def prepare_batch(examples, max_seq_len, device):

    batch_ids = []
    batch_masks = []

    for example in examples:

        ids = example["ids"][:max_seq_len]
        mask = example["mask"][:max_seq_len]

        padding = max_seq_len - len(ids)

        ids = ids + [0] * padding
        mask = mask + [0] * padding

        batch_ids.append(ids)
        batch_masks.append(mask)

    ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
    masks = torch.tensor(batch_masks, dtype=torch.long, device=device)
    
    inputs = ids[:, :-1].clone()
    targets = ids[:, 1:].clone()

    target_mask = masks[:, 1:]

    targets[target_mask == 0] = -100

    
    return inputs, targets


def calculate_loss(model, examples, max_seq_len, device):

    inputs, targets = prepare_batch(
        examples,
        max_seq_len,
        device
    )

    logits = model(inputs)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100
    )

    return loss


def save_adapters(model, step):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    adapter_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    save_path = OUTPUT_DIR / f"lora_step_{step}.pt"

    torch.save(adapter_state, save_path)

    print(f"LoRA adapters saved: {save_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--test_only", action="store_true")

    args = parser.parse_args()

    device = torch.device("cpu")

    print("Device:", device)
    print("Training steps:", args.steps)
    print("Maximum sequence length:", args.max_seq_len)

    # Load datasets
    train_data = load_data(TRAIN_PATH)
    val_data = load_data(VAL_PATH)

    # Load pretrained Kalike
    print("\nLoading pretrained Kalike d16...")

    model = load_kalike_model()

    # Apply LoRA
    print("\nApplying LoRA...")

    model = apply_lora(
        model,
        rank=4,
        alpha=8,
        dropout=0.05
    )

    model.to(device)

    print_trainable_parameters(model)

    # Only train LoRA parameters
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=args.learning_rate
    )

    # Forward-pass test
    print("\nTesting LoRA training pipeline...")

    model.eval()

    test_loss = calculate_loss(
        model,
        train_data[:1],
        args.max_seq_len,
        device
    )

    print("Initial loss:", test_loss.item())

    if args.test_only:
        print("\nPipeline test completed.")
        print("No training was performed.")
        return

    # Training
    print("\nStarting LoRA fine-tuning...")

    model.train()

    for step in range(1, args.steps + 1):

        example = random.choice(train_data)

        optimizer.zero_grad(set_to_none=True)

        loss = calculate_loss(
            model,
            [example],
            args.max_seq_len,
            device
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0
        )

        optimizer.step()

        if step % 5 == 0:
            print(
                f"Step {step}/{args.steps} | "
                f"Loss: {loss.item():.4f}"
            )

        if step % args.save_every == 0:
            save_adapters(model, step)

    save_adapters(model, args.steps)

    print("\nLoRA fine-tuning completed!")


if __name__ == "__main__":
    main()