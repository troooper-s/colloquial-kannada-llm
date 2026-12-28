import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from model_loader import load_kalike_model


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "encoded" / "train.pt"
VAL_PATH = ROOT / "data" / "encoded" / "validation.pt"

CHECKPOINT_DIR = ROOT / "checkpoints" / "kannada_sft"


def load_data(path):
    print(f"Loading dataset: {path}")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print(f"Loaded {len(data)} conversations")

    return data


def prepare_batch(examples, max_seq_len, device):
    """
    Converts conversations into input and target tensors.

    Input:
        Conversation tokens except the final token.

    Target:
        Next-token prediction targets.

    User tokens:
        Ignored in loss calculation.

    Assistant tokens:
        Used for loss calculation.
    """

    batch_size = len(examples)

    inputs = torch.full(
        (batch_size, max_seq_len),
        fill_value=0,
        dtype=torch.long
    )

    targets = torch.full(
        (batch_size, max_seq_len),
        fill_value=-100,
        dtype=torch.long
    )

    for i, example in enumerate(examples):

        ids = example["ids"]
        mask = example["mask"]

        # Need at least two tokens for next-token prediction
        if len(ids) < 2:
            continue

        # Limit sequence length
        ids = ids[:max_seq_len + 1]
        mask = mask[:max_seq_len + 1]

        # Input tokens
        x = ids[:-1]

        # Next-token targets
        y = ids[1:]

        # Corresponding assistant loss mask
        target_mask = mask[1:]

        length = min(len(x), max_seq_len)

        inputs[i, :length] = torch.tensor(
            x[:length],
            dtype=torch.long
        )

        target_tensor = torch.tensor(
            y[:length],
            dtype=torch.long
        )

        mask_tensor = torch.tensor(
            target_mask[:length],
            dtype=torch.bool
        )

        # Ignore user-side and padding targets
        target_tensor[~mask_tensor] = -100

        targets[i, :length] = target_tensor

    return inputs.to(device), targets.to(device)


def calculate_loss(logits, targets):

    vocab_size = logits.size(-1)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=-100
    )

    return loss


def evaluate(model, validation_data, max_seq_len, device):

    model.eval()

    total_loss = 0
    valid_batches = 0

    # Small validation sample to control memory
    sample_count = min(20, len(validation_data))

    with torch.no_grad():

        for i in range(sample_count):

            examples = [validation_data[i]]

            inputs, targets = prepare_batch(
                examples,
                max_seq_len,
                device
            )

            logits = model(inputs)

            loss = calculate_loss(
                logits,
                targets
            )

            total_loss += loss.item()
            valid_batches += 1

            del inputs, targets, logits

    model.train()

    if valid_batches == 0:
        return float("nan")

    return total_loss / valid_batches


def save_checkpoint(model, optimizer, step, loss):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = CHECKPOINT_DIR / f"step_{step}.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "loss": loss
        },
        checkpoint_path
    )

    print(f"Checkpoint saved: {checkpoint_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=128
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--eval_every",
        type=int,
        default=5
    )

    parser.add_argument(
        "--save_every",
        type=int,
        default=5
    )

    parser.add_argument(
        "--test_only",
        action="store_true"
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    device = torch.device("cpu")

    print("\nDevice:", device)
    print("Training steps:", args.steps)
    print("Batch size:", args.batch_size)
    print("Maximum sequence length:", args.max_seq_len)

    print("\nLoading datasets...")

    train_data = load_data(TRAIN_PATH)
    validation_data = load_data(VAL_PATH)

    print("\nLoading pretrained Kalike model...")

    model = load_kalike_model()

    model.to(device)

    model.train()

    print("\nModel loaded successfully!")

    if args.test_only:

        print("\nRunning forward-pass test...")

        inputs, targets = prepare_batch(
            [train_data[0]],
            args.max_seq_len,
            device
        )

        with torch.no_grad():

            logits = model(inputs)

            loss = calculate_loss(
                logits,
                targets
            )

        print("Input shape:", inputs.shape)
        print("Output shape:", logits.shape)
        print("Initial loss:", loss.item())

        print("\nForward-pass test completed!")

        return

    print("\nInitializing optimizer...")

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate
    )

    print("\nStarting training...")

    start_time = time.time()

    for step in range(1, args.steps + 1):

        optimizer.zero_grad()

        batch_start = ((step - 1) * args.batch_size) % len(train_data)

        batch_examples = train_data[
            batch_start:batch_start + args.batch_size
        ]

        inputs, targets = prepare_batch(
            batch_examples,
            args.max_seq_len,
            device
        )

        logits = model(inputs)

        loss = calculate_loss(
            logits,
            targets
        )

        print(f"\nStep {step}")
        print("Training loss:", loss.item())

        loss.backward()

        optimizer.step()

        del inputs, targets, logits

        if step % args.eval_every == 0:

            val_loss = evaluate(
                model,
                validation_data,
                args.max_seq_len,
                device
            )

            print("Validation loss:", val_loss)

        if step % args.save_every == 0:

            save_checkpoint(
                model,
                optimizer,
                step,
                loss.item()
            )

        elapsed = time.time() - start_time

        print(f"Elapsed time: {elapsed:.2f} seconds")

    print("\nTraining completed!")


if __name__ == "__main__":
    main()