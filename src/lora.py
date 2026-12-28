import torch
import torch.nn as nn
import math


class LoRALinear(nn.Module):

    def __init__(self, original_layer, rank=4, alpha=8, dropout=0.05):

        super().__init__()

        self.original_layer = original_layer

        # Freeze pretrained weights
        for param in self.original_layer.parameters():
            param.requires_grad = False

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        self.rank = rank
        self.scaling = alpha / rank

        # LoRA matrices
        self.lora_A = nn.Linear(
            in_features,
            rank,
            bias=False
        )

        self.lora_B = nn.Linear(
            rank,
            out_features,
            bias=False
        )

        self.dropout = nn.Dropout(dropout)

        # Initialization
        nn.init.kaiming_uniform_(
            self.lora_A.weight,
            a=math.sqrt(5)
        )

        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):

        original_output = self.original_layer(x)

        lora_output = self.lora_B(
            self.lora_A(
                self.dropout(x)
            )
        )

        return original_output + self.scaling * lora_output


def apply_lora(model, rank=4, alpha=8, dropout=0.05):

    target_names = {
        "c_q",
        "c_k",
        "c_v",
        "c_proj",
        "c_fc"
    }

    # Freeze the entire original model
    for param in model.parameters():
        param.requires_grad = False

    replacements = []

    for name, module in model.named_modules():

        if (
            isinstance(module, nn.Linear)
            and name.split(".")[-1] in target_names
            and name.startswith("transformer.h.")
        ):

            replacements.append((name, module))

    for name, module in replacements:

        parent_name, child_name = name.rsplit(".", 1)

        parent = model.get_submodule(parent_name)

        setattr(
            parent,
            child_name,
            LoRALinear(
                module,
                rank=rank,
                alpha=alpha,
                dropout=dropout
            )
        )

    return model


def print_trainable_parameters(model):

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nPARAMETER SUMMARY")
    print("-----------------")

    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    print(
        f"Trainable percentage: "
        f"{100 * trainable / total:.4f}%"
    )