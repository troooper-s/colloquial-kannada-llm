from model_loader import load_kalike_model
from lora import apply_lora, print_trainable_parameters

print("Loading Kalike d16...")

model = load_kalike_model()

print("\nApplying LoRA adapters...")

model = apply_lora(
    model,
    rank=4,
    alpha=8,
    dropout=0.05
)

print_trainable_parameters(model)

print("\nChecking trainable parameters...")

for name, param in model.named_parameters():

    if param.requires_grad:
        print(name, param.shape)

print("\nLoRA integration test completed!")