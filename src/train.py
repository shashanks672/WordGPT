import torch

from dataset import get_batch
from model import WordGPT


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 8
BLOCK_SIZE = 128

LEARNING_RATE = 3e-4
MAX_STEPS = 5000

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ============================================================
# Create Model
# ============================================================

model = WordGPT().to(DEVICE)

print("=" * 60)
print("WordGPT Training")
print("=" * 60)

print(f"Device: {DEVICE}")

num_parameters = sum(
    p.numel() for p in model.parameters()
)

print(f"Parameters: {num_parameters:,}")


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# Training
# ============================================================

model.train()

for step in range(MAX_STEPS):

    # Get random training batch
    x, y = get_batch()

    x = x.to(DEVICE)
    y = y.to(DEVICE)

    # Forward pass + loss
    logits, loss = model(x, y)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    # Print progress
    if step % 10 == 0:
        print(
            f"Step {step:4d} | "
            f"Loss: {loss.item():.4f}"
        )


# ============================================================
# Save Model
# ============================================================

torch.save(
    model.state_dict(),
    "wordgpt.pth"
)

print("=" * 60)
print("Training test complete!")
print("Model saved to wordgpt.pth")
print("=" * 60)