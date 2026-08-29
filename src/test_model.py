import torch

from dataset import get_batch
from model import WordGPT


# ============================================================
# 1. Load one batch
# ============================================================

x, y = get_batch()

print("Input shape:", x.shape)
print("Target shape:", y.shape)


# ============================================================
# 2. Create model
# ============================================================

model = WordGPT()

print("Model created successfully!")


# ============================================================
# 3. Forward pass
# ============================================================

logits, loss = model(x, y)


# ============================================================
# 4. Check outputs
# ============================================================

print("Logits shape:", logits.shape)
print("Loss:", loss.item())