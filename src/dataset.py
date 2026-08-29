import torch
from pathlib import Path

from tokenizer import encode


# ============================================================
# 1. Locate training data
# ============================================================

project_root = Path(__file__).resolve().parent.parent

train_path = project_root / "data" / "fineweb_20m.txt"

text = train_path.read_text(encoding="utf-8")


# ============================================================
# 2. Encode entire dataset
# ============================================================

data = encode(text)

print("Total token IDs:", len(data))


# ============================================================
# 3. Convert to PyTorch tensor
# ============================================================

data = torch.tensor(data, dtype=torch.long)


# ============================================================
# 4. Context and batch size
# ============================================================

block_size = 128
batch_size = 8


# ============================================================
# 5. Create a random batch
# ============================================================

def get_batch():

    starts = torch.randint(
        0,
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[start : start + block_size]
        for start in starts
    ])

    y = torch.stack([
        data[start + 1 : start + block_size + 1]
        for start in starts
    ])

    return x, y


# ============================================================
# 6. Test dataset
# ============================================================

if __name__ == "__main__":

    x, y = get_batch()

    print()
    print("Dataset test successful!")
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print()
    print("First input token IDs:")
    print(x[0][:20])

    print()
    print("First target token IDs:")
    print(y[0][:20])