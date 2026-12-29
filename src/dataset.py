"""FineWeb next-token batches. Loading is explicit and cached across steps."""

from functools import lru_cache

import torch

from tokenizer import DATA, fineweb

block_size = 128
batch_size = 8


@lru_cache(maxsize=1)
def load_data():
    tokenizer = fineweb()
    with DATA.open(encoding="utf-8") as lines:
        return torch.tensor([i for line in lines for i in tokenizer.encode(line)], dtype=torch.long)


def get_batch():
    data = load_data()
    starts = torch.randint(len(data) - block_size, (batch_size,))
    positions = starts[:, None] + torch.arange(block_size)
    return data[positions], data[positions + 1]


if __name__ == "__main__":
    x, y = get_batch()
    print("Total tokens:", len(load_data()))
    print("Input and target shapes:", x.shape, y.shape)
