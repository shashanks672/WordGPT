"""Train the full WordGPT configuration and save a self-contained checkpoint."""

from dataclasses import asdict

import torch

from dataset import get_batch
from model import Config, WordGPT
from tokenizer import ROOT, fineweb


def train(steps=5000):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = fineweb()
    cfg = Config(vocab=len(tokenizer.vocab))
    model = WordGPT(cfg).to(device)
    print(f"Training on {device} with {sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for step in range(steps):
        x, y = get_batch()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x.to(device), y.to(device))
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"Step {step:4d} | Loss {loss.item():.4f}")

    path = ROOT / "wordgpt.pth"
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(cfg), "vocab": tokenizer.vocab}, path
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    train()
