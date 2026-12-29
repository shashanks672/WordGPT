"""Stateless inference shared by the command line and FastAPI."""

import re
from dataclasses import dataclass
from pathlib import Path

import torch

from demo import load_demo
from model import Config, WordGPT
from tokenizer import Tokenizer, fineweb, tokenize


@dataclass(frozen=True)
class Settings:
    mode: str = "sample"
    temperature: float = 0.85
    top_k: int = 20
    top_p: float = 0.9
    seed: int = 42


def uniform(seed, step):
    """One reproducible draw per position, also implemented in web/engine.js."""
    value = (seed + (step + 1) * 0x9E3779B9) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x21F0AAAD) & 0xFFFFFFFF
    value = ((value ^ (value >> 15)) * 0x735A2D97) & 0xFFFFFFFF
    return (value ^ (value >> 15)) / 2**32


def distribution(logits, settings):
    """Rank real words, excluding UNK and PAD, then apply top-k and nucleus cuts."""
    scores = logits[2:]
    count = min(settings.top_k, len(scores))
    values, ids = scores.topk(count)
    ids = ids + 2
    if settings.mode == "greedy":
        return [(int(ids[0]), 1.0)]
    probs = (values.double() / settings.temperature).softmax(-1)
    # Include the first word that reaches the target cumulative mass.
    keep = (probs.cumsum(-1) - probs) < settings.top_p
    probs = probs[keep]
    return list(zip(ids[keep].tolist(), (probs / probs.sum()).tolist()))


def sample(ranked, draw):
    for token, prob in ranked:
        draw -= prob
        if draw < 0:
            return token
    return ranked[-1][0]


def join(prompt, words):
    return prompt.rstrip() + "".join(
        ("" if re.fullmatch(r"[.,!?;:%)]", word) else " ") + word for word in words
    )


class Engine:
    def __init__(self, checkpoint=None):
        if checkpoint:
            data = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
            if "state_dict" in data:
                self.tok = Tokenizer(data["vocab"])
                self.model = WordGPT(Config(**data["config"]))
                self.model.load_state_dict(data["state_dict"])
            else:
                # The first FineWeb run saved only weights. Rebuild its sorted
                # vocabulary from the exact corpus included in the repository.
                self.tok = fineweb()
                self.model = WordGPT()
                self.model.load_state_dict(data)
            self.name = "WordGPT"
        else:
            self.model, self.tok = load_demo()
            self.name = "WordGPT Mini"
        self.model.eval()
        self.cfg = self.model.cfg
        if len(self.tok.vocab) != self.cfg.vocab:
            raise ValueError("Checkpoint and tokenizer vocabulary sizes do not match")

    def info(self):
        return {
            "name": self.name,
            "params": sum(p.numel() for p in self.model.parameters()),
            "context": self.cfg.context,
            "vocab": self.cfg.vocab,
            "heads": self.cfg.heads,
            "layers": self.cfg.layers,
            "width": self.cfg.width,
        }

    @torch.inference_mode()
    def step(self, prompt, generated, settings, inspect=True):
        words = tokenize(prompt)
        if not words:
            raise ValueError("Enter at least one word or punctuation mark.")
        if any(i < 2 or i >= self.cfg.vocab for i in generated):
            raise ValueError("Invalid continuation token ID.")
        ids = [self.tok.stoi.get(word, 0) for word in words] + generated
        inputs = torch.tensor([ids[-self.cfg.context :]])
        attention = [] if inspect else None
        logits, _ = self.model(inputs, last_only=True, collect=attention)
        ranked = distribution(logits[0, -1], settings)
        chosen = sample(ranked, uniform(settings.seed, len(generated)))
        result = {"id": chosen, "word": self.tok.vocab[chosen]}
        if inspect:
            labels = words + [self.tok.vocab[i] for i in generated]
            result.update(
                total=len(ids),
                unknown=ids.count(0),
                tokens=[
                    {"id": i, "word": w}
                    for i, w in zip(ids[-self.cfg.context :], labels[-self.cfg.context :])
                ],
                choices=[
                    {"id": i, "word": self.tok.vocab[i], "probability": p} for i, p in ranked[:6]
                ],
                attention=attention[-1][0].mean(0)[-16:, -16:].tolist(),
            )
        return result

    def generate(self, prompt, settings, limit=20):
        ids = []
        for _ in range(limit):
            result = self.step(prompt, ids, settings, inspect=False)
            ids.append(result["id"])
        return {"text": join(prompt, [self.tok.vocab[i] for i in ids]), "ids": ids}
