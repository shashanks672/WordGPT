"""Run the same decoder as the playground from a terminal."""

import argparse

from inference import Engine, Settings
from tokenizer import ROOT


def main():
    checkpoint = ROOT / "wordgpt.pth"
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="The future of artificial intelligence")
    parser.add_argument("--checkpoint", default=checkpoint if checkpoint.exists() else None)
    parser.add_argument("--mode", choices=["greedy", "sample"], default="sample")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokens", type=int, default=20)
    args = parser.parse_args()
    if not (
        args.prompt.strip()
        and 0.1 <= args.temperature <= 2
        and 1 <= args.top_k <= 100
        and 0.05 <= args.top_p <= 1
        and 1 <= args.tokens <= 64
    ):
        parser.error(
            "Check prompt, temperature (0.1–2), top-k (1–100), top-p (0.05–1) and tokens (1–64)"
        )
    model = Engine(args.checkpoint)
    settings = Settings(args.mode, args.temperature, args.top_k, args.top_p, args.seed)
    print(model.name)
    print(model.generate(args.prompt, settings, args.tokens)["text"])


if __name__ == "__main__":
    main()
