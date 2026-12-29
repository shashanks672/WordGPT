"""Train a pocket WordGPT on original synthetic scenes and export it for offline use."""

import argparse
import base64
import json
import math
import random
from dataclasses import asdict

import torch
from torch.nn.utils.rnn import pad_sequence

from model import Config, WordGPT
from tokenizer import PAD_ID, ROOT, Tokenizer

BUNDLE = ROOT / "web" / "weights.js"
PREFIX = "const WORDGPT_WEIGHTS = "


def scenes():
    # Each row pairs related subjects and actions. Vary the setting and ending
    # independently so a single prefix can have several plausible continuations.
    groups = [
        (
            ["The stars", "A thousand stars", "The lights", "Tiny lights"],
            ["above the ocean", "in the night sky", "beyond the mountains", "over the valley"],
            [
                "shine like silver",
                "glow in the dark",
                "fade into the distance",
                "dance across the sky",
                "flicker like candles",
                "sparkle in the moonlight",
            ],
        ),
        (
            ["The ocean", "The water", "The river", "The lake"],
            ["at dawn", "under the moon", "in the distance", "below the cliffs"],
            [
                "turns to gold",
                "reflects the sky",
                "glows like glass",
                "hides a secret",
                "catches the light",
                "shimmers in the sun",
            ],
        ),
        (
            ["The moon", "The sun", "A bright star", "A silver cloud"],
            ["above the trees", "on the horizon", "over the city", "above the ocean"],
            [
                "rises slowly",
                "casts a shadow",
                "lights up the water",
                "appears again",
                "disappears behind the clouds",
                "paints the sky",
            ],
        ),
        (
            ["The wind", "The rain", "A cool breeze", "The first light"],
            ["in the forest", "on the mountain", "at sunrise", "in the morning"],
            [
                "moves through the trees",
                "wakes the birds",
                "touches the ground",
                "travels across the field",
                "fills the valley",
                "reaches the village",
            ],
        ),
        (
            ["A small robot", "The explorer", "A young scientist", "A little fox"],
            [
                "in the old forest",
                "near the river",
                "on a distant planet",
                "at the edge of the city",
            ],
            [
                "finds a hidden path",
                "looks up at the stars",
                "follows a strange sound",
                "discovers a new world",
                "waits for the sun",
                "sees a flash of light",
            ],
        ),
        (
            ["The future", "The story", "A new era", "The next chapter"],
            ["of artificial intelligence", "of science", "of space travel", "of technology"],
            [
                "begins with a question",
                "is still a mystery",
                "starts with an idea",
                "depends on us",
                "is full of surprises",
                "unfolds before our eyes",
            ],
        ),
    ]
    endings = [
        "as the world falls silent",
        "while the clouds drift by",
        "as the sky changes color",
        "and everything seems possible",
        "for a moment",
        "before the day begins",
        "as night falls",
        "once again",
        "just before dawn",
        "in the quiet air",
    ]
    tails = [
        "A bird flies across the valley.",
        "The air is still.",
        "A new day begins.",
        "For a moment everything is quiet.",
        "Far away a bell rings.",
        "Something moves in the distance.",
        "The sky turns blue.",
        "There is a sound of water.",
        "The world seems different now.",
        "Another light appears on the horizon.",
    ]
    rng = random.Random(42)
    rows = []
    for subjects, settings, actions in groups:
        for subject in subjects:
            for setting in settings:
                for action in actions:
                    for ending in rng.sample(endings, 6):
                        rows.append(f"{subject} {setting} {action} {ending}. {rng.choice(tails)}")
    rng.shuffle(rows)
    return rows[320:], rows[:320]


def batch(rows, tok, context):
    ids = [torch.tensor(tok.encode(row)) for row in rows]
    data = pad_sequence(ids, batch_first=True, padding_value=PAD_ID)
    if data.size(1) > context + 1:
        raise ValueError("A scene exceeds the context window")
    return data[:, :-1], data[:, 1:]


def pack(model, tok):
    tensors = {}
    for key, value in model.named_parameters():
        scale = max(value.detach().abs().max().item() / 127, 1e-10)
        quantized = (value.detach() / scale).round().to(torch.int8).flatten()
        raw = bytes(i % 256 for i in quantized.tolist())
        tensors[key] = [scale, base64.b64encode(raw).decode("ascii")]
    return {"config": asdict(model.cfg), "vocab": tok.vocab, "tensors": tensors}


def unpack(bundle):
    model = WordGPT(Config(**bundle["config"]))
    with torch.no_grad():
        for key, param in model.named_parameters():
            scale, encoded = bundle["tensors"][key]
            raw = bytearray(base64.b64decode(encoded, validate=True))
            param.copy_(torch.frombuffer(raw, dtype=torch.int8).view_as(param) * scale)
    return model.eval(), Tokenizer(bundle["vocab"])


def load_demo():
    data = BUNDLE.read_text(encoding="utf-8").strip()
    return unpack(json.loads(data.removeprefix(PREFIX).removesuffix(";")))


@torch.inference_mode()
def evaluate(model, val):
    model.eval()
    x, y = val
    total = correct = 0
    loss_sum = 0.0
    for inputs, targets in zip(x.split(32), y.split(32)):
        logits, loss = model(inputs, targets)
        valid = targets != PAD_ID
        n = valid.sum().item()
        loss_sum += loss.item() * n
        correct += ((logits.argmax(-1) == targets) & valid).sum().item()
        total += n
    loss = loss_sum / total
    return {
        "targets": total,
        "loss": round(loss, 4),
        "perplexity": round(math.exp(loss), 3),
        "top1": round(correct / total, 4),
    }


def train(steps):
    torch.manual_seed(42)
    train_rows, val_rows = scenes()
    tok = Tokenizer.build(train_rows)
    cfg = Config(vocab=len(tok.vocab), context=32, width=32, heads=4, layers=2, dropout=0.05)
    model = WordGPT(cfg)
    x, y = batch(train_rows, tok, cfg.context)
    val = batch(val_rows, tok, cfg.context)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.00035)
    print(len(train_rows), "training scenes,", len(val_rows), "validation scenes,", cfg)
    for step in range(steps):
        indices = torch.randint(len(x), (32,))
        _, loss = model(x[indices], y[indices])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        scheduler.step()
        if step % 250 == 0:
            print(step, loss.item(), flush=True)
    print("Before quantization", evaluate(model, val))
    bundle = pack(model, tok)
    BUNDLE.write_text(PREFIX + json.dumps(bundle, separators=(",", ":")) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Replace web/weights.js")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.train:
        train(2000)
    net, tokenizer = load_demo()
    print("Parameters", sum(p.numel() for p in net.parameters()))
    print("Bundled model", evaluate(net, batch(scenes()[1], tokenizer, net.cfg.context)))
