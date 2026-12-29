"""CPU tests for training, decoding, the API and cross-runtime equivalence."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from api import app
from demo import batch, evaluate, scenes
from inference import Engine, Settings, distribution
from model import Config, WordGPT
from tokenizer import Tokenizer

PROMPT = "The stars above the ocean"
OPTIONS = Settings(seed=7)


class ModelTests(unittest.TestCase):
    def test_tokenizer(self):
        tok = Tokenizer.build(["Hello, world!", "Hello, friend!"])
        self.assertEqual(tok.vocab, ["<UNK>", "<PAD>", "!", ",", "Hello"])
        self.assertEqual(tok.encode("Hello, hello!"), [4, 3, 0, 2])

    def test_causality_and_last_position(self):
        net = WordGPT(Config(vocab=10, width=8, layers=2, context=4, heads=2)).eval()
        self.assertIs(net.token_embedding.weight, net.lm_head.weight)
        x = torch.tensor([[2, 3, 4, 5]])
        y = torch.tensor([[2, 3, 8, 9]])
        a, _ = net(x)
        b, _ = net(y)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        last, _ = net(x, last_only=True)
        torch.testing.assert_close(a[:, -1:], last)
        with self.assertRaises(ValueError):
            net(torch.cat([x, y], dim=1))

    def test_training_gradients_and_padding(self):
        net = WordGPT(Config(vocab=10, width=8, layers=1, context=4, heads=2))
        x = torch.tensor([[2, 3, 4, 1]])
        logits, loss = net(x, torch.tensor([[3, 4, 1, 1]]))
        torch.testing.assert_close(
            loss, torch.nn.functional.cross_entropy(logits[0, :2], torch.tensor([3, 4]))
        )
        loss.backward()
        self.assertTrue(torch.isfinite(net.token_embedding.weight.grad).all())

    def test_sampling_filters(self):
        # Special tokens cannot be emitted, even if they have the largest logits.
        raw = torch.tensor([99.0, 88.0, 4.0, 3.0, 2.0, 1.0])
        self.assertEqual(distribution(raw, Settings(mode="greedy")), [(2, 1.0)])
        self.assertEqual(distribution(raw, Settings(top_k=1)), [(2, 1.0)])
        ranked = distribution(raw, Settings(temperature=1.0, top_p=0.75))
        self.assertEqual([i for i, _ in ranked], [2, 3])
        self.assertAlmostEqual(sum(p for _, p in ranked), 1.0)

    def test_checkpoint_roundtrip(self):
        source = Engine()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            torch.save(
                {
                    "state_dict": source.model.state_dict(),
                    "config": asdict(source.cfg),
                    "vocab": source.tok.vocab,
                },
                path,
            )
            restored = Engine(path)
            self.assertEqual(source.step(PROMPT, [], OPTIONS), restored.step(PROMPT, [], OPTIONS))

    def test_legacy_checkpoint_loader(self):
        source = Engine()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            torch.save(source.model.state_dict(), path)
            with (
                patch("inference.fineweb", return_value=source.tok),
                patch("inference.WordGPT", side_effect=lambda: WordGPT(source.cfg)),
            ):
                restored = Engine(path)
            self.assertEqual(source.step(PROMPT, [], OPTIONS), restored.step(PROMPT, [], OPTIONS))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_validation_rows_and_loss(self):
        train, val = scenes()
        self.assertFalse(set(train).intersection(val))
        self.assertEqual(len(set(train + val)), len(train) + len(val))
        data = batch(val, self.engine.tok, self.engine.cfg.context)
        stats = evaluate(self.engine.model, data)
        self.assertEqual(stats["targets"], 6020)
        self.assertLess(stats["loss"], 0.65)

    def test_context_window_and_mask(self):
        result = self.engine.step("unknown " * 40 + PROMPT, [], OPTIONS)
        self.assertEqual(result["unknown"], 40)
        self.assertEqual(len(result["tokens"]), 32)
        self.assertEqual(len(result["attention"]), 16)
        for i, row in enumerate(result["attention"]):
            self.assertTrue(all(p == 0 for p in row[i + 1 :]))
        self.assertEqual(result["tokens"][-1]["word"], "ocean")

    def test_seed_and_greedy(self):
        sample = self.engine.generate(PROMPT, OPTIONS, 15)
        self.assertEqual(sample, self.engine.generate(PROMPT, OPTIONS, 15))
        self.assertNotEqual(sample, self.engine.generate(PROMPT, replace(OPTIONS, seed=42), 15))
        self.assertNotEqual(
            sample, self.engine.generate(PROMPT, replace(OPTIONS, mode="greedy"), 15)
        )

    @unittest.skipUnless(shutil.which("node"), "Node required to test JavaScript")
    def test_javascript_matches_pytorch(self):
        cases = [
            dict(prompt=PROMPT, generated=[], **asdict(OPTIONS)),
            dict(
                prompt="The future of artificial intelligence", generated=[90], **asdict(Settings())
            ),
            dict(prompt="A small robot", generated=[], **asdict(Settings(mode="greedy"))),
            dict(
                prompt="unknown " * 40 + "The ocean",
                generated=[],
                **asdict(Settings(top_k=3, top_p=0.7, temperature=1.5)),
            ),
        ]
        script = "\n".join(
            (ROOT / "web" / file).read_text(encoding="utf-8")
            for file in ("weights.js", "engine.js")
        )
        script += "\nconst net = WordGPT.create(WORDGPT_WEIGHTS);"
        script += "console.log(JSON.stringify(" + json.dumps(cases) + ".map(net.step)));"
        js = json.loads(subprocess.check_output(["node"], input=script, text=True))
        for case, actual in zip(cases, js):
            expected = self.engine.step(case.pop("prompt"), case.pop("generated"), Settings(**case))
            self.assertEqual(actual["id"], expected["id"])
            self.assertEqual(actual["tokens"], expected["tokens"])
            self.assertEqual(
                [c["id"] for c in actual["choices"]], [c["id"] for c in expected["choices"]]
            )
            for a, b in zip(actual["choices"], expected["choices"]):
                self.assertAlmostEqual(a["probability"], b["probability"], delta=1e-5)
            torch.testing.assert_close(
                torch.tensor(actual["attention"]),
                torch.tensor(expected["attention"]),
                rtol=0,
                atol=1e-5,
            )


class ApiTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"WORDGPT_CHECKPOINT": ""})
        env.start()
        self.addCleanup(env.stop)
        self.client = self.enterContext(TestClient(app))

    def test_static_app_and_info(self):
        self.assertIn("Text playground", self.client.get("/").text)
        self.assertEqual(self.client.get("/api/info").json()["params"], 32224)
        self.assertEqual(self.client.get("/weights.js").status_code, 200)
        self.assertEqual(self.client.get("/src/train.py").status_code, 404)

    def test_invalid_requests(self):
        for payload in [
            {"prompt": "  "},
            {"prompt": "x" * 1001},
            {"temperature": 0},
            {"top_k": -1},
            {"top_p": 2},
            {"mode": "bad"},
            {"seed": -5},
            {"generated": [1]},
            {"generated": [99999]},
        ]:
            result = self.client.post("/api/step", json={"prompt": PROMPT, **payload})
            self.assertEqual(result.status_code, 422)
        result = self.client.post("/api/generate", json={"prompt": PROMPT, "max_new_tokens": 65})
        self.assertEqual(result.status_code, 422)

    def test_step_matches_generation(self):
        data = {"prompt": PROMPT, **asdict(OPTIONS)}
        generated = self.client.post("/api/generate", json={**data, "max_new_tokens": 5}).json()
        ids = []
        for _ in range(5):
            ids.append(self.client.post("/api/step", json={**data, "generated": ids}).json()["id"])
        self.assertEqual(ids, generated["ids"])
        self.assertTrue(generated["text"].startswith(PROMPT))
