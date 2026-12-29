# WordGPT

**A word-level Transformer built from scratch in PyTorch, with a browser playground for inspecting every prediction.** Explore the model one token at a time, compare decoding strategies and see which earlier words get the most attention.

![WordGPT Mini assigns 20.5% to fade and 13.7% to glow. Sampling with seed 7 selects glow.](docs/next-token.svg)

## Try it in a minute

Download the repository, extract it and open **`web/index.html`** in a modern browser. Keep the files in `web/` together. The included Mini model runs locally without Python, a network connection or an API key.

1. Start with **The stars above the ocean**. Select **1 token** to sample a word, or choose any word in the prediction chart.
2. Open **Attention**. Each row can attend to itself and earlier positions. Switch to **Token IDs** to see what the tokenizer recognized.
3. Open **Compare**, keep seed 7 and press **Compare**. Change the seed to see which output changes.
4. Open **History** to restore a previous run. The browser stores up to 30 prompts, results and settings locally when storage is available. Clear them before sharing a device.

To make a single portable HTML file, run `python3 src/export_demo.py` from the project root. This uses only the Python standard library and writes `WordGPT-Playground.html`.

## What the model learned

The same decoder architecture runs at two scales. **Mini** is a small demonstration of next-word prediction on short synthetic scenes. **WordGPT** is the original FineWeb experiment. The full checkpoint is excluded from Git.

| | Mini · bundled | WordGPT · original run |
|---|---:|---:|
| Trainable parameters | 32,224 | 43,380,736 |
| Layers × attention heads | 2 × 4 | 6 × 8 |
| Embedding width | 32 | 256 |
| Context window | 32 tokens | 128 tokens |
| Vocabulary | 179 | 150,816 |
| Training data | 3,136 synthetic scenes | 28,226 FineWeb documents |
| Training steps | 2,000 | 5,000 |
| Runtime | Browser or PyTorch | PyTorch |

**Mini evaluation.** The bundled model scored **0.5543 cross-entropy**, **1.741 perplexity** and **76.28% top-1 accuracy** on 6,020 non-padding targets from 320 held-out scenes. Training and validation use disjoint rows drawn from the same simple templates. The results measure this constrained task only. Mini is best explored with the example prompts. It shares one unknown token across unfamiliar words and can repeat phrases on long continuations.

**Original experiment.** The [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) sample contains approximately 20 million tokens by the source's accounting and 17,967,284 tokens after word-level encoding. The original run reported a final training batch loss around 6.29. No held-out score was recorded for that run.

## How it works

- [Tokenizer](src/tokenizer.py) separates words, numbers and punctuation with a case-sensitive regular expression. Words occurring at least twice enter a sorted vocabulary. IDs 0 and 1 represent unknown words and padding.
- [Transformer](src/model.py) adds learned token and positional embeddings, then applies pre-LayerNorm blocks with masked multi-head self-attention, residual connections and a 4× GELU feed-forward network. Input embeddings and the output projection share weights.
- [Decoder](src/inference.py) projects only the final hidden state when generating text. It excludes special tokens, scales scores by temperature, keeps the top k and then retains the smallest prefix reaching probability p. It normalizes again before sampling. Greedy decoding selects the highest-scoring token.
- [Browser engine](web/engine.js) reconstructs each parameter tensor from int8 values and a scale factor. It runs the forward pass in JavaScript with floating-point arithmetic. Both runtimes use the same seeded sampling procedure.
- [Inspector](web/app.js) displays up to six filtered choices and the final layer's attention averaged over heads. It shows at most 16 positions in the heatmap. Attention weights alone cannot explain a prediction.

## Run the FastAPI server

Use Python 3.11–3.13. From the repository root on macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open [the playground](http://127.0.0.1:8000) or [the API documentation](http://127.0.0.1:8000/docs). The server loads Mini once at startup. When connected to FastAPI, the UI sends prompts to that server for inference.

| Endpoint | Result |
|---|---|
| `GET /api/info` | Loaded model, parameter count, vocabulary and dimensions |
| `POST /api/step` | One prediction, ranked choices, token IDs and attention weights |
| `POST /api/generate` | A continuation with up to 64 new tokens and their IDs |

```bash
curl http://127.0.0.1:8000/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The stars above the ocean","seed":7,"max_new_tokens":15}'
```

> The stars above the ocean glow in the dark as night falls. For a moment everything is quiet.

The interface stops Mini after two generated periods or the selected limit. The API and CLI generate the requested token count.

## Reproduce an experiment

### Mini

```bash
python src/demo.py                         # Evaluate the bundled weights
python src/demo.py --train                 # Retrain and replace web/weights.js
python src/generate.py "A small robot" --mode sample --seed 7 --tokens 15
```

The trainer uses AdamW, gradient clipping, a cosine learning rate schedule and a fixed seed. Numerical differences across PyTorch versions and hardware can change the retrained weights. The CLI uses a local `wordgpt.pth` if one exists.

### Full WordGPT

The repository already includes `data/fineweb_20m.txt`. If you have the original `wordgpt.pth`, place it at the project root and use the following command. Keep the original corpus intact because the original state dictionary requires its exact vocabulary.

```bash
WORDGPT_CHECKPOINT=wordgpt.pth python -m uvicorn api:app --app-dir src
```

To train a new full model, run `python src/train.py`. This is a substantially longer job than Mini training. It writes `wordgpt.pth` and replaces any existing checkpoint at that path. New checkpoints include the configuration and vocabulary alongside the weights. The default training setup uses batches of eight sequences, 128 positions, AdamW at 0.0003 and Apple MPS when available.

The optional [data collection script](src/download_fineweb.py) requires `requirements-data.txt`. It streams the FineWeb sample-10BT split and overwrites the corpus. A fresh stream may produce a different vocabulary.

## Tests

```bash
python -m unittest discover -s tests -v
npm install
npm test
```

Use Node 22.12+ for the frontend suite and the JavaScript/PyTorch parity check. Tests cover causal masking, gradients, sampling, checkpoint loading, API validation, model outputs, manual token selection, history and the offline export. The UI tests use jsdom without a rendering engine.

Built by **Shashank S**.
