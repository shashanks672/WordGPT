# WordGPT — Word-Level GPT Language Model Built from Scratch with PyTorch

A decoder-only, GPT-style Transformer implemented from first principles in PyTorch — tokenizer, dataset pipeline, causal self-attention, training loop, and autoregressive generation, trained on a ~20M-token subset of FineWeb.

---

## Project Overview

WordGPT is an educational/research implementation of an autoregressive, decoder-only Transformer language model, built without relying on high-level Transformer libraries (e.g. `transformers`, `x-transformers`) or a pretrained checkpoint. Every component — tokenizer, batching, attention, training loop, and generation — is implemented and understood end-to-end.

The model is trained at the **word level** on a locally collected subset of the [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) dataset, using a custom regex-based tokenizer, and learns next-token prediction via standard causal language modeling.

This is not a production-grade LLM. It is a deliberately small, fully transparent system built to demonstrate a working understanding of how GPT-style models are constructed and trained.

---

## Why I Built WordGPT

WordGPT is part of a deliberate learning progression, where each project increases in tokenization granularity and model complexity:

```
Character-Level MiniGPT
        ↓
Word-Level WordGPT   ← this project
        ↓
BPE / Subword GPT
        ↓
Larger LLM
```

The character-level MiniGPT project established the core Transformer mechanics at the smallest possible token granularity. WordGPT moves to word-level tokenization to explore the tradeoffs of a much larger vocabulary, sparser token statistics, and the engineering required to handle a real (if modest) web-scale corpus — as a step toward subword/BPE tokenization and larger-scale training.

---

## What This Project Demonstrates

- Building a decoder-only Transformer architecture from scratch (no `nn.TransformerDecoder`, no pretrained blocks)
- Implementing multi-head causal self-attention manually, including QKV projections and tensor reshaping
- Writing a custom word-level tokenizer with vocabulary construction and frequency filtering
- Streaming and collecting a large text corpus (FineWeb) without downloading the full dataset
- Implementing a next-token-prediction training pipeline with random batch sampling
- Training and monitoring loss with AdamW and cross-entropy loss
- Implementing greedy autoregressive text generation
- Reasoning honestly about the limitations of a small, from-scratch language model

---

## Architecture Overview

WordGPT follows the standard GPT decoder-only architecture: token + positional embeddings, a stack of pre-LayerNorm Transformer blocks with causal self-attention, and a tied language modeling head.

| Component | Value |
|---|---|
| Architecture | Decoder-only Transformer (GPT-style) |
| Vocabulary size | 150,816 |
| Embedding dimension | 256 |
| Context length (block size) | 128 |
| Attention heads | 8 |
| Head dimension | 32 |
| Transformer layers | 6 |
| Feed-forward hidden dim | 1024 (4 × embedding dim) |
| Dropout | 0.1 |
| Total parameters | 43,380,736 |

---

## Mermaid Architecture Diagram

```mermaid
flowchart TD
    A[Input Token IDs] --> B[Token Embedding]
    A --> C[Position Embedding]
    B --> D[Sum: Token + Position Embedding]
    C --> D
    D --> E["6 × Transformer Blocks"]
    E --> F[Final LayerNorm]
    F --> G[Language Model Head]
    G --> H[Vocabulary Logits]
    H --> I[Next-Token Prediction]
```

---

## Transformer Block Diagram

Each block uses a **pre-LayerNorm** structure, where normalization is applied before each sub-layer rather than after.

```mermaid
flowchart TD
    X[Input] --> LN1[LayerNorm]
    LN1 --> ATTN[Multi-Head Causal Self-Attention]
    ATTN --> R1[Residual Addition]
    X --> R1
    R1 --> LN2[LayerNorm]
    LN2 --> FFN[Feed-Forward Network]
    FFN --> R2[Residual Addition]
    R1 --> R2
    R2 --> OUT[Output]
```

Pre-LayerNorm was chosen because it produces more stable gradients during training compared to post-LayerNorm, which matters even at this relatively small scale.

---

## Dataset

**Source:** [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (Hugging Face)

| Metric | Value |
|---|---|
| Approximate FineWeb tokens collected | 19,999,835 |
| Documents collected | 28,226 |
| Local file size | ~85 MB |
| Local file | `data/fineweb_20m.txt` |
| Token IDs after custom tokenization | 17,967,284 |

**Important:** the ~20M figure refers to FineWeb's own token accounting at collection time. After running the corpus through WordGPT's custom word-level tokenizer, the dataset produces **17,967,284 token IDs** — a different number, because FineWeb's tokenization scheme and this project's word-level regex tokenizer segment text differently (e.g. different handling of punctuation, whitespace, and subword boundaries). These two counts are not directly comparable and should not be conflated.

---

## FineWeb Data Collection

Rather than downloading the full FineWeb corpus, the data collection script (`src/download_fineweb.py`) uses the Hugging Face `datasets` library in **streaming mode**:

```python
from datasets import load_dataset

dataset = load_dataset(
    "HuggingFaceFW/fineweb",
    split="train",
    streaming=True
)
```

Streaming allows iterating over documents on demand and writing them to a local text file until the target token budget (~20M FineWeb tokens) is reached, without materializing the entire multi-terabyte dataset on disk.

---

## Word-Level Tokenization

WordGPT uses a custom tokenizer (`src/tokenizer.py`), written from scratch rather than relying on an off-the-shelf tokenizer library.

**Behavior:**
- Reads `data/fineweb_20m.txt`
- Splits text into word-level tokens using regular expressions
- Keeps punctuation as separate tokens (e.g. `"Hello world!"` → `["Hello", "world", "!"]`)
- Builds a vocabulary from all observed tokens
- Applies frequency filtering to exclude rare tokens
- Maps tokens to integer IDs via `encode(text)` / `decode(ids)`

**Special tokens:**

| Token | ID | Purpose |
|---|---|---|
| `<UNK>` | 0 | Unknown / out-of-vocabulary token |
| `<PAD>` | 1 | Padding token |

**Minimum token frequency:** 2 (tokens occurring fewer than 2 times are excluded from the vocabulary)

For context, this differs from the alternatives further along the project's roadmap:

- **Character-level tokenization** (used in the earlier MiniGPT project): every character is a token — tiny vocabulary, very long sequences.
- **Word-level tokenization** (used here): every whitespace/punctuation-delimited word is a token — large vocabulary, shorter sequences, but no way to represent unseen words except `<UNK>`.
- **Subword/BPE tokenization** (planned next step): a middle ground — a vocabulary of frequent subword units that can compose to represent arbitrary words, avoiding both the huge vocabulary of word-level and the long sequences of character-level tokenization.

---

## Vocabulary Construction

| Property | Value |
|---|---|
| Vocabulary size | 150,816 |
| Minimum frequency threshold | 2 |
| Special tokens | `<UNK>` (0), `<PAD>` (1) |

The vocabulary is built directly from the frequency-filtered set of tokens observed in `fineweb_20m.txt`. Because tokenization is word-level, the vocabulary is substantially larger than a comparable character-level or subword vocabulary would be for the same corpus.

---

## Dataset and Next-Token Prediction

`src/dataset.py` handles batching:

- Loads and encodes the full `fineweb_20m.txt` corpus using the tokenizer
- Converts the resulting token IDs into a single PyTorch tensor
- Randomly samples starting positions across the corpus for each batch
- Constructs input/target pairs for next-token prediction, where the target sequence is the input sequence **shifted by one token**

**Configuration:**

```python
batch_size = 8
block_size = 128
```

**Shapes:**

```
Input shape:  [8, 128]
Target shape: [8, 128]
```

**Conceptual example:**

```
Input:  the cat is sleeping ...
Target: cat is sleeping ...    (shifted one token to the right)
```

At each position, the model is trained to predict the token that comes immediately after it, using only the tokens seen so far.

---

## Model Configuration

```python
vocab_size        = 150816
embedding_dim      = 256
context_length     = 128     # block_size
n_heads            = 8
head_dim           = 32      # embedding_dim / n_heads
n_layers           = 6
ffn_hidden_dim     = 1024    # 4 * embedding_dim
dropout            = 0.1
```

**Total parameters: 43,380,736**

---

## Model Architecture

```
Input Token IDs
        ↓
Token Embedding + Position Embedding
        ↓
6 × Transformer Blocks
        ↓
Final LayerNorm
        ↓
Language Model Head
        ↓
Vocabulary Logits
        ↓
Next-Token Prediction
```

Implemented components:

- Multi-head self-attention with causal masking
- Scaled dot-product attention
- Combined Q/K/V projections
- Feed-forward network with GELU activation
- Residual connections around both sub-layers
- Pre-LayerNorm normalization
- Learned positional embeddings
- Weight tying between the input embedding and output projection
- Dropout for regularization

---

## Multi-Head Self-Attention

Attention uses a single combined linear layer to project inputs into Q, K, and V simultaneously:

```python
qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
```

The output is split into three equal chunks (Q, K, V), each reshaped into `n_heads` attention heads of dimension `head_dim = 256 / 8 = 32`.

**Attention score computation:**

```
scores = (Q @ K.transpose(-2, -1)) / sqrt(head_dim)
```

**Steps:**
1. Compute raw attention scores: `QK^T / sqrt(d_head)`
2. Apply the causal mask (see below)
3. Apply softmax over the last dimension to obtain attention weights
4. Multiply attention weights by `V`
5. Concatenate all heads back into a single tensor
6. Apply the output projection

---

## Causal Masking

GPT-style autoregressive models must never attend to future tokens when predicting the current position — otherwise the model would trivially "see the answer" during training and generation would be undefined, since future tokens don't exist yet at inference time.

This is enforced with a lower-triangular causal mask applied to the attention scores before softmax, so each position can only attend to itself and earlier positions:

```
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

Positions marked `0` are masked out (set to `-inf` before softmax), so their attention weight becomes zero after normalization.

---

## Feed-Forward Network

Each Transformer block includes a position-wise feed-forward network applied identically to every token:

```
Linear(256 → 1024) → GELU → Linear(1024 → 256)
```

The hidden dimension (1024) is 4× the embedding dimension, following the standard GPT feed-forward expansion ratio. GELU is used as the activation function, consistent with common GPT-style implementations.

---

## Residual Connections and LayerNorm

Each sub-layer (attention and feed-forward) is wrapped in a residual connection, with LayerNorm applied **before** the sub-layer (pre-LN):

```
x = x + Attention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

Residual connections allow gradients to flow directly through the network depth, and pre-LN improves training stability relative to applying normalization after the residual addition.

---

## Weight Tying

The token embedding matrix and the language modeling head share the same weight tensor:

```python
self.lm_head.weight = self.token_embedding.weight
```

Since both matrices map between the vocabulary space and the embedding space (in opposite directions), tying them reduces the parameter count substantially — meaningful here given the vocabulary size is 150,816 — and has been shown in prior language modeling work to act as a useful regularizer that keeps the input and output token representations aligned.

---

## Training Pipeline

```
Get batch
   ↓
Forward pass
   ↓
Compute logits
   ↓
Flatten predictions and targets
   ↓
Cross-entropy loss
   ↓
Zero gradients
   ↓
Backward pass
   ↓
AdamW update
   ↓
Repeat
```

Implemented in `src/train.py`.

---

## Loss and Optimization

| Setting | Value |
|---|---|
| Objective | Next-token prediction |
| Loss function | `CrossEntropyLoss` |
| Optimizer | AdamW |
| Learning rate | 0.0003 |

**Initial sanity-check run (100 steps):**

Training loss decreased from approximately **11.94 → 7.54**, confirming the training loop, gradient flow, and optimizer were functioning correctly before committing to a longer run.

**Main training run (5,000 steps):**

Final training loss was approximately **6.29**.

This is **training loss computed on randomly sampled training batches**, not a held-out validation loss, and should not be interpreted as a benchmark or perplexity figure. No validation split or evaluation has been implemented yet (see [Limitations](#limitations)).

**Hardware:** training was run locally using Apple's MPS backend when available:

```python
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
```

No specific runtime, memory usage, or utilization figures are reported, as these were not rigorously measured during this run.

---

## Tensor Shapes

| Stage | Shape |
|---|---|
| Input token IDs | `[B, T]` |
| Token embeddings | `[B, T, 256]` |
| After splitting into heads | `[B, 8, T, 32]` |
| Attention scores | `[B, 8, T, T]` |
| Combined attention output | `[B, T, 256]` |

Where `B` = batch size (8) and `T` = sequence length (up to `block_size` = 128).

---

## Text Generation

Generation is fully autoregressive and implemented in `src/generate.py`:

```
Prompt
  ↓
Word-level encode
  ↓
WordGPT forward pass
  ↓
Last-token logits
  ↓
Softmax
  ↓
Argmax
  ↓
Next token
  ↓
Append to context
  ↓
Repeat
  ↓
Decode
```

**Decoding strategy:** greedy decoding via `argmax` over the output logits at each step. Temperature sampling, top-k, and top-p (nucleus) sampling are **not** currently implemented.

---

## Example Output

**Prompt:**

```
"The future of artificial intelligence"
```

The model generates syntactically plausible word sequences but falls into repetitive loops, for example patterns resembling:

```
"the most of the most of the most ..."
```

This is expected behavior for a ~43M-parameter model trained for only 5,000 steps on a ~20M-token corpus with greedy decoding and no repetition penalty — the model has not been trained long enough, nor given a sampling strategy, to avoid degenerate high-probability loops. Improving generation quality (via longer training, better sampling, and larger context) is a known next step rather than an unexpected failure.

---

## Project Structure

```
WordGPT/
│
├── data/
│   └── fineweb_20m.txt        # Collected FineWeb text corpus (~85 MB)
│
├── src/
│   ├── tokenizer.py           # Custom word-level tokenizer (encode/decode, vocab)
│   ├── dataset.py             # Batching, tensor conversion, input/target sampling
│   ├── download_fineweb.py    # Streams FineWeb via Hugging Face datasets
│   ├── test_model.py          # Sanity-check forward pass on the model
│   ├── model.py                # WordGPT model definition (Transformer blocks, attention)
│   ├── train.py                # Training loop (AdamW, cross-entropy, logging)
│   └── generate.py             # Autoregressive greedy text generation
│
├── wordgpt.pth                 # Trained model checkpoint
├── requirements.txt
├── README.md
└── .gitignore
```

---

## How to Run

1. **Create/activate a virtual environment** (optional but recommended):

```bash
python3 -m venv venv
source venv/bin/activate
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Collect the dataset** (streams FineWeb and writes `data/fineweb_20m.txt`):

```bash
python3 src/download_fineweb.py
```

4. **Test the tokenizer:**

```bash
python3 src/tokenizer.py
```

5. **Test the dataset/batching pipeline:**

```bash
python3 src/dataset.py
```

6. **Test the model's forward pass:**

```bash
python3 src/test_model.py
```

7. **Train the model:**

```bash
python3 src/train.py
```

8. **Generate text:**

```bash
python3 src/generate.py
```

---

## Requirements

```
torch
datasets
```

---

## Limitations

This project is a from-scratch educational implementation, and the following constraints are known and intentional rather than oversights:

- **Word-level tokenization** produces a very large vocabulary (150,816) relative to the corpus size, leading to sparse statistics for many tokens
- **43.4M parameters** is small by modern LLM standards
- **~20M-token corpus subset** is a small fraction of what production language models are trained on
- **128-token context length** limits how much prior text the model can condition on
- **5,000 training steps** is a short training run, insufficient for full convergence
- **Greedy decoding only** — no temperature, top-k, or top-p sampling, which contributes directly to repetitive generation
- **No validation split or held-out evaluation** has been implemented yet — reported loss is training loss only
- **No perplexity or other standard benchmark** has been computed
- **Limited training compute** (local MPS backend, no multi-GPU or cloud training)
- **Repetitive generation quality**, consistent with the model size, training duration, and decoding strategy above

These are treated as the expected characteristics of an educational, from-scratch language model at this stage — not as failures of the implementation.

---

## Engineering / Learning Outcomes

Building WordGPT required working directly with:

- The mechanics of multi-head causal self-attention, including manual QKV splitting and reshaping across heads
- Tensor shape management through a multi-layer Transformer stack
- The practical tradeoffs of word-level tokenization versus character-level and subword tokenization
- Streaming large datasets from Hugging Face without full local downloads
- Building a training loop from scratch (batching, loss computation, optimizer step)
- Debugging and validating a model via a short sanity-check run before committing to a full training run
- Reasoning about generation quality in terms of model capacity, training budget, and decoding strategy, rather than treating output as a black box

---

## Future Improvements

- Replace word-level tokenization with **BPE / subword tokenization**
- Train on a larger corpus (**~100M+ tokens**)
- Improve vocabulary control (e.g. merge rules, better frequency thresholds)
- Add a **validation split** and track validation loss separately from training loss
- Implement **perplexity evaluation**
- Add **learning-rate scheduling** (warmup + decay)
- Add **gradient accumulation** for effectively larger batch sizes
- Add **mixed-precision training**
- Implement better sampling strategies (temperature, top-k, top-p) to reduce repetitive generation
- Increase the **context window** beyond 128 tokens
- Scale up to a **larger model** (more layers/heads/embedding dimension)
- Move larger experiments to **Google Colab / CUDA**
- Add **checkpoint/resume** support for training

Project progression:

```
Character-level MiniGPT
        ↓
WordGPT
        ↓
BPE GPT
        ↓
Large-scale LLM
```

---

## Project Status

Actively developed as part of an ongoing, structured progression through Transformer-based language modeling — from character-level to word-level tokenization, with subword/BPE tokenization and larger-scale training planned next.

---

## Author

**Shashank S**
Artificial Intelligence & Machine Learning
