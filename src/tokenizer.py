import re
from collections import Counter
from pathlib import Path


# ============================================================
# 1. Locate dataset
# ============================================================

project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "fineweb_20m.txt"

text = data_path.read_text(encoding="utf-8")


# ============================================================
# 2. Split text into word-level tokens
# ============================================================

def tokenize(text):
    """
    Convert raw text into word-level tokens.

    Words, numbers and punctuation are kept as separate tokens.
    """

    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


tokens = tokenize(text)


# ============================================================
# 3. Build vocabulary
# ============================================================

counter = Counter(tokens)

# Special tokens
UNK = "<UNK>"
PAD = "<PAD>"

# Minimum frequency for a word to enter vocabulary
MIN_FREQ = 2


vocab_words = [
    word
    for word, count in counter.items()
    if count >= MIN_FREQ
]


# Put special tokens first
vocab = [UNK, PAD] + sorted(vocab_words)


# ============================================================
# 4. Create mappings
# ============================================================

stoi = {
    token: i
    for i, token in enumerate(vocab)
}

itos = {
    i: token
    for i, token in enumerate(vocab)
}


vocab_size = len(vocab)


# IDs of special tokens
UNK_ID = stoi[UNK]
PAD_ID = stoi[PAD]


# ============================================================
# 5. Encode
# ============================================================

def encode(text):
    """
    Convert text into integer token IDs.
    """

    tokens = tokenize(text)

    return [
        stoi.get(token, UNK_ID)
        for token in tokens
    ]


# ============================================================
# 6. Decode
# ============================================================

def decode(ids):
    """
    Convert token IDs back into text.
    """

    return " ".join(
        itos[i]
        for i in ids
    )


# ============================================================
# 7. Tests
# ============================================================

if __name__ == "__main__":

    print("========================================")
    print("WordGPT Word-Level Tokenizer")
    print("========================================")

    print("Total raw tokens:", len(tokens))
    print("Vocabulary size:", vocab_size)

    print()
    print("Sample vocabulary:")
    print(vocab[:50])

    print()
    print("Special tokens:")
    print("UNK ID:", UNK_ID)
    print("PAD ID:", PAD_ID)

    print()
    print("Testing tokenizer...")

    sample_text = "Hello world! This is WordGPT."

    encoded = encode(sample_text)
    decoded = decode(encoded)

    print()
    print("Original:")
    print(sample_text)

    print()
    print("Tokens:")
    print(tokenize(sample_text))

    print()
    print("Encoded:")
    print(encoded)

    print()
    print("Decoded:")
    print(decoded)