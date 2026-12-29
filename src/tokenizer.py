"""Case-sensitive word tokenizer with no dataset reads at import time."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fineweb_20m.txt"
UNK, PAD = "<UNK>", "<PAD>"
UNK_ID, PAD_ID = 0, 1
PATTERN = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    return PATTERN.findall(text)


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.stoi = {word: i for i, word in enumerate(vocab)}
        if self.vocab[:2] != [UNK, PAD] or len(self.stoi) != len(self.vocab):
            raise ValueError("Expected unique words with <UNK> and <PAD> at IDs 0 and 1")

    @classmethod
    def build(cls, lines, min_freq=2):
        counts = Counter()
        for line in lines:
            counts.update(tokenize(line))
        return cls([UNK, PAD] + sorted(word for word, n in counts.items() if n >= min_freq))

    def encode(self, text):
        return [self.stoi.get(word, UNK_ID) for word in tokenize(text)]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)


@lru_cache(maxsize=1)
def fineweb():
    with DATA.open(encoding="utf-8") as lines:
        return Tokenizer.build(lines)


def encode(text):
    return fineweb().encode(text)


def decode(ids):
    return fineweb().decode(ids)


if __name__ == "__main__":
    print("Vocabulary size:", len(fineweb().vocab))
    print(decode(encode("Hello world! This is WordGPT.")))
