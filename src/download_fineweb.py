from datasets import load_dataset
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

TARGET_TOKENS = 20_000_000


# ============================================================
# Project paths
# ============================================================

project_root = Path(__file__).resolve().parent.parent

data_dir = project_root / "data"
data_dir.mkdir(exist_ok=True)

output_path = data_dir / "fineweb_20m.txt"


# ============================================================
# Load FineWeb using streaming
# ============================================================

print("Loading FineWeb...")

dataset = load_dataset(
    "HuggingFaceFW/fineweb",
    name="sample-10BT",
    split="train",
    streaming=True
)

print("FineWeb loaded successfully!")


# ============================================================
# Collect text
# ============================================================

total_tokens = 0
documents = 0

print("Collecting approximately 20M tokens...")


with output_path.open("w", encoding="utf-8") as file:

    for example in dataset:

        text = example["text"].strip()

        if not text:
            continue

        # FineWeb provides an approximate token count
        token_count = example.get("token_count", 0)

        # Stop once we reach our target
        if total_tokens + token_count >= TARGET_TOKENS:
            break

        file.write(text)
        file.write("\n\n")

        total_tokens += token_count
        documents += 1

        if documents % 1000 == 0:
            print(
                f"Documents: {documents:,} | "
                f"Approx tokens: {total_tokens:,}"
            )


# ============================================================
# Final information
# ============================================================

print()
print("========================================")
print("FineWeb collection complete!")
print("========================================")
print(f"Documents: {documents:,}")
print(f"Approx tokens: {total_tokens:,}")
print(f"Saved to: {output_path}")
print(f"File size: {output_path.stat().st_size / (1024 ** 2):.2f} MB")