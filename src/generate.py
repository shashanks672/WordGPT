import torch

from tokenizer import encode, decode
from model import WordGPT


# ============================================================
# Configuration
# ============================================================

BLOCK_SIZE = 128

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ============================================================
# Load model
# ============================================================

model = WordGPT().to(DEVICE)

model.load_state_dict(
    torch.load(
        "wordgpt.pth",
        map_location=DEVICE
    )
)

model.eval()

print("WordGPT loaded successfully!")
print(f"Device: {DEVICE}")


# ============================================================
# Text generation
# ============================================================

def generate_text(prompt, max_new_tokens=30):

    # --------------------------------------------------------
    # Convert prompt → token IDs
    # --------------------------------------------------------

    token_ids = encode(prompt)

    # --------------------------------------------------------
    # Convert token IDs → PyTorch tensor
    # --------------------------------------------------------

    context = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )

    # --------------------------------------------------------
    # Generate tokens
    # --------------------------------------------------------

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the latest tokens
            context = context[:, -BLOCK_SIZE:]

            # Forward pass
            logits, _ = model(context)

            # Take the final position
            logits = logits[:, -1, :]

            # Convert logits → probabilities
            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            # Choose most likely next token
            next_token = torch.argmax(
                probabilities,
                dim=-1,
                keepdim=True
            )

            # Add next token to context
            context = torch.cat(
                (
                    context,
                    next_token
                ),
                dim=1
            )

    # --------------------------------------------------------
    # Convert token IDs → text
    # --------------------------------------------------------

    generated_text = decode(
        context[0].tolist()
    )

    return generated_text


# ============================================================
# Test generation
# ============================================================

prompt = "The future of artificial intelligence"

generated_text = generate_text(
    prompt,
    max_new_tokens=30
)

print()
print("Prompt:")
print(prompt)

print()
print("Generated text:")
print(generated_text)