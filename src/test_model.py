"""Small forward-pass smoke test. Run with python src/test_model.py."""


def main():
    from dataset import get_batch
    from model import Config, WordGPT
    from tokenizer import fineweb

    x, y = get_batch()
    model = WordGPT(Config(vocab=len(fineweb().vocab)))
    logits, loss = model(x, y)
    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())


if __name__ == "__main__":
    main()
