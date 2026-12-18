"""Train the neural language model and generate text.

Examples:
    python main.py
    python main.py --prompt "the agent" --temperature 0.7 --epochs 30
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from corpus import generate_corpus  # noqa: E402
from language_model import TinyLanguageModel  # noqa: E402
from neural_lm import NeuralLanguageModel, build_dataset, generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=str, default="the model")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    corpus = generate_corpus()
    X, y, vocabulary, token_to_id = build_dataset(corpus)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(X))
    X, y = X[order], y[order]
    split = int(len(X) * 0.9)

    print(f"Corpus: {len(X)} training samples, vocabulary {len(vocabulary)} tokens")
    model = NeuralLanguageModel(len(vocabulary), dim=32, hidden=64)
    losses = model.train(X[:split], y[:split], epochs=args.epochs)
    results = {
        "loss_history": losses,
        "train_accuracy": round(model.accuracy(X[:split], y[:split]), 3),
        "test_accuracy": round(model.accuracy(X[split:], y[split:]), 3),
        "test_perplexity": model.perplexity(X[split:], y[split:]),
        "vocabulary_size": len(vocabulary),
        "samples": len(X),
    }
    print("Neural LM results:", json.dumps(results))
    Path(__file__).parent.joinpath("results.json").write_text(
        json.dumps(results, indent=2))

    for prompt in [args.prompt, "machine learning", "the agent"]:
        print(f"\nPrompt: {prompt!r}")
        print("Neural LM:", generate(model, prompt, vocabulary, token_to_id,
                                     temperature=args.temperature))

    baseline = TinyLanguageModel().train(corpus)
    print(f"\nN-gram baseline corpus perplexity: {baseline.perplexity(corpus)}")
    print("N-gram baseline:", baseline.generate(args.prompt, temperature=args.temperature))


if __name__ == "__main__":
    main()
