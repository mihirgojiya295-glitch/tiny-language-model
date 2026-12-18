import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from language_model import TinyLanguageModel, self_attention, tokenize  # noqa: E402

CORPUS = (Path(__file__).parent.parent / "data" / "corpus.txt").read_text(encoding="utf-8")


class TestTinyLanguageModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = TinyLanguageModel().train(CORPUS)

    def test_tokenize(self):
        self.assertEqual(tokenize("AI is great."), ["ai", "is", "great", "."])

    def test_probabilities_sum_to_one(self):
        probs = self.model.next_token_probabilities(("machine", "learning"))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_generation_is_deterministic_with_seed(self):
        first = self.model.generate("artificial intelligence", seed=7)
        second = self.model.generate("artificial intelligence", seed=7)
        self.assertEqual(first, second)
        self.assertTrue(len(first) > 10)

    def test_perplexity_lower_on_training_text(self):
        known = self.model.perplexity("machine learning models learn patterns from data")
        unknown = self.model.perplexity("zebra quantum banana helicopter spaceship")
        self.assertLess(known, unknown)

    def test_self_attention_weights_sum_to_one(self):
        output, weights = self_attention(np.random.default_rng(0).normal(size=(4, 8)))
        self.assertEqual(output.shape, (4, 8))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(4), atol=1e-6)


if __name__ == "__main__":
    unittest.main()


class TestNeuralLanguageModel(unittest.TestCase):
    def test_gradient_matches_numerical_gradient(self):
        from neural_lm import NeuralLanguageModel, build_dataset
        X, y, vocabulary, _ = build_dataset(CORPUS)
        model = NeuralLanguageModel(len(vocabulary), dim=8, hidden=16)
        idx, targets = X[:8], y[:8]
        _, grads = model.loss_and_grads(idx, targets)
        param = model.params["P"]
        index = (0, 0)
        original, epsilon = param[index], 1e-5
        param[index] = original + epsilon
        loss_plus, _ = model.loss_and_grads(idx, targets)
        param[index] = original - epsilon
        loss_minus, _ = model.loss_and_grads(idx, targets)
        param[index] = original
        numerical = (loss_plus - loss_minus) / (2 * epsilon)
        self.assertAlmostEqual(float(grads["P"][index]), numerical, places=4)

    def test_training_reduces_loss(self):
        from corpus import generate_corpus
        from neural_lm import NeuralLanguageModel, build_dataset
        X, y, vocabulary, _ = build_dataset(generate_corpus(sentences=300))
        model = NeuralLanguageModel(len(vocabulary), dim=16, hidden=32)
        losses = model.train(X, y, epochs=10)
        self.assertLess(losses[-1], losses[0])
