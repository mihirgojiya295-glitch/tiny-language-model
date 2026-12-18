"""A tiny language model built from scratch.

Implements the core ideas behind large language models (LLMs) at a small,
explainable scale:
- tokenisation and vocabulary building
- next-token prediction with trigram/bigram counts and backoff smoothing
- temperature and top-k sampling during text generation
- perplexity evaluation
- a scaled dot-product self-attention implementation (the mechanism at
  the heart of Transformer models like GPT), written in NumPy
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[.!?]")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class TinyLanguageModel:
    """Word-level n-gram language model with backoff and sampling."""

    def __init__(self) -> None:
        self.unigrams: Counter = Counter()
        self.bigrams: dict[str, Counter] = defaultdict(Counter)
        self.trigrams: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.vocabulary: set[str] = set()

    def train(self, text: str) -> "TinyLanguageModel":
        tokens = ["<s>", "<s>"] + tokenize(text) + ["</s>"]
        self.vocabulary = set(tokens)
        for i, token in enumerate(tokens):
            self.unigrams[token] += 1
            if i >= 1:
                self.bigrams[tokens[i - 1]][token] += 1
            if i >= 2:
                self.trigrams[(tokens[i - 2], tokens[i - 1])][token] += 1
        return self

    def next_token_probabilities(self, context: tuple[str, str]) -> dict[str, float]:
        """Backoff: prefer trigram counts, then bigram, then unigram."""
        for counts in (self.trigrams.get(context), self.bigrams.get(context[1])):
            if counts:
                total = sum(counts.values())
                return {token: count / total for token, count in counts.items()}
        total = sum(self.unigrams.values())
        return {token: count / total for token, count in self.unigrams.items()}

    def generate(self, prompt: str = "", max_tokens: int = 40,
                 temperature: float = 0.8, top_k: int = 5,
                 seed: int = 42) -> str:
        rng = random.Random(seed)
        tokens = ["<s>", "<s>"] + tokenize(prompt)
        generated: list[str] = []
        for _ in range(max_tokens):
            probabilities = self.next_token_probabilities((tokens[-2], tokens[-1]))
            candidates = sorted(probabilities.items(), key=lambda kv: -kv[1])[:top_k]
            # Temperature scaling: lower = safer/more predictable text.
            weights = [p ** (1 / max(temperature, 0.01)) for _, p in candidates]
            choice = rng.choices([t for t, _ in candidates], weights=weights)[0]
            if choice == "</s>":
                break
            if choice not in {"<s>"}:
                generated.append(choice)
            tokens.append(choice)
        text = " ".join(generated)
        return re.sub(r" ([.!?])", r"\1", text).capitalize()

    def perplexity(self, text: str) -> float:
        """Lower perplexity = the model is less surprised by the text."""
        tokens = ["<s>", "<s>"] + tokenize(text)
        log_probability, count = 0.0, 0
        for i in range(2, len(tokens)):
            probabilities = self.next_token_probabilities((tokens[i - 2], tokens[i - 1]))
            probability = probabilities.get(tokens[i], 1e-6)
            log_probability += math.log(probability)
            count += 1
        return round(math.exp(-log_probability / max(count, 1)), 2)


def self_attention(X: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product self-attention, as used in Transformers.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    Returns the attention output and the attention weights.
    """
    rng = np.random.default_rng(seed)
    d_model = X.shape[1]
    W_q = rng.normal(0, 0.5, (d_model, d_model))
    W_k = rng.normal(0, 0.5, (d_model, d_model))
    W_v = rng.normal(0, 0.5, (d_model, d_model))
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    scores = Q @ K.T / math.sqrt(d_model)
    scores = scores - scores.max(axis=1, keepdims=True)  # numerical stability
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return weights @ V, weights
