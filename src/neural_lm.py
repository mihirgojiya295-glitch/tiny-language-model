"""Neural language model with causal self-attention, trained from scratch.

Architecture (a miniature Transformer-style decoder):
    token embeddings + positional embeddings
    -> causal scaled dot-product self-attention
    -> MLP head -> softmax over the vocabulary

All gradients are derived and implemented manually in NumPy and optimised
with Adam. No autograd framework is used.
"""
from __future__ import annotations

import numpy as np

from language_model import tokenize


class NeuralLanguageModel:
    def __init__(self, vocab_size: int, context: int = 6, dim: int = 24,
                 hidden: int = 64, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.context, self.dim, self.vocab_size = context, dim, vocab_size
        scale = 0.08
        self.params = {
            "E": rng.normal(0, scale, (vocab_size, dim)),
            "P": rng.normal(0, scale, (context, dim)),
            "Wq": rng.normal(0, scale, (dim, dim)),
            "Wk": rng.normal(0, scale, (dim, dim)),
            "Wv": rng.normal(0, scale, (dim, dim)),
            "W1": rng.normal(0, np.sqrt(1 / (2 * dim)), (2 * dim, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(1 / hidden), (hidden, vocab_size)),
            "b2": np.zeros(vocab_size),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    # -- forward ---------------------------------------------------------
    def _forward(self, idx: np.ndarray):
        p = self.params
        B, T = idx.shape
        X = p["E"][idx] + p["P"]                                   # (B,T,D)
        Q, K, V = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(self.dim)     # (B,T,T)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        exp = np.exp(scores)
        A = exp / exp.sum(axis=-1, keepdims=True)                 # attention
        att = A @ V                                               # (B,T,D)
        u = np.concatenate([att[:, -1], p["E"][idx[:, -1]]], axis=1)
        h = np.tanh(u @ p["W1"] + p["b1"])
        logits = h @ p["W2"] + p["b2"]
        cache = (idx, X, Q, K, V, A, u, h)
        return logits, cache

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss_and_grads(self, idx: np.ndarray, targets: np.ndarray):
        p = self.params
        B = len(idx)
        logits, (idx, X, Q, K, V, A, u, h) = self._forward(idx)
        probs = self._softmax(logits)
        loss = -np.log(probs[np.arange(B), targets] + 1e-12).mean()

        dlogits = probs.copy()
        dlogits[np.arange(B), targets] -= 1
        dlogits /= B

        grads = {}
        grads["W2"] = h.T @ dlogits
        grads["b2"] = dlogits.sum(axis=0)
        dz = (dlogits @ p["W2"].T) * (1 - h ** 2)
        grads["W1"] = u.T @ dz
        grads["b1"] = dz.sum(axis=0)
        du = dz @ p["W1"].T
        d_att_last, d_e_last = du[:, : self.dim], du[:, self.dim:]

        d_att = np.zeros_like(X)
        d_att[:, -1] = d_att_last
        dV = A.transpose(0, 2, 1) @ d_att
        dA = d_att @ V.transpose(0, 2, 1)
        dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True)) / np.sqrt(self.dim)
        dQ = dS @ K
        dK = dS.transpose(0, 2, 1) @ Q

        grads["Wq"] = np.einsum("btd,bte->de", X, dQ)
        grads["Wk"] = np.einsum("btd,bte->de", X, dK)
        grads["Wv"] = np.einsum("btd,bte->de", X, dV)
        dX = dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
        grads["P"] = dX.sum(axis=0)
        grads["E"] = np.zeros_like(p["E"])
        np.add.at(grads["E"], idx, dX)
        np.add.at(grads["E"], idx[:, -1], d_e_last)
        return float(loss), grads

    # -- training --------------------------------------------------------
    def train(self, idx: np.ndarray, targets: np.ndarray,
              epochs: int = 30, lr: float = 0.008, batch_size: int = 256,
              weight_decay: float = 1e-4, seed: int = 42) -> list[float]:
        rng = np.random.default_rng(seed)
        losses = []
        for epoch in range(epochs):
            order = rng.permutation(len(idx))
            epoch_losses = []
            for start in range(0, len(idx), batch_size):
                batch = order[start:start + batch_size]
                loss, grads = self.loss_and_grads(idx[batch], targets[batch])
                epoch_losses.append(loss)
                # Adam update with decoupled-style weight decay on matrices
                self._step += 1
                for name, param in self.params.items():
                    grad = np.clip(grads[name], -5, 5)
                    if param.ndim == 2:
                        grad = grad + weight_decay * param
                    self._m[name] = 0.9 * self._m[name] + 0.1 * grad
                    self._v[name] = 0.999 * self._v[name] + 0.001 * grad ** 2
                    m_hat = self._m[name] / (1 - 0.9 ** self._step)
                    v_hat = self._v[name] / (1 - 0.999 ** self._step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            if epoch % 10 == 0 or epoch == epochs - 1:
                losses.append(round(float(np.mean(epoch_losses)), 3))
        return losses

    def predict_proba(self, idx: np.ndarray) -> np.ndarray:
        logits, _ = self._forward(idx)
        return self._softmax(logits)

    def accuracy(self, idx: np.ndarray, targets: np.ndarray) -> float:
        return float((self.predict_proba(idx).argmax(axis=1) == targets).mean())

    def perplexity(self, idx: np.ndarray, targets: np.ndarray) -> float:
        probs = self.predict_proba(idx)
        return round(float(np.exp(-np.log(
            probs[np.arange(len(targets)), targets] + 1e-12).mean())), 2)


def build_dataset(text: str, context: int = 6):
    tokens = tokenize(text)
    vocabulary = sorted(set(tokens))
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    ids = [token_to_id[token] for token in tokens]
    X = np.array([ids[i:i + context] for i in range(len(ids) - context)])
    y = np.array([ids[i + context] for i in range(len(ids) - context)])
    return X, y, vocabulary, token_to_id


def generate(model: NeuralLanguageModel, prompt: str, vocabulary: list[str],
             token_to_id: dict[str, int], max_tokens: int = 30,
             temperature: float = 0.8, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    ids = [token_to_id[t] for t in tokenize(prompt) if t in token_to_id]
    if not ids:
        ids = [token_to_id["artificial"]]
    generated = list(ids)
    for _ in range(max_tokens):
        context_ids = generated[-model.context:]
        context_ids = [context_ids[0]] * (model.context - len(context_ids)) + context_ids
        probs = model.predict_proba(np.array([context_ids]))[0]
        scaled = probs ** (1 / max(temperature, 0.01))
        scaled = scaled / scaled.sum()
        next_id = int(rng.choice(len(vocabulary), p=scaled))
        generated.append(next_id)
        if vocabulary[next_id] in {".", "!", "?"} and len(generated) > len(ids) + 8:
            break
    words = [vocabulary[i] for i in generated]
    text = " ".join(words).replace(" .", ".").replace(" !", "!").replace(" ?", "?")
    return text.capitalize()
