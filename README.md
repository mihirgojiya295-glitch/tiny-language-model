# Tiny Language Model — Neural LM with Self-Attention from Scratch

A miniature language model that implements the core ideas behind LLMs **from scratch in NumPy** — no PyTorch, no TensorFlow, no autograd framework. Every gradient is derived and coded manually, and verified against numerical gradients in the tests.

## Architecture

```
tokens → token embeddings + positional embeddings
       → causal scaled dot-product self-attention  (Attention(Q,K,V) = softmax(QKᵀ/√d)·V)
       → MLP head → softmax over vocabulary
```

- Manual backpropagation through embeddings, attention, and the MLP head
- Adam optimiser with mini-batch training and weight decay
- Temperature sampling for generation (low = safe, high = creative)
- N-gram language model included as a classical baseline for comparison
- Deterministic synthetic AI corpus generator (2,500 sentences, ~26k samples) so the model learns patterns instead of memorising a tiny text file

## Results

| Metric | Value |
|---|---|
| Vocabulary | 114 tokens |
| Training samples | 25,855 |
| Next-token test accuracy | **67.1%** |
| Test perplexity | **2.47** |
| Loss | 1.99 → 0.87 |

Example generation:

```
Prompt: machine learning
Neural LM: Machine learning turns raw data into useful decisions. When the
engineer generates the next token the result improves at inference time.
```

## How to run

```bash
pip install -r requirements.txt
python main.py --prompt "the agent" --temperature 0.7 --epochs 30
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests include a **numerical gradient check** of the hand-derived backpropagation, generation determinism, perplexity ordering, and attention weights summing to 1.

## Concepts used

Tokenisation · embeddings · positional encoding · causal self-attention · backpropagation · Adam · temperature sampling · perplexity · n-gram backoff

## Future improvements

- Multi-block Transformer with layer normalisation and residual connections
- Byte-pair encoding (BPE) tokeniser
- Train on a real text corpus

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
