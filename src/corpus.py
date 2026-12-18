"""Deterministic synthetic corpus about AI, generated from templates.

A small hand-written corpus is too easy for a neural model to memorise.
Generating thousands of varied sentences from templates gives the model
real patterns to generalise from, while keeping the project self-contained
and reproducible.
"""
from __future__ import annotations

import random

SUBJECTS = [
    "the model", "the neural network", "the language model", "the agent",
    "the engineer", "the data scientist", "the system", "the chatbot",
    "the transformer", "the algorithm",
]
VERBS = [
    "learns", "predicts", "generates", "analyses", "processes",
    "understands", "creates", "improves", "evaluates", "retrieves",
]
OBJECTS = [
    "patterns from data", "the next token", "useful answers",
    "text and images", "complex questions", "relevant documents",
    "accurate predictions", "new content", "hidden features",
    "meaningful representations",
]
CONTEXTS = [
    "during training", "at inference time", "with attention",
    "using gradient descent", "from examples", "step by step",
    "with careful evaluation", "in production", "for the user",
    "with less data",
]
TOPICS = [
    "machine learning", "deep learning", "generative ai",
    "natural language processing", "computer vision", "agentic ai",
    "retrieval augmented generation", "prompt engineering",
    "data science", "artificial intelligence",
]
CLAIMS = [
    "helps engineers build intelligent products",
    "needs clean data and careful evaluation",
    "improves with more training examples",
    "combines mathematics with programming",
    "is changing how software is built",
    "requires practice and strong fundamentals",
    "works best with clear goals and feedback",
    "turns raw data into useful decisions",
]


def generate_corpus(sentences: int = 2500, seed: int = 42) -> str:
    rng = random.Random(seed)
    lines = []
    for _ in range(sentences):
        kind = rng.randrange(3)
        if kind == 0:
            sentence = (
                f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} "
                f"{rng.choice(OBJECTS)} {rng.choice(CONTEXTS)}."
            )
        elif kind == 1:
            sentence = f"{rng.choice(TOPICS)} {rng.choice(CLAIMS)}."
        else:
            sentence = (
                f"when {rng.choice(SUBJECTS)} {rng.choice(VERBS)} "
                f"{rng.choice(OBJECTS)}, the result improves "
                f"{rng.choice(CONTEXTS)}."
            )
        lines.append(sentence)
    return " ".join(lines)
