"""Embedder interface for the optional vector leg. The vault never ships a model.

Anything with ``embed(texts) -> list[list[float]]`` works (a local GGUF/ONNX
embedder wrapped by the caller). ``HashingEmbedder`` is a deterministic,
dependency-free feature-hashing embedder: lexical, not semantic. It exists so
the vector path is testable offline and works with no model at all.
"""
from __future__ import annotations

import hashlib
import math
from typing import Protocol

from .text import content_words


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in content_words(text):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0 if digest[4] & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))
