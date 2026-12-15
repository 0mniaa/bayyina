"""Pooling and normalisation, kept separate from any model runtime so they can be tested.

Which pooling a model wants is a property of the model, not a universal rule: BGE-M3 is CLS,
E5 wants the mean of the attention mask, Qwen3-Embedding wants the last token. Getting it
wrong still produces unit-length vectors that look fine and retrieve badly, which is why this
is configuration and why these functions are tested on their own.
"""

from __future__ import annotations

import numpy as np


def pool_hidden(hidden: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Reduce (batch, sequence, dimension) hidden states to (batch, dimension)."""
    if hidden.ndim != 3:
        raise ValueError(f"hidden states must be 3-dimensional, got shape {hidden.shape}")
    if mask.shape[:2] != hidden.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match hidden states {hidden.shape}")

    if mode == "cls":
        return hidden[:, 0, :]
    if mode == "mean":
        weights = mask[..., None].astype(np.float32)
        total = weights.sum(axis=1)
        return (hidden * weights).sum(axis=1) / np.clip(total, 1e-6, None)
    if mode == "last_token":
        # the last position that is actually attended to, not the last padded slot
        lengths = np.clip(mask.sum(axis=1).astype(int) - 1, 0, None)
        return hidden[np.arange(hidden.shape[0]), lengths, :]
    raise ValueError(f"unknown pooling mode {mode!r}; expected cls, mean or last_token")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)
