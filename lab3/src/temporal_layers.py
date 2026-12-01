from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
Cache = Any


def temporal_affine_forward(h: Array, W: Array, b: Array) -> tuple[Array, Cache]:
    """Apply the same affine layer to the hidden state at every time step.

    Args:
        h: hidden states, shape (N, T, H).
        W: weights, shape (H, M).
        b: bias, shape (M,).

    Returns:
        out: shape (N, T, M), with out[:, t] = h[:, t] @ W + b for every t.
        cache: values needed by temporal_affine_backward.
    """
    raise NotImplementedError


def temporal_affine_backward(dout: Array, cache: Cache) -> tuple[Array, Array, Array]:
    """Backward pass for temporal_affine_forward.

    Args:
        dout: upstream gradient, shape (N, T, M).
        cache: the cache returned by temporal_affine_forward.

    Returns:
        dh: gradient w.r.t. h, shape (N, T, H).
        dW: gradient w.r.t. W, shape (H, M).
        db: gradient w.r.t. b, shape (M,).
    """
    raise NotImplementedError


def temporal_softmax_loss(scores: Array, y: IntArray) -> tuple[float, Array]:
    """Softmax cross-entropy at every time step, averaged over all of them.

    Every one of the N * T positions is an independent classification
    problem, and the loss is the mean over all N * T of them -- not the sum
    over time. With this convention the loss of an untrained model is about
    log(C) no matter how long the sequences are.

    Args:
        scores: unnormalized class scores, shape (N, T, C).
        y: correct class index at every position, integer array of shape
            (N, T) with entries in [0, C).

    Returns:
        loss: the mean cross-entropy, a Python float.
        dscores: gradient of the loss w.r.t. scores, shape (N, T, C).
    """
    raise NotImplementedError
