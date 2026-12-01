from __future__ import annotations

import numpy as np


def affine_forward(x, w, b):
    """Forward pass for an affine (fully connected) layer.

    Inputs:
    - x: (N, d_1, ..., d_k), flattened internally to (N, D) with D = prod(d_i)
    - w: (D, M)
    - b: (M,)

    Returns a tuple of:
    - out: (N, M)
    - cache: (x, w, b)
    """
    raise NotImplementedError


def affine_backward(dout, cache):
    """Backward pass for an affine layer.

    Inputs:
    - dout: (N, M) upstream gradient
    - cache: (x, w, b) from affine_forward

    Returns a tuple of:
    - dx: same shape as x
    - dw: (D, M)
    - db: (M,)
    """
    x, w, b = cache
    raise NotImplementedError


def relu_forward(x):
    """ReLU forward pass. Returns (out, cache)."""
    raise NotImplementedError


def relu_backward(dout, cache):
    """ReLU backward pass. Gradient is zero where the input was non-positive."""
    x = cache
    raise NotImplementedError


def softmax_loss(scores, y):
    """Softmax cross-entropy loss and its gradient w.r.t. scores.

    Inputs:
    - scores: (N, C)
    - y: (N,) integer labels in [0, C)

    Returns a tuple of:
    - loss: float
    - dscores: (N, C)
    """
    raise NotImplementedError
