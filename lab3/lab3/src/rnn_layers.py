from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# Whatever a forward function saves for its backward function. Callers treat
# it as opaque and only ever pass it straight back, so its contents are up to
# you.
Cache = Any


def rnn_step_forward(
    x: Array, prev_h: Array, Wx: Array, Wh: Array, b: Array
) -> tuple[Array, Cache]:
    """Run one time step of a vanilla (tanh) RNN.

    Computes next_h = tanh(x @ Wx + prev_h @ Wh + b) for a whole minibatch
    at once.

    Args:
        x: input at this time step, shape (N, D).
        prev_h: hidden state from the previous time step, shape (N, H).
        Wx: input-to-hidden weights, shape (D, H).
        Wh: hidden-to-hidden weights, shape (H, H).
        b: bias, shape (H,).

    Returns:
        next_h: the new hidden state, shape (N, H).
        cache: values needed by rnn_step_backward.
    """
    raise NotImplementedError


def rnn_step_backward(
    dnext_h: Array, cache: Cache
) -> tuple[Array, Array, Array, Array, Array]:
    """Backward pass for one time step of a vanilla RNN.

    Args:
        dnext_h: gradient of the loss w.r.t. next_h, shape (N, H).
        cache: the cache returned by rnn_step_forward.

    Returns:
        dx: gradient w.r.t. x, shape (N, D).
        dprev_h: gradient w.r.t. prev_h, shape (N, H).
        dWx: gradient w.r.t. Wx, shape (D, H).
        dWh: gradient w.r.t. Wh, shape (H, H).
        db: gradient w.r.t. b, shape (H,).
    """
    raise NotImplementedError


def rnn_forward(
    x: Array, h0: Array, Wx: Array, Wh: Array, b: Array
) -> tuple[Array, Cache]:
    """Run a vanilla RNN over a whole sequence.

    The same Wx, Wh and b are used at every time step.

    Args:
        x: input sequence, shape (N, T, D). x[:, t] is the input at step t.
        h0: initial hidden state, shape (N, H).
        Wx: input-to-hidden weights, shape (D, H).
        Wh: hidden-to-hidden weights, shape (H, H).
        b: bias, shape (H,).

    Returns:
        h: hidden states for all time steps, shape (N, T, H). h[:, t] is the
            state right after reading x[:, t]; h0 itself is not included.
        cache: values needed by rnn_backward.
    """
    raise NotImplementedError


def rnn_backward(dh: Array, cache: Cache) -> tuple[Array, Array, Array, Array, Array]:
    """Backpropagation through time for a vanilla RNN.

    Args:
        dh: upstream gradients of the loss w.r.t. every hidden state, shape
            (N, T, H). dh[:, t] holds only the gradient that reaches h[:, t]
            from the layers above it (for example the output layer at step t).
            The gradient that reaches h[:, t] through h[:, t + 1] is NOT
            included -- computing that is this function's job.
        cache: the cache returned by rnn_forward.

    Returns:
        dx: gradient w.r.t. the input sequence, shape (N, T, D).
        dh0: gradient w.r.t. the initial hidden state, shape (N, H).
        dWx: gradient w.r.t. Wx, shape (D, H).
        dWh: gradient w.r.t. Wh, shape (H, H).
        db: gradient w.r.t. b, shape (H,).
    """
    raise NotImplementedError
