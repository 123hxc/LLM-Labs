from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.tensor import Tensor, softmax_cross_entropy


class Linear:
    """A fully connected layer: out = X @ W + b.

    Mirrors torch.nn.Linear, except that the weight is stored as
    (in_features, out_features) so that the forward pass reads left to
    right with no transpose.

    Attributes:
        W: Tensor of shape (in_features, out_features).
        b: Tensor of shape (out_features,).
    """

    W: Tensor
    b: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.RandomState | None = None,
    ) -> None:
        """Create the layer and initialize its parameters.

        Weights use Kaiming (He) initialization -- normal noise scaled by
        sqrt(2 / in_features) -- which keeps the signal from shrinking as it
        passes through a stack of ReLU layers. Biases start at zero.

        Args:
            in_features: length of each input vector.
            out_features: length of each output vector.
            rng: source of randomness. Draw the weights from it rather than
                from np.random, so that a fixed seed gives a fixed network.
        """
        rng = np.random.RandomState() if rng is None else rng

        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        """Run the forward pass.

        Args:
            x: Tensor of shape (N, in_features).

        Returns:
            Tensor of shape (N, out_features).
        """
        raise NotImplementedError

    def parameters(self) -> list[Tensor]:
        return [self.W, self.b]


class MLP:
    """A stack of Linear layers with ReLU between them.

    The last layer is left un-activated: it produces the logits that
    softmax_cross_entropy expects.

    Attributes:
        layers: the Linear layers, in forward order. len(sizes) - 1 of them.
    """

    layers: list[Linear]

    def __init__(self, sizes: Sequence[int], rng: np.random.RandomState | None = None) -> None:
        """Build the layer stack.

        Args:
            sizes: widths from input to output, e.g. [2, 32, 32, 2] for a
                network taking 2-D coordinates and emitting 2 class scores.
                Consecutive pairs give each layer's in/out features.
            rng: source of randomness, passed through to each layer.
        """
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        """Run the forward pass.

        Args:
            x: Tensor of shape (N, sizes[0]).

        Returns:
            Tensor of shape (N, sizes[-1]) holding logits -- unnormalized
            and unactivated.
        """
        raise NotImplementedError

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


def predict(model: MLP, X: NDArray[np.float64]) -> NDArray[np.int64]:
    """Pick the highest-scoring class for every row of X.

    Args:
        model: an MLP.
        X: float array of shape (N, D). A plain array, not a Tensor.

    Returns:
        Integer array of shape (N,) holding predicted class indices.
    """
    raise NotImplementedError


def train(
    model: MLP,
    X: NDArray[np.float64],
    y: NDArray[np.int64],
    lr: float,
    num_epochs: int,
    log_every: int = 0,
) -> NDArray[np.float64]:
    """Fit the model by full-batch gradient descent.

    One epoch is: zero every parameter's gradient, run the forward pass,
    compute the loss, call backward, then step every parameter against its
    gradient. This is the same four-line rhythm a PyTorch training loop has.
    Zeroing first is not optional -- grads accumulate with +=, so skipping
    it makes every epoch inherit the last one's gradient.

    Args:
        model: an MLP.
        X: float array of shape (N, D).
        y: integer array of shape (N,) holding class indices.
        lr: learning rate, a positive float.
        num_epochs: number of full-batch steps to take.
        log_every: if positive, print the loss every this many epochs.

    Returns:
        Float array of shape (num_epochs,): the loss at each epoch, each
        recorded *before* the corresponding update, so history[0] is the
        loss of the initial parameters.
    """
    raise NotImplementedError
