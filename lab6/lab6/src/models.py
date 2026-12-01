"""DCGAN generator and discriminator used in Lab 6."""

from __future__ import annotations

import torch
from torch import nn


class Generator(nn.Module):
    """Map a latent vector ``(N, z_dim)`` to images ``(N, 1, 28, 28)``."""

    def __init__(self, z_dim: int = 100, base_channels: int = 32):
        super().__init__()
        if z_dim <= 0 or base_channels <= 0:
            raise ValueError("z_dim and base_channels must be positive")
        self.z_dim = z_dim
        # TODO: build the three-layer transposed-convolution generator.
        raise NotImplementedError

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # TODO: validate, reshape to NCHW, and run self.net.
        raise NotImplementedError


class Discriminator(nn.Module):
    """Return one real/fake logit per input image (no sigmoid layer)."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")
        # TODO: build the three-layer convolutional discriminator (no sigmoid).
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: validate shape and return one logit per image.
        raise NotImplementedError


def weights_init(module: nn.Module) -> None:
    """DCGAN initialization: conv N(0, .02), batch-norm N(1, .02)."""

    # TODO: implement the DCGAN initialization rules from the handout.
    raise NotImplementedError
