"""Small diagnostics that do not require a pretrained evaluation network."""

from __future__ import annotations

import torch


def batch_diversity(images: torch.Tensor) -> torch.Tensor:
    """Average per-pixel standard deviation across a generated batch."""

    if images.ndim != 4:
        raise ValueError("images must have shape (N, C, H, W)")
    return images.std(dim=0, correction=0).mean()


def interpolate_latents(z_start: torch.Tensor, z_end: torch.Tensor, steps: int) -> torch.Tensor:
    """Linearly interpolate between equally shaped latent vectors, endpoints included."""

    # TODO: return an endpoint-inclusive linear interpolation.
    raise NotImplementedError
