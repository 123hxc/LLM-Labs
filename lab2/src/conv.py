from __future__ import annotations

import numpy as np

from src.im2col import col2im, conv_output_size, im2col


def conv_forward_naive(x, w, b, conv_param):
    """Direct convolution with explicit loops. Slow but obviously correct.

    This exists as a reference to check the im2col version against. Never use
    it for anything but small test inputs.
 
    Inputs:
    - x: (N, C, H, W)
    - w: (F, C, HH, WW)
    - b: (F,)
    - conv_param: dict with 'stride' and 'pad'

    Returns a tuple of:
    - out: (N, F, out_h, out_w)
    - cache: (x, w, b, conv_param)
    """
    stride, pad = conv_param["stride"], conv_param["pad"]
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    out_h, out_w = conv_output_size(H, W, HH, WW, stride, pad)
    raise NotImplementedError

    # return out, (x, w, b, conv_param)


def conv_forward(x, w, b, conv_param):
    """Convolution via im2col plus one matrix multiply.

    Numerically identical to conv_forward_naive but orders of magnitude
    faster, because it hands the work to a single optimized GEMM call.

    Returns a tuple of (out, cache).
    """
    stride, pad = conv_param["stride"], conv_param["pad"]
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    out_h, out_w = conv_output_size(H, W, HH, WW, stride, pad)
    raise NotImplementedError

    # return out, (x, w, b, conv_param, col, w_col)


def conv_backward(dout, cache):
    """Backward pass for the im2col convolution.

    Once the forward pass is a matrix multiply, its backward pass is the same
    pair of matrix multiplies as an affine layer. The only extra work is
    folding the gradient of the patch matrix back into the image layout,
    which is what col2im does.

    Inputs:
    - dout: (N, F, out_h, out_w)
    - cache: from conv_forward

    Returns a tuple of (dx, dw, db).
    """
    x, w, b, conv_param, col, w_col = cache
    stride, pad = conv_param["stride"], conv_param["pad"]
    F, C, HH, WW = w.shape
    raise NotImplementedError

