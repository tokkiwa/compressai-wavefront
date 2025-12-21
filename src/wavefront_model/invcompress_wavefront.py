"""Wavefront-parallelized InvCompress models.

This module provides wavefront-parallelized versions of InvCompress:
    - InvCompressWaveFrontV2: Optimized mixin-based implementation
    - InvCompressWaveFrontV3: TorchRans C++ extension for fastest entropy coding

Reference:
    Yueqi Xie, Ka Leong Cheng, Qifeng Chen:
    "Enhanced Invertible Encoding for Learned Image Compression"
    https://arxiv.org/abs/2108.03690

Usage:
    >>> model = InvCompressWaveFrontV3(N=192)  # Recommended
    >>> model.load_state_dict(checkpoint)
    >>> model.eval().cuda()
    >>> 
    >>> with torch.no_grad():
    ...     out = model.compress_wavefront(x)
    ...     rec = model.decompress_wavefront(out["strings"], out["shape"])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any

from .wavefront_mixin_v2 import WaveFrontMixinV2
from .wavefront_mixin_v3 import WaveFrontMixinV3
from .invcompress import InvCompress


class _FuncModule(nn.Module):
    """Wraps a plain function so it can live in nn.Module slots."""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


class InvCompressWaveFrontV2(WaveFrontMixinV2, InvCompress):
    """InvCompress with V2 wavefront parallelization.
    
    Performance (vs original):
        - Kodak: ~13× faster (0.61s vs 8.2s)
        - Tecnick: ~22× faster (1.4s vs 31s)
        - CLIC: ~28× faster (1.9s vs 52s)
    """

    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        self.g_a = _FuncModule(self.g_a_func)
        self.g_s = _FuncModule(self.g_s_func)

    def compress_wavefront(self, x):
        """Override to align params spatial size with y for InvCompress."""
        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = y.size(2)
        y_width = y.size(3)
        params = params[:, :, :y_height, :y_width]

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            if y_hat.is_cuda:
                string = self._compress_ar_wavefront_optimized(
                    y_hat[i:i+1], params[i:i+1],
                    y_height, y_width, kernel_size, padding,
                )
            else:
                string = self._compress_ar_sequential(
                    y_hat[i:i+1], params[i:i+1],
                    y_height, y_width, kernel_size, padding,
                )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": {"z": z.size()[-2:], "y": (y_height, y_width)}}

    def decompress_wavefront(self, strings, shape):
        """Override to use stored y_shape when available."""
        assert isinstance(strings, list) and len(strings) == 2

        if isinstance(shape, dict):
            z_shape = shape.get("z")
            y_shape = shape.get("y")
        else:
            z_shape = shape
            y_shape = None

        z_hat = self.entropy_bottleneck.decompress(strings[1], z_shape)
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        if y_shape is None:
            y_height = params.size(2)
            y_width = params.size(3)
        else:
            y_height, y_width = y_shape
            params = params[:, :, :y_height, :y_width]

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            if z_hat.is_cuda:
                self._decompress_ar_wavefront_optimized(
                    y_string,
                    y_hat[i:i+1],
                    params[i:i+1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            else:
                self._decompress_ar_sequential(
                    y_string,
                    y_hat[i:i+1],
                    params[i:i+1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


class InvCompressWaveFrontV3(WaveFrontMixinV3, InvCompress):
    """InvCompress with V3 wavefront parallelization (TorchRans C++ extension).
    
    Uses custom TorchRans C++ extension for ~2× faster than V2.
    
    Performance (vs original):
        - Kodak: ~27× faster (0.31s vs 8.2s)
        - Tecnick: ~42× faster (0.73s vs 31s)
        - CLIC: ~52× faster (1.0s vs 52s)
    """

    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        self.g_a = _FuncModule(self.g_a_func)
        self.g_s = _FuncModule(self.g_s_func)

    def compress_wavefront(self, x: torch.Tensor) -> Dict[str, Any]:
        """Override to align params spatial size with y for InvCompress."""
        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = y.size(2)
        y_width = y.size(3)
        params = params[:, :, :y_height, :y_width]

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            string = self._compress_ar_wavefront_v3(
                y_hat[i:i+1], params[i:i+1],
                y_height, y_width, kernel_size, padding,
            )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress_wavefront(
        self, strings: List[List[bytes]], shape: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        """Override to align params spatial size with y for InvCompress."""
        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * 4
        y_width = z_hat.size(3) * 4
        params = params[:, :, :y_height, :y_width]

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar_wavefront_v3(
                y_string,
                y_hat[i:i+1],
                params[i:i+1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


# Backward compatibility alias
InvCompressWaveFront = InvCompressWaveFrontV2

