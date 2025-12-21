"""InvCompress with Wavefront Parallelization V3.

Uses TorchRans C++ extension for faster entropy coding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any

from .wavefront_mixin_v3 import WaveFrontMixinV3
from .invcompress import InvCompress


class _FuncModule(nn.Module):
    """Wraps a plain function so it can live in nn.Module slots."""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


class InvCompressWaveFrontV3(WaveFrontMixinV3, InvCompress):
    """InvCompress with V3 Wavefront parallelization (TorchRans C++ extension).
    
    Performance (Kodak avg):
        - V2: ~611ms total
        - V3: ~260ms total (2.4× faster)
    """
    
    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        
        # InvCompress は g_a / g_s を None に設定しているため、
        # WaveFrontMixin が使用できるように nn.Module でラップしてマッピングする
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

        # Align params to y spatial dims (h_s may produce larger map)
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
        
        # Align params to y spatial dims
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
