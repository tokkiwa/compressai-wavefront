import torch
import torch.nn as nn

from .wavefront_mixin import WaveFrontMixin
from .invcompress import InvCompress


class _FuncModule(nn.Module):
    """Wraps a plain function so it can live in nn.Module slots."""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

class InvCompressWaveFront(WaveFrontMixin, InvCompress):
    """
    InvCompress に Wavefront 並列化処理を追加したクラス。
    """
    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        
        # InvCompress は g_a / g_s を None に設定しているため、
        # WaveFrontMixin が使用できるように nn.Module でラップしてマッピングする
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

        # Align params to y spatial dims (h_s may produce larger map)
        y_height = y.size(2)
        y_width = y.size(3)
        params = params[:, :, :y_height, :y_width]

        y_hat = torch.nn.functional.pad(y, (padding, padding, padding, padding))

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

        y_hat = torch.nn.functional.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}
