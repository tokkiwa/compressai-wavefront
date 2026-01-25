import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import warnings
from compressai.models.google import JointAutoregressiveHierarchicalPriors
from .invcompress_utils import *
from compressai.layers import *
from compressai.models.waseda import Cheng2020Anchor

class InvCompress(Cheng2020Anchor):
    def __init__(self, N=192, **kwargs):
        super().__init__(N=N)
        self.g_a = None
        self.g_s = None
        self.enh = EnhModule(64)
        self.inv = InvComp(M=N)
        self.attention = AttModule(N)
        

    def g_a_func(self, x):
        x = self.enh(x)
        x = self.inv(x)
        x = self.attention(x)
        return x

    def g_s_func(self, x):
        x = self.attention(x, rev = True)
        x = self.inv(x, rev=True)
        x = self.enh(x, rev=True)
        return x

    def forward(self, x):
        y = self.g_a_func(x)
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        params = self.h_s(z_hat)

        y_hat = self.gaussian_conditional.quantize(
            y, "noise" if self.training else "dequantize"
        )
        ctx_params = self.context_prediction(y_hat)
        gaussian_params = self.entropy_parameters(
            torch.cat((params, ctx_params), dim=1)
        )
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        _, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)
        x_hat = self.g_s_func(y_hat)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods}
        }

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["h_a.0.weight"].size(0)
        net = cls(N)
        net.load_state_dict(state_dict)
        return net

    def compress(self, x):
        if next(self.parameters()).device != torch.device("cpu"):
            warnings.warn(
                "Inference on GPU is not recommended for the autoregressive "
                "models (the entropy coder is run sequentially on CPU)."
            )

        y = self.g_a_func(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        # Use actual y dimensions instead of z_hat.size * s to handle rounding correctly
        y_height = y.size(2)
        y_width = y.size(3)

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            string = self._compress_ar(
                y_hat[i : i + 1],
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:], "y_shape": y.size()[-2:], "y": y}

    def decompress(self, strings, shape, y_shape=None):
        assert isinstance(strings, list) and len(strings) == 2

        if next(self.parameters()).device != torch.device("cpu"):
            warnings.warn(
                "Inference on GPU is not recommended for the autoregressive "
                "models (the entropy coder is run sequentially on CPU)."
            )

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        # Use provided y_shape if available, otherwise fall back to z_hat.size * s
        if y_shape is not None:
            y_height, y_width = y_shape
        else:
            y_height = z_hat.size(2) * s
            y_width = z_hat.size(3) * s

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar(
                y_string,
                y_hat[i : i + 1],
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s_func(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


# TorchRans raster-scan variant (original compress/decompress with tensorized RANS)
try:
    from .torch_ans import TorchRansEncoder, TorchRansDecoder
    _HAS_TORCH_ANS = True
except ImportError:
    _HAS_TORCH_ANS = False


class InvCompressTorchRans(InvCompress):
    """InvCompress with TorchRans for faster entropy coding (raster order)."""

    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        self._cdf_cache = {}

    def _get_cdf_tensors(self):
        cache_key = "gaussian_conditional"
        if cache_key not in self._cdf_cache:
            gc = self.gaussian_conditional
            cdfs = gc.quantized_cdf.int().contiguous()
            cdfs_sizes = gc.cdf_length.int().contiguous()
            offsets = gc.offset.int().contiguous()
            self._cdf_cache[cache_key] = (cdfs, cdfs_sizes, offsets)
        return self._cdf_cache[cache_key]

    def _compress_ar_torch_ans(self, y_hat, params, height, width, kernel_size, padding):
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        device = y_hat.device
        M = y_hat.size(1)
        encoder = TorchRansEncoder()

        total_pixels = height * width
        all_symbols = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        all_indexes = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        pixel_idx = 0

        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self.gaussian_conditional.build_indexes(scales_hat)

                y_val = y_hat[:, :, h + padding, w + padding]
                y_q = self.gaussian_conditional.quantize(y_val, "symbols", means_hat)
                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                all_symbols[pixel_idx] = y_q.squeeze().int()
                all_indexes[pixel_idx] = indexes.squeeze().int()
                pixel_idx += 1

        symbols_flat = all_symbols.reshape(-1).contiguous()
        indexes_flat = all_indexes.reshape(-1).contiguous()
        encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        return encoder.flush()

    def _decompress_ar_torch_ans(self, string, y_hat, params, height, width, kernel_size, padding):
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        device = y_hat.device
        decoder = TorchRansDecoder()
        decoder.set_stream(string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask

        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self.gaussian_conditional.build_indexes(scales_hat)
                indexes_tensor = indexes.squeeze().int().contiguous()

                rv = decoder.decode_stream(indexes_tensor, cdfs, cdfs_sizes, offsets)
                rv = rv.to(device=device, dtype=y_hat.dtype).reshape(means_hat.shape)

                y_hat[:, :, h + padding, w + padding] = rv + means_hat

    def compress(self, x):
        if not _HAS_TORCH_ANS:
            return super().compress(x)

        y = self.g_a_func(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2
        y_height = y.size(2)
        y_width = y.size(3)

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            string = self._compress_ar_torch_ans(
                y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
            )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:], "y_shape": y.size()[-2:], "y": y}

    def decompress(self, strings, shape, y_shape=None):
        if not _HAS_TORCH_ANS:
            return super().decompress(strings, shape, y_shape=y_shape)

        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        if y_shape is not None:
            y_height, y_width = y_shape
        else:
            y_height = z_hat.size(2) * 4
            y_width = z_hat.size(3) * 4

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar_torch_ans(
                y_string, y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
            )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s_func(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}
