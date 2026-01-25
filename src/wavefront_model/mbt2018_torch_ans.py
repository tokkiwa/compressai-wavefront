"""MBT2018 (JointAR) with TorchRans C++ extension for entropy coding.

This keeps the original raster-scan AR order, but replaces Python list-based
RANS calls with tensorized TorchRans calls for faster encode/decode.
"""

from typing import Dict, List, Tuple, Any

import torch
import torch.nn.functional as F

from compressai.models.google import JointAutoregressiveHierarchicalPriors

# Try to import TorchRans extension
try:
    from .torch_ans import TorchRansEncoder, TorchRansDecoder
    HAS_TORCH_ANS = True
except ImportError:
    HAS_TORCH_ANS = False
    print("Warning: torch_ans extension not available")


class MBT2018TorchRans(JointAutoregressiveHierarchicalPriors):
    """MBT2018 with TorchRans for faster entropy coding (raster order)."""

    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)
        self._cdf_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_cdf_tensors(self):
        cache_key = "gaussian_conditional"
        if cache_key not in self._cdf_cache:
            gc = self.gaussian_conditional
            cdfs = gc.quantized_cdf.int().contiguous()
            cdfs_sizes = gc.cdf_length.int().contiguous()
            offsets = gc.offset.int().contiguous()
            self._cdf_cache[cache_key] = (cdfs, cdfs_sizes, offsets)
        return self._cdf_cache[cache_key]

    def _compress_ar_torch_ans(
        self, y_hat: torch.Tensor, params: torch.Tensor, height: int, width: int, kernel_size: int, padding: int
    ) -> bytes:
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

    def _decompress_ar_torch_ans(
        self, string: bytes, y_hat: torch.Tensor, params: torch.Tensor, height: int, width: int, kernel_size: int, padding: int
    ) -> None:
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

    def compress(self, x: torch.Tensor) -> Dict[str, Any]:
        if not HAS_TORCH_ANS:
            return super().compress(x)

        y = self.g_a(x)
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

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        if not HAS_TORCH_ANS:
            return super().decompress(strings, shape)

        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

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
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}

