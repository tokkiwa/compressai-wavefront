"""Wavefront parallelization mixin (V1, legacy diagonal implementation).

This inlines the original wavefront logic from the legacy MBT2018/Cheng2020
classes so we can reuse it via multiple inheritance.
"""

import torch
import torch.nn.functional as F
from compressai.ans import BufferedRansEncoder, RansDecoder


class WaveFrontMixinV1:
    """Provides compress_wavefront/decompress_wavefront (legacy diagonal)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # caches reused across images of same shape
        self._diag_cache = {}
        self._flat_indices_cache = {}

    # Helpers copied from legacy classes
    def _get_diag_indices(self, height, width, device):
        diag_factor = 3
        max_diag = (height - 1) * diag_factor + (width - 1)
        diag_indices = []
        for diag in range(max_diag + 1):
            h_coords = []
            w_coords = []
            for h in range(height):
                w = diag - h * diag_factor
                if 0 <= w < width:
                    h_coords.append(h)
                    w_coords.append(w)
            if h_coords:
                diag_indices.append(
                    (
                        torch.tensor(h_coords, device=device, dtype=torch.long),
                        torch.tensor(w_coords, device=device, dtype=torch.long),
                    )
                )
        return diag_indices

    def _get_flat_update_indices(self, height, width, padding, M, device):
        cache_key = (height, width, padding, M)
        if cache_key not in self._flat_indices_cache:
            padded_width = width + 2 * padding
            diag_indices = self._get_diag_indices(height, width, device)

            flat_indices_list = []
            for h_coords, w_coords in diag_indices:
                flat_idx = (h_coords + padding) * padded_width + (w_coords + padding)
                flat_indices_list.append(flat_idx)

            self._flat_indices_cache[cache_key] = flat_indices_list

        cached = self._flat_indices_cache[cache_key]
        if cached and cached[0].device != device:
            self._flat_indices_cache[cache_key] = [idx.to(device) for idx in cached]

        return self._flat_indices_cache[cache_key]

    # Public API (legacy diagonal version)
    def compress_wavefront(self, x):
        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        s = 4  # Downsampling factor
        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            string = self._compress_ar_wavefront(
                y_hat[i : i + 1],
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress_wavefront(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        s = 4
        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar_wavefront(
                y_string,
                y_hat[i : i + 1],
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}

    # Internal AR routines (legacy diagonal)
    def _compress_ar_wavefront(
        self, y_hat, params, height, width, kernel_size, padding
    ):
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()

        encoder = BufferedRansEncoder()
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device

        y_original = y_hat.clone()
        symbols_list = []
        indexes_list = []

        for h_coords, w_coords in self._get_diag_indices(height, width, device):
            y_crops = y_hat[:, :, h_coords[:, None] + torch.arange(kernel_size, device=device), :]
            y_crops = y_crops[:, :, :, w_coords[:, None] + torch.arange(kernel_size, device=device)]
            ctx_p = F.conv2d(y_crops, masked_weight, bias=self.context_prediction.bias)

            p = params[:, :, h_coords, w_coords]
            gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
            scales_hat, means_hat = gaussian_params.chunk(2, 1)

            indexes = self.gaussian_conditional.build_indexes(scales_hat)

            y_vals = y_original[:, :, h_coords + padding, w_coords + padding]
            y_q = self.gaussian_conditional.quantize(
                y_vals, "symbols", means_hat
            )

            y_hat[:, :, h_coords + padding, w_coords + padding] = y_q + means_hat

            symbols_list.extend(y_q.squeeze().tolist())
            indexes_list.extend(indexes.squeeze().tolist())

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        return encoder.flush()

    def _decompress_ar_wavefront(
        self, y_string, y_hat, params, height, width, kernel_size, padding
    ):
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()

        decoder = RansDecoder()
        decoder.set_stream(y_string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device

        for h_coords, w_coords in self._get_diag_indices(height, width, device):
            # Gather patches
            y_crops = y_hat[:, :, h_coords[:, None] + torch.arange(kernel_size, device=device), :]
            y_crops = y_crops[:, :, :, w_coords[:, None] + torch.arange(kernel_size, device=device)]
            ctx_p = F.conv2d(y_crops, masked_weight, bias=self.context_prediction.bias)

            p = params[:, :, h_coords, w_coords]
            gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
            scales_hat, means_hat = gaussian_params.chunk(2, 1)

            indexes = self.gaussian_conditional.build_indexes(scales_hat)

            rv = decoder.decode_stream(
                indexes.squeeze().tolist(), cdf, cdf_lengths, offsets
            )
            rv = torch.Tensor(rv).reshape(1, -1, 1, 1).to(device)
            rv = self.gaussian_conditional.dequantize(rv, means_hat)

            y_hat[:, :, h_coords + padding, w_coords + padding] = rv.squeeze()
