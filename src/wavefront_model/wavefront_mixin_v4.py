"""Wavefront Parallelization Mixin V4 (consolidated, mean-fill only).

Features kept:
  - diagonal grouping (diag_group_size)
  - optional masked-mean group fill (use_group_fill + group_fill_masked_mean)

Hyperprior blending, adaptive grouping, refine passes, Triton paths, etc. are removed
for simplicity and stability.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from .wavefront_mixin_v3 import HAS_TORCH_ANS, TorchRansDecoder, TorchRansEncoder, WaveFrontMixinV3


class WaveFrontMixinV4(WaveFrontMixinV3):
    """Wavefront parallelization with cached flat patch indices and optional mean fill."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # cache key: (height, width, padding, group_size)
        self._diag_cache_v4: Dict[Tuple[int, int, int, Any], Tuple[List, List, List]] = {}
        self.diag_group_size: int = getattr(self, "diag_group_size", 1)
        # mean-fill approximation (breaks strict AR order if enabled)
        self.use_group_fill: bool = getattr(self, "use_group_fill", False)
        self.group_fill_masked_mean: bool = getattr(self, "group_fill_masked_mean", False)
        self.group_fill_value: float = getattr(self, "group_fill_value", 0.0)

    # --- helpers ---
    def _get_diag_data_v4(
        self, height: int, width: int, padding: int, device: torch.device, group_size: int
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor], List[torch.Tensor]]:
        """Return grouped diagonals, flat patch indices, and center positions."""
        cache_key = (height, width, padding, group_size)
        if cache_key not in self._diag_cache_v4:
            diag_factor = 3
            max_diag = (height - 1) * diag_factor + (width - 1)
            diag_indices: List[Tuple[torch.Tensor, torch.Tensor]] = []
            flat_patches: List[torch.Tensor] = []
            centers: List[torch.Tensor] = []

            W_padded = width + 2 * padding
            ks = 5
            offset_h = torch.arange(ks)
            offset_w = torch.arange(ks)

            g = max(1, int(group_size))
            h_acc: List[int] = []
            w_acc: List[int] = []

            for diag in range(max_diag + 1):
                h_coords: List[int] = []
                w_coords: List[int] = []
                for h in range(height):
                    w = diag - h * diag_factor
                    if 0 <= w < width:
                        h_coords.append(h)
                        w_coords.append(w)

                if h_coords:
                    h_acc.extend(h_coords)
                    w_acc.extend(w_coords)

                if (diag % g == g - 1) or (diag == max_diag):
                    if h_acc:
                        h_t = torch.tensor(h_acc, dtype=torch.long)
                        w_t = torch.tensor(w_acc, dtype=torch.long)
                        diag_indices.append((h_t, w_t))

                        patch_h = h_t.view(-1, 1, 1) + offset_h.view(1, -1, 1)
                        patch_w = w_t.view(-1, 1, 1) + offset_w.view(1, 1, -1)
                        flat_patch_idx = (patch_h * W_padded + patch_w).reshape(h_t.size(0), -1)
                        flat_patches.append(flat_patch_idx)

                        center_idx = (h_t + padding) * W_padded + (w_t + padding)
                        centers.append(center_idx)

                    h_acc = []
                    w_acc = []

            self._diag_cache_v4[cache_key] = (diag_indices, flat_patches, centers)

        diag_indices, flat_patches, centers = self._diag_cache_v4[cache_key]
        if diag_indices and diag_indices[0][0].device != device:
            diag_indices = [(h.to(device), w.to(device)) for h, w in diag_indices]
            flat_patches = [fp.to(device) for fp in flat_patches]
            centers = [c.to(device) for c in centers]
            self._diag_cache_v4[cache_key] = (diag_indices, flat_patches, centers)
        return diag_indices, flat_patches, centers

    # --- public API ---
    def compress_wavefront(self, x: torch.Tensor) -> Dict[str, Any]:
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

        y_strings: List[bytes] = []
        for i in range(y.size(0)):
            string = self._compress_ar_wavefront_v4(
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

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * 4
        y_width = z_hat.size(3) * 4

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar_wavefront_v4(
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

    # --- internal ---
    def _compress_ar_wavefront_v4(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> bytes:
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        encoder = TorchRansEncoder() if HAS_TORCH_ANS else None
        if not HAS_TORCH_ANS:
            from compressai.ans import BufferedRansEncoder

            encoder = BufferedRansEncoder()
            cdf_list = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths_list = self.gaussian_conditional.cdf_length.tolist()
            offsets_list = self.gaussian_conditional.offset.tolist()

        device = y_hat.device
        M = y_hat.size(1)
        ks2 = kernel_size * kernel_size

        y_original = y_hat.clone()
        diag_indices, flat_patches, centers = self._get_diag_data_v4(
            height, width, padding, device, self.diag_group_size
        )

        total_pixels = height * width
        y_hat_flat = y_hat.view(M, -1)
        all_symbols = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        all_indexes = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        known_mask = torch.zeros(y_hat_flat.size(1), device=device, dtype=torch.bool)

        pixel_idx = 0
        for (h_coords, w_coords), patch_idx, center_idx in zip(diag_indices, flat_patches, centers):
            n_pixels = len(h_coords)
            y_hat_2d = y_hat.view(M, -1)

            if self.use_group_fill:
                patch_flat = patch_idx.reshape(-1)
                patches = y_hat_flat[:, patch_flat].view(M, n_pixels, ks2)
                if self.group_fill_masked_mean:
                    known_patch = known_mask[patch_flat].view(n_pixels, ks2)
                    known_counts = known_patch.sum(dim=1)
                    summed = (patches * known_patch.unsqueeze(0)).sum(dim=-1)
                    mean_fill = summed / torch.clamp(known_counts.unsqueeze(0), min=1)
                    fill_vals = torch.where(
                        known_counts.unsqueeze(0) > 0,
                        mean_fill,
                        torch.full_like(mean_fill, self.group_fill_value),
                    )
                else:
                    fill_vals = torch.full((M, n_pixels), self.group_fill_value, device=device, dtype=y_hat.dtype)
                y_hat_2d.scatter_(1, center_idx.unsqueeze(0).expand(M, -1), fill_vals)

            patches = y_hat_2d[:, patch_idx.reshape(-1)].view(M, n_pixels, ks2)
            patches = patches.permute(1, 0, 2).view(n_pixels, M, kernel_size, kernel_size)
            ctx_p_batch = self._ctx_from_patches(patches)
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

            gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)

            indexes_batch = self._build_indexes_optimized(scales_hat_batch)

            y_vals_batch = y_original[0, :, h_coords + padding, w_coords + padding].t()
            y_q_batch = self.gaussian_conditional.quantize(y_vals_batch, "symbols", means_hat_batch)
            y_hat_updated_batch = y_q_batch + means_hat_batch

            y_hat_flat.scatter_(1, center_idx.unsqueeze(0).expand(M, -1), y_hat_updated_batch.t())
            known_mask[center_idx] = True

            all_symbols[pixel_idx : pixel_idx + n_pixels] = y_q_batch.to(torch.int32)
            all_indexes[pixel_idx : pixel_idx + n_pixels] = indexes_batch.to(torch.int32)
            pixel_idx += n_pixels

        symbols_flat = all_symbols.reshape(-1).contiguous()
        indexes_flat = all_indexes.reshape(-1).contiguous()
        if HAS_TORCH_ANS:
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            encoder.encode_with_indexes(
                symbols_flat.tolist(), indexes_flat.tolist(), cdf_list, cdf_lengths_list, offsets_list
            )
        return encoder.flush()

    def _decompress_ar_wavefront_v4(
        self,
        y_string: bytes,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> None:
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        decoder = TorchRansDecoder() if HAS_TORCH_ANS else None
        if not HAS_TORCH_ANS:
            from compressai.ans import RansDecoder

            decoder = RansDecoder()
            cdf_list = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths_list = self.gaussian_conditional.cdf_length.tolist()
            offsets_list = self.gaussian_conditional.offset.tolist()

        decoder.set_stream(y_string)

        device = y_hat.device
        M = y_hat.size(1)
        ks2 = kernel_size * kernel_size
        y_hat_flat = y_hat.view(M, -1)

        diag_indices, flat_patches, centers = self._get_diag_data_v4(
            height, width, padding, device, self.diag_group_size
        )
        known_mask = torch.zeros(y_hat_flat.size(1), device=device, dtype=torch.bool)

        for (h_coords, w_coords), patch_idx, center_idx in zip(diag_indices, flat_patches, centers):
            n_pixels = len(h_coords)
            y_hat_2d = y_hat.view(M, -1)

            if self.use_group_fill:
                patch_flat = patch_idx.reshape(-1)
                patches = y_hat_flat[:, patch_flat].view(M, n_pixels, ks2)
                if self.group_fill_masked_mean:
                    known_patch = known_mask[patch_flat].view(n_pixels, ks2)
                    known_counts = known_patch.sum(dim=1)
                    summed = (patches * known_patch.unsqueeze(0)).sum(dim=-1)
                    mean_fill = summed / torch.clamp(known_counts.unsqueeze(0), min=1)
                    fill_vals = torch.where(
                        known_counts.unsqueeze(0) > 0,
                        mean_fill,
                        torch.full_like(mean_fill, self.group_fill_value),
                    )
                else:
                    fill_vals = torch.full((M, n_pixels), self.group_fill_value, device=device, dtype=y_hat.dtype)
                y_hat_2d.scatter_(1, center_idx.unsqueeze(0).expand(M, -1), fill_vals)

            patches = y_hat_2d[:, patch_idx.reshape(-1)].view(M, n_pixels, ks2)
            patches = patches.permute(1, 0, 2).view(n_pixels, M, kernel_size, kernel_size)
            ctx_p_batch = self._ctx_from_patches(patches)
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

            gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)

            indexes_batch = self._build_indexes_optimized(scales_hat_batch)
            idx_flat = indexes_batch.reshape(-1).int().contiguous()
            if HAS_TORCH_ANS:
                rv_flat = decoder.decode_stream(idx_flat, cdfs, cdfs_sizes, offsets)
            else:
                rv_flat = decoder.decode_stream(idx_flat.tolist(), cdf_list, cdf_lengths_list, offsets_list)
            rv_batch = rv_flat.to(device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            rv_batch = self.gaussian_conditional.dequantize(rv_batch, means_hat_batch)

            y_hat_flat.scatter_(1, center_idx.unsqueeze(0).expand(M, -1), rv_batch.t())
            known_mask[center_idx] = True

    def _ctx_from_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Masked conv context."""
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        return F.conv2d(patches, masked_weight, bias=self.context_prediction.bias)


# backward compatibility alias
WaveFrontMixin = WaveFrontMixinV4
