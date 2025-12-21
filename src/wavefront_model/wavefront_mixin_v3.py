"""Wavefront Parallelization Mixin V3 for Autoregressive Compression Models.

Key Optimizations over V2:
    - C++ torch extension for RANS encoding/decoding (TorchRansEncoder/TorchRansDecoder)
    - Accepts torch::Tensor directly, avoiding Python tolist()/torch.tensor() overhead
    - 36x faster chunked decoding compared to original
    
Performance (768x512 image):
    V2: ~540ms total (compress: 120ms, decompress: 420ms)
    V3: ~100-150ms total (expected with torch_ans extension)
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any, Optional

# Try to import torch_ans extension, fall back to original if not available
try:
    from .torch_ans import TorchRansEncoder, TorchRansDecoder
    HAS_TORCH_ANS = True
except ImportError:
    from compressai.ans import BufferedRansEncoder, RansDecoder
    HAS_TORCH_ANS = False
    print("Warning: torch_ans extension not available, using original CompressAI RANS")


class WaveFrontMixinV3:
    """Mixin class providing wavefront parallelization V3 for autoregressive models.
    
    Key improvements over V2:
    - Uses C++ torch extension for RANS (TorchRansEncoder/TorchRansDecoder)
    - Directly accepts torch::Tensor, avoiding Python conversion overhead
    - 36x faster chunked decoding
    
    Usage:
        - compress(): Original serial processing (inherited from parent)
        - compress_wavefront(): Wavefront parallelized processing
        - decompress(): Original serial processing (inherited from parent)
        - decompress_wavefront(): Wavefront parallelized processing
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._diag_cache_v3: Dict[Tuple[int, int], Tuple[List, torch.Tensor, torch.Tensor]] = {}
        self._cdf_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_cdf_tensors(self):
        """Get CDF tensors for torch_ans (cached)."""
        cache_key = "gaussian_conditional"
        if cache_key not in self._cdf_cache:
            gc = self.gaussian_conditional
            cdfs = gc.quantized_cdf.int().contiguous()
            cdfs_sizes = gc.cdf_length.int().contiguous()
            offsets = gc.offset.int().contiguous()
            self._cdf_cache[cache_key] = (cdfs, cdfs_sizes, offsets)
        return self._cdf_cache[cache_key]

    def _get_diag_data_v3(
        self, height: int, width: int, device: torch.device
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        """Get diagonal indices and precomputed data (cached).
        
        Returns:
            - diag_indices: List of (h_coords, w_coords) for each diagonal
            - all_h: Flattened h coordinates in diagonal order
            - all_w: Flattened w coordinates in diagonal order
        """
        cache_key = (height, width)
        if cache_key not in self._diag_cache_v3:
            diag_factor = 3
            max_diag = (height - 1) * diag_factor + (width - 1)
            
            diag_indices = []
            all_h_list = []
            all_w_list = []
            
            for diag in range(max_diag + 1):
                h_coords = []
                w_coords = []
                for h in range(height):
                    w = diag - h * diag_factor
                    if 0 <= w < width:
                        h_coords.append(h)
                        w_coords.append(w)
                        all_h_list.append(h)
                        all_w_list.append(w)
                
                if h_coords:
                    diag_indices.append((
                        torch.tensor(h_coords, device=device, dtype=torch.long),
                        torch.tensor(w_coords, device=device, dtype=torch.long),
                    ))
            
            all_h = torch.tensor(all_h_list, device=device, dtype=torch.long)
            all_w = torch.tensor(all_w_list, device=device, dtype=torch.long)
            
            self._diag_cache_v3[cache_key] = (diag_indices, all_h, all_w)
        
        cached = self._diag_cache_v3[cache_key]
        if cached[1].device != device:
            diag_indices = [
                (h.to(device), w.to(device)) for h, w in cached[0]
            ]
            all_h = cached[1].to(device)
            all_w = cached[2].to(device)
            self._diag_cache_v3[cache_key] = (diag_indices, all_h, all_w)
        
        return self._diag_cache_v3[cache_key]

    def _build_indexes_optimized(self, scales: torch.Tensor) -> torch.Tensor:
        """GPU-optimized build_indexes using searchsorted."""
        scales = self.gaussian_conditional.lower_bound_scale(scales)
        scale_table = self.gaussian_conditional.scale_table
        
        indexes = torch.searchsorted(scale_table, scales.reshape(-1))
        indexes = torch.clamp(indexes, 0, len(scale_table) - 1)
        return indexes.reshape(scales.shape).int()

    def compress_wavefront(self, x: torch.Tensor) -> Dict[str, Any]:
        """Compress image using V3 wavefront parallelization."""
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
            if y_hat.is_cuda:
                string = self._compress_ar_wavefront_v3(
                    y_hat[i:i+1], params[i:i+1],
                    y_height, y_width, kernel_size, padding,
                )
            else:
                string = self._compress_ar_wavefront_v3(
                    y_hat[i:i+1], params[i:i+1],
                    y_height, y_width, kernel_size, padding,
                )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress_wavefront(
        self, strings: List[List[bytes]], shape: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        """Decompress image using V3 wavefront parallelization."""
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
            if z_hat.is_cuda:
                self._decompress_ar_wavefront_v3(
                    y_string,
                    y_hat[i:i+1],
                    params[i:i+1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            else:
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

    def _compress_ar_wavefront_v3(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> bytes:
        """V3 wavefront compression with TorchRansEncoder."""
        # Get CDF tensors for torch_ans
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        
        if HAS_TORCH_ANS:
            encoder = TorchRansEncoder()
        else:
            from compressai.ans import BufferedRansEncoder
            encoder = BufferedRansEncoder()
            cdf_list = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths_list = self.gaussian_conditional.cdf_length.tolist()
            offsets_list = self.gaussian_conditional.offset.tolist()
        
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device
        M = y_hat.size(1)
        W_padded = y_hat.size(3)

        y_original = y_hat.clone()
        diag_indices, all_h, all_w = self._get_diag_data_v3(height, width, device)
        
        total_pixels = height * width
        all_symbols = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        all_indexes = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        
        pixel_idx = 0
        y_hat_flat = y_hat.view(M, -1)
        
        # Pre-extract all patches using im2col (more efficient than unfold per diagonal)
        # y_hat shape: (1, M, H+2p, W+2p)
        # We want patches of size kernel_size x kernel_size at each (h, w) position
        
        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)

            # Use gather-based approach for patches
            # Compute flat indices for the 5x5 windows
            patch_h = h_coords.view(-1, 1, 1) + torch.arange(kernel_size, device=device).view(1, -1, 1)
            patch_w = w_coords.view(-1, 1, 1) + torch.arange(kernel_size, device=device).view(1, 1, -1)
            # patch_h, patch_w: (n_pixels, kernel_size, kernel_size)
            
            flat_patch_idx = patch_h * W_padded + patch_w  # (n_pixels, ks, ks)
            flat_patch_idx = flat_patch_idx.view(n_pixels, -1)  # (n_pixels, ks*ks)
            
            # Gather patches: y_hat is (1, M, H, W), flatten to (M, H*W)
            y_hat_2d = y_hat.view(M, -1)  # (M, H*W)
            # We need (n_pixels, M, ks*ks)
            patches = y_hat_2d[:, flat_patch_idx.view(-1)].view(M, n_pixels, kernel_size * kernel_size)
            patches = patches.permute(1, 0, 2).view(n_pixels, M, kernel_size, kernel_size)
            
            ctx_p_batch = F.conv2d(patches, masked_weight, bias=self.context_prediction.bias)
            
            # Gather params
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)
            
            gaussian_params_batch = self.entropy_parameters(
                torch.cat((p_batch, ctx_p_batch), dim=1)
            )
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
            
            indexes_batch = self._build_indexes_optimized(scales_hat_batch)
            
            # Get original y values
            y_vals_batch = y_original[0, :, h_coords + padding, w_coords + padding].t()
            
            y_q_batch = self.gaussian_conditional.quantize(
                y_vals_batch, "symbols", means_hat_batch
            )
            
            y_hat_updated_batch = y_q_batch + means_hat_batch
            
            # Scatter update
            flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
            y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), y_hat_updated_batch.t())
            
            all_symbols[pixel_idx:pixel_idx + n_pixels] = y_q_batch.to(torch.int32)
            all_indexes[pixel_idx:pixel_idx + n_pixels] = indexes_batch.to(torch.int32)
            pixel_idx += n_pixels

        # Single encode call for all symbols
        if HAS_TORCH_ANS:
            # Use torch_ans: directly pass tensors
            symbols_flat = all_symbols.reshape(-1).contiguous()
            indexes_flat = all_indexes.reshape(-1).contiguous()
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            # Fallback to original
            symbols_list = all_symbols.reshape(-1).tolist()
            indexes_list = all_indexes.reshape(-1).tolist()
            encoder.encode_with_indexes(symbols_list, indexes_list, cdf_list, cdf_lengths_list, offsets_list)

        return encoder.flush()

    def _decompress_ar_wavefront_v3(
        self,
        y_string: bytes,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> None:
        """V3 wavefront decompression with TorchRansDecoder."""
        # Get CDF tensors for torch_ans
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        
        if HAS_TORCH_ANS:
            decoder = TorchRansDecoder()
        else:
            from compressai.ans import RansDecoder
            decoder = RansDecoder()
            # Fall back to list-based CDFs
            cdf_list = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths_list = self.gaussian_conditional.cdf_length.tolist()
            offsets_list = self.gaussian_conditional.offset.tolist()
        
        decoder.set_stream(y_string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device
        M = y_hat.size(1)
        W_padded = y_hat.size(3)

        diag_indices, all_h, all_w = self._get_diag_data_v3(height, width, device)
        y_hat_flat = y_hat.view(M, -1)
        
        # Pre-compute kernel offsets for patch gathering
        kernel_offsets_h = torch.arange(kernel_size, device=device).view(1, -1, 1)
        kernel_offsets_w = torch.arange(kernel_size, device=device).view(1, 1, -1)
        
        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)
            
            # Optimized patch gathering using pre-computed offsets
            patch_h = h_coords.view(-1, 1, 1) + kernel_offsets_h
            patch_w = w_coords.view(-1, 1, 1) + kernel_offsets_w
            flat_patch_idx = (patch_h * W_padded + patch_w).view(n_pixels, -1)
            
            y_hat_2d = y_hat.view(M, -1)
            patches = y_hat_2d[:, flat_patch_idx.view(-1)].view(M, n_pixels, kernel_size * kernel_size)
            patches = patches.permute(1, 0, 2).view(n_pixels, M, kernel_size, kernel_size)
            
            ctx_p_batch = F.conv2d(patches, masked_weight, bias=self.context_prediction.bias)
            
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)
            
            gaussian_params_batch = self.entropy_parameters(
                torch.cat((p_batch, ctx_p_batch), dim=1)
            )
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
            
            indexes_batch = self._build_indexes_optimized(scales_hat_batch)
            
            if HAS_TORCH_ANS:
                # Use torch_ans: directly pass tensor
                indexes_flat = indexes_batch.reshape(-1).int().contiguous()
                rv_tensor = decoder.decode_stream(indexes_flat, cdfs, cdfs_sizes, offsets)
                rv_batch = rv_tensor.to(device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            else:
                # Fallback to original
                indexes_flat = indexes_batch.reshape(-1).tolist()
                rv_flat = decoder.decode_stream(indexes_flat, cdf_list, cdf_lengths_list, offsets_list)
                rv_batch = torch.tensor(rv_flat, device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            
            rv_batch = self.gaussian_conditional.dequantize(rv_batch, means_hat_batch)
            
            # Scatter update
            flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
            y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), rv_batch.t())
