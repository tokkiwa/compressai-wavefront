"""Wavefront Parallelization Mixin for Autoregressive Compression Models.

This module provides a Mixin class that adds wavefront parallelization
capabilities to any autoregressive compression model from CompressAI.

Key Optimizations:
    - torch.searchsorted() for GPU-accelerated build_indexes (18x faster)
    - F.unfold() for batch crop gathering
    - Advanced indexing for parameter gathering
    - scatter_() for efficient y_hat updates

Usage:
    Use multiple inheritance to add wavefront capabilities to any model:
    
    class MyWaveFrontModel(WaveFrontMixin, SomeCompressAIModel):
        pass
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any

from compressai.ans import BufferedRansEncoder, RansDecoder

# Optional TorchRans extension
try:
    from .torch_ans import TorchRansEncoder, TorchRansDecoder
    HAS_TORCH_ANS = True
except ImportError:
    HAS_TORCH_ANS = False


class WaveFrontMixinV2:
    """Mixin class providing wavefront parallelization for autoregressive models.
    
    This mixin adds compress_wavefront() and decompress_wavefront() methods
    to any autoregressive compression model that has:
        - g_a, g_s: Main encoder/decoder
        - h_a, h_s: Hyper encoder/decoder  
        - entropy_bottleneck: For z compression
        - gaussian_conditional: For y compression
        - context_prediction: Masked convolution for autoregressive context
        - entropy_parameters: For computing Gaussian parameters
        - M: Number of latent channels
    
    The wavefront pattern processes pixels along diagonals with factor 3,
    which corresponds to the 5x5 masked convolution kernel.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Cache for diagonal indices (reused for same image sizes)
        self._diag_cache: Dict[Tuple[int, int], List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self._cdf_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_diag_indices(
        self, height: int, width: int, device: torch.device
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Get coordinate lists for each diagonal (cached).
        
        The diagonal factor of 3 ensures that pixels on the same diagonal
        do not have dependencies on each other through the 5x5 context window.
        """
        cache_key = (height, width)
        if cache_key not in self._diag_cache:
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
                    diag_indices.append((
                        torch.tensor(h_coords, device=device, dtype=torch.long),
                        torch.tensor(w_coords, device=device, dtype=torch.long),
                    ))
            
            self._diag_cache[cache_key] = diag_indices
        
        # Move to correct device if needed
        cached = self._diag_cache[cache_key]
        if cached and cached[0][0].device != device:
            self._diag_cache[cache_key] = [
                (h.to(device), w.to(device)) for h, w in cached
            ]
        
        return self._diag_cache[cache_key]

    def _build_indexes_optimized(self, scales: torch.Tensor) -> torch.Tensor:
        """GPU-optimized build_indexes using searchsorted (~18x faster)."""
        scales = self.gaussian_conditional.lower_bound_scale(scales)
        scale_table = self.gaussian_conditional.scale_table
        
        indexes = torch.searchsorted(scale_table, scales.reshape(-1))
        indexes = torch.clamp(indexes, 0, len(scale_table) - 1)
        return indexes.reshape(scales.shape).int()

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

    def compress_wavefront(self, x: torch.Tensor) -> Dict[str, Any]:
        """Compress image using optimized wavefront parallelization.
        
        Args:
            x: Input image tensor of shape (B, 3, H, W) with values in [0, 1].
        
        Returns:
            Dictionary containing:
                - "strings": List of [y_strings, z_strings]
                - "shape": Shape of the hyperprior latent
        """
        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        s = 4  # Downsampling factor
        kernel_size = 5
        padding = (kernel_size - 1) // 2

        # Use actual y dimensions, not computed from z_hat
        y_height = y.size(2)
        y_width = y.size(3)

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

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress_wavefront(
        self, strings: List[List[bytes]], shape: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        """Decompress image using optimized wavefront parallelization.
        
        Args:
            strings: List of [y_strings, z_strings] from compress_wavefront.
            shape: Shape of the hyperprior latent.
        
        Returns:
            Dictionary containing:
                - "x_hat": Reconstructed image tensor of shape (B, 3, H, W).
        """
        assert isinstance(strings, list) and len(strings) == 2

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        params = self.h_s(z_hat)

        s = 4
        kernel_size = 5
        padding = (kernel_size - 1) // 2

        # y dimensions are z_hat * s (requires proper padding of input image)
        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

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

    def _compress_ar_wavefront_optimized(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> bytes:
        """Optimized wavefront-parallelized autoregressive compression."""
        use_torch_ans = bool(getattr(self, "torchrans", False)) and HAS_TORCH_ANS
        if use_torch_ans:
            cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
            encoder = TorchRansEncoder()
        else:
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
            offsets = self.gaussian_conditional.offset.tolist()
            encoder = BufferedRansEncoder()
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device
        M = y_hat.size(1)
        W_padded = y_hat.size(3)
        W_out = width

        y_original = y_hat.clone()
        diag_indices = self._get_diag_indices(height, width, device)
        
        total_pixels = height * width
        all_symbols = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        all_indexes = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        
        pixel_idx = 0
        y_hat_flat = y_hat.view(M, -1)

        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)

            if n_pixels == 1:
                h, w = h_coords[0].item(), w_coords[0].item()
                
                y_crop = y_hat[:, :, h:h+kernel_size, w:w+kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h:h+1, w:w+1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self._build_indexes_optimized(scales_hat)

                y_val = y_original[:, :, h + padding, w + padding]
                y_q = self.gaussian_conditional.quantize(y_val, "symbols", means_hat)

                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                all_symbols[pixel_idx] = y_q.squeeze().to(torch.int32)
                all_indexes[pixel_idx] = indexes.squeeze().to(torch.int32)
                pixel_idx += 1
            else:
                # Use unfold for batch crop
                patches = F.unfold(y_hat, kernel_size=kernel_size)
                # unfold output corresponds to sliding window from (0,0) to (H_out-1, W_out-1)
                # so index for (h, w) is simply h * W_out + w
                patch_indices = h_coords * W_out + w_coords
                selected_patches = patches[0, :, patch_indices]
                y_crops_batch = selected_patches.t().reshape(n_pixels, M, kernel_size, kernel_size)

                ctx_p_batch = F.conv2d(
                    y_crops_batch, masked_weight, bias=self.context_prediction.bias
                )

                # Advanced indexing for params
                p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

                gaussian_params_batch = self.entropy_parameters(
                    torch.cat((p_batch, ctx_p_batch), dim=1)
                )
                gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
                scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)

                indexes_batch = self._build_indexes_optimized(scales_hat_batch)

                # Advanced indexing for y_vals
                y_vals_batch = y_original[0, :, h_coords + padding, w_coords + padding].t()

                y_q_batch = self.gaussian_conditional.quantize(
                    y_vals_batch, "symbols", means_hat_batch
                )

                y_hat_updated_batch = y_q_batch + means_hat_batch

                # scatter_ for batch update
                flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
                y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), y_hat_updated_batch.t())

                all_symbols[pixel_idx:pixel_idx + n_pixels] = y_q_batch.to(torch.int32)
                all_indexes[pixel_idx:pixel_idx + n_pixels] = indexes_batch.to(torch.int32)
                pixel_idx += n_pixels

        if use_torch_ans:
            symbols_flat = all_symbols.reshape(-1).contiguous()
            indexes_flat = all_indexes.reshape(-1).contiguous()
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            symbols_list = all_symbols.reshape(-1).tolist()
            indexes_list = all_indexes.reshape(-1).tolist()
            encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)

        return encoder.flush()

    def _compress_ar_sequential(
        self,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> bytes:
        """Sequential autoregressive compression for CPU (diagonal order)."""
        use_torch_ans = bool(getattr(self, "torchrans", False)) and HAS_TORCH_ANS
        if use_torch_ans:
            cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
            encoder = TorchRansEncoder()
        else:
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
            offsets = self.gaussian_conditional.offset.tolist()
            encoder = BufferedRansEncoder()
        masked_weight = self.context_prediction.weight * self.context_prediction.mask

        y_original = y_hat.clone()
        symbols_list = []
        indexes_list = []

        diag_factor = 3
        max_diag = (height - 1) * diag_factor + (width - 1)

        for diag in range(max_diag + 1):
            for h in range(height):
                w = diag - h * diag_factor
                if not (0 <= w < width):
                    continue

                y_crop = y_hat[:, :, h:h+kernel_size, w:w+kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h:h+1, w:w+1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self._build_indexes_optimized(scales_hat)

                y_val = y_original[:, :, h + padding, w + padding]
                y_q = self.gaussian_conditional.quantize(y_val, "symbols", means_hat)

                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                symbols_list.extend(y_q.squeeze().tolist())
                indexes_list.extend(indexes.squeeze().tolist())

        if use_torch_ans:
            symbols_flat = torch.tensor(symbols_list, dtype=torch.int32)
            indexes_flat = torch.tensor(indexes_list, dtype=torch.int32)
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        return encoder.flush()

    def _decompress_ar_wavefront_optimized(
        self,
        y_string: bytes,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> None:
        """Optimized wavefront-parallelized autoregressive decompression."""
        use_torch_ans = bool(getattr(self, "torchrans", False)) and HAS_TORCH_ANS
        if use_torch_ans:
            cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
            decoder = TorchRansDecoder()
        else:
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
            offsets = self.gaussian_conditional.offset.tolist()
            decoder = RansDecoder()
        decoder.set_stream(y_string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device
        M = y_hat.size(1)
        W_padded = y_hat.size(3)
        W_out = width

        diag_indices = self._get_diag_indices(height, width, device)
        y_hat_flat = y_hat.view(M, -1)

        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)
            
            # Use unfold for batch crop
            patches = F.unfold(y_hat, kernel_size=kernel_size)
            # unfold output corresponds to sliding window from (0,0) to (H_out-1, W_out-1)
            # so index for (h, w) is simply h * W_out + w
            patch_indices = h_coords * W_out + w_coords
            selected_patches = patches[0, :, patch_indices]
            y_crops_batch = selected_patches.t().reshape(n_pixels, M, kernel_size, kernel_size)
            
            ctx_p_batch = F.conv2d(
                y_crops_batch, masked_weight, bias=self.context_prediction.bias
            )
            
            # Advanced indexing for params
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)
            
            gaussian_params_batch = self.entropy_parameters(
                torch.cat((p_batch, ctx_p_batch), dim=1)
            )
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
            
            indexes_batch = self._build_indexes_optimized(scales_hat_batch)
            
            if use_torch_ans:
                indexes_flat = indexes_batch.reshape(-1).int().contiguous()
                rv_tensor = decoder.decode_stream(indexes_flat, cdfs, cdfs_sizes, offsets)
                rv_batch = rv_tensor.to(device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            else:
                indexes_flat = indexes_batch.reshape(-1).tolist()
                rv_flat = decoder.decode_stream(indexes_flat, cdf, cdf_lengths, offsets)
                rv_batch = torch.tensor(rv_flat, device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            rv_batch = self.gaussian_conditional.dequantize(rv_batch, means_hat_batch)
            
            # scatter_ for batch update
            flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
            y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), rv_batch.t())

    def _decompress_ar_sequential(
        self,
        y_string: bytes,
        y_hat: torch.Tensor,
        params: torch.Tensor,
        height: int,
        width: int,
        kernel_size: int,
        padding: int,
    ) -> None:
        """Sequential autoregressive decompression for CPU (diagonal order)."""
        use_torch_ans = bool(getattr(self, "torchrans", False)) and HAS_TORCH_ANS
        if use_torch_ans:
            cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
            decoder = TorchRansDecoder()
        else:
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
            offsets = self.gaussian_conditional.offset.tolist()
            decoder = RansDecoder()
        decoder.set_stream(y_string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device

        diag_factor = 3
        max_diag = (height - 1) * diag_factor + (width - 1)

        for diag in range(max_diag + 1):
            for h in range(height):
                w = diag - h * diag_factor
                if not (0 <= w < width):
                    continue

                y_crop = y_hat[:, :, h:h+kernel_size, w:w+kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h:h+1, w:w+1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self._build_indexes_optimized(scales_hat)

                if use_torch_ans:
                    indexes_tensor = indexes.squeeze().int().contiguous()
                    rv = decoder.decode_stream(indexes_tensor, cdfs, cdfs_sizes, offsets)
                    rv = rv.to(device=device, dtype=y_hat.dtype).reshape(1, -1, 1, 1)
                else:
                    rv = decoder.decode_stream(
                        indexes.squeeze().tolist(), cdf, cdf_lengths, offsets
                    )
                    rv = torch.Tensor(rv).reshape(1, -1, 1, 1).to(device)
                rv = self.gaussian_conditional.dequantize(rv, means_hat)

                y_hat[:, :, h + padding, w + padding] = rv.squeeze()

# Backward compatibility
WaveFrontMixin = WaveFrontMixinV2
