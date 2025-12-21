"""Cheng2020Attention with TorchRans C++ extension for entropy coding.

This module provides variants that use the TorchRans C++ extension to speed up
entropy coding for:
    - Cheng2020AttentionTorchRans: Original AR model with TorchRans (batched RANS)
    - Cheng2020AttentionCheckerboardTorchRans: Checkerboard model with TorchRans

These models replace the Python tolist() conversions with direct tensor operations.

Key differences from original:
    - Original: Each pixel encodes/decodes immediately via tolist()
    - TorchRans: Collect all symbols/indexes, then single batched encode/decode call
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Optional

from compressai.models.waseda import Cheng2020Attention
from compressai.models.sensetime import Cheng2020AnchorCheckerboard
from compressai.ans import BufferedRansEncoder, RansDecoder

# Try to import TorchRans extension
try:
    from .torch_ans import TorchRansEncoder, TorchRansDecoder
    HAS_TORCH_ANS = True
except ImportError:
    HAS_TORCH_ANS = False
    print("Warning: torch_ans extension not available")


class Cheng2020AttentionTorchRans(Cheng2020Attention):
    """Cheng2020Attention with TorchRans for faster entropy coding.
    
    Uses TorchRans C++ extension to avoid Python tolist() overhead.
    This is the original serial AR model, NOT wavefront parallelized.
    
    Key optimization: Instead of encoding each pixel immediately,
    we collect all symbols/indexes during the serial AR loop,
    then perform a single batched encode at the end.
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
        self._cdf_cache: Dict[str, tuple] = {}

    def _get_cdf_tensors(self):
        """Get CDF tensors for TorchRans (cached)."""
        cache_key = "gaussian_conditional"
        if cache_key not in self._cdf_cache:
            gc = self.gaussian_conditional
            cdfs = gc.quantized_cdf.int().contiguous()
            cdfs_sizes = gc.cdf_length.int().contiguous()
            offsets = gc.offset.int().contiguous()
            self._cdf_cache[cache_key] = (cdfs, cdfs_sizes, offsets)
        return self._cdf_cache[cache_key]

    def _compress_ar_torch_ans(self, y_hat, params, height, width, kernel_size, padding):
        """Compress using TorchRans C++ extension.
        
        Collect all symbols/indexes during serial AR loop, then single batch encode.
        """
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        device = y_hat.device
        M = y_hat.size(1)
        
        encoder = TorchRansEncoder()
        
        # Pre-allocate storage for all symbols and indexes
        total_pixels = height * width
        all_symbols = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)
        all_indexes = torch.zeros(total_pixels, M, device=device, dtype=torch.int32)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        pixel_idx = 0
        
        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )

                p = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self.gaussian_conditional.build_indexes(scales_hat)

                y_crop = y_crop[:, :, padding, padding]
                y_q = self.gaussian_conditional.quantize(y_crop, "symbols", means_hat)
                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                # Store instead of encode immediately
                all_symbols[pixel_idx] = y_q.squeeze().int()
                all_indexes[pixel_idx] = indexes.squeeze().int()
                pixel_idx += 1

        # Single batched encode call
        symbols_flat = all_symbols.reshape(-1).contiguous()
        indexes_flat = all_indexes.reshape(-1).contiguous()
        encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        
        return encoder.flush()

    def _decompress_ar_torch_ans(self, string, y_hat, params, height, width, kernel_size, padding):
        """Decompress using TorchRans C++ extension.
        
        For decompress, we still need serial AR because each pixel depends on previous.
        But we use TorchRans for faster RANS decoding without tolist().
        """
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        device = y_hat.device
        M = y_hat.size(1)
        
        decoder = TorchRansDecoder()
        decoder.set_stream(string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        
        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )

                p = params[:, :, h : h + 1, w : w + 1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = self.gaussian_conditional.build_indexes(scales_hat)
                indexes_tensor = indexes.squeeze().int().contiguous()

                # Decode using TorchRans - single pixel, M channels
                rv = decoder.decode_stream(indexes_tensor, cdfs, cdfs_sizes, offsets)
                rv = rv.to(device=device, dtype=y_hat.dtype).reshape(means_hat.shape)

                y_hat[:, :, h + padding, w + padding] = rv + means_hat

    def compress(self, x):
        """Compress using TorchRans if available."""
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
                y_hat[i:i+1], params[i:i+1],
                y_height, y_width, kernel_size, padding,
            )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        """Decompress using TorchRans if available."""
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


class GaussianConditionalTorchRans:
    """Wrapper to add TorchRans compress/decompress to GaussianConditional.
    
    This wrapper replaces the tolist() conversions in GaussianConditional
    with direct tensor operations using the TorchRans C++ extension.
    
    NOTE: This is provided for potential future use with models that use
    GaussianConditional (e.g., Checkerboard models), but requires the model
    to have pretrained weights available.
    """
    
    def __init__(self, gaussian_conditional):
        self.gc = gaussian_conditional
        self._cdf_cache = None
    
    def _get_cdf_tensors(self):
        if self._cdf_cache is None:
            self._cdf_cache = (
                self.gc.quantized_cdf.int().contiguous(),
                self.gc.cdf_length.int().contiguous(),
                self.gc.offset.int().contiguous(),
            )
        return self._cdf_cache
    
    def compress(self, inputs, indexes, means=None):
        """Compress using TorchRans."""
        symbols = self.gc.quantize(inputs, "symbols", means)
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        
        strings = []
        for i in range(symbols.size(0)):
            encoder = TorchRansEncoder()
            sym = symbols[i].reshape(-1).int().contiguous()
            idx = indexes[i].reshape(-1).int().contiguous()
            encoder.encode_with_indexes(sym, idx, cdfs, cdfs_sizes, offsets)
            strings.append(encoder.flush())
        return strings
    
    def decompress(self, strings, indexes, means=None):
        """Decompress using TorchRans."""
        cdfs, cdfs_sizes, offsets = self._get_cdf_tensors()
        device = indexes.device
        
        outputs = []
        for i, string in enumerate(strings):
            decoder = TorchRansDecoder()
            decoder.set_stream(string)
            idx = indexes[i].reshape(-1).int().contiguous()
            rv = decoder.decode_stream(idx, cdfs, cdfs_sizes, offsets)
            outputs.append(rv.reshape(indexes[i].shape).to(device))
        
        outputs = torch.stack(outputs).float()
        if means is not None:
            outputs = outputs + means
        return outputs


class Cheng2020AnchorCheckerboardTorchRans(Cheng2020AnchorCheckerboard):
    """Cheng2020 Checkerboard with TorchRans for faster entropy coding.
    
    Replaces GaussianConditional.compress/decompress with TorchRans version
    to avoid Python tolist() overhead in the 2-pass checkerboard encoding.
    
    Speedup on GaussianConditional level:
        - Compress: ~6x faster
        - Decompress: ~9x faster
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
        self._gc_torch_rans = None
        
    def _get_gc_torch_rans(self):
        """Get TorchRans wrapper for the nested GaussianConditional."""
        if self._gc_torch_rans is None:
            gc = self.latent_codec["y"]["y"].gaussian_conditional
            self._gc_torch_rans = GaussianConditionalTorchRans(gc)
        return self._gc_torch_rans

    def compress(self, x):
        """Compress using TorchRans for GaussianConditional."""
        if not HAS_TORCH_ANS:
            return super().compress(x)
        
        y = self.g_a(x)
        
        # Hyper encoding (use original - entropy_bottleneck is different)
        hyper_codec = self.latent_codec["hyper"]
        z = hyper_codec.h_a(y)
        z_strings = hyper_codec.entropy_bottleneck.compress(z)
        z_hat = hyper_codec.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        side_params = hyper_codec.h_s(z_hat)
        
        # Checkerboard encoding with TorchRans
        gc_torch = self._get_gc_torch_rans()
        ckbd_codec = self.latent_codec["y"]
        gc_codec = ckbd_codec.latent_codec["y"]
        
        n, c, h, w = y.shape
        y_hat_ = side_params.new_zeros((2, n, c, h, w // 2))
        side_params_ = ckbd_codec.unembed(side_params)
        y_ = ckbd_codec.unembed(y)
        y_strings_ = [None, None]

        for i in range(2):
            y_ctx_i = ckbd_codec.unembed(ckbd_codec.context_prediction(ckbd_codec.embed(y_hat_)))[i]
            if i == 0:
                y_ctx_i = ckbd_codec._mask_all(y_ctx_i)
            params_i = ckbd_codec.entropy_parameters(ckbd_codec.merge(y_ctx_i, side_params_[i]))
            
            gaussian_params = gc_codec.entropy_parameters(params_i)
            scales_hat, means_hat = gc_codec._chunk(gaussian_params)
            indexes = gc_codec.gaussian_conditional.build_indexes(scales_hat)
            
            # TorchRans compress
            y_strings_[i] = gc_torch.compress(y_[i], indexes, means_hat)
            
            # Get y_hat for context
            y_hat_[i] = gc_torch.decompress(y_strings_[i], indexes, means_hat)

        # Match original format: [y0_strings, y1_strings, z_strings]
        return {
            "strings": [y_strings_[0], y_strings_[1], z_strings],
            "shape": z.size()[-2:],
        }

    def decompress(self, strings, shape):
        """Decompress using TorchRans for GaussianConditional."""
        if not HAS_TORCH_ANS:
            return super().decompress(strings, shape)
        
        # Match original format: [y0_strings, y1_strings, z_strings]
        y_strings_ = [strings[0], strings[1]]
        z_strings = strings[2]
        
        # Decompress z
        hyper_codec = self.latent_codec["hyper"]
        z_hat = hyper_codec.entropy_bottleneck.decompress(z_strings, shape)
        side_params = hyper_codec.h_s(z_hat)
        
        # Checkerboard decoding with TorchRans
        gc_torch = self._get_gc_torch_rans()
        ckbd_codec = self.latent_codec["y"]
        gc_codec = ckbd_codec.latent_codec["y"]
        
        n = 1
        c = side_params.size(1) // 2
        h = shape[0] * 4
        w = shape[1] * 4
        
        y_hat_ = side_params.new_zeros((2, n, c, h, w // 2))
        side_params_ = ckbd_codec.unembed(side_params)

        for i in range(2):
            y_ctx_i = ckbd_codec.unembed(ckbd_codec.context_prediction(ckbd_codec.embed(y_hat_)))[i]
            if i == 0:
                y_ctx_i = ckbd_codec._mask_all(y_ctx_i)
            params_i = ckbd_codec.entropy_parameters(ckbd_codec.merge(y_ctx_i, side_params_[i]))
            
            gaussian_params = gc_codec.entropy_parameters(params_i)
            scales_hat, means_hat = gc_codec._chunk(gaussian_params)
            indexes = gc_codec.gaussian_conditional.build_indexes(scales_hat)
            
            # TorchRans decompress
            y_hat_[i] = gc_torch.decompress(y_strings_[i], indexes, means_hat)

        y_hat = ckbd_codec.embed(y_hat_)
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        
        return {"x_hat": x_hat}