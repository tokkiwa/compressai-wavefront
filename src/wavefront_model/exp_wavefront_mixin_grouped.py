"""Experimental Wavefront Parallelization with different group fill methods.

This module implements and compares different fill strategies for group-based
wavefront parallelization:

1. Zero Fill: Fill unknown pixels with 0 (baseline)
2. Masked Mean Fill: Fill with mean of known pixels in patch (current V4)
3. Median Fill: Fill with median of known pixels in patch (new)
4. Gaussian Mean Fill: Fill with predicted mean from hyperprior (new)

The goal is to find a fill method that improves RD performance compared
to the current masked-mean approach.
"""

from typing import Any, Dict, List, Tuple, Optional
import time

import torch
import torch.nn.functional as F

from .wavefront_mixin_v3 import HAS_TORCH_ANS, TorchRansDecoder, TorchRansEncoder, WaveFrontMixinV3


class WaveFrontMixinV4Exp(WaveFrontMixinV3):
    """Experimental wavefront mixin with selectable fill methods.

    Supported fill_method values:
        - "zero": Fill unknown with 0.0
        - "mean": Fill with masked mean of known pixels (V4 default)
        - "median": Fill with median of known pixels
        - "gaussian_mean": Fill with predicted Gaussian mean from hyperprior
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._diag_cache_v4exp: Dict[Tuple[int, int, int, Any], Tuple[List, List, List]] = {}
        self.diag_group_size: int = getattr(self, "diag_group_size", 1)
        self.fill_method: str = getattr(self, "fill_method", "mean")
        self.fill_value: float = getattr(self, "fill_value", 0.0)

    def _get_diag_data_v4exp(
        self, height: int, width: int, padding: int, device: torch.device, group_size: int
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor], List[torch.Tensor]]:
        """Return grouped diagonals, flat patch indices, and center positions."""
        cache_key = (height, width, padding, group_size)
        if cache_key not in self._diag_cache_v4exp:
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

            self._diag_cache_v4exp[cache_key] = (diag_indices, flat_patches, centers)

        diag_indices, flat_patches, centers = self._diag_cache_v4exp[cache_key]
        if diag_indices and diag_indices[0][0].device != device:
            diag_indices = [(h.to(device), w.to(device)) for h, w in diag_indices]
            flat_patches = [fp.to(device) for fp in flat_patches]
            centers = [c.to(device) for c in centers]
            self._diag_cache_v4exp[cache_key] = (diag_indices, flat_patches, centers)
        return diag_indices, flat_patches, centers

    def _compute_fill_values(
        self,
        y_hat_flat: torch.Tensor,
        known_mask: torch.Tensor,
        patch_idx: torch.Tensor,
        n_pixels: int,
        M: int,
        ks2: int,
        device: torch.device,
        dtype: torch.dtype,
        params: Optional[torch.Tensor] = None,
        h_coords: Optional[torch.Tensor] = None,
        w_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute fill values based on the selected method.

        Args:
            y_hat_flat: Flattened y_hat tensor (M, H*W)
            known_mask: Boolean mask of known pixels (H*W,)
            patch_idx: Flat indices for patches (n_pixels, ks*ks)
            n_pixels: Number of pixels in this group
            M: Number of channels
            ks2: kernel_size squared (25 for 5x5)
            device: torch device
            dtype: tensor dtype
            params: Hyperprior parameters (for gaussian_mean method)
            h_coords: Height coordinates (for gaussian_mean method)
            w_coords: Width coordinates (for gaussian_mean method)

        Returns:
            fill_vals: (M, n_pixels) tensor of fill values
        """
        if self.fill_method == "zero":
            return torch.full((M, n_pixels), self.fill_value, device=device, dtype=dtype)

        patch_flat = patch_idx.reshape(-1)
        patches = y_hat_flat[:, patch_flat].view(M, n_pixels, ks2)
        known_patch = known_mask[patch_flat].view(n_pixels, ks2)
        known_counts = known_patch.sum(dim=1)

        if self.fill_method == "mean":
            # Masked mean of known pixels
            summed = (patches * known_patch.unsqueeze(0)).sum(dim=-1)
            mean_fill = summed / torch.clamp(known_counts.unsqueeze(0), min=1)
            fill_vals = torch.where(
                known_counts.unsqueeze(0) > 0,
                mean_fill,
                torch.full_like(mean_fill, self.fill_value),
            )
            return fill_vals

        elif self.fill_method == "median":
            # Median of known pixels - vectorized implementation
            fill_vals = torch.full((M, n_pixels), self.fill_value, device=device, dtype=dtype)

            # For efficiency, use masked_select + quantile approach
            # When there are known pixels, compute median per channel
            has_known = known_counts > 0  # (n_pixels,)

            if has_known.any():
                # Replace unknown with inf to push them to the end when sorted
                masked_patches = torch.where(
                    known_patch.unsqueeze(0).expand(M, -1, -1),
                    patches,
                    torch.full_like(patches, float('inf'))
                )  # (M, n_pixels, ks2)

                # Sort along patch dimension
                sorted_patches, _ = torch.sort(masked_patches, dim=-1)  # (M, n_pixels, ks2)

                # For median: take middle element(s) based on known_counts
                # median index = (known_counts - 1) // 2
                median_idx = ((known_counts - 1) // 2).clamp(min=0)  # (n_pixels,)

                # Gather median values
                median_idx_expanded = median_idx.view(1, n_pixels, 1).expand(M, -1, 1)
                medians = sorted_patches.gather(2, median_idx_expanded).squeeze(-1)  # (M, n_pixels)

                # Only fill where we have known pixels
                fill_vals = torch.where(has_known.unsqueeze(0), medians, fill_vals)

            return fill_vals

        elif self.fill_method == "gaussian_mean":
            # Use predicted Gaussian mean from hyperprior
            # This provides a better estimate based on the learned model
            if params is None or h_coords is None or w_coords is None:
                return torch.full((M, n_pixels), self.fill_value, device=device, dtype=dtype)

            # Get hyperprior params for these positions
            # params shape: (1, C, H, W) where C includes both context info
            # We need to compute means using only hyperprior (no context yet)
            # Use zero context as approximation
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

            # Create zero context (since we don't have context yet)
            # context_prediction output channels = self.M * 2
            ctx_zero = torch.zeros(
                n_pixels, self.M * 2, 1, 1, device=device, dtype=dtype
            )

            # Combine params with zero context
            gaussian_params = self.entropy_parameters(torch.cat((p_batch, ctx_zero), dim=1))
            gaussian_params = gaussian_params.squeeze(-1).squeeze(-1)
            _, means_hat = gaussian_params.chunk(2, dim=1)  # (n_pixels, M)

            return means_hat.t()  # (M, n_pixels)

        elif self.fill_method == "hybrid":
            # Hybrid: use mean of known pixels when available,
            # fall back to hyperprior mean when no known pixels exist
            # This combines local information (mean) with global prediction (hyperprior)

            # First compute masked mean
            summed = (patches * known_patch.unsqueeze(0)).sum(dim=-1)
            mean_fill = summed / torch.clamp(known_counts.unsqueeze(0), min=1)

            # Compute hyperprior mean for fallback
            if params is None or h_coords is None or w_coords is None:
                # Fallback to zero if no params available
                fallback = torch.zeros(M, n_pixels, device=device, dtype=dtype)
            else:
                p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)
                ctx_zero = torch.zeros(
                    n_pixels, self.M * 2, 1, 1, device=device, dtype=dtype
                )
                gaussian_params = self.entropy_parameters(torch.cat((p_batch, ctx_zero), dim=1))
                gaussian_params = gaussian_params.squeeze(-1).squeeze(-1)
                _, means_hat = gaussian_params.chunk(2, dim=1)  # (n_pixels, M)
                fallback = means_hat.t()  # (M, n_pixels)

            # Use mean where we have known pixels, otherwise use hyperprior mean
            fill_vals = torch.where(
                known_counts.unsqueeze(0) > 0,
                mean_fill,
                fallback,
            )
            return fill_vals

        else:
            raise ValueError(f"Unknown fill_method: {self.fill_method}")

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
            string = self._compress_ar_wavefront_v4exp(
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
            self._decompress_ar_wavefront_v4exp(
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

    def _compress_ar_wavefront_v4exp(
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
        dtype = y_hat.dtype
        M = y_hat.size(1)
        ks2 = kernel_size * kernel_size

        y_original = y_hat.clone()
        diag_indices, flat_patches, centers = self._get_diag_data_v4exp(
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

            # Apply fill method if group_size > 1
            if self.diag_group_size > 1:
                fill_vals = self._compute_fill_values(
                    y_hat_flat, known_mask, patch_idx, n_pixels, M, ks2,
                    device, dtype, params, h_coords, w_coords
                )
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

    def _decompress_ar_wavefront_v4exp(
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
        dtype = y_hat.dtype
        M = y_hat.size(1)
        ks2 = kernel_size * kernel_size
        y_hat_flat = y_hat.view(M, -1)

        diag_indices, flat_patches, centers = self._get_diag_data_v4exp(
            height, width, padding, device, self.diag_group_size
        )
        known_mask = torch.zeros(y_hat_flat.size(1), device=device, dtype=torch.bool)

        for (h_coords, w_coords), patch_idx, center_idx in zip(diag_indices, flat_patches, centers):
            n_pixels = len(h_coords)
            y_hat_2d = y_hat.view(M, -1)

            # Apply fill method if group_size > 1
            if self.diag_group_size > 1:
                fill_vals = self._compute_fill_values(
                    y_hat_flat, known_mask, patch_idx, n_pixels, M, ks2,
                    device, dtype, params, h_coords, w_coords
                )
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


# Model classes for different fill methods
from compressai.models.waseda import Cheng2020Attention


class Cheng2020WaveFrontExpBase(WaveFrontMixinV4Exp, Cheng2020Attention):
    """Base class for experimental wavefront models."""

    def __init__(self, N: int = 192, diag_group_size: int = 4, fill_method: str = "mean", **kwargs):
        self.diag_group_size = diag_group_size
        self.fill_method = fill_method
        self.fill_value = 0.0
        super().__init__(N=N, **kwargs)


class Cheng2020WaveFrontZeroFill(Cheng2020WaveFrontExpBase):
    """Zero fill: baseline for comparison."""

    def __init__(self, N: int = 192, diag_group_size: int = 4, **kwargs):
        super().__init__(N=N, diag_group_size=diag_group_size, fill_method="zero", **kwargs)


class Cheng2020WaveFrontMeanFill(Cheng2020WaveFrontExpBase):
    """Masked mean fill: current V4 default."""

    def __init__(self, N: int = 192, diag_group_size: int = 4, **kwargs):
        super().__init__(N=N, diag_group_size=diag_group_size, fill_method="mean", **kwargs)


class Cheng2020WaveFrontMedianFill(Cheng2020WaveFrontExpBase):
    """Median fill: robust to outliers."""

    def __init__(self, N: int = 192, diag_group_size: int = 4, **kwargs):
        super().__init__(N=N, diag_group_size=diag_group_size, fill_method="median", **kwargs)


class Cheng2020WaveFrontGaussianMeanFill(Cheng2020WaveFrontExpBase):
    """Gaussian mean fill: use predicted mean from hyperprior."""

    def __init__(self, N: int = 192, diag_group_size: int = 4, **kwargs):
        super().__init__(N=N, diag_group_size=diag_group_size, fill_method="gaussian_mean", **kwargs)


# ============================================================================
# Evaluation functions
# ============================================================================

def compute_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Compute PSNR between original and reconstructed images."""
    mse = F.mse_loss(original, reconstructed)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(1.0 / mse).item()


def compute_bpp(num_bits: int, num_pixels: int) -> float:
    """Compute bits per pixel."""
    return num_bits / num_pixels


def evaluate_model(
    model: torch.nn.Module,
    image_paths: List[str],
    device: torch.device,
    show_progress: bool = True,
) -> Dict[str, float]:
    """Evaluate model on a set of images.

    Returns:
        Dict with 'bpp', 'psnr', 'enc_time', 'dec_time' (averaged over images)
    """
    import os
    from PIL import Image
    import torchvision.transforms as transforms
    from tqdm import tqdm

    transform = transforms.ToTensor()

    total_bpp = 0.0
    total_psnr = 0.0
    total_enc_time = 0.0
    total_dec_time = 0.0

    model.eval()

    iterator = tqdm(image_paths, desc="Images", leave=False) if show_progress else image_paths

    with torch.no_grad():
        for img_path in iterator:
            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)

            num_pixels = x.shape[2] * x.shape[3]

            # Compress
            start = time.time()
            out = model.compress_wavefront(x)
            enc_time = time.time() - start

            # Calculate bits
            num_bits = sum(len(s) * 8 for s in out["strings"][0])  # y strings
            num_bits += sum(len(s) * 8 for s in out["strings"][1])  # z strings

            # Decompress
            start = time.time()
            rec = model.decompress_wavefront(out["strings"], out["shape"])
            dec_time = time.time() - start

            x_hat = rec["x_hat"]

            psnr = compute_psnr(x, x_hat)
            bpp = compute_bpp(num_bits, num_pixels)

            total_bpp += bpp
            total_psnr += psnr
            total_enc_time += enc_time
            total_dec_time += dec_time

    n = len(image_paths)
    return {
        "bpp": total_bpp / n,
        "psnr": total_psnr / n,
        "enc_time": total_enc_time / n,
        "dec_time": total_dec_time / n,
    }


def run_experiment(
    quality: int = 3,
    group_sizes: List[int] = [1, 2, 4, 8],
    fill_methods: List[str] = ["zero", "mean", "median", "gaussian_mean"],
    kodak_path: str = "/root/shared_smurai/kodak",
    device_str: str = "cuda",
):
    """Run comparison experiment across different fill methods and group sizes.

    Args:
        quality: Cheng2020 quality level (1-6)
        group_sizes: List of diagonal group sizes to test
        fill_methods: List of fill methods to test
        kodak_path: Path to Kodak dataset
        device_str: Device to use ("cuda" or "cpu")
    """
    import os
    import glob

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get image paths
    image_paths = sorted(glob.glob(os.path.join(kodak_path, "*.png")))
    print(f"Found {len(image_paths)} images in {kodak_path}")

    # Load pretrained weights and get N from the model
    from compressai.zoo import cheng2020_attn
    pretrained = cheng2020_attn(quality=quality, pretrained=True)
    N = pretrained.N  # Get the correct N value from pretrained model
    state_dict = pretrained.state_dict()
    print(f"Loaded pretrained model with N={N}")

    results = []

    for group_size in group_sizes:
        for fill_method in fill_methods:
            if group_size == 1 and fill_method != "zero":
                # group_size=1 means no grouping, fill method doesn't matter
                continue

            print(f"\n{'='*60}")
            print(f"Testing: group_size={group_size}, fill_method={fill_method}")
            print(f"{'='*60}")

            # Create model with correct N from pretrained
            model = Cheng2020WaveFrontExpBase(
                N=N,
                diag_group_size=group_size,
                fill_method=fill_method,
            )
            model.load_state_dict(state_dict)
            model = model.to(device).eval()
            model.update()

            # Evaluate
            metrics = evaluate_model(model, image_paths, device)

            result = {
                "group_size": group_size,
                "fill_method": fill_method,
                **metrics,
            }
            results.append(result)

            print(f"Results: BPP={metrics['bpp']:.4f}, PSNR={metrics['psnr']:.2f}dB, "
                  f"Enc={metrics['enc_time']*1000:.1f}ms, Dec={metrics['dec_time']*1000:.1f}ms")

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'Group Size':<12} {'Fill Method':<15} {'BPP':<10} {'PSNR (dB)':<12} {'Enc (ms)':<10} {'Dec (ms)':<10}")
    print("-"*80)

    # Sort by group_size, then by BPP (lower is better at same PSNR)
    for r in sorted(results, key=lambda x: (x['group_size'], x['bpp'])):
        print(f"{r['group_size']:<12} {r['fill_method']:<15} {r['bpp']:<10.4f} {r['psnr']:<12.2f} "
              f"{r['enc_time']*1000:<10.1f} {r['dec_time']*1000:<10.1f}")

    # Find best fill method for each group size
    print("\n" + "="*80)
    print("BEST FILL METHOD PER GROUP SIZE (by BPP at similar PSNR)")
    print("="*80)

    for gs in group_sizes:
        gs_results = [r for r in results if r['group_size'] == gs]
        if gs_results:
            # Sort by PSNR (higher better), then by BPP (lower better)
            best = min(gs_results, key=lambda x: x['bpp'] - x['psnr'] * 0.01)
            print(f"Group size {gs}: {best['fill_method']} (BPP={best['bpp']:.4f}, PSNR={best['psnr']:.2f}dB)")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate different group fill methods")
    parser.add_argument("--quality", type=int, default=3, help="Cheng2020 quality (1-6)")
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[1, 2, 4],
                        help="Diagonal group sizes to test")
    parser.add_argument("--fill-methods", type=str, nargs="+",
                        default=["zero", "mean", "median", "gaussian_mean"],
                        help="Fill methods to test")
    parser.add_argument("--kodak-path", type=str, default="/root/shared_smurai/kodak",
                        help="Path to Kodak dataset")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    args = parser.parse_args()

    results = run_experiment(
        quality=args.quality,
        group_sizes=args.group_sizes,
        fill_methods=args.fill_methods,
        kodak_path=args.kodak_path,
        device_str=args.device,
    )
