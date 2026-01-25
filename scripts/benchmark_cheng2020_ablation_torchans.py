"""Benchmark Cheng2020 ablations with torch_ans + build_index_optimized across batching modes.

Variants:
    (1) loop_batch_torchans   : Legacy V1 batching (per-diagonal loops) but torch_ans + searchsorted indexes
    (2) unfold_batch_torchans : V2 unfold batching, torch_ans + searchsorted indexes
    (3) selective_batch_v3    : V3 selective batching (default), torch_ans + searchsorted indexes

Notes:
    - Expects torch_ans extension to be available (V3 will warn/fallback otherwise).
    - Uses full searchsorted-based _build_indexes_optimized in all variants.
    - Designed for GPU runs; falls back to CPU but will be slow.
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wavefront_model.archive_cheng2020_wavefront_v1 import Cheng2020WaveFront as Cheng2020WaveFrontV1Legacy
from wavefront_model.cheng2020_wavefront import (
    Cheng2020AttentionWaveFrontV2,
    Cheng2020AttentionWaveFrontV3,
    Cheng2020AttentionWaveFrontV4,
    Cheng2020AttentionWaveFrontV4GroupFill2Mean,
    Cheng2020AttentionWaveFrontV4GroupFill3Mean,
    Cheng2020AttentionWaveFrontV4GroupFillMean,
)
from wavefront_model.wavefront_mixin_v2 import WaveFrontMixinV2
from wavefront_model import wavefront_mixin_v3
from wavefront_model.wavefront_mixin_v3 import TorchRansEncoder, TorchRansDecoder
from compressai.ans import BufferedRansEncoder, RansDecoder


# --------------------------------------------------------------------------------------
# Helpers

def load_image(path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def pad_to_factor(x: torch.Tensor, factor: int) -> torch.Tensor:
    if factor <= 1:
        return x
    h, w = x.size(2), x.size(3)
    ph = (-h) % factor
    pw = (-w) % factor
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph))


def _build_indexes_optimized(gc, scales: torch.Tensor) -> torch.Tensor:
    """searchsorted build_indexes identical to V2/V3."""
    scales = gc.lower_bound_scale(scales)
    scale_table = gc.scale_table
    idx = torch.searchsorted(scale_table, scales.reshape(-1))
    idx = torch.clamp(idx, 0, len(scale_table) - 1)
    return idx.reshape(scales.shape).int()


def _cdf_tensors(gc):
    cdfs = gc.quantized_cdf.int().contiguous()
    cdfs_sizes = gc.cdf_length.int().contiguous()
    offsets = gc.offset.int().contiguous()
    return cdfs, cdfs_sizes, offsets


@dataclass
class BenchResult:
    enc: float
    dec: float
    alloc_avg: float
    alloc_peak: float
    reserved_avg: float
    reserved_peak: float
    bpp: float
    psnr: float
    n: int


def _load_state(model: torch.nn.Module, checkpoint: str):
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    model.update()
    return model


def _mark_channels_last(model: torch.nn.Module):
    model._use_channels_last = True
    return model


# --------------------------------------------------------------------------------------
# Variant classes with torch_ans + searchsorted indexes


class Cheng2020LoopTorchAns(Cheng2020WaveFrontV1Legacy):
    """V1 loop batching but torch_ans encode/decode and searchsorted indexes."""

    def __init__(self, *args, use_torch_ans: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_torch_ans = use_torch_ans

    def _compress_ar_wavefront(self, y_hat, params, height, width, kernel_size, padding):
        gc = self.gaussian_conditional
        cdfs, cdfs_sizes, offsets = _cdf_tensors(gc)
        if self.use_torch_ans:
            encoder = TorchRansEncoder()
        else:
            encoder = BufferedRansEncoder()
            self._cdf_list = gc.quantized_cdf.tolist()
            self._cdf_lengths_list = gc.cdf_length.tolist()
            self._offsets_list = gc.offset.tolist()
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

        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)
            h_list = h_coords.tolist()
            w_list = w_coords.tolist()

            if n_pixels == 1:
                h, w = h_list[0], w_list[0]
                y_crop = y_hat[:, :, h:h+kernel_size, w:w+kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h:h+1, w:w+1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = _build_indexes_optimized(gc, scales_hat)

                y_val = y_original[:, :, h + padding, w + padding]
                y_q = gc.quantize(y_val, "symbols", means_hat)

                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                all_symbols[pixel_idx] = y_q.squeeze().to(torch.int32)
                all_indexes[pixel_idx] = indexes.squeeze().to(torch.int32)
                pixel_idx += 1
            else:
                y_crops_batch = torch.stack([
                    y_hat[0, :, h:h+kernel_size, w:w+kernel_size]
                    for h, w in zip(h_list, w_list)
                ], dim=0)

                ctx_p_batch = F.conv2d(y_crops_batch, masked_weight, bias=self.context_prediction.bias)

                p_batch = torch.stack([
                    params[0, :, h:h+1, w:w+1].squeeze(-1).squeeze(-1)
                    for h, w in zip(h_list, w_list)
                ], dim=0).unsqueeze(-1).unsqueeze(-1)

                gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
                gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
                scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)

                indexes_batch = _build_indexes_optimized(gc, scales_hat_batch)

                y_vals_batch = torch.stack([
                    y_original[0, :, h + padding, w + padding]
                    for h, w in zip(h_list, w_list)
                ], dim=0)

                y_q_batch = gc.quantize(y_vals_batch, "symbols", means_hat_batch)
                y_hat_updated_batch = y_q_batch + means_hat_batch

                flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
                y_hat.view(M, -1).scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), y_hat_updated_batch.t())

                all_symbols[pixel_idx:pixel_idx+n_pixels] = y_q_batch.to(torch.int32)
                all_indexes[pixel_idx:pixel_idx+n_pixels] = indexes_batch.to(torch.int32)
                pixel_idx += n_pixels

        symbols_flat = all_symbols.reshape(-1).contiguous()
        indexes_flat = all_indexes.reshape(-1).contiguous()
        if self.use_torch_ans:
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            encoder.encode_with_indexes(
                symbols_flat.tolist(), indexes_flat.tolist(), self._cdf_list, self._cdf_lengths_list, self._offsets_list
            )
        return encoder.flush()

    def _decompress_ar_wavefront(self, y_string, y_hat, params, height, width, kernel_size, padding):
        gc = self.gaussian_conditional
        cdfs, cdfs_sizes, offsets = _cdf_tensors(gc)
        if self.use_torch_ans:
            decoder = TorchRansDecoder()
        else:
            decoder = RansDecoder()
            self._cdf_list = gc.quantized_cdf.tolist()
            self._cdf_lengths_list = gc.cdf_length.tolist()
            self._offsets_list = gc.offset.tolist()
        decoder.set_stream(y_string)

        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        device = y_hat.device
        M = y_hat.size(1)
        y_hat_flat = y_hat.view(M, -1)
        W_padded = y_hat.size(3)

        diag_indices = self._get_diag_indices(height, width, device)

        for h_coords, w_coords in diag_indices:
            n_pixels = len(h_coords)
            h_list = h_coords.tolist()
            w_list = w_coords.tolist()

            if n_pixels == 1:
                h, w = h_list[0], w_list[0]
                y_crop = y_hat[:, :, h:h+kernel_size, w:w+kernel_size]
                ctx_p = F.conv2d(y_crop, masked_weight, bias=self.context_prediction.bias)

                p = params[:, :, h:h+1, w:w+1]
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = _build_indexes_optimized(gc, scales_hat)
                if self.use_torch_ans:
                    rv = decoder.decode_stream(indexes.reshape(-1).int().contiguous(), cdfs, cdfs_sizes, offsets)
                    rv = rv.to(device=device, dtype=y_hat.dtype).reshape(1, -1, 1, 1)
                else:
                    rv = decoder.decode_stream(
                        indexes.reshape(-1).int().contiguous().tolist(),
                        self._cdf_list,
                        self._cdf_lengths_list,
                        self._offsets_list,
                    )
                    rv = torch.tensor(rv, device=device, dtype=y_hat.dtype).reshape(1, -1, 1, 1)
                rv = gc.dequantize(rv, means_hat)
                y_hat[:, :, h + padding, w + padding] = rv.squeeze()
            else:
                y_crops_batch = torch.stack([
                    y_hat[0, :, h:h+kernel_size, w:w+kernel_size]
                    for h, w in zip(h_list, w_list)
                ], dim=0)
                ctx_p_batch = F.conv2d(y_crops_batch, masked_weight, bias=self.context_prediction.bias)

                p_batch = torch.stack([
                    params[0, :, h:h+1, w:w+1].squeeze(-1).squeeze(-1)
                    for h, w in zip(h_list, w_list)
                ], dim=0).unsqueeze(-1).unsqueeze(-1)

                gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
                gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
                scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
                indexes_batch = _build_indexes_optimized(gc, scales_hat_batch)

                idx_flat = indexes_batch.reshape(-1).int().contiguous()
                if self.use_torch_ans:
                    rv_flat = decoder.decode_stream(idx_flat, cdfs, cdfs_sizes, offsets)
                    rv_batch = rv_flat.to(device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
                else:
                    rv_flat = decoder.decode_stream(
                        idx_flat.tolist(), self._cdf_list, self._cdf_lengths_list, self._offsets_list
                    )
                    rv_batch = torch.tensor(rv_flat, device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
                rv_batch = gc.dequantize(rv_batch, means_hat_batch)

                flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
                y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), rv_batch.t())


class Cheng2020UnfoldTorchAns(Cheng2020AttentionWaveFrontV2):
    """V2 unfold batching with torch_ans and searchsorted indexes."""

    def __init__(self, *args, use_torch_ans: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_torch_ans = use_torch_ans

    def _build_indexes_optimized(self, scales: torch.Tensor) -> torch.Tensor:
        return _build_indexes_optimized(self.gaussian_conditional, scales)

    def _compress_ar_wavefront_optimized(self, y_hat, params, height, width, kernel_size, padding):
        gc = self.gaussian_conditional
        cdfs, cdfs_sizes, offsets = _cdf_tensors(gc)
        if self.use_torch_ans:
            encoder = TorchRansEncoder()
        else:
            encoder = BufferedRansEncoder()
            self._cdf_list = gc.quantized_cdf.tolist()
            self._cdf_lengths_list = gc.cdf_length.tolist()
            self._offsets_list = gc.offset.tolist()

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
            patches = F.unfold(y_hat, kernel_size=kernel_size)
            patch_indices = h_coords * W_out + w_coords
            selected_patches = patches[0, :, patch_indices]
            y_crops_batch = selected_patches.t().reshape(n_pixels, M, kernel_size, kernel_size)

            ctx_p_batch = F.conv2d(y_crops_batch, masked_weight, bias=self.context_prediction.bias)
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

            gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
            indexes_batch = self._build_indexes_optimized(scales_hat_batch)

            y_vals_batch = y_original[0, :, h_coords + padding, w_coords + padding].t()
            y_q_batch = gc.quantize(y_vals_batch, "symbols", means_hat_batch)
            y_hat_updated_batch = y_q_batch + means_hat_batch

            flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
            y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), y_hat_updated_batch.t())

            all_symbols[pixel_idx:pixel_idx + n_pixels] = y_q_batch.to(torch.int32)
            all_indexes[pixel_idx:pixel_idx + n_pixels] = indexes_batch.to(torch.int32)
            pixel_idx += n_pixels

        symbols_flat = all_symbols.reshape(-1).contiguous()
        indexes_flat = all_indexes.reshape(-1).contiguous()
        if self.use_torch_ans:
            encoder.encode_with_indexes(symbols_flat, indexes_flat, cdfs, cdfs_sizes, offsets)
        else:
            encoder.encode_with_indexes(
                symbols_flat.tolist(), indexes_flat.tolist(), self._cdf_list, self._cdf_lengths_list, self._offsets_list
            )
        return encoder.flush()

    def _decompress_ar_wavefront_optimized(self, y_string, y_hat, params, height, width, kernel_size, padding):
        gc = self.gaussian_conditional
        cdfs, cdfs_sizes, offsets = _cdf_tensors(gc)
        if self.use_torch_ans:
            decoder = TorchRansDecoder()
        else:
            decoder = RansDecoder()
            self._cdf_list = gc.quantized_cdf.tolist()
            self._cdf_lengths_list = gc.cdf_length.tolist()
            self._offsets_list = gc.offset.tolist()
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
            patches = F.unfold(y_hat, kernel_size=kernel_size)
            patch_indices = h_coords * W_out + w_coords
            selected_patches = patches[0, :, patch_indices]
            y_crops_batch = selected_patches.t().reshape(n_pixels, M, kernel_size, kernel_size)

            ctx_p_batch = F.conv2d(y_crops_batch, masked_weight, bias=self.context_prediction.bias)
            p_batch = params[0, :, h_coords, w_coords].t().unsqueeze(-1).unsqueeze(-1)

            gaussian_params_batch = self.entropy_parameters(torch.cat((p_batch, ctx_p_batch), dim=1))
            gaussian_params_batch = gaussian_params_batch.squeeze(-1).squeeze(-1)
            scales_hat_batch, means_hat_batch = gaussian_params_batch.chunk(2, dim=1)
            indexes_batch = self._build_indexes_optimized(scales_hat_batch)

            idx_flat = indexes_batch.reshape(-1).int().contiguous()
            if self.use_torch_ans:
                rv_flat = decoder.decode_stream(idx_flat, cdfs, cdfs_sizes, offsets)
                rv_batch = rv_flat.to(device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            else:
                rv_flat = decoder.decode_stream(
                    idx_flat.tolist(), self._cdf_list, self._cdf_lengths_list, self._offsets_list
                )
                rv_batch = torch.tensor(rv_flat, device=device, dtype=y_hat.dtype).reshape(n_pixels, M)
            rv_batch = gc.dequantize(rv_batch, means_hat_batch)

            flat_idx = (h_coords + padding) * W_padded + (w_coords + padding)
            y_hat_flat.scatter_(1, flat_idx.unsqueeze(0).expand(M, -1), rv_batch.t())


class Cheng2020SelectiveTorchAns(Cheng2020AttentionWaveFrontV3):
    """V3 default; already torch_ans + searchsorted."""

    pass


class Cheng2020CachedPatchTorchAns(Cheng2020AttentionWaveFrontV4):
    """V4 cached flat patch indices + torch_ans + searchsorted."""

    pass


class Cheng2020CachedPatchTorchAnsGemm(Cheng2020AttentionWaveFrontV4):
    """V4 + GEMM-based masked conv from gathered patches."""

    def _ctx_from_patches(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (n_pixels, M, ks, ks)
        n_pixels, M, ks, _ = patches.shape
        masked_weight = self.context_prediction.weight * self.context_prediction.mask  # (C_out, M, ks, ks)
        Cout = masked_weight.size(0)
        weight_flat = masked_weight.view(Cout, -1)  # (C_out, M*ks*ks)
        patches_flat = patches.reshape(n_pixels, M * ks * ks)  # (n_pixels, M*ks*ks)
        bias = self.context_prediction.bias
        ctx = torch.matmul(patches_flat, weight_flat.t())
        if bias is not None:
            ctx = ctx + bias
        return ctx.view(n_pixels, Cout, 1, 1)


class Cheng2020CachedPatchTorchAnsGroupFillMean(Cheng2020AttentionWaveFrontV4GroupFillMean):
    """V4 with masked-mean group fill, diag_group_size=4."""

    pass


class Cheng2020CachedPatchTorchAnsGroupFill2Mean(Cheng2020AttentionWaveFrontV4GroupFill2Mean):
    """V4 with masked-mean group fill, diag_group_size=2."""

    pass


class Cheng2020CachedPatchTorchAnsGroupFill3Mean(Cheng2020AttentionWaveFrontV4GroupFill3Mean):
    """V4 with masked-mean group fill, diag_group_size=3."""

    pass


# --------------------------------------------------------------------------------------
# Benchmark runner


def gather_images(folder: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg"}
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
    return [p for p in paths if os.path.splitext(p)[1].lower() in exts]


def benchmark_dataset(
    name: str,
    image_paths: List[str],
    model_builder: Callable[[], torch.nn.Module],
    device: torch.device,
    warmup: int,
    runs: int,
    pad_factor: int,
) -> BenchResult:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = model_builder().to(device)
    use_channels_last = getattr(model, "_use_channels_last", False)
    if use_channels_last:
        torch.backends.cudnn.benchmark = True
        model = model.to(memory_format=torch.channels_last)
    # Warmup
    if warmup > 0:
        img0 = pad_to_factor(load_image(image_paths[0], device), pad_factor)
        if use_channels_last:
            img0 = img0.to(memory_format=torch.channels_last)
        with torch.no_grad():
            for _ in range(warmup):
                out = model.compress_wavefront(img0)
                model.decompress_wavefront(out["strings"], out["shape"])
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    enc_times = []
    dec_times = []
    allocs = []
    reserves = []
    peak_alloc = 0.0
    peak_reserve = 0.0
    bpps = []
    psnrs = []

    for img_path in tqdm(image_paths, desc=name):
        img_orig = load_image(img_path, device)
        orig_h, orig_w = img_orig.size(2), img_orig.size(3)
        img = pad_to_factor(img_orig, pad_factor)
        if use_channels_last:
            img = img.to(memory_format=torch.channels_last)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            enc_run = []
            dec_run = []
            out = None
            dec = None
            for _ in range(runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                out = model.compress_wavefront(img)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                dec = model.decompress_wavefront(out["strings"], out["shape"])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                enc_run.append(t2 - t1)
                dec_run.append(t3 - t2)
            enc_times.append(sum(enc_run) / runs)
            dec_times.append(sum(dec_run) / runs)

        # metrics from last run
        if out is not None and dec is not None:
            num_pixels = orig_h * orig_w
            bpp = (
                sum(len(s) for s in out["strings"][0]) + sum(len(s) for s in out["strings"][1])
            ) * 8 / num_pixels
            bpps.append(bpp)
            rec = dec["x_hat"][:, :, :orig_h, :orig_w]
            mse = torch.mean((rec - img_orig) ** 2)
            eps = 1e-12
            psnr = 10 * torch.log10(1.0 / torch.clamp(mse, min=eps)).item()
            psnrs.append(psnr)

        if device.type == "cuda":
            alloc = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            reserve = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
            allocs.append(alloc)
            reserves.append(reserve)
            peak_alloc = max(peak_alloc, alloc)
            peak_reserve = max(peak_reserve, reserve)
            torch.cuda.empty_cache()

    return BenchResult(
        enc=sum(enc_times) / len(enc_times),
        dec=sum(dec_times) / len(dec_times),
        alloc_avg=sum(allocs) / len(allocs) if allocs else 0.0,
        alloc_peak=peak_alloc,
        reserved_avg=sum(reserves) / len(reserves) if reserves else 0.0,
        reserved_peak=peak_reserve,
        bpp=sum(bpps) / len(bpps) if bpps else 0.0,
        psnr=sum(psnrs) / len(psnrs) if psnrs else 0.0,
        n=len(image_paths),
    )


def main():
    parser = argparse.ArgumentParser(description="Cheng2020 ablations (torch_ans + searchsorted)")
    parser.add_argument("--checkpoint", required=True, help="Cheng2020Attention checkpoint path")
    parser.add_argument("--kodak-dir", required=True)
    parser.add_argument("--clic-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pad-factor", type=int, default=64)
    parser.add_argument("--N", type=int, default=128, help="Base channel size of the checkpoint")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "loop_batch_torchans",
            "unfold_batch_torchans",
            "selective_batch_v3",
            "cached_patch_v4",
            "cached_patch_v4_channels_last",
            "cached_patch_v4_gemm",
            "cached_patch_v4_groupfill2_mean",
            "cached_patch_v4_groupfill3_mean",
            "cached_patch_v4_groupfill4_mean",
        ],
        choices=[
            "loop_batch_torchans",
            "unfold_batch_torchans",
            "selective_batch_v3",
            "cached_patch_v4",
            "cached_patch_v4_channels_last",
            "cached_patch_v4_gemm",
            "cached_patch_v4_groupfill2_mean",
            "cached_patch_v4_groupfill3_mean",
            "cached_patch_v4_groupfill4_mean",
        ],
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    kodak = gather_images(args.kodak_dir)
    clic = gather_images(args.clic_dir)

    builders: Dict[str, Callable[[], torch.nn.Module]] = {
        "loop_batch_torchans": lambda: _load_state(Cheng2020LoopTorchAns(N=args.N), args.checkpoint),
        "unfold_batch_torchans": lambda: _load_state(Cheng2020UnfoldTorchAns(N=args.N), args.checkpoint),
        "selective_batch_v3": lambda: _load_state(Cheng2020SelectiveTorchAns(N=args.N), args.checkpoint),
        "cached_patch_v4": lambda: _load_state(Cheng2020CachedPatchTorchAns(N=args.N), args.checkpoint),
        "cached_patch_v4_channels_last": lambda: _mark_channels_last(
            _load_state(Cheng2020CachedPatchTorchAns(N=args.N), args.checkpoint)
        ),
        "cached_patch_v4_gemm": lambda: _load_state(Cheng2020CachedPatchTorchAnsGemm(N=args.N), args.checkpoint),
        "cached_patch_v4_groupfill2_mean": lambda: _load_state(
            Cheng2020CachedPatchTorchAnsGroupFill2Mean(N=args.N), args.checkpoint
        ),
        "cached_patch_v4_groupfill3_mean": lambda: _load_state(
            Cheng2020CachedPatchTorchAnsGroupFill3Mean(N=args.N), args.checkpoint
        ),
        "cached_patch_v4_groupfill4_mean": lambda: _load_state(
            Cheng2020CachedPatchTorchAnsGroupFillMean(N=args.N), args.checkpoint
        ),
    }

    for variant in args.variants:
        print(f"\n=== Variant: {variant} ===")
        builder = builders[variant]
        for name, imgs in [("Kodak", kodak), ("CLIC", clic)]:
            result = benchmark_dataset(name, imgs, builder, device, args.warmup, args.runs, args.pad_factor)
            print(
                f"{name}: enc {result.enc:.4f}s dec {result.dec:.4f}s | "
                f"alloc avg {result.alloc_avg:.1f}MB peak {result.alloc_peak:.1f}MB | "
                f"reserved avg {result.reserved_avg:.1f}MB peak {result.reserved_peak:.1f}MB | "
                f"bpp {result.bpp:.4f} psnr {result.psnr:.2f} | "
                f"images {result.n}"
            )


if __name__ == "__main__":
    main()
