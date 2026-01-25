"""Benchmark ablations of Cheng2020 wavefront variants.

Variants:
    1) V1  : loop-based batching (legacy diagonal, CompressAI build_indexes/RANS)
    2) V2  : unfold() batching, but CompressAI build_indexes/RANS (no searchsorted)
    3) V3a : selective batching logic, but CompressAI build_indexes/RANS (force no torch_ans)
    4) V3b : V3a + searchsorted build_index + torch_ans (if available)

Outputs average encode/decode time and average/peak VRAM for Kodak and CLIC.
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compressai.models.waseda import Cheng2020Attention

from wavefront_model.archive_cheng2020_wavefront_v1 import Cheng2020WaveFront as Cheng2020WaveFrontV1Legacy
from wavefront_model.cheng2020_wavefront import (
    Cheng2020AttentionWaveFrontV2,
    Cheng2020AttentionWaveFrontV3,
)
from wavefront_model import wavefront_mixin_v3
from wavefront_model.wavefront_mixin_v2 import WaveFrontMixinV2
from wavefront_model.wavefront_mixin_v3 import WaveFrontMixinV3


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


@dataclass
class BenchResult:
    avg_enc: float
    avg_dec: float
    avg_alloc_mb: float
    peak_alloc_mb: float
    avg_reserved_mb: float
    peak_reserved_mb: float
    num_images: int


def _load_state(model: torch.nn.Module, checkpoint: str):
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    model.update()
    return model


# -------- Variant definitions -------------------------------------------------
class Cheng2020AttentionWaveFrontV2_NoOptIndex(WaveFrontMixinV2, Cheng2020Attention):
    """V2 logic but stick to CompressAI build_indexes (no searchsorted)."""

    def _build_indexes_optimized(self, scales: torch.Tensor) -> torch.Tensor:
        return self.gaussian_conditional.build_indexes(scales)


class Cheng2020AttentionWaveFrontV3_NoOptIndex_NoTorchAns(WaveFrontMixinV3, Cheng2020Attention):
    """V3 selective batching, but force CompressAI build_indexes and no torch_ans."""

    def _build_indexes_optimized(self, scales: torch.Tensor) -> torch.Tensor:
        return self.gaussian_conditional.build_indexes(scales)

    def _compress_ar_wavefront_v3(self, *args, **kwargs):
        prev = wavefront_mixin_v3.HAS_TORCH_ANS
        wavefront_mixin_v3.HAS_TORCH_ANS = False
        try:
            return super()._compress_ar_wavefront_v3(*args, **kwargs)
        finally:
            wavefront_mixin_v3.HAS_TORCH_ANS = prev

    def _decompress_ar_wavefront_v3(self, *args, **kwargs):
        prev = wavefront_mixin_v3.HAS_TORCH_ANS
        wavefront_mixin_v3.HAS_TORCH_ANS = False
        try:
            return super()._decompress_ar_wavefront_v3(*args, **kwargs)
        finally:
            wavefront_mixin_v3.HAS_TORCH_ANS = prev


def get_variants(N: int) -> Dict[str, Callable[[str, torch.device], torch.nn.Module]]:
    return {
        "v1_loop": lambda ckpt, dev: _load_state(Cheng2020WaveFrontV1Legacy(N=N), ckpt).to(dev),
        "v2_unfold_no_opt": lambda ckpt, dev: _load_state(
            Cheng2020AttentionWaveFrontV2_NoOptIndex(N=N), ckpt
        ).to(dev),
        "v3_selective_no_opt": lambda ckpt, dev: _load_state(
            Cheng2020AttentionWaveFrontV3_NoOptIndex_NoTorchAns(N=N), ckpt
        ).to(dev),
        "v3_full_torchans": lambda ckpt, dev: _load_state(Cheng2020AttentionWaveFrontV3(N=N), ckpt).to(dev),
    }


def benchmark_dataset(
    name: str,
    image_paths: List[str],
    model_builder: Callable[[str, torch.device], torch.nn.Module],
    checkpoint: str,
    device: torch.device,
    warmup: int,
    runs: int,
    pad_factor: int,
) -> BenchResult:
    print(f"\nDataset: {name}, images={len(image_paths)}")
    model = model_builder(checkpoint, device)

    # Warmup on first image
    img0 = pad_to_factor(load_image(image_paths[0], device), pad_factor)
    with torch.no_grad():
        for _ in range(warmup):
            wf = model.compress_wavefront(img0)
            model.decompress_wavefront(wf["strings"], wf["shape"])
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    enc_times: List[float] = []
    dec_times: List[float] = []
    allocs: List[float] = []
    reserves: List[float] = []
    peak_alloc = 0.0
    peak_reserve = 0.0

    for img_path in tqdm(image_paths, desc=name):
        img = pad_to_factor(load_image(img_path, device), pad_factor)

        # VRAM stats per image
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            enc_runs: List[float] = []
            dec_runs: List[float] = []
            for _ in range(runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                out = model.compress_wavefront(img)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                model.decompress_wavefront(out["strings"], out["shape"])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                enc_runs.append(t2 - t1)
                dec_runs.append(t3 - t2)
            enc_times.append(sum(enc_runs) / runs)
            dec_times.append(sum(dec_runs) / runs)

        if device.type == "cuda":
            alloc = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            reserve = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
            allocs.append(alloc)
            reserves.append(reserve)
            peak_alloc = max(peak_alloc, alloc)
            peak_reserve = max(peak_reserve, reserve)
            torch.cuda.empty_cache()

    return BenchResult(
        avg_enc=sum(enc_times) / len(enc_times),
        avg_dec=sum(dec_times) / len(dec_times),
        avg_alloc_mb=sum(allocs) / len(allocs) if allocs else 0.0,
        peak_alloc_mb=peak_alloc,
        avg_reserved_mb=sum(reserves) / len(reserves) if reserves else 0.0,
        peak_reserved_mb=peak_reserve,
        num_images=len(image_paths),
    )


def gather_images(folder: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg"}
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
    return [p for p in paths if os.path.splitext(p)[1].lower() in exts]


def main():
    parser = argparse.ArgumentParser(description="Cheng2020 wavefront ablation benchmark")
    parser.add_argument("--checkpoint", required=True, help="Path to Cheng2020Attention checkpoint")
    parser.add_argument("--N", type=int, default=128, help="Base channel size of the checkpoint (default 128)")
    parser.add_argument("--kodak-dir", required=True, help="Path to Kodak images")
    parser.add_argument("--clic-dir", required=True, help="Path to CLIC images")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pad-factor", type=int, default=64, help="Pad images to this multiple")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        choices=None,
        help="Which variants to run",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    kodak = gather_images(args.kodak_dir)
    clic = gather_images(args.clic_dir)

    variants = get_variants(args.N)
    if args.variants is None:
        args.variants = list(variants.keys())
    for variant in args.variants:
        print(f"\n=== Variant: {variant} ===")
        builder = variants[variant]
        for ds_name, imgs in [("Kodak", kodak), ("CLIC", clic)]:
            result = benchmark_dataset(
                ds_name,
                imgs,
                builder,
                args.checkpoint,
                device,
                args.warmup,
                args.runs,
                args.pad_factor,
            )
            print(
                f"{ds_name}: enc {result.avg_enc:.4f}s, dec {result.avg_dec:.4f}s "
                f"| alloc avg {result.avg_alloc_mb:.1f}MB peak {result.peak_alloc_mb:.1f}MB "
                f"| reserved avg {result.avg_reserved_mb:.1f}MB peak {result.peak_reserved_mb:.1f}MB "
                f"| images {result.num_images}"
            )


if __name__ == "__main__":
    main()
