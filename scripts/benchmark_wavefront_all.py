"""Benchmark all wavefront models on a dataset (e.g., Kodak).

This benchmarks wavefront vs. original autoregressive paths for:
  - MBT2018WaveFrontV2
  - Cheng2020AttentionWaveFrontV2
  - Cheng2020AnchorWaveFrontV2
  - InvCompressWaveFront

Example:
python scripts/benchmark_wavefront_all.py \
  --dataset-dir /root/shared_smurai/kodak \
  --mbt-checkpoint /root/shared_smurai/mbt2018-3-22901978.pth.tar \
  --cheng-attn-checkpoint /root/shared_smurai/cheng2020_attn-mse-3.pth.tar \
  --invcompress-checkpoint /root/shared_smurai/invcompress_q3.tar \
  --device cuda --warmup 1 --runs 1
"""

import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compressai.zoo.pretrained import load_pretrained
from wavefront_model import (
    MBT2018WaveFrontV2,
    Cheng2020AttentionWaveFrontV2,
    Cheng2020AnchorWaveFrontV2,
)
from wavefront_model.invcompress_wavefront import InvCompressWaveFront


def setup_deterministic():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_image(path: str, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bpp_from_strings(strings: List[List[bytes]], num_pixels: int) -> float:
    y_bytes = sum(len(s) for s in strings[0])
    z_bytes = sum(len(s) for s in strings[1])
    return (y_bytes + z_bytes) * 8 / num_pixels


def benchmark_model(
    model_name: str,
    model_builder: Callable[[], torch.nn.Module],
    image_paths: List[str],
    device: str,
    warmup: int,
    runs: int,
) -> Dict[str, float]:
    print(f"\n=== {model_name} ===")
    model = model_builder().to(device)
    model.eval()
    model.update()

    # Warmup on first image
    img0 = load_image(image_paths[0], device)
    with torch.no_grad():
        for _ in range(warmup):
            wf = model.compress_wavefront(img0)
            model.decompress_wavefront(wf["strings"], wf["shape"])
            orig = model.compress(img0)
            model.decompress(orig["strings"], orig["shape"])
        synchronize()

    metrics = {
        "compress_wf": [],
        "decompress_wf": [],
        "compress_orig": [],
        "decompress_orig": [],
        "bpp_wf": [],
        "bpp_orig": [],
        "psnr_wf": [],
        "psnr_orig": [],
    }

    for img_path in image_paths:
        img = load_image(img_path, device)
        num_pixels = img.size(2) * img.size(3)

        with torch.no_grad():
            # Wavefront
            compress_times = []
            decompress_times = []
            for _ in range(runs):
                synchronize()
                t1 = time.perf_counter()
                out_wf = model.compress_wavefront(img)
                synchronize()
                t2 = time.perf_counter()
                dec_wf = model.decompress_wavefront(out_wf["strings"], out_wf["shape"])
                synchronize()
                t3 = time.perf_counter()
                compress_times.append(t2 - t1)
                decompress_times.append(t3 - t2)
            metrics["compress_wf"].append(sum(compress_times) / runs)
            metrics["decompress_wf"].append(sum(decompress_times) / runs)

            # Original
            compress_times = []
            decompress_times = []
            for _ in range(runs):
                synchronize()
                t1 = time.perf_counter()
                out_orig = model.compress(img)
                synchronize()
                t2 = time.perf_counter()
                dec_orig = model.decompress(out_orig["strings"], out_orig["shape"])
                synchronize()
                t3 = time.perf_counter()
                compress_times.append(t2 - t1)
                decompress_times.append(t3 - t2)
            metrics["compress_orig"].append(sum(compress_times) / runs)
            metrics["decompress_orig"].append(sum(decompress_times) / runs)

        # Quality
        metrics["bpp_wf"].append(bpp_from_strings(out_wf["strings"], num_pixels))
        metrics["bpp_orig"].append(bpp_from_strings(out_orig["strings"], num_pixels))
        metrics["psnr_wf"].append(
            10 * torch.log10(1 / F.mse_loss(dec_wf["x_hat"], img)).item()
        )
        metrics["psnr_orig"].append(
            10 * torch.log10(1 / F.mse_loss(dec_orig["x_hat"], img)).item()
        )

        print(f"{img_path} done")

    def avg(key: str) -> float:
        return sum(metrics[key]) / len(metrics[key])

    summary = {
        "compress_wf": avg("compress_wf"),
        "decompress_wf": avg("decompress_wf"),
        "compress_orig": avg("compress_orig"),
        "decompress_orig": avg("decompress_orig"),
        "bpp_wf": avg("bpp_wf"),
        "bpp_orig": avg("bpp_orig"),
        "psnr_wf": avg("psnr_wf"),
        "psnr_orig": avg("psnr_orig"),
        "speedup_compress": avg("compress_orig") / avg("compress_wf"),
        "speedup_decompress": avg("decompress_orig") / avg("decompress_wf"),
    }
    print(f"\n{model_name} summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


def build_mbt_model(ckpt: str, device: str):
    def _builder():
        model = MBT2018WaveFrontV2(N=192, M=192)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(load_pretrained(state))
        return model

    return _builder


def build_cheng_attn_model(ckpt: str, device: str):
    def _builder():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if "state_dict" in state:
            state = state["state_dict"]
        flat_state = {}
        for k, v in state.items():
            nk = k
            if nk.startswith("latent_codec.y."):
                nk = nk.replace("latent_codec.y.", "")
            elif nk.startswith("latent_codec.hyper."):
                nk = nk.replace("latent_codec.hyper.", "")
            if nk.startswith("y.gaussian_conditional."):
                nk = nk.replace("y.", "")
            flat_state[nk] = v
        state = flat_state
        N = state["h_a.0.weight"].size(0)
        model = Cheng2020AttentionWaveFrontV2(N=N)
        model.load_state_dict(load_pretrained(state))
        return model

    return _builder


def build_cheng_anchor_model(ckpt: str, device: str):
    def _builder():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if "state_dict" in state:
            state = state["state_dict"]
        flat_state = {}
        for k, v in state.items():
            nk = k
            if nk.startswith("latent_codec.y."):
                nk = nk.replace("latent_codec.y.", "")
            elif nk.startswith("latent_codec.hyper."):
                nk = nk.replace("latent_codec.hyper.", "")
            if nk.startswith("y.gaussian_conditional."):
                nk = nk.replace("y.", "")
            flat_state[nk] = v
        state = flat_state

        # Some checkpoints may not include hyperprior keys; infer N from g_a conv
        first_ga = next(v for k, v in state.items() if k.startswith("g_a.") and "weight" in k)
        N = first_ga.size(0)
        model = Cheng2020AnchorWaveFrontV2(N=N)
        model.load_state_dict(load_pretrained(state))
        return model

    return _builder


def build_invcompress_model(ckpt: str, device: str):
    def _builder():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        N = state["h_a.0.weight"].size(0)
        model = InvCompressWaveFront(N=N)
        model.load_state_dict(state)
        return model

    return _builder


def main():
    parser = argparse.ArgumentParser(description="Benchmark all wavefront models")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to image dataset directory (e.g., Kodak)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per model")
    parser.add_argument("--runs", type=int, default=1, help="Benchmark runs per image")
    parser.add_argument("--mbt-checkpoint", type=str, help="Path to MBT2018 checkpoint")
    parser.add_argument("--cheng-attn-checkpoint", type=str, help="Path to Cheng2020 Attention checkpoint")
    parser.add_argument("--cheng-anchor-checkpoint", type=str, help="Path to Cheng2020 Anchor checkpoint")
    parser.add_argument("--invcompress-checkpoint", type=str, help="Path to InvCompress checkpoint")
    args = parser.parse_args()

    setup_deterministic()

    image_paths = sorted(
        [
            os.path.join(args.dataset_dir, f)
            for f in os.listdir(args.dataset_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {args.dataset_dir}")

    benchmarks: List[Tuple[str, Callable[[], torch.nn.Module]]] = []
    if args.mbt_checkpoint:
        benchmarks.append(("MBT2018WaveFrontV2", build_mbt_model(args.mbt_checkpoint, args.device)))
    if args.cheng_attn_checkpoint:
        benchmarks.append(("Cheng2020AttentionWaveFrontV2", build_cheng_attn_model(args.cheng_attn_checkpoint, args.device)))
    if args.cheng_anchor_checkpoint:
        benchmarks.append(("Cheng2020AnchorWaveFrontV2", build_cheng_anchor_model(args.cheng_anchor_checkpoint, args.device)))
    if args.invcompress_checkpoint:
        benchmarks.append(("InvCompressWaveFront", build_invcompress_model(args.invcompress_checkpoint, args.device)))

    if not benchmarks:
        raise RuntimeError("No checkpoints provided. Supply at least one model checkpoint.")

    all_results: Dict[str, Dict[str, float]] = {}
    for name, builder in benchmarks:
        summary = benchmark_model(
            name, builder, image_paths, args.device, args.warmup, args.runs
        )
        all_results[name] = summary
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== Final Summary ===")
    for name, res in all_results.items():
        print(f"\n{name}:")
        print(f"  Compress speedup:   {res['speedup_compress']:.2f}x")
        print(f"  Decompress speedup: {res['speedup_decompress']:.2f}x")
        print(f"  PSNR (wf/orig):    {res['psnr_wf']:.4f} / {res['psnr_orig']:.4f}")
        print(f"  BPP  (wf/orig):    {res['bpp_wf']:.4f} / {res['bpp_orig']:.4f}")


if __name__ == "__main__":
    main()
