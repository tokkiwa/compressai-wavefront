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
import gc
import sys
import time
import csv
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compressai.zoo.pretrained import load_pretrained
from compressai.models.sensetime import Cheng2020AnchorCheckerboard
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
    pad_factor: Optional[int] = None,
    skip_original: bool = False,
    csv_out: Optional[str] = None,
) -> Dict[str, float]:
    print(f"\n=== {model_name} ===")
    model = model_builder().to(device)
    model.eval()
    model.update()

    # Warmup on first image
    img0 = load_image(image_paths[0], device)
    if pad_factor:
        ph = (-img0.size(2)) % pad_factor
        pw = (-img0.size(3)) % pad_factor
        if ph or pw:
            img0 = F.pad(img0, (0, pw, 0, ph))
    with torch.no_grad():
        for _ in range(warmup):
            wf = model.compress_wavefront(img0)
            model.decompress_wavefront(wf["strings"], wf["shape"])
            if not skip_original:
                orig = model.compress(img0)
                model.decompress(orig["strings"], orig["shape"])
        synchronize()
        gc.collect()
        torch.cuda.empty_cache()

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
    csv_rows: List[Dict[str, float]] = []

    for img_path in tqdm(image_paths, desc=f"{model_name}"):
        img = load_image(img_path, device)
        orig_h, orig_w = img.size(2), img.size(3)
        
        if pad_factor:
            ph = (-orig_h) % pad_factor
            pw = (-orig_w) % pad_factor
            if ph or pw:
                img = F.pad(img, (0, pw, 0, ph))
        num_pixels = orig_h * orig_w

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
            if not skip_original:
                compress_times = []
                decompress_times = []
                for _ in range(runs):
                    synchronize()
                    t1 = time.perf_counter()
                    out_orig = model.compress(img)
                    synchronize()
                    t2 = time.perf_counter()
                    # Pass y_shape if available (for InvCompress)
                    y_shape = out_orig.get("y_shape")
                    dec_orig = model.decompress(out_orig["strings"], out_orig["shape"], y_shape=y_shape) if y_shape else model.decompress(out_orig["strings"], out_orig["shape"])
                    synchronize()
                    t3 = time.perf_counter()
                    compress_times.append(t2 - t1)
                    decompress_times.append(t3 - t2)
                metrics["compress_orig"].append(sum(compress_times) / runs)
                metrics["decompress_orig"].append(sum(decompress_times) / runs)
            else:
                out_orig = None
                dec_orig = None
                metrics["compress_orig"].append(metrics["compress_wf"][-1])
                metrics["decompress_orig"].append(metrics["decompress_wf"][-1])

        # Quality
        metrics["bpp_wf"].append(bpp_from_strings(out_wf["strings"], num_pixels))
        metrics["bpp_orig"].append(
            bpp_from_strings(out_orig["strings"], num_pixels) if out_orig else metrics["bpp_wf"][-1]
        )
        dec_wf_crop = dec_wf["x_hat"][:, :, :orig_h, :orig_w]
        dec_orig_crop = (
            dec_orig["x_hat"][:, :, :orig_h, :orig_w] if dec_orig else dec_wf_crop
        )
        img_crop = img[:, :, :orig_h, :orig_w]
        metrics["psnr_wf"].append(
            10 * torch.log10(1 / F.mse_loss(dec_wf_crop, img_crop)).item()
        )
        metrics["psnr_orig"].append(
            10 * torch.log10(1 / F.mse_loss(dec_orig_crop, img_crop)).item()
        )
        csv_rows.append(
            {
                "image": os.path.basename(img_path),
                "compress_wf": metrics["compress_wf"][-1],
                "decompress_wf": metrics["decompress_wf"][-1],
                "compress_orig": metrics["compress_orig"][-1],
                "decompress_orig": metrics["decompress_orig"][-1],
                "bpp_wf": metrics["bpp_wf"][-1],
                "bpp_orig": metrics["bpp_orig"][-1],
                "psnr_wf": metrics["psnr_wf"][-1],
                "psnr_orig": metrics["psnr_orig"][-1],
            }
        )

        # Clear per-image buffers to reduce GPU memory pressure
        del img, out_wf, dec_wf, out_orig, dec_orig, dec_wf_crop, dec_orig_crop, img_crop
        gc.collect()
        torch.cuda.empty_cache()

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

    if csv_out:
        os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
        fieldnames = [
            "image",
            "compress_wf",
            "decompress_wf",
            "compress_orig",
            "decompress_orig",
            "bpp_wf",
            "bpp_orig",
            "psnr_wf",
            "psnr_orig",
        ]
        with open(csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"Wrote CSV to {csv_out}")
    return summary


def benchmark_non_wavefront_model(
    model_name: str,
    model_builder: Callable[[], torch.nn.Module],
    image_paths: List[str],
    device: str,
    warmup: int,
    runs: int,
    pad_factor: Optional[int] = None,
    csv_out: Optional[str] = None,
) -> Dict[str, float]:
    """Benchmark a model that does NOT have wavefront methods (only compress/decompress)."""
    print(f"\n=== {model_name} ===")
    model = model_builder().to(device)
    model.eval()
    model.update()

    # Warmup on first image
    img0 = load_image(image_paths[0], device)
    if pad_factor:
        ph = (-img0.size(2)) % pad_factor
        pw = (-img0.size(3)) % pad_factor
        if ph or pw:
            img0 = F.pad(img0, (0, pw, 0, ph))
    with torch.no_grad():
        for _ in range(warmup):
            out = model.compress(img0)
            model.decompress(out["strings"], out["shape"])
        synchronize()
        gc.collect()
        torch.cuda.empty_cache()

    metrics = {
        "compress": [],
        "decompress": [],
        "bpp": [],
        "psnr": [],
    }
    csv_rows: List[Dict[str, float]] = []

    for img_path in tqdm(image_paths, desc=f"{model_name}"):
        img = load_image(img_path, device)
        orig_h, orig_w = img.size(2), img.size(3)
        
        if pad_factor:
            ph = (-orig_h) % pad_factor
            pw = (-orig_w) % pad_factor
            if ph or pw:
                img = F.pad(img, (0, pw, 0, ph))
        num_pixels = orig_h * orig_w

        with torch.no_grad():
            compress_times = []
            decompress_times = []
            for _ in range(runs):
                synchronize()
                t1 = time.perf_counter()
                out = model.compress(img)
                synchronize()
                t2 = time.perf_counter()
                dec = model.decompress(out["strings"], out["shape"])
                synchronize()
                t3 = time.perf_counter()
                compress_times.append(t2 - t1)
                decompress_times.append(t3 - t2)
            metrics["compress"].append(sum(compress_times) / runs)
            metrics["decompress"].append(sum(decompress_times) / runs)

        # Quality
        metrics["bpp"].append(bpp_from_strings(out["strings"], num_pixels))
        dec_crop = dec["x_hat"][:, :, :orig_h, :orig_w]
        img_crop = img[:, :, :orig_h, :orig_w]
        metrics["psnr"].append(
            10 * torch.log10(1 / F.mse_loss(dec_crop, img_crop)).item()
        )
        csv_rows.append(
            {
                "image": os.path.basename(img_path),
                "compress": metrics["compress"][-1],
                "decompress": metrics["decompress"][-1],
                "bpp": metrics["bpp"][-1],
                "psnr": metrics["psnr"][-1],
            }
        )

        del img, out, dec, dec_crop, img_crop
        gc.collect()
        torch.cuda.empty_cache()

    def avg(key: str) -> float:
        return sum(metrics[key]) / len(metrics[key])

    summary = {
        "compress": avg("compress"),
        "decompress": avg("decompress"),
        "bpp": avg("bpp"),
        "psnr": avg("psnr"),
    }
    print(f"\n{model_name} summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if csv_out:
        os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
        fieldnames = ["image", "compress", "decompress", "bpp", "psnr"]
        with open(csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"Wrote CSV to {csv_out}")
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


def build_cheng_anchor_checkerboard_model(ckpt: str, device: str):
    """Build Cheng2020AnchorCheckerboard model (non-wavefront, checkerboard latent codec)."""
    def _builder():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if "state_dict" in state:
            state = state["state_dict"]
        # Infer N from g_a conv weight
        first_ga = next(v for k, v in state.items() if k.startswith("g_a.") and "weight" in k)
        N = first_ga.size(0)
        model = Cheng2020AnchorCheckerboard(N=N)
        model.load_state_dict(state)
        return model

    return _builder


def resolve_csv_path(base_path: str, model_name: str) -> str:
    """Derive a per-model CSV path.

    - If base_path contains `{model}`, replace it with the model name (lowercase).
    - Otherwise append `_{model}` before the extension (default .csv if none).
    """
    model_key = model_name.lower()
    if "{model}" in base_path:
        return base_path.format(model=model_key)
    root, ext = os.path.splitext(base_path)
    if not ext:
        ext = ".csv"
    return f"{root}_{model_key}{ext}"


def main():
    parser = argparse.ArgumentParser(description="Benchmark all wavefront models")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to image dataset directory (e.g., Kodak)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per model")
    parser.add_argument("--runs", type=int, default=1, help="Benchmark runs per image")
    parser.add_argument("--mbt-checkpoint", type=str, help="Path to MBT2018 checkpoint")
    parser.add_argument("--cheng-attn-checkpoint", type=str, help="Path to Cheng2020 Attention checkpoint")
    parser.add_argument("--cheng-anchor-checkpoint", type=str, help="Path to Cheng2020 Anchor checkpoint")
    parser.add_argument("--cheng-anchor-checkerboard-checkpoint", type=str, help="Path to Cheng2020AnchorCheckerboard checkpoint")
    parser.add_argument("--invcompress-checkpoint", type=str, help="Path to InvCompress checkpoint")
    parser.add_argument(
        "--invcompress-only",
        action="store_true",
        help="Run only InvCompress even if other checkpoints are provided.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the selected images and models, then exit without running benchmarks.",
    )
    parser.add_argument(
        "--dry-run-images",
        type=int,
        default=0,
        help="When using --dry-run, actually run inference on up to this many images (0 = default small sample).",
    )
    parser.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="Optional CSV output path. Use {model} placeholder to write separate files per model (default appends _{model}).",
    )
    parser.add_argument(
        "--skip-original",
        action="store_true",
        help="Skip original (non-wavefront) compression/decompression benchmarks.",
    )
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to cpu.")
        args.device = "cpu"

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

    benchmarks: List[Tuple[str, Callable[[], torch.nn.Module], Optional[int], bool]] = []
    if args.mbt_checkpoint:
        benchmarks.append(("MBT2018WaveFrontV2", build_mbt_model(args.mbt_checkpoint, args.device), 64, args.skip_original))
    if args.cheng_attn_checkpoint:
        benchmarks.append(("Cheng2020AttentionWaveFrontV2", build_cheng_attn_model(args.cheng_attn_checkpoint, args.device), 64, args.skip_original))
    if args.cheng_anchor_checkpoint:
        benchmarks.append(("Cheng2020AnchorWaveFrontV2", build_cheng_anchor_model(args.cheng_anchor_checkpoint, args.device), 64, args.skip_original))
    if args.cheng_anchor_checkerboard_checkpoint:
        benchmarks.append(("Cheng2020AnchorCheckerboard", build_cheng_anchor_checkerboard_model(args.cheng_anchor_checkerboard_checkpoint, args.device), 64, False))
    if args.invcompress_checkpoint:
        benchmarks.append(("InvCompressWaveFront", build_invcompress_model(args.invcompress_checkpoint, args.device), 64, args.skip_original))

    if args.invcompress_only:
        benchmarks = [b for b in benchmarks if b[0] == "InvCompressWaveFront"]

    if not benchmarks:
        raise RuntimeError("No checkpoints provided. Supply at least one model checkpoint.")

    if args.dry_run:
        print("Dry run: no benchmarks will be executed.")
        print(f"Dataset dir: {args.dataset_dir}")
        print(f"Found {len(image_paths)} image(s)")
        print("Selected models:")
        for name, _, pad_factor, skip_orig in benchmarks:
            csv_path = resolve_csv_path(args.csv_out, name) if args.csv_out else None
            suffix = f", csv_out={csv_path}" if csv_path else ""
            print(f"  - {name} (pad_factor={pad_factor}, skip_original={skip_orig}{suffix})")
        sample_n = args.dry_run_images if args.dry_run_images > 0 else min(2, len(image_paths))
        if sample_n <= 0:
            print("No images will be processed in dry run (set --dry-run-images to a positive number).")
            return
        print(f"\nRunning light dry-run inference on first {sample_n} image(s) with warmup=0, runs=1.")
        sample_paths = image_paths[:sample_n]
        for name, builder, pad_factor, skip_orig in benchmarks:
            model_csv = None  # avoid writing CSV during dry run
            benchmark_model(
                name,
                builder,
                sample_paths,
                args.device,
                warmup=0,
                runs=1,
                pad_factor=pad_factor,
                skip_original=skip_orig,
                csv_out=model_csv,
            )
        return

    all_results: Dict[str, Dict[str, float]] = {}
    non_wavefront_models = {"Cheng2020AnchorCheckerboard"}
    for name, builder, pad_factor, skip_orig in benchmarks:
        model_csv = resolve_csv_path(args.csv_out, name) if args.csv_out else None
        if name in non_wavefront_models:
            summary = benchmark_non_wavefront_model(
                name,
                builder,
                image_paths,
                args.device,
                args.warmup,
                args.runs,
                pad_factor,
                csv_out=model_csv,
            )
        else:
            summary = benchmark_model(
                name,
                builder,
                image_paths,
                args.device,
                args.warmup,
                args.runs,
                pad_factor,
                skip_orig,
                csv_out=model_csv,
            )
        all_results[name] = summary
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== Final Summary ===")
    for name, res in all_results.items():
        if name in non_wavefront_models:
            print(f"\n{name} (non-wavefront/checkerboard):")
            print(f"  Compress:   {res['compress']:.4f}s")
            print(f"  Decompress: {res['decompress']:.4f}s")
            print(f"  PSNR:       {res['psnr']:.4f}")
            print(f"  BPP:        {res['bpp']:.4f}")
        else:
            print(f"\n{name}:")
            print(f"  Compress speedup:   {res['speedup_compress']:.2f}x")
            print(f"  Decompress speedup: {res['speedup_decompress']:.2f}x")
            print(f"  PSNR (wf/orig):    {res['psnr_wf']:.4f} / {res['psnr_orig']:.4f}")
            print(f"  BPP  (wf/orig):    {res['bpp_wf']:.4f} / {res['bpp_orig']:.4f}")


if __name__ == "__main__":
    main()
