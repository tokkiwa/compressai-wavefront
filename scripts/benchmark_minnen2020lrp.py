"""Benchmark Minnen2020LRPCompressAI on datasets (speed only, no pretrained weights).

Example:
python scripts/benchmark_minnen2020lrp.py \
  --dataset-dir /root/shared_smurai/kodak \
  --device cuda --warmup 2 --runs 3
"""

import argparse
import os
import gc
import sys
import time
from typing import List, Dict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from benchmark_model.minnen2020_compressai import Minnen2020LRPCompressAI


def load_image(path: str, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_minnen2020lrp(
    image_paths: List[str],
    device: str,
    warmup: int,
    runs: int,
) -> Dict[str, float]:
    print("\n=== Minnen2020LRPCompressAI (random weights, speed only) ===")
    model = Minnen2020LRPCompressAI(N=192, M=320, num_slices=10).to(device)
    model.eval()
    model.update()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Warmup on first image
    img0 = load_image(image_paths[0], device)
    # Pad to 64
    pad_factor = 64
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

    compress_times = []
    decompress_times = []
    
    for img_path in tqdm(image_paths, desc="Minnen2020LRPCompressAI"):
        img = load_image(img_path, device)
        orig_h, orig_w = img.size(2), img.size(3)
        
        ph = (-orig_h) % pad_factor
        pw = (-orig_w) % pad_factor
        if ph or pw:
            img = F.pad(img, (0, pw, 0, ph))

        with torch.no_grad():
            run_compress = []
            run_decompress = []
            for _ in range(runs):
                synchronize()
                t1 = time.perf_counter()
                out = model.compress(img)
                synchronize()
                t2 = time.perf_counter()
                model.decompress(out["strings"], out["shape"])
                synchronize()
                t3 = time.perf_counter()
                run_compress.append(t2 - t1)
                run_decompress.append(t3 - t2)
            compress_times.append(sum(run_compress) / runs)
            decompress_times.append(sum(run_decompress) / runs)

        del img, out
        gc.collect()
        torch.cuda.empty_cache()

    avg_compress = sum(compress_times) / len(compress_times)
    avg_decompress = sum(decompress_times) / len(decompress_times)
    
    print(f"\nResults ({len(image_paths)} images, {runs} runs each):")
    print(f"  Avg compress:   {avg_compress * 1000:.2f} ms")
    print(f"  Avg decompress: {avg_decompress * 1000:.2f} ms")
    print(f"  Avg total:      {(avg_compress + avg_decompress) * 1000:.2f} ms")
    
    return {
        "avg_compress_ms": avg_compress * 1000,
        "avg_decompress_ms": avg_decompress * 1000,
        "num_images": len(image_paths),
        "compress_times": [t * 1000 for t in compress_times],
        "decompress_times": [t * 1000 for t in decompress_times],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, help="Path to dataset folder")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-images", type=int, default=None, help="Limit number of images")
    args = parser.parse_args()

    # Collect images
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    image_paths = sorted([
        os.path.join(args.dataset_dir, f)
        for f in os.listdir(args.dataset_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])
    
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    
    print(f"Dataset: {args.dataset_dir}")
    print(f"Found {len(image_paths)} images")
    print(f"Device: {args.device}")
    print(f"Warmup: {args.warmup}, Runs: {args.runs}")
    
    if not image_paths:
        print("No images found!")
        return

    results = benchmark_minnen2020lrp(
        image_paths=image_paths,
        device=args.device,
        warmup=args.warmup,
        runs=args.runs,
    )
    
    return results


if __name__ == "__main__":
    main()
