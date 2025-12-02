"""Benchmark script for comparing wavefront vs original performance."""

import os
import sys
import time
import argparse
import gc

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wavefront_model import MBT2018WaveFront


def setup_deterministic():
    """Set up deterministic mode for reproducible results."""
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_image(path: str, device: str = 'cuda') -> torch.Tensor:
    """Load image and convert to tensor."""
    img = Image.open(path).convert('RGB')
    img_tensor = to_tensor(img).unsqueeze(0).to(device)
    return img_tensor


def benchmark_compression(
    model: MBT2018WaveFront,
    image: torch.Tensor,
    n_warmup: int = 3,
    n_runs: int = 10,
) -> dict:
    """Benchmark compression methods."""
    results = {}
    
    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            _ = model.compress_wavefront(image)
            _ = model.compress(image)
            torch.cuda.synchronize()
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark wavefront
        times_wf = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out_wf = model.compress_wavefront(image)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            times_wf.append(t2 - t1)
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark original
        times_orig = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out_orig = model.compress(image)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            times_orig.append(t2 - t1)
    
    results['compress'] = {
        'wavefront': {'avg': sum(times_wf) / n_runs, 'min': min(times_wf), 'max': max(times_wf)},
        'original': {'avg': sum(times_orig) / n_runs, 'min': min(times_orig), 'max': max(times_orig)},
        'speedup': sum(times_orig) / sum(times_wf),
    }
    results['compress_outputs'] = {'wavefront': out_wf, 'original': out_orig}
    
    return results


def benchmark_decompression(
    model: MBT2018WaveFront,
    compress_outputs: dict,
    n_warmup: int = 3,
    n_runs: int = 10,
) -> dict:
    """Benchmark decompression methods."""
    results = {}
    out_wf = compress_outputs['wavefront']
    out_orig = compress_outputs['original']
    
    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            _ = model.decompress_wavefront(out_wf['strings'], out_wf['shape'])
            _ = model.decompress(out_orig['strings'], out_orig['shape'])
            torch.cuda.synchronize()
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark wavefront
        times_wf = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            dec_wf = model.decompress_wavefront(out_wf['strings'], out_wf['shape'])
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            times_wf.append(t2 - t1)
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark original
        times_orig = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            dec_orig = model.decompress(out_orig['strings'], out_orig['shape'])
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            times_orig.append(t2 - t1)
    
    results['decompress'] = {
        'wavefront': {'avg': sum(times_wf) / n_runs, 'min': min(times_wf), 'max': max(times_wf)},
        'original': {'avg': sum(times_orig) / n_runs, 'min': min(times_orig), 'max': max(times_orig)},
        'speedup': sum(times_orig) / sum(times_wf),
    }
    results['decompress_outputs'] = {'wavefront': dec_wf, 'original': dec_orig}
    
    return results


def compute_quality_metrics(
    image: torch.Tensor,
    compress_outputs: dict,
    decompress_outputs: dict,
) -> dict:
    """Compute quality metrics for both methods."""
    out_wf = compress_outputs['wavefront']
    out_orig = compress_outputs['original']
    dec_wf = decompress_outputs['wavefront']
    dec_orig = decompress_outputs['original']
    
    num_pixels = image.size(2) * image.size(3)
    
    # BPP
    bpp_wf = (sum(len(s) for s in out_wf['strings'][0]) + 
              sum(len(s) for s in out_wf['strings'][1])) * 8 / num_pixels
    bpp_orig = (sum(len(s) for s in out_orig['strings'][0]) + 
                sum(len(s) for s in out_orig['strings'][1])) * 8 / num_pixels
    
    # PSNR
    mse_wf = F.mse_loss(dec_wf['x_hat'], image)
    mse_orig = F.mse_loss(dec_orig['x_hat'], image)
    psnr_wf = 10 * torch.log10(1 / mse_wf).item()
    psnr_orig = 10 * torch.log10(1 / mse_orig).item()
    
    return {
        'wavefront': {'bpp': bpp_wf, 'psnr': psnr_wf},
        'original': {'bpp': bpp_orig, 'psnr': psnr_orig},
    }


def main():
    parser = argparse.ArgumentParser(description='Benchmark wavefront compression')
    parser.add_argument('--image', type=str, required=True, help='Path to test image')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--warmup', type=int, default=3, help='Number of warmup runs')
    parser.add_argument('--runs', type=int, default=10, help='Number of benchmark runs')
    args = parser.parse_args()
    
    # Set deterministic mode for reproducible results
    setup_deterministic()
    
    print("=" * 70)
    print("Wavefront Compression Benchmark")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    from compressai.zoo.pretrained import load_pretrained
    model = MBT2018WaveFront(N=192, M=192)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(load_pretrained(checkpoint))
    model.to(args.device)
    model.eval()
    model.update()  # Important: Update entropy model parameters
    
    # Load image
    print(f"Loading image from {args.image}...")
    image = load_image(args.image, args.device)
    print(f"Image size: {image.shape}")
    
    # Run benchmarks
    print(f"\nRunning benchmark (warmup={args.warmup}, runs={args.runs})...")
    
    compress_results = benchmark_compression(model, image, args.warmup, args.runs)
    decompress_results = benchmark_decompression(
        model, compress_results['compress_outputs'], args.warmup, args.runs
    )
    quality_metrics = compute_quality_metrics(
        image,
        compress_results['compress_outputs'],
        decompress_results['decompress_outputs'],
    )
    
    # Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print("\n[Compression]")
    c = compress_results['compress']
    print(f"  Wavefront: avg={c['wavefront']['avg']:.4f}s, min={c['wavefront']['min']:.4f}s")
    print(f"  Original:  avg={c['original']['avg']:.4f}s, min={c['original']['min']:.4f}s")
    print(f"  Speedup:   {c['speedup']:.2f}x")
    
    print("\n[Decompression]")
    d = decompress_results['decompress']
    print(f"  Wavefront: avg={d['wavefront']['avg']:.4f}s, min={d['wavefront']['min']:.4f}s")
    print(f"  Original:  avg={d['original']['avg']:.4f}s, min={d['original']['min']:.4f}s")
    print(f"  Speedup:   {d['speedup']:.2f}x")
    
    print("\n[Quality]")
    q = quality_metrics
    print(f"  Wavefront: PSNR={q['wavefront']['psnr']:.4f} dB, BPP={q['wavefront']['bpp']:.4f}")
    print(f"  Original:  PSNR={q['original']['psnr']:.4f} dB, BPP={q['original']['bpp']:.4f}")
    
    print("\n[Summary]")
    total_wf = c['wavefront']['avg'] + d['wavefront']['avg']
    total_orig = c['original']['avg'] + d['original']['avg']
    print(f"  Total speedup: {total_orig / total_wf:.2f}x ({total_orig:.3f}s -> {total_wf:.3f}s)")
    print(f"  PSNR diff: {abs(q['wavefront']['psnr'] - q['original']['psnr']):.4f} dB")
    print(f"  BPP diff: {abs(q['wavefront']['bpp'] - q['original']['bpp']) / q['original']['bpp'] * 100:.2f}%")


if __name__ == '__main__':
    main()
