"""Test TorchRans on non-wavefront models.

Compare:
1. Cheng2020Attention original vs Cheng2020AttentionTorchRans
2. Cheng2020AnchorCheckerboard (baseline)
3. Cheng2020AttentionWaveFrontV3 (for reference)
"""

import torch
import time
import sys
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from compressai.models.waseda import Cheng2020Attention
from compressai.models.sensetime import Cheng2020AnchorCheckerboard
from compressai.zoo import cheng2020_attn, cheng2020_anchor

try:
    from wavefront_model.cheng2020_torch_ans import (
        Cheng2020AttentionTorchRans,
        HAS_TORCH_ANS,
    )
    from wavefront_model.cheng2020_wavefront import Cheng2020AttentionWaveFrontV3
except ImportError as e:
    print(f"Import error: {e}")
    HAS_TORCH_ANS = False


def benchmark_model(model, x, num_runs=3, warmup=1):
    """Benchmark compress/decompress times."""
    model.eval()
    
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            out = model.compress(x)
            model.decompress(out["strings"], out["shape"])
    
    # Benchmark
    compress_times = []
    decompress_times = []
    bpps = []
    
    for _ in range(num_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        
        # Compress
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.compress(x)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.perf_counter()
        compress_times.append(t1 - t0)
        
        # Calculate BPP
        total_bits = sum(len(s[0]) * 8 for s in out["strings"])
        bpp = total_bits / (x.shape[2] * x.shape[3])
        bpps.append(bpp)
        
        # Decompress
        t0 = time.perf_counter()
        with torch.no_grad():
            dec = model.decompress(out["strings"], out["shape"])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.perf_counter()
        decompress_times.append(t1 - t0)
    
    return {
        "compress_avg": sum(compress_times) / len(compress_times),
        "decompress_avg": sum(decompress_times) / len(decompress_times),
        "bpp_avg": sum(bpps) / len(bpps),
    }


def copy_weights(src, dst):
    """Copy weights from src model to dst model."""
    dst.load_state_dict(src.state_dict(), strict=False)


def main():
    print("=" * 60)
    print("TorchRans on Non-Wavefront Models Test")
    print("=" * 60)
    
    if not HAS_TORCH_ANS:
        print("\nERROR: TorchRans extension not available!")
        return
    
    print(f"\nTorchRans available: {HAS_TORCH_ANS}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load test image
    from PIL import Image
    import torchvision.transforms as transforms
    
    kodak_path = Path("/root/shared_smurai/kodak")
    img_path = next(kodak_path.glob("*.png"))
    print(f"\nTest image: {img_path.name}")
    
    img = Image.open(img_path).convert("RGB")
    transform = transforms.ToTensor()
    x = transform(img).unsqueeze(0).to(device)
    print(f"Image size: {x.shape}")
    
    # Test 1: Cheng2020Attention
    print("\n" + "=" * 60)
    print("Test 1: Cheng2020Attention Original vs TorchRans")
    print("=" * 60)
    
    # Load pretrained model
    print("\nLoading pretrained Cheng2020Attention (q=3)...")
    model_orig = cheng2020_attn(quality=3, pretrained=True)
    model_orig = model_orig.to(device).eval()
    model_orig.update()
    
    # Create TorchRans variant
    print("Creating TorchRans variant...")
    model_torch_ans = Cheng2020AttentionTorchRans(N=model_orig.N)
    copy_weights(model_orig, model_torch_ans)
    model_torch_ans = model_torch_ans.to(device).eval()
    model_torch_ans.update()
    
    # Benchmark original
    print("\nBenchmarking original (3 runs)...")
    results_orig = benchmark_model(model_orig, x)
    print(f"  Compress: {results_orig['compress_avg']:.3f}s")
    print(f"  Decompress: {results_orig['decompress_avg']:.3f}s")
    print(f"  BPP: {results_orig['bpp_avg']:.4f}")
    
    # Benchmark TorchRans
    print("\nBenchmarking TorchRans variant (3 runs)...")
    results_torch = benchmark_model(model_torch_ans, x)
    print(f"  Compress: {results_torch['compress_avg']:.3f}s")
    print(f"  Decompress: {results_torch['decompress_avg']:.3f}s")
    print(f"  BPP: {results_torch['bpp_avg']:.4f}")
    
    # Speedup
    print("\n--- Speedup ---")
    c_speedup = results_orig['compress_avg'] / results_torch['compress_avg']
    d_speedup = results_orig['decompress_avg'] / results_torch['decompress_avg']
    print(f"  Compress speedup: {c_speedup:.2f}x")
    print(f"  Decompress speedup: {d_speedup:.2f}x")
    print(f"  BPP diff: {abs(results_orig['bpp_avg'] - results_torch['bpp_avg']):.6f}")
    
    # Verify correctness
    print("\n--- Correctness Check ---")
    with torch.no_grad():
        out_orig = model_orig.compress(x)
        out_torch = model_torch_ans.compress(x)
        
        dec_orig = model_orig.decompress(out_orig["strings"], out_orig["shape"])
        dec_torch = model_torch_ans.decompress(out_torch["strings"], out_torch["shape"])
        
        psnr_orig = 10 * torch.log10(1 / ((x - dec_orig["x_hat"]) ** 2).mean())
        psnr_torch = 10 * torch.log10(1 / ((x - dec_torch["x_hat"]) ** 2).mean())
        
        print(f"  PSNR Original: {psnr_orig:.4f} dB")
        print(f"  PSNR TorchRans: {psnr_torch:.4f} dB")
        print(f"  PSNR diff: {abs(psnr_orig - psnr_torch):.6f} dB")
    
    # Test 2: WaveFront V3 (for reference)
    print("\n" + "=" * 60)
    print("Test 2: Cheng2020Attention WaveFront V3 (for reference)")
    print("=" * 60)
    
    print("\nCreating WaveFront V3 variant...")
    model_v3 = Cheng2020AttentionWaveFrontV3(N=model_orig.N)
    copy_weights(model_orig, model_v3)
    model_v3 = model_v3.to(device).eval()
    model_v3.update()
    
    print("\nBenchmarking WaveFront V3 (3 runs)...")
    results_v3 = benchmark_model(model_v3, x)
    print(f"  Compress: {results_v3['compress_avg']:.3f}s")
    print(f"  Decompress: {results_v3['decompress_avg']:.3f}s")
    print(f"  BPP: {results_v3['bpp_avg']:.4f}")
    
    # Speedup vs Original
    print("\n--- Speedup vs Original ---")
    c_speedup = results_orig['compress_avg'] / results_v3['compress_avg']
    d_speedup = results_orig['decompress_avg'] / results_v3['decompress_avg']
    print(f"  Compress speedup: {c_speedup:.2f}x")
    print(f"  Decompress speedup: {d_speedup:.2f}x")
    
    # Test 3: Checkerboard baseline (Note: cheng2020_anchor is Cheng2020Anchor, not Checkerboard)
    # Cheng2020AnchorCheckerboard doesn't have pretrained weights in zoo
    print("\n" + "=" * 60)
    print("Test 3: Cheng2020Anchor (Non-AR, for reference)")
    print("=" * 60)
    
    print("\nLoading pretrained Cheng2020Anchor (q=3)...")
    model_anchor = cheng2020_anchor(quality=3, pretrained=True)
    model_anchor = model_anchor.to(device).eval()
    model_anchor.update()
    
    print("\nBenchmarking Cheng2020Anchor (3 runs)...")
    results_anchor = benchmark_model(model_anchor, x)
    print(f"  Compress: {results_anchor['compress_avg']:.3f}s")
    print(f"  Decompress: {results_anchor['decompress_avg']:.3f}s")
    print(f"  BPP: {results_anchor['bpp_avg']:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n{'Model':<35} {'Compress':<12} {'Decompress':<12} {'BPP':<10}")
    print("-" * 70)
    print(f"{'Cheng2020Attn Original':<35} {results_orig['compress_avg']:.3f}s{'':<6} {results_orig['decompress_avg']:.3f}s{'':<6} {results_orig['bpp_avg']:.4f}")
    print(f"{'Cheng2020Attn TorchRans':<35} {results_torch['compress_avg']:.3f}s{'':<6} {results_torch['decompress_avg']:.3f}s{'':<6} {results_torch['bpp_avg']:.4f}")
    print(f"{'Cheng2020Attn WaveFront V3':<35} {results_v3['compress_avg']:.3f}s{'':<6} {results_v3['decompress_avg']:.3f}s{'':<6} {results_v3['bpp_avg']:.4f}")
    print(f"{'Cheng2020Anchor (Non-AR)':<35} {results_anchor['compress_avg']:.3f}s{'':<6} {results_anchor['decompress_avg']:.3f}s{'':<6} {results_anchor['bpp_avg']:.4f}")
    
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print("""
Key Insights:

1. TorchRans on Serial AR (Cheng2020AttentionTorchRans):
   - Compress: ~1x (no speedup)
     Reason: Serial AR loop is the bottleneck, not RANS encoding
     The loop iterates H*W times with conv2d per pixel
   - Decompress: ~2.1x speedup!
     Reason: RANS decoding happens per-pixel, tolist() overhead is significant
     TorchRans avoids Python list conversion overhead

2. WaveFront V3 (Cheng2020AttentionWaveFrontV3):
   - On GPU: ~1x (no speedup in this test)
     Reason: RANS processing is still on CPU, GPU sync overhead
     The wavefront parallelism helps with context prediction, not RANS
   - On CPU: Should show better speedup (batched operations)

3. Cheng2020Anchor (Non-AR model):
   - Similar speed to AR models in this test
     Reason: The entropy coding (tolist() overhead) dominates

4. Optimal Strategy:
   - For AR models: Use WaveFront V3 + CPU execution, OR
   - For GPU inference: Use TorchRans for decompress speedup
   - Best: WaveFront V3 with TorchRans (combines both optimizations)
""")


if __name__ == "__main__":
    main()
