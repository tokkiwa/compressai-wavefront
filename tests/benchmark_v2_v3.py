"""Benchmark V2 vs V3 wavefront implementations."""

import sys
sys.path.insert(0, '/root/shared_smurai/compressai-wavefront/src')

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
import time
import gc

# Setup deterministic mode
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

from wavefront_model import MBT2018WaveFrontV2, MBT2018WaveFrontV3
from wavefront_model import Cheng2020WaveFrontV2, Cheng2020WaveFrontV3
from compressai.zoo.pretrained import load_pretrained


def benchmark_model(model, x, name, n_warmup=3, n_runs=10):
    """Benchmark a model's wavefront compress/decompress."""
    print(f"\n{'='*60}")
    print(f"Benchmarking: {name}")
    print(f"{'='*60}")
    
    model._diag_cache.clear()
    if hasattr(model, '_flat_indices_cache'):
        model._flat_indices_cache.clear()
    
    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            out = model.compress_wavefront(x)
            _ = model.decompress_wavefront(out['strings'], out['shape'])
            torch.cuda.synchronize()
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark compress
        compress_times = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out = model.compress_wavefront(x)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            compress_times.append(t2 - t1)
        
        gc.collect()
        torch.cuda.empty_cache()
        
        # Benchmark decompress
        decompress_times = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            rec = model.decompress_wavefront(out['strings'], out['shape'])
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            decompress_times.append(t2 - t1)
        
        # Quality check
        mse = F.mse_loss(rec['x_hat'], x)
        psnr = 10 * torch.log10(1 / mse).item()
        num_pixels = x.size(2) * x.size(3)
        bpp = (sum(len(s) for s in out['strings'][0]) + 
               sum(len(s) for s in out['strings'][1])) * 8 / num_pixels
    
    avg_compress = sum(compress_times) / n_runs
    avg_decompress = sum(decompress_times) / n_runs
    min_compress = min(compress_times)
    min_decompress = min(decompress_times)
    
    print(f"Compress:   avg={avg_compress*1000:.1f}ms, min={min_compress*1000:.1f}ms")
    print(f"Decompress: avg={avg_decompress*1000:.1f}ms, min={min_decompress*1000:.1f}ms")
    print(f"Total:      avg={(avg_compress+avg_decompress)*1000:.1f}ms")
    print(f"PSNR: {psnr:.4f} dB, BPP: {bpp:.6f}")
    
    return {
        'compress_avg': avg_compress,
        'decompress_avg': avg_decompress,
        'compress_min': min_compress,
        'decompress_min': min_decompress,
        'psnr': psnr,
        'bpp': bpp,
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load test image
    img = Image.open('/root/shared_smurai/kodak/kodim01.png').convert('RGB')
    x = to_tensor(img).unsqueeze(0).to(device)
    print(f"Image shape: {x.shape}")
    
    # ========== MBT2018 Comparison ==========
    print("\n" + "="*70)
    print("MBT2018 COMPARISON: V2 vs V3")
    print("="*70)
    
    checkpoint_path = '/root/shared_smurai/mbt2018-3-22901978.pth.tar'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # V2
    model_v2 = MBT2018WaveFrontV2(N=192, M=192)
    model_v2.load_state_dict(load_pretrained(checkpoint))
    model_v2.to(device).eval()
    model_v2.update()
    
    results_v2 = benchmark_model(model_v2, x, "MBT2018 V2")
    
    del model_v2
    gc.collect()
    torch.cuda.empty_cache()
    
    # V3
    model_v3 = MBT2018WaveFrontV3(N=192, M=192)
    model_v3.load_state_dict(load_pretrained(checkpoint))
    model_v3.to(device).eval()
    model_v3.update()
    
    results_v3 = benchmark_model(model_v3, x, "MBT2018 V3")
    
    del model_v3
    gc.collect()
    torch.cuda.empty_cache()
    
    # Compare
    print("\n--- MBT2018 V2 vs V3 ---")
    compress_speedup = results_v2['compress_avg'] / results_v3['compress_avg']
    decompress_speedup = results_v2['decompress_avg'] / results_v3['decompress_avg']
    total_v2 = results_v2['compress_avg'] + results_v2['decompress_avg']
    total_v3 = results_v3['compress_avg'] + results_v3['decompress_avg']
    total_speedup = total_v2 / total_v3
    
    print(f"V3 compress speedup vs V2:   {compress_speedup:.2f}x")
    print(f"V3 decompress speedup vs V2: {decompress_speedup:.2f}x")
    print(f"V3 total speedup vs V2:      {total_speedup:.2f}x")
    print(f"PSNR diff: {abs(results_v2['psnr'] - results_v3['psnr']):.6f} dB")
    
    # ========== Cheng2020 Comparison ==========
    print("\n" + "="*70)
    print("CHENG2020 COMPARISON: V2 vs V3")
    print("="*70)
    
    checkpoint_path = '/root/shared_smurai/cheng2020_attn-mse-3.pth.tar'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # V2
    model_v2 = Cheng2020WaveFrontV2(N=128)
    model_v2.load_state_dict(load_pretrained(checkpoint))
    model_v2.to(device).eval()
    model_v2.update()
    
    results_v2_c = benchmark_model(model_v2, x, "Cheng2020 V2")
    
    del model_v2
    gc.collect()
    torch.cuda.empty_cache()
    
    # V3
    model_v3 = Cheng2020WaveFrontV3(N=128)
    model_v3.load_state_dict(load_pretrained(checkpoint))
    model_v3.to(device).eval()
    model_v3.update()
    
    results_v3_c = benchmark_model(model_v3, x, "Cheng2020 V3")
    
    # Compare
    print("\n--- Cheng2020 V2 vs V3 ---")
    compress_speedup = results_v2_c['compress_avg'] / results_v3_c['compress_avg']
    decompress_speedup = results_v2_c['decompress_avg'] / results_v3_c['decompress_avg']
    total_v2 = results_v2_c['compress_avg'] + results_v2_c['decompress_avg']
    total_v3 = results_v3_c['compress_avg'] + results_v3_c['decompress_avg']
    total_speedup = total_v2 / total_v3
    
    print(f"V3 compress speedup vs V2:   {compress_speedup:.2f}x")
    print(f"V3 decompress speedup vs V2: {decompress_speedup:.2f}x")
    print(f"V3 total speedup vs V2:      {total_speedup:.2f}x")
    print(f"PSNR diff: {abs(results_v2_c['psnr'] - results_v3_c['psnr']):.6f} dB")


if __name__ == '__main__':
    main()
