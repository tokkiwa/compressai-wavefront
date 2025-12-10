"""Test V2 implementations against original compress/decompress."""

import sys
import os
sys.path.insert(0, '/root/shared_smurai/compressai-wavefront/src')

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
import time

from wavefront_model import Cheng2020WaveFrontV2, MBT2018WaveFrontV2
from compressai.zoo.pretrained import load_pretrained


def setup_deterministic():
    """Setup deterministic mode for reproducible inference."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Enable deterministic algorithms
        torch.use_deterministic_algorithms(True, warn_only=True)
    print("Deterministic mode enabled")


def test_cheng2020_v2():
    """Test Cheng2020WaveFrontV2 against original compress/decompress."""
    print("=" * 60)
    print("Testing Cheng2020WaveFrontV2")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    checkpoint_path = '/root/shared_smurai/cheng2020_attn-mse-3.pth.tar'
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    model = Cheng2020WaveFrontV2(N=128)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(load_pretrained(checkpoint))
    model.to(device)
    model.eval()
    model.update()
    
    # Load test image
    image_path = '/root/shared_smurai/kodak/kodim01.png'
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    img = Image.open(image_path).convert('RGB')
    x = to_tensor(img).unsqueeze(0).to(device)
    print(f"Image shape: {x.shape}")
    
    with torch.no_grad():
        # Original compress/decompress
        print("\n--- Original compress/decompress ---")
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        out_orig = model.compress(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        compress_orig_time = time.perf_counter() - start
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        rec_orig = model.decompress(out_orig['strings'], out_orig['shape'])
        torch.cuda.synchronize() if device == 'cuda' else None
        decompress_orig_time = time.perf_counter() - start
        
        mse_orig = F.mse_loss(rec_orig['x_hat'], x)
        psnr_orig = 10 * torch.log10(1 / mse_orig).item()
        num_pixels = x.size(2) * x.size(3)
        bpp_orig = (sum(len(s) for s in out_orig['strings'][0]) + 
                    sum(len(s) for s in out_orig['strings'][1])) * 8 / num_pixels
        
        print(f"Compress time:   {compress_orig_time*1000:.2f} ms")
        print(f"Decompress time: {decompress_orig_time*1000:.2f} ms")
        print(f"PSNR: {psnr_orig:.4f} dB")
        print(f"BPP:  {bpp_orig:.6f}")
        
        # V2 wavefront compress/decompress
        print("\n--- V2 wavefront compress/decompress ---")
        model._diag_cache.clear()
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        out_v2 = model.compress_wavefront(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        compress_v2_time = time.perf_counter() - start
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        rec_v2 = model.decompress_wavefront(out_v2['strings'], out_v2['shape'])
        torch.cuda.synchronize() if device == 'cuda' else None
        decompress_v2_time = time.perf_counter() - start
        
        mse_v2 = F.mse_loss(rec_v2['x_hat'], x)
        psnr_v2 = 10 * torch.log10(1 / mse_v2).item()
        bpp_v2 = (sum(len(s) for s in out_v2['strings'][0]) + 
                  sum(len(s) for s in out_v2['strings'][1])) * 8 / num_pixels
        
        print(f"Compress time:   {compress_v2_time*1000:.2f} ms")
        print(f"Decompress time: {decompress_v2_time*1000:.2f} ms")
        print(f"PSNR: {psnr_v2:.4f} dB")
        print(f"BPP:  {bpp_v2:.6f}")
        
        # Comparison
        print("\n--- Comparison ---")
        print(f"PSNR difference: {abs(psnr_orig - psnr_v2):.6f} dB")
        print(f"BPP difference:  {abs(bpp_orig - bpp_v2):.6f}")
        print(f"Compress speedup:   {compress_orig_time/compress_v2_time:.2f}x")
        print(f"Decompress speedup: {decompress_orig_time/decompress_v2_time:.2f}x")
        
        # Reconstruction difference
        rec_diff = (rec_orig['x_hat'] - rec_v2['x_hat']).abs()
        print(f"Max reconstruction diff: {rec_diff.max().item():.6e}")
        print(f"Mean reconstruction diff: {rec_diff.mean().item():.6e}")
        
        # Verify quality is virtually identical
        psnr_ok = abs(psnr_orig - psnr_v2) < 0.01
        bpp_ok = abs(bpp_orig - bpp_v2) / bpp_orig < 0.01
        print(f"\nQuality check: PSNR OK={psnr_ok}, BPP OK={bpp_ok}")


def test_mbt2018_v2():
    """Test MBT2018WaveFrontV2 against original compress/decompress."""
    print("\n" + "=" * 60)
    print("Testing MBT2018WaveFrontV2")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    checkpoint_path = '/root/shared_smurai/mbt2018-3-22901978.pth.tar'
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    model = MBT2018WaveFrontV2(N=192, M=192)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    model.load_state_dict(load_pretrained(state_dict))
    model.to(device)
    model.eval()
    model.update()
    
    # Load test image
    image_path = '/root/shared_smurai/kodak/kodim01.png'
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    img = Image.open(image_path).convert('RGB')
    x = to_tensor(img).unsqueeze(0).to(device)
    print(f"Image shape: {x.shape}")
    
    with torch.no_grad():
        # Original compress/decompress
        print("\n--- Original compress/decompress ---")
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        out_orig = model.compress(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        compress_orig_time = time.perf_counter() - start
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        rec_orig = model.decompress(out_orig['strings'], out_orig['shape'])
        torch.cuda.synchronize() if device == 'cuda' else None
        decompress_orig_time = time.perf_counter() - start
        
        mse_orig = F.mse_loss(rec_orig['x_hat'], x)
        psnr_orig = 10 * torch.log10(1 / mse_orig).item()
        num_pixels = x.size(2) * x.size(3)
        bpp_orig = (sum(len(s) for s in out_orig['strings'][0]) + 
                    sum(len(s) for s in out_orig['strings'][1])) * 8 / num_pixels
        
        print(f"Compress time:   {compress_orig_time*1000:.2f} ms")
        print(f"Decompress time: {decompress_orig_time*1000:.2f} ms")
        print(f"PSNR: {psnr_orig:.4f} dB")
        print(f"BPP:  {bpp_orig:.6f}")
        
        # V2 wavefront compress/decompress
        print("\n--- V2 wavefront compress/decompress ---")
        model._diag_cache.clear()
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        out_v2 = model.compress_wavefront(x)
        torch.cuda.synchronize() if device == 'cuda' else None
        compress_v2_time = time.perf_counter() - start
        
        torch.cuda.synchronize() if device == 'cuda' else None
        start = time.perf_counter()
        rec_v2 = model.decompress_wavefront(out_v2['strings'], out_v2['shape'])
        torch.cuda.synchronize() if device == 'cuda' else None
        decompress_v2_time = time.perf_counter() - start
        
        mse_v2 = F.mse_loss(rec_v2['x_hat'], x)
        psnr_v2 = 10 * torch.log10(1 / mse_v2).item()
        bpp_v2 = (sum(len(s) for s in out_v2['strings'][0]) + 
                  sum(len(s) for s in out_v2['strings'][1])) * 8 / num_pixels
        
        print(f"Compress time:   {compress_v2_time*1000:.2f} ms")
        print(f"Decompress time: {decompress_v2_time*1000:.2f} ms")
        print(f"PSNR: {psnr_v2:.4f} dB")
        print(f"BPP:  {bpp_v2:.6f}")
        
        # Comparison
        print("\n--- Comparison ---")
        print(f"PSNR difference: {abs(psnr_orig - psnr_v2):.6f} dB")
        print(f"BPP difference:  {abs(bpp_orig - bpp_v2):.6f}")
        print(f"Compress speedup:   {compress_orig_time/compress_v2_time:.2f}x")
        print(f"Decompress speedup: {decompress_orig_time/decompress_v2_time:.2f}x")
        
        # Reconstruction difference
        rec_diff = (rec_orig['x_hat'] - rec_v2['x_hat']).abs()
        print(f"Max reconstruction diff: {rec_diff.max().item():.6e}")
        print(f"Mean reconstruction diff: {rec_diff.mean().item():.6e}")
        
        # Verify quality is virtually identical
        psnr_ok = abs(psnr_orig - psnr_v2) < 0.01
        bpp_ok = abs(bpp_orig - bpp_v2) / bpp_orig < 0.01
        print(f"\nQuality check: PSNR OK={psnr_ok}, BPP OK={bpp_ok}")


if __name__ == '__main__':
    setup_deterministic()
    test_cheng2020_v2()
    test_mbt2018_v2()
