"""Debug script to test wavefront on specific images."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from compressai.zoo.pretrained import load_pretrained
from wavefront_model import MBT2018WaveFrontV2

def load_image(path: str, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)

def test_image(image_path: str, device: str = "cuda"):
    print(f"Testing: {image_path}")
    
    # Load model
    checkpoint = "/root/shared_smurai/mbt2018-3-22901978.pth.tar"
    model = MBT2018WaveFrontV2(N=192, M=192)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(load_pretrained(state))
    model = model.to(device)
    model.eval()
    model.update()
    
    # Load image
    img = load_image(image_path, device)
    print(f"Image size: {img.shape}")
    orig_h, orig_w = img.size(2), img.size(3)
    
    # Pad to 64 (required for g_a 16x + h_a 4x = 64x total downsampling)
    pad_factor = 64
    ph = (-orig_h) % pad_factor
    pw = (-orig_w) % pad_factor
    if ph or pw:
        img = F.pad(img, (0, pw, 0, ph))
    print(f"Padded size: {img.shape}")
    
    # Test wavefront compress
    try:
        print("Testing compress_wavefront...")
        with torch.no_grad():
            out = model.compress_wavefront(img)
        print(f"✓ compress_wavefront succeeded")
        print(f"  y_strings: {len(out['strings'][0])}")
        print(f"  z_strings: {len(out['strings'][1])}")
        
        # Test wavefront decompress
        print("Testing decompress_wavefront...")
        with torch.no_grad():
            dec = model.decompress_wavefront(out["strings"], out["shape"])
        print(f"✓ decompress_wavefront succeeded")
        print(f"  x_hat shape: {dec['x_hat'].shape}")
        
        # Test PSNR
        dec_crop = dec["x_hat"][:, :, :orig_h, :orig_w]
        img_crop = img[:, :, :orig_h, :orig_w]
        print(f"  dec_crop shape: {dec_crop.shape}, min: {dec_crop.min().item():.4f}, max: {dec_crop.max().item():.4f}, has_nan: {torch.isnan(dec_crop).any().item()}")
        print(f"  img_crop shape: {img_crop.shape}, min: {img_crop.min().item():.4f}, max: {img_crop.max().item():.4f}, has_nan: {torch.isnan(img_crop).any().item()}")
        mse = F.mse_loss(dec_crop, img_crop)
        print(f"  MSE: {mse.item()}")
        if mse.item() > 0:
            psnr = 10 * torch.log10(1 / mse)
            print(f"  PSNR: {psnr.item():.2f} dB")
        else:
            print(f"  PSNR: inf (perfect reconstruction)")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    
    test_image(args.image_path, args.device)
