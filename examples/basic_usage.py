"""Example: Basic usage of MBT2018WaveFront for image compression."""

import os
import sys
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wavefront_model import MBT2018WaveFront


def main():
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Basic usage example of MBT2018WaveFront')
    parser.add_argument('image_path', nargs='?', default='/root/shared_smurai/kodak/kodim01.png',
                        help='Path to input image')
    parser.add_argument('checkpoint_path', nargs='?', default='/root/shared_smurai/mbt2018-3-22901978.pth.tar',
                        help='Path to model checkpoint')
    parser.add_argument('--output', '-o', default='/tmp/reconstructed.png',
                        help='Path for reconstructed output image')
    args = parser.parse_args()
    
    # Configuration
    image_path = args.image_path
    checkpoint_path = args.checkpoint_path
    output_path = args.output
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Set deterministic mode for reproducible results
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print("CompressAI Wavefront - Basic Example")
    print("=" * 50)
    
    # Load model
    print(f"\n1. Loading model (device={device})...")
    from compressai.zoo.pretrained import load_pretrained
    
    model = MBT2018WaveFront(N=192, M=192)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(load_pretrained(checkpoint))
    model.to(device)
    model.eval()
    model.update()  # Important: Update entropy model parameters for inference
    print("   Model loaded successfully!")
    
    # Load image
    print(f"\n2. Loading image from {image_path}...")
    img = Image.open(image_path).convert('RGB')
    img_tensor = to_tensor(img).unsqueeze(0).to(device)
    print(f"   Image size: {img_tensor.shape}")
    
    # Compress
    print("\n3. Compressing with wavefront parallelization...")
    with torch.no_grad():
        compressed = model.compress_wavefront(img_tensor)
    
    y_bytes = sum(len(s) for s in compressed['strings'][0])
    z_bytes = sum(len(s) for s in compressed['strings'][1])
    total_bytes = y_bytes + z_bytes
    num_pixels = img_tensor.size(2) * img_tensor.size(3)
    bpp = total_bytes * 8 / num_pixels
    
    print(f"   Compressed size: {total_bytes} bytes")
    print(f"   BPP: {bpp:.4f}")
    
    # Decompress
    print("\n4. Decompressing...")
    with torch.no_grad():
        decompressed = model.decompress_wavefront(
            compressed['strings'], compressed['shape']
        )
    
    # Calculate PSNR
    import torch.nn.functional as F
    mse = F.mse_loss(decompressed['x_hat'], img_tensor)
    psnr = 10 * torch.log10(1 / mse).item()
    print(f"   PSNR: {psnr:.2f} dB")
    
    # Save reconstructed image
    print(f"\n5. Saving reconstructed image to {output_path}...")
    rec_img = to_pil_image(decompressed['x_hat'].squeeze().cpu())
    rec_img.save(output_path)
    print("   Done!")
    
    print("\n" + "=" * 50)
    print("Summary:")
    print(f"  Original size: {os.path.getsize(image_path)} bytes")
    print(f"  Compressed size: {total_bytes} bytes")
    print(f"  Compression ratio: {os.path.getsize(image_path) / total_bytes:.2f}x")
    print(f"  BPP: {bpp:.4f}")
    print(f"  PSNR: {psnr:.2f} dB")


if __name__ == '__main__':
    main()
