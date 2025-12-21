"""Quick benchmark for InvCompress on CLIC dataset (first N images)."""

import argparse
import gc
import os
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wavefront_model.invcompress_wavefront import InvCompressWaveFront


def load_image(path: str, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Load model
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    N = state["h_a.0.weight"].size(0)
    model = InvCompressWaveFront(N=N)
    model.load_state_dict(state)
    model = model.to(args.device)
    model.eval()
    model.update()

    # Get images
    image_paths = sorted([
        os.path.join(args.dataset_dir, f)
        for f in os.listdir(args.dataset_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])[:args.max_images]

    print(f"Processing {len(image_paths)} images from {args.dataset_dir}")
    print(f"Model: InvCompressWaveFront (N={N})")

    # Warmup
    print("Warming up...")
    img0 = load_image(image_paths[0], args.device)
    h, w = img0.size(2), img0.size(3)
    ph = (-h) % 16
    pw = (-w) % 16
    if ph or pw:
        img0 = F.pad(img0, (0, pw, 0, ph))
    with torch.no_grad():
        model.compress_wavefront(img0)
        model.decompress_wavefront(
            model.compress_wavefront(img0)["strings"],
            model.compress_wavefront(img0)["shape"]
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    # Benchmark
    total_wf_compress = 0
    total_wf_decompress = 0
    total_orig_compress = 0
    total_orig_decompress = 0
    total_bpp_wf = 0
    total_bpp_orig = 0
    total_psnr_wf = 0
    total_psnr_orig = 0

    for i, img_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] {os.path.basename(img_path)}", end=" ")
        img = load_image(img_path, args.device)
        orig_h, orig_w = img.size(2), img.size(3)
        ph = (-orig_h) % 16
        pw = (-orig_w) % 16
        if ph or pw:
            img = F.pad(img, (0, pw, 0, ph))

        with torch.no_grad():
            # Wavefront
            wf_compress_times = []
            wf_decompress_times = []
            for _ in range(args.runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                out_wf = model.compress_wavefront(img)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                dec_wf = model.decompress_wavefront(out_wf["strings"], out_wf["shape"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                wf_compress_times.append(t2 - t1)
                wf_decompress_times.append(t3 - t2)

            # Original
            orig_compress_times = []
            orig_decompress_times = []
            for _ in range(args.runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                out_orig = model.compress(img)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                dec_orig = model.decompress(out_orig["strings"], out_orig["shape"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                orig_compress_times.append(t2 - t1)
                orig_decompress_times.append(t3 - t2)

        # Metrics
        wf_comp_time = sum(wf_compress_times) / args.runs
        wf_decomp_time = sum(wf_decompress_times) / args.runs
        orig_comp_time = sum(orig_compress_times) / args.runs
        orig_decomp_time = sum(orig_decompress_times) / args.runs

        num_pixels = orig_h * orig_w
        y_bytes_wf = sum(len(s) for s in out_wf["strings"][0])
        z_bytes_wf = sum(len(s) for s in out_wf["strings"][1])
        bpp_wf = (y_bytes_wf + z_bytes_wf) * 8 / num_pixels

        y_bytes_orig = sum(len(s) for s in out_orig["strings"][0])
        z_bytes_orig = sum(len(s) for s in out_orig["strings"][1])
        bpp_orig = (y_bytes_orig + z_bytes_orig) * 8 / num_pixels

        dec_wf_crop = dec_wf["x_hat"][:, :, :orig_h, :orig_w]
        dec_orig_crop = dec_orig["x_hat"][:, :, :orig_h, :orig_w]
        img_crop = img[:, :, :orig_h, :orig_w]

        psnr_wf = 10 * torch.log10(1 / F.mse_loss(dec_wf_crop, img_crop)).item()
        psnr_orig = 10 * torch.log10(1 / F.mse_loss(dec_orig_crop, img_crop)).item()

        total_wf_compress += wf_comp_time
        total_wf_decompress += wf_decomp_time
        total_orig_compress += orig_comp_time
        total_orig_decompress += orig_decomp_time
        total_bpp_wf += bpp_wf
        total_bpp_orig += bpp_orig
        total_psnr_wf += psnr_wf
        total_psnr_orig += psnr_orig

        speedup_comp = orig_comp_time / wf_comp_time
        speedup_decomp = orig_decomp_time / wf_decomp_time
        print(f"comp: {speedup_comp:.1f}x, decomp: {speedup_decomp:.1f}x")

        del img, out_wf, dec_wf, out_orig, dec_orig
        gc.collect()
        torch.cuda.empty_cache()

    n = len(image_paths)
    print("\n=== Summary ===")
    print(f"Compress time:    WF {total_wf_compress/n:.4f}s vs Orig {total_orig_compress/n:.4f}s -> {(total_orig_compress/total_wf_compress):.2f}x speedup")
    print(f"Decompress time:  WF {total_wf_decompress/n:.4f}s vs Orig {total_orig_decompress/n:.4f}s -> {(total_orig_decompress/total_wf_decompress):.2f}x speedup")
    print(f"BPP:              WF {total_bpp_wf/n:.4f} vs Orig {total_bpp_orig/n:.4f}")
    print(f"PSNR:             WF {total_psnr_wf/n:.2f} dB vs Orig {total_psnr_orig/n:.2f} dB")


if __name__ == "__main__":
    main()
