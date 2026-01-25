"""Benchmark Cheng2020Attention (mse q1-6) on Kodak and compute BD-rate vs speed.

Variants compared (mean-fill only):
    - baseline: cached_patch_v4 (bitstream互換)
    - groupfillX_mean: masked-mean fill with diagonal grouping (non-bitcompatible, faster)

Outputs average bpp/PSNR/enc/dec per quality and BD-rate (groupfill vs baseline).
"""

import os
import sys
import time
import argparse
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wavefront_model.cheng2020_wavefront import (
    Cheng2020AttentionWaveFrontV4,
    Cheng2020AttentionWaveFrontV4GroupFill2Mean,
    Cheng2020AttentionWaveFrontV4GroupFill3Mean,
    Cheng2020AttentionWaveFrontV4GroupFillMean,
)


def load_image(path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def pad_to_factor(x: torch.Tensor, factor: int) -> torch.Tensor:
    if factor <= 1:
        return x
    h, w = x.size(2), x.size(3)
    ph = (-h) % factor
    pw = (-w) % factor
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph))


def load_model(path: str, cls, device: torch.device, N: int):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    if N <= 0:
        # infer from checkpoint
        N = state["g_a.0.conv1.weight"].shape[0]
    m = cls(N=N).to(device)
    m.load_state_dict(state)
    m.eval()
    m.update()
    return m


def benchmark_variant(
    model,
    image_paths: List[str],
    device: torch.device,
    pad_factor: int,
) -> Dict[str, float]:
    enc_times = []
    dec_times = []
    bpps = []
    psnrs = []
    for p in image_paths:
        img = load_image(p, device)
        orig_h, orig_w = img.size(2), img.size(3)
        img_p = pad_to_factor(img, pad_factor)
        with torch.no_grad():
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out = model.compress_wavefront(img_p)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            dec = model.decompress_wavefront(out["strings"], out["shape"])
            torch.cuda.synchronize()
            t3 = time.perf_counter()
        enc_times.append(t2 - t1)
        dec_times.append(t3 - t2)
        num_pix = orig_h * orig_w
        bpp = (
            sum(len(s) for s in out["strings"][0]) + sum(len(s) for s in out["strings"][1])
        ) * 8 / num_pix
        bpps.append(bpp)
        rec = dec["x_hat"][:, :, :orig_h, :orig_w]
        mse = torch.mean((rec - img) ** 2)
        psnr = 10 * torch.log10(1.0 / torch.clamp(mse, min=1e-12)).item()
        psnrs.append(psnr)
    return {
        "enc": sum(enc_times) / len(enc_times),
        "dec": sum(dec_times) / len(dec_times),
        "bpp": sum(bpps) / len(bpps),
        "psnr": sum(psnrs) / len(psnrs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kodak-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad-factor", type=int, default=64)
    parser.add_argument("--weights-dir", default="/root/shared_smurai")
    parser.add_argument("--N", type=int, default=0, help="channel size (0 to infer from checkpoint)")
    parser.add_argument(
        "--csv-out",
        default="results/kodak_bpp_psnr.csv",
        help="CSV path to dump per-quality bpp/PSNR/enc/dec for each variant",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    urls = {
        1: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-1-465f2b64.pth.tar",
        2: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-2-e0805385.pth.tar",
        3: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-3-2d07bbdf.pth.tar",
        4: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-4-f7b0ccf2.pth.tar",
        5: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-5-26c8920e.pth.tar",
        6: "https://compressai.s3.amazonaws.com/models/v1/cheng2020_attn-mse-6-730501f2.pth.tar",
    }
    ckpts = {}
    os.makedirs(args.weights_dir, exist_ok=True)
    for q, url in urls.items():
        fname = os.path.join(args.weights_dir, os.path.basename(url))
        if not os.path.exists(fname):
            os.system(f"wget -q -O {fname} {url}")
        ckpts[q] = fname

    kodak = [
        os.path.join(args.kodak_dir, f)
        for f in sorted(os.listdir(args.kodak_dir))
        if f.lower().endswith(".png")
    ]

    variants = {
        "baseline": Cheng2020AttentionWaveFrontV4,
        "groupfill2_mean": Cheng2020AttentionWaveFrontV4GroupFill2Mean,
        "groupfill3_mean": Cheng2020AttentionWaveFrontV4GroupFill3Mean,
        "groupfill4_mean": Cheng2020AttentionWaveFrontV4GroupFillMean,
    }

    results = {k: {} for k in variants}
    for q, path in ckpts.items():
        print(f"\nQuality {q}")
        for name, cls in variants.items():
            model = load_model(path, cls, device, args.N)
            res = benchmark_variant(model, kodak, device, args.pad_factor)
            results[name][q] = res
            print(
                f"  {name}: enc {res['enc']:.4f}s dec {res['dec']:.4f}s bpp {res['bpp']:.4f} psnr {res['psnr']:.2f}"
            )

    # dump curves to CSV
    import csv

    os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
    with open(args.csv_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "quality", "bpp", "psnr", "enc_s", "dec_s"])
        for q in sorted(ckpts):
            for variant in variants:
                r = results[variant][q]
                writer.writerow([variant, q, r["bpp"], r["psnr"], r["enc"], r["dec"]])
    print(f"\nWrote bpp/PSNR curves to {args.csv_out}")

    try:
        from bjontegaard import bd_rate
        import numpy as np

        # BD-rate: each variant vs baseline (PSNR-bpp curves)
        base_rate = np.array([results["baseline"][q]["bpp"] for q in sorted(ckpts)])
        base_psnr = np.array([results["baseline"][q]["psnr"] for q in sorted(ckpts)])
        for variant in variants:
            if variant == "baseline":
                continue
            rate = np.array([results[variant][q]["bpp"] for q in sorted(ckpts)])
            psnr = np.array([results[variant][q]["psnr"] for q in sorted(ckpts)])
            bdrate = bd_rate(base_rate, base_psnr, rate, psnr, method="pchip")
            print(f"\nBD-rate ({variant} vs baseline, Kodak): {bdrate:.2f}%")
    except Exception as e:
        print(f"BD-rate computation skipped: {e}")


if __name__ == "__main__":
    main()
