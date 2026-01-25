#!/usr/bin/env python3
"""Benchmark Cheng2020/MBT2018/InvCompress q=3 on Kodak for 8 variants.

Variants (per model family):
  - raster
  - raster_torchrans
  - wavefront_loop
  - wavefront_loop_torchrans
  - wavefront_batched
  - wavefront_batched_torchrans
  - wavefront_selective
  - wavefront_selective_torchrans
"""

import os
import time
import csv
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compressai.models.waseda import Cheng2020Attention
from compressai.models.google import JointAutoregressiveHierarchicalPriors
from wavefront_model import (
    Cheng2020AttentionTorchRans,
    Cheng2020AttentionWaveFrontAll,
    MBT2018TorchRans,
)
from wavefront_model.mbt2018_wavefront import MBT2018WaveFrontV1, MBT2018WaveFrontV2, MBT2018WaveFrontV3
from wavefront_model.invcompress import InvCompress, InvCompressTorchRans
from wavefront_model.invcompress_wavefront import InvCompressWaveFrontV2, InvCompressWaveFrontV3


def load_image(path, device):
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def pad_to_factor(x, factor=64):
    h, w = x.size(2), x.size(3)
    ph = (-h) % factor
    pw = (-w) % factor
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph))


def infer_n(state):
    return state["g_a.0.conv1.weight"].shape[0]


def _normalize_entropy_bottleneck_keys(state):
    """Normalize entropy_bottleneck keys across CompressAI versions."""
    if not state:
        return state
    fixed = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("entropy_bottleneck._matrices."):
            nk = nk.replace("entropy_bottleneck._matrices.", "entropy_bottleneck.matrices.")
        if nk.startswith("entropy_bottleneck._biases."):
            nk = nk.replace("entropy_bottleneck._biases.", "entropy_bottleneck.biases.")
        if nk.startswith("entropy_bottleneck._factors."):
            nk = nk.replace("entropy_bottleneck._factors.", "entropy_bottleneck.factors.")
        if nk.startswith("entropy_bottleneck.biases.es."):
            nk = nk.replace("entropy_bottleneck.biases.es.", "entropy_bottleneck.biases.")
        if nk.startswith("entropy_bottleneck.factors.s."):
            nk = nk.replace("entropy_bottleneck.factors.s.", "entropy_bottleneck.factors.")
        fixed[nk] = v
    return fixed


def load_model(cls, device, ckpt_path, **kwargs):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    state = _normalize_entropy_bottleneck_keys(state)
    torchrans = kwargs.pop("torchrans", None)
    if "g_a.0.conv1.weight" in state:
        n = infer_n(state)
        m = cls(N=n, **kwargs).to(device)
    elif "g_a.0.weight" in state:
        n = state["g_a.0.weight"].shape[0]
        m = cls(N=n, **kwargs).to(device)
    elif "h_a.0.weight" in state:
        n = state["h_a.0.weight"].shape[0]
        m = cls(N=n, **kwargs).to(device)
    else:
        m = cls(**kwargs).to(device)
    m.load_state_dict(state, strict=False)
    if torchrans is not None:
        m.torchrans = bool(torchrans)
    m.eval()
    m.update()
    return m


@torch.no_grad()
def eval_model(model, img, use_wavefront=False):
    orig_h, orig_w = img.size(2), img.size(3)
    img_p = pad_to_factor(img, 64)
    if img_p.is_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    if use_wavefront:
        out = model.compress_wavefront(img_p)
    else:
        out = model.compress(img_p)
    if img_p.is_cuda:
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    if use_wavefront:
        dec = model.decompress_wavefront(out["strings"], out["shape"])
    else:
        dec = model.decompress(out["strings"], out["shape"])
    if img_p.is_cuda:
        torch.cuda.synchronize()
    t3 = time.perf_counter()
    rec = dec["x_hat"][:, :, :orig_h, :orig_w]
    num_pix = orig_h * orig_w
    bpp = (sum(len(s) for s in out["strings"][0]) + sum(len(s) for s in out["strings"][1])) * 8 / num_pix
    mse = torch.mean((rec - img) ** 2)
    psnr = 10 * torch.log10(1.0 / torch.clamp(mse, min=1e-12)).item()
    return bpp, psnr, t2 - t1, t3 - t2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kodak-dir", required=True)
    parser.add_argument("--cheng-ckpt", required=True)
    parser.add_argument("--mbt-ckpt", required=True)
    parser.add_argument("--inv-ckpt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--csv-out", default="results/kodak_q3_all8_allmodels.csv")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("device", device)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    imgs = [
        os.path.join(args.kodak_dir, f)
        for f in sorted(os.listdir(args.kodak_dir))
        if f.lower().endswith(".png")
    ]
    if not imgs:
        raise SystemExit("No Kodak images found")

    models = []
    # Cheng2020
    models.append(("cheng_raster", Cheng2020Attention, {}, False, args.cheng_ckpt))
    models.append(("cheng_raster_torchrans", Cheng2020AttentionTorchRans, {}, False, args.cheng_ckpt))
    for method in ["loop", "batched", "selective"]:
        models.append(
            (f"cheng_wavefront_{method}", Cheng2020AttentionWaveFrontAll, {"wf_methods": method, "torchrans": False}, True, args.cheng_ckpt)
        )
        models.append(
            (f"cheng_wavefront_{method}_torchrans", Cheng2020AttentionWaveFrontAll, {"wf_methods": method, "torchrans": True}, True, args.cheng_ckpt)
        )

    # MBT2018
    models.append(("mbt_raster", JointAutoregressiveHierarchicalPriors, {}, False, args.mbt_ckpt))
    models.append(("mbt_raster_torchrans", MBT2018TorchRans, {}, False, args.mbt_ckpt))
    models.append(("mbt_wavefront_loop", MBT2018WaveFrontV1, {}, True, args.mbt_ckpt))
    models.append(("mbt_wavefront_loop_torchrans", MBT2018WaveFrontV1, {"torchrans": True}, True, args.mbt_ckpt))
    models.append(("mbt_wavefront_batched", MBT2018WaveFrontV2, {}, True, args.mbt_ckpt))
    models.append(("mbt_wavefront_batched_torchrans", MBT2018WaveFrontV2, {"torchrans": True}, True, args.mbt_ckpt))
    models.append(("mbt_wavefront_selective", MBT2018WaveFrontV3, {}, True, args.mbt_ckpt))
    models.append(("mbt_wavefront_selective_torchrans", MBT2018WaveFrontV3, {"torchrans": True}, True, args.mbt_ckpt))

    # InvCompress
    models.append(("inv_raster", InvCompress, {}, False, args.inv_ckpt))
    models.append(("inv_raster_torchrans", InvCompressTorchRans, {}, False, args.inv_ckpt))
    # InvCompress has V2/V3 wavefront only; use V2 for loop/batched, V3 for selective
    models.append(("inv_wavefront_loop", InvCompressWaveFrontV2, {}, True, args.inv_ckpt))
    models.append(("inv_wavefront_loop_torchrans", InvCompressWaveFrontV2, {"torchrans": True}, True, args.inv_ckpt))
    models.append(("inv_wavefront_batched", InvCompressWaveFrontV2, {}, True, args.inv_ckpt))
    models.append(("inv_wavefront_batched_torchrans", InvCompressWaveFrontV2, {"torchrans": True}, True, args.inv_ckpt))
    models.append(("inv_wavefront_selective", InvCompressWaveFrontV3, {}, True, args.inv_ckpt))
    models.append(("inv_wavefront_selective_torchrans", InvCompressWaveFrontV3, {"torchrans": True}, True, args.inv_ckpt))

    os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
    done = set()
    if os.path.exists(args.csv_out):
        with open(args.csv_out, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for r in reader:
                if r:
                    done.add(r[0])

    need_header = not os.path.exists(args.csv_out)
    with open(args.csv_out, "a", newline="") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(["model", "mean_bpp", "mean_psnr", "mean_enc_s", "mean_dec_s"])

        for name, cls, kwargs, use_wf, ckpt in models:
            if name in done:
                continue
            m = load_model(cls, device, ckpt, **kwargs)
            bpps, psnrs, encs, decs = [], [], [], []
            for p in imgs:
                img = load_image(p, device)
                bpp, psnr, enc, dec = eval_model(m, img, use_wavefront=use_wf)
                bpps.append(bpp)
                psnrs.append(psnr)
                encs.append(enc)
                decs.append(dec)
            mb = sum(bpps) / len(bpps)
            mp = sum(psnrs) / len(psnrs)
            me = sum(encs) / len(encs)
            md = sum(decs) / len(decs)
            writer.writerow([name, mb, mp, me, md])
            f.flush()
            print(name, mb, mp, me, md)

    print("wrote", args.csv_out)


if __name__ == "__main__":
    main()
