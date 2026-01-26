#!/usr/bin/env python3
"""Benchmark grid for cheng2020/mbt2018/invcompress at quality=3.

Modes:
  1) raster (compress/decompress)
  2) raster + torchrans
  3) wavefront (WaveFrontMixinAll), selective, torchrans=False
  4) wavefront (WaveFrontMixinAll), selective, torchrans=True

Datasets expected to be directories of images.
"""

import argparse
import csv
import gc
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from compressai.models.google import JointAutoregressiveHierarchicalPriors
from compressai.models.waseda import Cheng2020Attention

from wavefront_model import (
    Cheng2020AttentionTorchRans,
    Cheng2020AttentionWaveFrontAll,
    MBT2018TorchRans,
)
from wavefront_model.invcompress import InvCompress, InvCompressTorchRans
from wavefront_model.wavefront_mixin_all import WaveFrontMixinAll
from wavefront_model.wavefront_mixin_v1 import WaveFrontMixinV1
from wavefront_model.wavefront_mixin_v2 import WaveFrontMixinV2
from wavefront_model.wavefront_mixin_v3 import WaveFrontMixinV3

# Local helper from invcompress_wavefront
from wavefront_model.invcompress_wavefront import _FuncModule


@dataclass
class Result:
    mean_bpp: float
    mean_psnr: float
    mean_enc_s: float
    mean_dec_s: float
    peak_mem_bytes: int


def setup_deterministic():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image(path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)


def pad_to_factor(x: torch.Tensor, factor: int = 64) -> torch.Tensor:
    h, w = x.size(2), x.size(3)
    ph = (-h) % factor
    pw = (-w) % factor
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph))


def _normalize_entropy_bottleneck_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state:
        return state
    fixed: Dict[str, torch.Tensor] = {}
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


def _infer_n_from_state(state: Dict[str, torch.Tensor]) -> int:
    if "g_a.0.conv1.weight" in state:
        return state["g_a.0.conv1.weight"].shape[0]
    if "g_a.0.weight" in state:
        return state["g_a.0.weight"].shape[0]
    if "h_a.0.weight" in state:
        return state["h_a.0.weight"].shape[0]
    raise ValueError("Unable to infer N from state dict")


def _load_ckpt_state(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    return _normalize_entropy_bottleneck_keys(state)


def _load_zoo_state(model_name: str, quality: int) -> Dict[str, torch.Tensor]:
    from compressai import zoo

    if model_name == "cheng2020":
        if hasattr(zoo, "cheng2020_attn"):
            model = zoo.cheng2020_attn(quality=quality, pretrained=True)
            return model.state_dict()
        raise RuntimeError("compressai.zoo.cheng2020_attn not available")
    if model_name == "mbt2018":
        if hasattr(zoo, "mbt2018"):
            model = zoo.mbt2018(quality=quality, pretrained=True)
            return model.state_dict()
        raise RuntimeError("compressai.zoo.mbt2018 not available")
    raise ValueError(f"Unknown zoo model: {model_name}")


class MBT2018WaveFrontAll(WaveFrontMixinAll, JointAutoregressiveHierarchicalPriors):
    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)


class InvCompressWaveFrontAll(WaveFrontMixinAll, InvCompress):
    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
        # Mixins expect g_a/g_s modules
        self.g_a = _FuncModule(self.g_a_func)
        self.g_s = _FuncModule(self.g_s_func)

    def compress_wavefront(self, x: torch.Tensor):
        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        y_height = y.size(2)
        y_width = y.size(3)
        params = params[:, :, :y_height, :y_width]

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            method = self._dispatch()
            if method == "loop":
                string = WaveFrontMixinV1._compress_ar_wavefront(
                    self, y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
                )
            elif method == "batched":
                string = WaveFrontMixinV2._compress_ar_wavefront_optimized(
                    self, y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
                )
            else:
                string = self._call_v3(
                    WaveFrontMixinV3._compress_ar_wavefront_v3,
                    y_hat[i : i + 1],
                    params[i : i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            y_strings.append(string)

        return {"strings": [y_strings, z_strings], "shape": {"z": z.size()[-2:], "y": (y_height, y_width)}}

    def decompress_wavefront(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2

        if isinstance(shape, dict):
            z_shape = shape.get("z")
            y_shape = shape.get("y")
        else:
            z_shape = shape
            y_shape = None

        z_hat = self.entropy_bottleneck.decompress(strings[1], z_shape)
        params = self.h_s(z_hat)

        kernel_size = 5
        padding = (kernel_size - 1) // 2

        if y_shape is None:
            y_height = params.size(2)
            y_width = params.size(3)
        else:
            y_height, y_width = y_shape
            params = params[:, :, :y_height, :y_width]

        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )

        for i, y_string in enumerate(strings[0]):
            method = self._dispatch()
            if method == "loop":
                WaveFrontMixinV1._decompress_ar_wavefront(
                    self, y_string, y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
                )
            elif method == "batched":
                WaveFrontMixinV2._decompress_ar_wavefront_optimized(
                    self, y_string, y_hat[i : i + 1], params[i : i + 1], y_height, y_width, kernel_size, padding
                )
            else:
                self._call_v3(
                    WaveFrontMixinV3._decompress_ar_wavefront_v3,
                    y_string,
                    y_hat[i : i + 1],
                    params[i : i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))
        x_hat = self.g_s(y_hat).clamp_(0, 1)
        return {"x_hat": x_hat}


@torch.no_grad()
def eval_one(model, img: torch.Tensor, use_wavefront: bool) -> Tuple[float, float, float, float, int]:
    orig_h, orig_w = img.size(2), img.size(3)
    img_p = pad_to_factor(img, 64)

    if img_p.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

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

    rec = dec["x_hat"][..., :orig_h, :orig_w]
    num_pix = orig_h * orig_w
    bpp = (sum(len(s) for s in out["strings"][0]) + sum(len(s) for s in out["strings"][1])) * 8 / num_pix
    mse = torch.mean((rec - img) ** 2)
    psnr = 10 * torch.log10(1.0 / torch.clamp(mse, min=1e-12)).item()

    peak_mem = 0
    if img_p.is_cuda:
        peak_mem = int(torch.cuda.max_memory_allocated())
    return bpp, psnr, t2 - t1, t3 - t2, peak_mem


def load_model_for_mode(
    model_name: str,
    mode: str,
    device: torch.device,
    state: Dict[str, torch.Tensor],
) -> torch.nn.Module:
    if model_name == "cheng2020":
        if mode == "raster":
            cls = Cheng2020Attention
            kwargs = {}
        elif mode == "raster_torchrans":
            cls = Cheng2020AttentionTorchRans
            kwargs = {}
        else:
            cls = Cheng2020AttentionWaveFrontAll
            kwargs = {"wf_methods": "selective", "torchrans": mode == "wavefront_selective_torchrans"}
    elif model_name == "mbt2018":
        if mode == "raster":
            cls = JointAutoregressiveHierarchicalPriors
            kwargs = {}
        elif mode == "raster_torchrans":
            cls = MBT2018TorchRans
            kwargs = {}
        else:
            cls = MBT2018WaveFrontAll
            kwargs = {"wf_methods": "selective", "torchrans": mode == "wavefront_selective_torchrans"}
    elif model_name == "invcompress":
        if mode == "raster":
            cls = InvCompress
            kwargs = {}
        elif mode == "raster_torchrans":
            cls = InvCompressTorchRans
            kwargs = {}
        else:
            cls = InvCompressWaveFrontAll
            kwargs = {"wf_methods": "selective", "torchrans": mode == "wavefront_selective_torchrans"}
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    N = _infer_n_from_state(state)
    model = cls(N=N, **kwargs).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    model.update()
    return model


def benchmark_model_dataset(
    model_name: str,
    mode: str,
    image_paths: List[str],
    device: torch.device,
    state: Dict[str, torch.Tensor],
    warmup: int,
    runs: int,
) -> Result:
    model = load_model_for_mode(model_name, mode, device, state)

    # Warmup on first image if requested
    if warmup > 0 and image_paths:
        img = load_image(image_paths[0], device)
        for _ in range(warmup):
            _ = eval_one(model, img, use_wavefront=mode.startswith("wavefront"))

    bpps: List[float] = []
    psnrs: List[float] = []
    encs: List[float] = []
    decs: List[float] = []
    peak_mem = 0

    for p in image_paths:
        img = load_image(p, device)
        for _ in range(runs):
            bpp, psnr, enc_s, dec_s, mem = eval_one(model, img, use_wavefront=mode.startswith("wavefront"))
            bpps.append(bpp)
            psnrs.append(psnr)
            encs.append(enc_s)
            decs.append(dec_s)
            if mem > peak_mem:
                peak_mem = mem
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return Result(
        mean_bpp=sum(bpps) / len(bpps),
        mean_psnr=sum(psnrs) / len(psnrs),
        mean_enc_s=sum(encs) / len(encs),
        mean_dec_s=sum(decs) / len(decs),
        peak_mem_bytes=peak_mem,
    )


def load_state_for_model(model_name: str, quality: int, ckpt_path: Optional[str]) -> Dict[str, torch.Tensor]:
    if ckpt_path:
        return _load_ckpt_state(ckpt_path)
    if model_name in {"cheng2020", "mbt2018"}:
        return _load_zoo_state(model_name, quality)
    raise RuntimeError(f"Checkpoint required for {model_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kodak-dir", default="/root/shared_smurai/kodak")
    parser.add_argument("--tecnick-dir", default="/root/shared_smurai/tecnick")
    parser.add_argument("--clic-dir", default="/root/shared_smurai/clic2020_professional_valid")
    parser.add_argument("--cheng-ckpt", default=None)
    parser.add_argument("--mbt-ckpt", default=None)
    parser.add_argument("--inv-ckpt", default=None)
    parser.add_argument("--quality", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--csv-out", default="results/benchmark_q3_grid.csv")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_deterministic()

    datasets = {
        "kodak": args.kodak_dir,
        "tecnick": args.tecnick_dir,
        "clic2020_professional_valid": args.clic_dir,
    }

    image_paths: Dict[str, List[str]] = {}
    for name, d in datasets.items():
        if not os.path.isdir(d):
            raise RuntimeError(f"Dataset dir not found: {d}")
        paths = [
            os.path.join(d, f)
            for f in sorted(os.listdir(d))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not paths:
            raise RuntimeError(f"No images found in {d}")
        image_paths[name] = paths

    states = {
        "cheng2020": load_state_for_model("cheng2020", args.quality, args.cheng_ckpt),
        "mbt2018": load_state_for_model("mbt2018", args.quality, args.mbt_ckpt),
        "invcompress": load_state_for_model("invcompress", args.quality, args.inv_ckpt),
    }

    modes = [
        "raster",
        "raster_torchrans",
        "wavefront_selective_no_torchrans",
        "wavefront_selective_torchrans",
    ]

    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
    need_header = not os.path.exists(args.csv_out)
    with open(args.csv_out, "a", newline="") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(
                [
                    "dataset",
                    "model",
                    "mode",
                    "mean_enc_s",
                    "mean_dec_s",
                    "mean_total_s",
                    "speedup_vs_raster",
                    "peak_mem_bytes",
                    "mean_bpp",
                    "mean_psnr",
                    "n_images",
                    "runs_per_image",
                ]
            )

        for dataset_name, paths in image_paths.items():
            for model_name in ["cheng2020", "mbt2018", "invcompress"]:
                baseline: Optional[Result] = None
                for mode in modes:
                    print(f"[{dataset_name}] {model_name} / {mode}")
                    res = benchmark_model_dataset(
                        model_name,
                        mode,
                        paths,
                        device,
                        states[model_name],
                        warmup=args.warmup,
                        runs=args.runs,
                    )
                    if mode == "raster":
                        baseline = res
                    if baseline is None:
                        raise RuntimeError("Baseline raster must run first")
                    total = res.mean_enc_s + res.mean_dec_s
                    base_total = baseline.mean_enc_s + baseline.mean_dec_s
                    speedup = base_total / total if total > 0 else 0.0
                    writer.writerow(
                        [
                            dataset_name,
                            model_name,
                            mode,
                            res.mean_enc_s,
                            res.mean_dec_s,
                            total,
                            speedup,
                            res.peak_mem_bytes,
                            res.mean_bpp,
                            res.mean_psnr,
                            len(paths),
                            args.runs,
                        ]
                    )
                    f.flush()

    print(f"wrote {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
