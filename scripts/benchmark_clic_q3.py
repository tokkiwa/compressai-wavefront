"""Benchmark CLIC2020: original vs WaveFront V2 (Q=3) over whole dataset.

This script iterates images in a dataset directory and measures
compress + decompress times for the model's original pipeline and
the wavefront V2 pipeline. It writes per-image timings to CSV and
prints an aggregate summary.

Usage example:
  python3 scripts/benchmark_clic_q3.py --dataset /root/shared_smurai/CLIC2020 \
      --device cuda --runs 1 --out results/clic_q3_times.csv
"""
import os
import sys
import time
import argparse
import csv
import gc

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wavefront_model import MBT2018WaveFrontV2, Cheng2020AttentionWaveFrontV2, Cheng2020AnchorWaveFrontV2
from importlib import import_module


def get_model_by_name(name: str):
    """Attempt to import a model class from common compressai modules by name."""
    candidates = [
        'compressai.models.waseda',
        'compressai.models.google',
        'compressai.models',
    ]
    for mod_name in candidates:
        try:
            mod = import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, name):
            return getattr(mod, name)
    # Last resort: try to import directly by module path if provided
    parts = name.rsplit('.', 1)
    if len(parts) == 2:
        try:
            mod = import_module(parts[0])
            return getattr(mod, parts[1])
        except Exception:
            pass
    raise ImportError(f"Model class {name} not found in known modules")


def setup_deterministic():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_image(path: str, device: str = 'cuda') -> torch.Tensor:
    img = Image.open(path).convert('RGB')
    img_t = to_tensor(img).unsqueeze(0)
    # center-pad to multiples of p (default 128) to avoid small latent maps
    def pad(x, p=128):
        h, w = x.size(2), x.size(3)
        new_h = (h + p - 1) // p * p
        new_w = (w + p - 1) // p * p
        padding_left = (new_w - w) // 2
        padding_right = new_w - w - padding_left
        padding_top = (new_h - h) // 2
        padding_bottom = new_h - h - padding_top
        x_padded = F.pad(
            x,
            (padding_left, padding_right, padding_top, padding_bottom),
            mode="constant",
            value=0,
        )
        return x_padded, (padding_left, padding_right, padding_top, padding_bottom)

    img_p, padding = pad(img_t, p=128)
    # attach padding info as attribute for potential cropping later
    img_p._padding = padding
    return img_p.to(device)


def crop(x, padding):
    return F.pad(
        x,
        (-padding[0], -padding[1], -padding[2], -padding[3]),
    )


def time_call(fn, sync=True):
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = fn()
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    return out, t2 - t1


def benchmark_dataset(model_cls, checkpoint_path, dataset_dir, device='cuda', runs=1, warmup=1, max_images: int = None):
    """Benchmark over all images in `dataset_dir`.
    Returns list of per-image dicts and aggregate summary.
    """
    # Special-case: support 'compressai' to fetch official pretrained weights.
    # We only fetch the pretrained state_dict here; actual loading on the
    # instantiated model happens after model creation below.
    pretrained_state = None
    if checkpoint_path in (None, '', 'compressai', 'pretrained'):
        try:
            from compressai.zoo import image as zoo_image
            # model_cls may be a (cls, kwargs) tuple -- normalize for name lookup
            cls_for_name = model_cls[0] if isinstance(model_cls, tuple) else model_cls
            cname = cls_for_name.__name__.lower() if hasattr(cls_for_name, '__name__') else ''
            if 'anchor' in cname:
                pretrained_model = zoo_image.cheng2020_anchor(3, metric='mse', pretrained=True)
            elif 'attn' in cname or 'attention' in cname:
                pretrained_model = zoo_image.cheng2020_attn(3, metric='mse', pretrained=True)
            else:
                pretrained_model = None

            if pretrained_model is not None:
                state = pretrained_model.state_dict()
                from compressai.zoo.pretrained import load_pretrained
                pretrained_state = load_pretrained(state)
                print(f"Fetched compressai pretrained state for {cls_for_name.__name__}")
            else:
                print(f"No pretrained mapping for {cls_for_name.__name__}; skipping weight load")
        except Exception as e:
            print(f"Failed to fetch compressai pretrained weights: {e}")
    else:
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}. Skipping {model_cls.__name__}.")
            return [], None

    # model_cls can be a class or a tuple (cls, kwargs)
    model_kwargs = {}
    if isinstance(model_cls, tuple):
        model_cls, model_kwargs = model_cls
    model = model_cls(**model_kwargs)
    # If we fetched a pretrained_state above, apply it now
    if pretrained_state is not None:
        try:
            model.load_state_dict(pretrained_state)
            print(f"Loaded compressai pretrained weights for {model.__class__.__name__}")
        except Exception:
            model.load_state_dict(pretrained_state, strict=False)
            print(f"Loaded compressai pretrained weights non-strict for {model.__class__.__name__}")

    # If checkpoint_path was not the special compressai case, try file-based loading
    if checkpoint_path not in (None, '', 'compressai', 'pretrained'):
        try:
            ck = torch.load(checkpoint_path, map_location=device)
            if isinstance(ck, dict) and 'state_dict' in ck:
                state = ck['state_dict']
            else:
                state = ck
            try:
                model.load_state_dict(state)
            except Exception:
                # try non-strict load to allow for small mismatches
                try:
                    model.load_state_dict(state, strict=False)
                    print(f"Loaded checkpoint {checkpoint_path} with strict=False (partial match)")
                except Exception:
                    raise
        except Exception:
            # Fall back to compressai helper if available
            try:
                from compressai.zoo.pretrained import load_pretrained
                ck = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(load_pretrained(ck))
            except Exception as e:
                print(f"Failed to load checkpoint {checkpoint_path}: {e}")
                return [], None

    model.to(device)
    model.eval()
    # update entropy models
    try:
        model.update()
    except Exception:
        pass

    # collect image list
    exts = ('.png', '.jpg', '.jpeg', '.tif', '.bmp')
    images = [os.path.join(dataset_dir, f) for f in sorted(os.listdir(dataset_dir)) if f.lower().endswith(exts)]
    if not images:
        print(f"No images found in {dataset_dir}")
        return [], None

    if max_images and max_images > 0:
        images = images[:max_images]

    # warmup on first image
    img0 = load_image(images[0], device)
    with torch.no_grad():
        for _ in range(warmup):
            try:
                _ = model.compress(img0)
            except Exception:
                print("Warmup: model.compress failed on sample (ignored)")
            try:
                _ = model.compress_wavefront(img0)
            except Exception:
                print("Warmup: model.compress_wavefront failed on sample (ignored)")
            try:
                out_o = model.compress(img0)
                _ = model.decompress(out_o['strings'], out_o['shape'])
            except Exception:
                pass
            try:
                out_w = model.compress_wavefront(img0)
                _ = model.decompress_wavefront(out_w['strings'], out_w['shape'])
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    results = []
    totals = {
        'orig_comp': 0.0, 'orig_decomp': 0.0, 'orig_total': 0.0,
        'wf_comp': 0.0, 'wf_decomp': 0.0, 'wf_total': 0.0,
    }

    for img_path in tqdm(images, desc=f"{model.__class__.__name__} images", unit='img'):
        img = load_image(img_path, device)
        # original compress
        with torch.no_grad():
            try:
                out_orig, t_comp_orig = time_call(lambda: model.compress(img))
                dec_orig, t_decomp_orig = time_call(lambda: model.decompress(out_orig['strings'], out_orig['shape']))
            except Exception as e:
                print(f"Skipping original compress/decompress for {os.path.basename(img_path)}: {e}")
                out_orig = None
                dec_orig = None
                t_comp_orig = float('nan')
                t_decomp_orig = float('nan')

            try:
                out_wf, t_comp_wf = time_call(lambda: model.compress_wavefront(img))
                dec_wf, t_decomp_wf = time_call(lambda: model.decompress_wavefront(out_wf['strings'], out_wf['shape']))
            except Exception as e:
                print(f"Skipping wavefront compress/decompress for {os.path.basename(img_path)}: {e}")
                out_wf = None
                dec_wf = None
                t_comp_wf = float('nan')
                t_decomp_wf = float('nan')

        total_orig = (t_comp_orig + t_decomp_orig) if not (torch.isnan(torch.tensor(t_comp_orig)).item() or torch.isnan(torch.tensor(t_decomp_orig)).item()) else float('nan')
        total_wf = (t_comp_wf + t_decomp_wf) if not (torch.isnan(torch.tensor(t_comp_wf)).item() or torch.isnan(torch.tensor(t_decomp_wf)).item()) else float('nan')

        totals['orig_comp'] += t_comp_orig
        totals['orig_decomp'] += t_decomp_orig
        totals['orig_total'] += total_orig
        totals['wf_comp'] += t_comp_wf
        totals['wf_decomp'] += t_decomp_wf
        totals['wf_total'] += total_wf

        results.append({
            'image': os.path.basename(img_path),
            'orig_comp': t_comp_orig,
            'orig_decomp': t_decomp_orig,
            'orig_total': total_orig,
            'wf_comp': t_comp_wf,
            'wf_decomp': t_decomp_wf,
            'wf_total': total_wf,
        })

        # free memory
        del img, out_orig, dec_orig, out_wf, dec_wf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n = len(results)
    summary = {
        'n_images': n,
        'orig_comp_avg': totals['orig_comp'] / n,
        'orig_decomp_avg': totals['orig_decomp'] / n,
        'orig_total_avg': totals['orig_total'] / n,
        'wf_comp_avg': totals['wf_comp'] / n,
        'wf_decomp_avg': totals['wf_decomp'] / n,
        'wf_total_avg': totals['wf_total'] / n,
        'total_speedup': (totals['orig_total'] / totals['wf_total']) if totals['wf_total'] > 0 else float('inf'),
    }

    return results, summary


def save_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    keys = ['image','orig_comp','orig_decomp','orig_total','wf_comp','wf_decomp','wf_total']
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--out', default='results/clic_q3_times.csv')
    parser.add_argument('--only', choices=['all', 'mbt', 'cheng', 'anchor', 'checker_attn'], default='all',
                        help='Which model(s) to run: all, mbt, cheng, anchor, checker_attn')
    parser.add_argument('--mbt_checkpoint', default='/root/shared_smurai/mbt2018-3-22901978.pth.tar')
    parser.add_argument('--cheng_checkpoint', default='/root/shared_smurai/cheng2020_attn-mse-3.pth.tar')
    parser.add_argument('--anchor_checkpoint', default='/root/shared_smurai/0.0067Cheng2020AnchorCheckerboard_checkpoint_best.pth.tar')
    parser.add_argument('--max_images', type=int, default=0, help='Limit number of images processed (0 = all)')
    args = parser.parse_args()

    setup_deterministic()

    # MBT2018
    if args.only in ('all', 'mbt'):
        print('\nBenchmarking MBT2018WaveFrontV2 (Q=3) over dataset...')
        rows_mbt, sum_mbt = benchmark_dataset((MBT2018WaveFrontV2, {'N':192, 'M':192}), args.mbt_checkpoint, args.dataset, device=args.device, runs=args.runs, max_images=args.max_images)
        if rows_mbt:
            out_path = args.out.replace('.csv', '_mbt2018.csv')
            save_csv(rows_mbt, out_path)
            print('MBT2018 summary:', sum_mbt)

    # Cheng2020
    if args.only in ('all', 'cheng'):
        print('\nBenchmarking Cheng2020AttentionWaveFrontV2 (Q=3) over dataset...')
        rows_cheng, sum_cheng = benchmark_dataset((Cheng2020AttentionWaveFrontV2, {'N':128}), args.cheng_checkpoint, args.dataset, device=args.device, runs=args.runs, max_images=args.max_images)
        if rows_cheng:
            out_path = args.out.replace('.csv', '_cheng2020.csv')
            save_csv(rows_cheng, out_path)
            print('Cheng2020 summary:', sum_cheng)

    # Optional: Cheng2020AnchorCheckerboard (user-supplied checkpoint)
    if args.only in ('all', 'anchor'):
        print('\nBenchmarking Cheng2020AnchorWaveFrontV2 (Q=3, compressai pretrained) over dataset...')
        # Use compressai official pretrained weights for anchor variant
        rows_cb, sum_cb = benchmark_dataset((Cheng2020AnchorWaveFrontV2, {'N':128}), 'compressai', args.dataset, device=args.device, runs=args.runs, max_images=args.max_images)
        if rows_cb:
            out_path = args.out.replace('.csv', '_cheng2020_anchor_wavefront.csv')
            save_csv(rows_cb, out_path)
            print('Cheng2020AnchorWaveFrontV2 summary:', sum_cb)

    # Optional: Cheng2020AttentionCheckerboard (no pretrained)
    if args.only in ('all', 'checker_attn'):
        print('\nBenchmarking Cheng2020AttentionCheckerboard (Q=3, random init) over dataset...')
        # instantiate and run a small decode-only smoke (uses max_images)
        from wavefront_model import Cheng2020AttentionCheckerboard
        cls = Cheng2020AttentionCheckerboard
        model = cls(N=192)
        model.to(args.device)
        model.eval()
        try:
            model.update()
        except Exception:
            pass

        # collect image list
        exts = ('.png', '.jpg', '.jpeg', '.tif', '.bmp')
        images = [os.path.join(args.dataset, f) for f in sorted(os.listdir(args.dataset)) if f.lower().endswith(exts)]
        if args.max_images and args.max_images > 0:
            images = images[:args.max_images]

        rows = []
        totals = {'orig_comp':0.0,'orig_decomp':0.0,'orig_total':0.0}
        # warmup
        if images:
            img0 = load_image(images[0], args.device)
            with torch.no_grad():
                try:
                    _ = model.compress(img0)
                except Exception:
                    pass

        for img_path in tqdm(images, desc='Cheng2020AttentionCheckerboard images', unit='img'):
            img = load_image(img_path, args.device)
            with torch.no_grad():
                try:
                    out_o, t_comp = time_call(lambda: model.compress(img))
                    dec_o, t_decomp = time_call(lambda: model.decompress(out_o['strings'], out_o['shape']))
                except Exception as e:
                    print(f"Skipping {os.path.basename(img_path)}: {e}")
                    t_comp = float('nan')
                    t_decomp = float('nan')

            total = (t_comp + t_decomp) if not (torch.isnan(torch.tensor(t_comp)).item() or torch.isnan(torch.tensor(t_decomp)).item()) else float('nan')
            totals['orig_comp'] += t_comp if not torch.isnan(torch.tensor(t_comp)).item() else 0.0
            totals['orig_decomp'] += t_decomp if not torch.isnan(torch.tensor(t_decomp)).item() else 0.0
            totals['orig_total'] += total if not (total!=total) else 0.0

            rows.append({'image':os.path.basename(img_path),'orig_comp':t_comp,'orig_decomp':t_decomp,'orig_total':total,'wf_comp':float('nan'),'wf_decomp':float('nan'),'wf_total':float('nan')})

        if rows:
            out_path = args.out.replace('.csv', '_cheng2020_attention_checkerboard.csv')
            save_csv(rows, out_path)
            n = len(rows)
            summary = {'n_images':n,'orig_comp_avg':totals['orig_comp']/n,'orig_decomp_avg':totals['orig_decomp']/n,'orig_total_avg':totals['orig_total']/n}
            print('Cheng2020AttentionCheckerboard summary:', summary)

    print('\nDone.')


if __name__ == '__main__':
    main()
