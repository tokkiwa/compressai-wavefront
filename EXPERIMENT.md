# Benchmark experiment (Q=3, 3 models × 4 modes × 3 datasets)

This experiment measures:
- mean encode time
- mean decode time
- speedup vs raster-scan baseline
- peak GPU memory
- mean bpp
- mean PSNR

It runs 36 combinations:
- Models: cheng2020, mbt2018, invcompress
- Modes:
  1) `raster` (original `compress`/`decompress`)
  2) `raster_torchrans`
  3) `wavefront_selective_no_torchrans` (WaveFrontMixinAll, selective)
  4) `wavefront_selective_torchrans` (WaveFrontMixinAll, selective)
- Datasets: `kodak`, `tecnick`, `clic2020_professional_valid`

## Prerequisites
- CUDA GPU for speed/peak memory stats
- Python env with torch + compressai
- Build TorchRans extension (for `*_torchrans` modes):
  - `python setup.py build_ext --inplace`
  - (or `pip install -e .` if you also copy the built `.so` into `src/wavefront_model/`)

If the extension is missing, the `*_torchrans` modes will fall back to the non-TorchRans code paths (and will log a warning).

## Datasets
Expected directories:
- `/root/shared_smurai/kodak`
- `/root/shared_smurai/tecnick`
- `/root/shared_smurai/clic2020_professional_valid`

## Checkpoints
- **cheng2020 / mbt2018**: If no checkpoint is provided, the script will load CompressAI zoo pretrained models at `quality=3`.
- **invcompress**: **must** provide a checkpoint path (Q3 checkpoint used below).

## Run (nohup)
Use nohup to avoid terminal disconnects:

```bash
nohup python scripts/benchmark_grid_q3.py \
  --inv-ckpt /root/shared_smurai/compressai-wavefront/weights/invcompress/exp_03_mse_q3/checkpoint_updated/checkpoint_best_loss-dd0523ad.pth.tar \
  --csv-out results/benchmark_q3_grid.csv \
  --warmup 0 \
  --runs 1 \
  > results/benchmark_q3_grid.log 2>&1 &
```

Optional checkpoint overrides:

```bash
--cheng-ckpt /path/to/cheng_q3.pth.tar
--mbt-ckpt /path/to/mbt_q3.pth.tar
```

## Output
CSV is written to:
- `results/benchmark_q3_grid.csv`

Columns:
- `dataset`
- `model`
- `mode`
- `mean_enc_s`
- `mean_dec_s`
- `mean_total_s`
- `speedup_vs_raster`
- `peak_mem_bytes`
- `mean_bpp`
- `mean_psnr`
- `n_images`
- `runs_per_image`

## Notes
- Speedup is computed **per dataset+model** relative to the `raster` baseline.
- Peak memory is the max `torch.cuda.max_memory_allocated()` observed across images in that condition.
- Images are padded to a factor of 64 before compression; PSNR/bpp are computed on the original crop.
