# CompressAI Wavefront

**Wavefront-parallelized autoregressive image compression for 10-17x faster encoding/decoding**

This repository provides optimized implementations of autoregressive image compression models that use wavefront parallelization to achieve significant speedups on GPU.

## 🎯 Supported Models

| Model | Description | Reference |
|-------|-------------|-----------|
| **MBT2018WaveFrontV2** | Mean-scale hyperprior with autoregressive context | [Minnen et al., 2018](https://arxiv.org/abs/1809.02736) |
| **Cheng2020WaveFrontV2** | Attention-based model with autoregressive context | [Cheng et al., 2020](https://arxiv.org/abs/2001.01568) |

### Key Optimizations (V2)

- **torch.searchsorted()**: 18x faster `build_indexes` compared to original loop-based implementation
- **F.unfold()**: Efficient batch crop extraction for diagonal processing
- **scatter_()**: Fast in-place updates for y_hat tensor
- **Diagonal batching**: Process all pixels on same diagonal in parallel

Quality is identical to original implementation (same compressed bitstream when using same processing order).

## 📊 Measured Speed (avg seconds per image)

Benchmark results on Kodak (24 images) and CLIC (quality 3, average across dataset). Speedup is `orig_total / wf_total`.

| Model                         | Data  | wf\_comp | wf\_decomp | wf\_total | orig\_comp | orig\_decomp | orig\_total | Speedup |
|-------------------------------|-------|---------:|-----------:|----------:|-----------:|-------------:|------------:|--------:|
| MBT2018WaveFrontV2            | Kodak | 0.1223   | 0.4280     | 0.5503    | 2.5491     | 5.6723       | 8.2214      | 14.9×   |
| Cheng2020AttentionWaveFrontV2 | Kodak | 0.1606   | 0.4629     | 0.6235    | 2.8112     | 5.9367       | 8.7480      | 14.0×   |
| Cheng2020 Anchor Checkerboard | Kodak | –        | –          | –         | 0.0831     | 0.0620       | 0.1451      | –       |
| InvCompressWaveFront          | Kodak | 0.1504   | 0.4607     | 0.6111    | 2.5268     | 5.6637       | 8.1905      | 13.4×   |
| MBT2018WaveFrontV2            | CLIC  | 0.4635   | 1.3920     | 1.8555    | 18.2797    | 40.6651      | 58.9448     | 31.8×   |
| Cheng2020AttentionWaveFrontV2 | CLIC  | 0.5039   | 1.4191     | 1.9229    | 19.5904    | 41.9153      | 61.5056     | 32.0×   |
| Cheng2020 Anchor Checkerboard | CLIC  | –        | –          | –         | 0.4567     | 0.3504       | 0.8070      | –       |
| InvCompressWaveFront          | CLIC  | 0.8146   | 1.6610     | 2.4756    | 21.2993    | 43.0305      | 64.3298     | 26.0×   |

## 📦 Installation

### Requirements
- Python >= 3.8
- PyTorch >= 1.9
- CompressAI >= 1.1

### Install from source

```bash
git clone https://github.com/yourusername/compressai-wavefront.git
cd compressai-wavefront
pip install -e .
```

### Dependencies

```bash
pip install torch torchvision compressai pillow pytest
```
## 🧪 Testing

Run the test suite:

```bash
# Set paths to test resources
export TEST_IMAGE_PATH=/path/to/test/image.png
export MODEL_CHECKPOINT_PATH=/path/to/checkpoint.pth.tar

# Run tests
pytest tests/ -v
```

## 📊 Benchmarking

Run the benchmark script:

```bash
python scripts/benchmark.py \
    --image /path/to/image.png \
    --checkpoint /path/to/checkpoint.pth.tar \
    --device cuda \
    --runs 10
```

## 🔧 How It Works

### Wavefront Parallelization

Traditional autoregressive models process pixels sequentially in raster-scan order, which is slow due to data dependencies. Our implementation uses **wavefront parallelization**:

1. **Diagonal Processing**: Pixels are processed along diagonals instead of row-by-row
2. **Parallel Independence**: Pixels on the same diagonal have no dependencies on each other (given the 5×5 context window)
3. **Batch Processing**: Multiple pixels are processed in parallel on GPU

```
Traditional (sequential):
→ → → → →
→ → → → →
→ → → → →

Wavefront (parallel diagonals):
↘ ↘ ↘ ↘ ↘
  ↘ ↘ ↘ ↘
    ↘ ↘ ↘
```

### Diagonal Factor

We use a diagonal factor of 3 to ensure independence with the 5×5 masked convolution kernel:

```
diag = h * 3 + w
```

This ensures that for any two pixels on the same diagonal, they are at least 3 rows or columns apart, preventing overlap in their 5×5 context windows.

## ⚠️ Important Notes

1. **Compatibility**: Data compressed with `compress_wavefront()` must be decompressed with `decompress_wavefront()`. It is NOT compatible with the original `compress()`/`decompress()` methods due to different processing order.

2. **Pre-trained Weights**: This implementation uses the same architecture as the original models, so pre-trained weights from CompressAI zoo can be used directly.

3. **GPU Required**: The speedup requires CUDA GPU. The implementation falls back to sequential processing on CPU.

4. **Model Update**: Always call `model.update()` after loading weights and before inference to update entropy model parameters.

5. **Deterministic Mode**: For reproducible results on GPU, enable deterministic mode:
   ```python
   torch.use_deterministic_algorithms(True)
   torch.backends.cudnn.deterministic = True
   ```

6. **V1 vs V2**: V2 models (`MBT2018WaveFrontV2`, `Cheng2020WaveFrontV2`) are recommended as they include additional optimizations for better performance.

## 📚 References

- D. Minnen, J. Ballé, G. Toderici: ["Joint Autoregressive and Hierarchical Priors for Learned Image Compression"](https://arxiv.org/abs/1809.02736), NeurIPS 2018
- Z. Cheng, H. Sun, M. Takeuchi, J. Katto: ["Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"](https://arxiv.org/abs/2001.01568), CVPR 2020
- [CompressAI](https://github.com/InterDigitalInc/CompressAI): A PyTorch library for learned image compression

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
