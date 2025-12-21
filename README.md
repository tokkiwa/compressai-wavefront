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

Benchmark results on Kodak (24 images), Tecnick (100 images, 1200×1200), and CLIC 2020 Pro Valid (41 images, ~2048×1363). Speedup is `orig_total / wf_total`.

**V3 Models**: Use custom TorchRans C++ extension for ~3.6× faster entropy coding (avoids Python call overhead).

### Kodak (24 images, 768×512)

| Model                         | wf\_comp | wf\_decomp | wf\_total | orig\_comp | orig\_decomp | orig\_total | Speedup |
|-------------------------------|--------:|-----------:|----------:|-----------:|-------------:|------------:|--------:|
| **MBT2018WaveFrontV3**        | **0.1104** | **0.1197** | **0.2300** | 2.5491   | 5.6723       | 8.2214      | **35.7×** |
| **Cheng2020AttentionWaveFrontV3** | **0.1285** | **0.1390** | **0.2674** | 2.8112 | 5.9367     | 8.7480      | **32.7×** |
| **InvCompressWaveFrontV3**    | **0.1457** | **0.1607** | **0.3063** | 2.5268   | 5.6637       | 8.1905      | **26.7×** |
| MBT2018WaveFrontV2            | 0.1223  | 0.4280     | 0.5503    | 2.5491     | 5.6723       | 8.2214      | 14.9×   |
| Cheng2020AttentionWaveFrontV2 | 0.1606  | 0.4629     | 0.6235    | 2.8112     | 5.9367       | 8.7480      | 14.0×   |
| InvCompressWaveFrontV2        | 0.1504  | 0.4607     | 0.6111    | 2.5268     | 5.6637       | 8.1905      | 13.4×   |
| Cheng2020AnchorCheckerboard   | –       | –          | –         | 0.0831     | 0.0620       | 0.1451      | –       |
| Cheng2020AttentionCheckerboard| –       | –          | –         | 0.0878     | 0.0656       | 0.1535      | –       |
| Elic2022Official (reference)  | –       | –          | –         | 0.2069     | 0.1288       | 0.3357      | –       |
| Minnen2020LRP (reference)     | –       | –          | –         | 0.0661     | 0.0996       | 0.1656      | –       |
| Minnen2020LRPCompressAI       | –       | –          | –         | 0.1773     | 0.1069       | 0.2841      | –       |

### Tecnick (100 images, 1200×1200)

| Model                         | wf\_comp | wf\_decomp | wf\_total | orig\_comp | orig\_decomp | orig\_total | Speedup |
|-------------------------------|--------:|-----------:|----------:|-----------:|-------------:|------------:|--------:|
| **MBT2018WaveFrontV3**        | **0.2478** | **0.2527** | **0.5005** | 9.2562   | 21.0453      | 30.3014     | **60.5×** |
| **Cheng2020AttentionWaveFrontV3** | **0.3004** | **0.3260** | **0.6264** | 9.3437 | 21.2190    | 30.5626     | **48.8×** |
| **InvCompressWaveFrontV3**    | **0.3536** | **0.3807** | **0.7344** | 9.4182   | 21.2080      | 30.6262     | **41.7×** |
| MBT2018WaveFrontV2            | 0.2915  | 0.9232     | 1.2148    | 9.2562     | 21.0453      | 30.3014     | 24.9×   |
| Cheng2020AttentionWaveFrontV2 | 0.2811  | 0.9202     | 1.2014    | 9.3437     | 21.2190      | 30.5626     | 25.4×   |
| InvCompressWaveFrontV2        | 0.3730  | 1.0064     | 1.3794    | 9.4182     | 21.2080      | 30.6262     | 22.2×   |
| Cheng2020AnchorCheckerboard   | –       | –          | –         | 0.2472     | 0.1887       | 0.4360      | –       |
| Cheng2020AttentionCheckerboard| –       | –          | –         | 0.2575     | 0.2002       | 0.4577      | –       |
| Elic2022Official (reference)  | –       | –          | –         | 0.4440     | 0.2843       | 0.7284      | –       |
| Minnen2020LRP (reference)     | –       | –          | –         | 0.1984     | 0.2348       | 0.4331      | –       |
| Minnen2020LRPCompressAI       | –       | –          | –         | 0.3813     | 0.2368       | 0.6181      | –       |

### CLIC 2020 Pro Valid (41 images, ~2048×1363)

| Model                         | wf\_comp | wf\_decomp | wf\_total | orig\_comp | orig\_decomp | orig\_total | Speedup |
|-------------------------------|--------:|-----------:|----------:|-----------:|-------------:|------------:|--------:|
| **MBT2018WaveFrontV3**        | **0.3432** | **0.3297** | **0.6729** | 14.9438  | 33.4093      | 48.3531     | **71.9×** |
| **Cheng2020AttentionWaveFrontV3** | **0.4177** | **0.4539** | **0.8716** | 15.5123 | 34.0732   | 49.5855     | **56.9×** |
| **InvCompressWaveFrontV3**    | **0.5046** | **0.4953** | **0.9998** | 16.5186   | 35.0467      | 51.5653     | **51.6×** |
| MBT2018WaveFrontV2            | 0.3898  | 1.1108     | 1.5006    | 14.9438    | 33.4093      | 48.3531     | 32.2×   |
| Cheng2020AttentionWaveFrontV2 | 0.3976  | 1.1152     | 1.5128    | 15.5123    | 34.0732      | 49.5855     | 32.8×   |
| InvCompressWaveFrontV2        | 0.5848  | 1.2829     | 1.8677    | 16.5186    | 35.0467      | 51.5653     | 27.6×   |
| Cheng2020AnchorCheckerboard   | –       | –          | –         | 0.3923     | 0.2925       | 0.6848      | –       |
| Cheng2020AttentionCheckerboard| –       | –          | –         | 0.4036     | 0.3085       | 0.7121      | –       |
| Elic2022Official (reference)  | –       | –          | –         | 0.6574     | 0.4091       | 1.0665      | –       |
| Minnen2020LRP (reference)     | –       | –          | –         | 0.3061     | 0.3466       | 0.6526      | –       |
| Minnen2020LRPCompressAI       | –       | –          | –         | 0.5469     | 0.3403       | 0.8871      | –       |

**Notes**:
- **V3 Models** use custom TorchRans C++ extension for ~2.4× overall speedup (3.6× faster decompress) over V2
- V3 achieves near-checkerboard speeds while maintaining better RD performance of autoregressive models
- Minnen2020LRPCompressAI is a clean reimplementation using CompressAI's modular latent codecs (42M params, random weights - speed only)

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

## � Performance Bottleneck Analysis

Profiling on 768×512 image (32×48 latent, 141 diagonals):

| Component | Time | Notes |
|-----------|------|-------|
| GPU compute (conv, entropy_params) | ~50-60ms | Already optimized with batching |
| RANS decoder calls (141×) | ~280-300ms | **Main bottleneck** |
| tolist()/torch.tensor() | ~50ms | Python-C++ conversion overhead |

The RANS decoder's Python binding overhead dominates. Each `decode_stream()` call has ~2ms overhead regardless of data size.

### TODO: C++ Extension for Further Speedup

To achieve parity with checkerboard models (~0.1-0.2s total), we need:
1. C++ extension using `torch::Tensor` directly (avoid Python tolist())
2. Batched RANS decode API that amortizes call overhead
3. Potential: Custom CUDA kernel for parallel entropy decoding

## �📚 References

- D. Minnen, J. Ballé, G. Toderici: ["Joint Autoregressive and Hierarchical Priors for Learned Image Compression"](https://arxiv.org/abs/1809.02736), NeurIPS 2018
- Z. Cheng, H. Sun, M. Takeuchi, J. Katto: ["Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"](https://arxiv.org/abs/2001.01568), CVPR 2020
- [CompressAI](https://github.com/InterDigitalInc/CompressAI): A PyTorch library for learned image compression

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
