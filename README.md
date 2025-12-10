# CompressAI Wavefront

**Wavefront-parallelized autoregressive image compression for 10-17x faster encoding/decoding**

This repository provides optimized implementations of autoregressive image compression models that use wavefront parallelization to achieve significant speedups on GPU.

## 🎯 Supported Models

| Model | Description | Reference |
|-------|-------------|-----------|
| **MBT2018WaveFrontV2** | Mean-scale hyperprior with autoregressive context | [Minnen et al., 2018](https://arxiv.org/abs/1809.02736) |
| **Cheng2020WaveFrontV2** | Attention-based model with autoregressive context | [Cheng et al., 2020](https://arxiv.org/abs/2001.01568) |

## 🚀 Performance

Benchmarked on NVIDIA A100 GPU with 768×512 Kodak images using all pre-trained quality levels:

### MBT2018WaveFrontV2

| Quality | Compress Speedup | Decompress Speedup | PSNR | BPP |
|---------|------------------|-------------------|------|-----|
| 1 | 9.7x | 13.7x | 28.62 dB | 0.0892 |
| 2 | 18.8x | 13.4x | 29.99 dB | 0.1600 |
| 3 | 18.8x | 13.3x | 31.66 dB | 0.2584 |
| 4 | 18.9x | 13.4x | 33.31 dB | 0.4026 |
| 5 | 14.5x | 12.9x | 35.26 dB | 0.6070 |
| 6 | 16.8x | 13.0x | 37.19 dB | 0.8569 |
| 7 | 17.2x | 13.1x | 39.29 dB | 1.1685 |
| 8 | 17.4x | 12.9x | 41.14 dB | 1.5485 |
| **Average** | **16.5x** | **13.2x** | - | - |

### Cheng2020WaveFrontV2

| Quality | Compress Speedup | Decompress Speedup | PSNR | BPP |
|---------|------------------|-------------------|------|-----|
| 1 | 16.0x | 13.6x | 28.77 dB | 0.0900 |
| 2 | 18.2x | 13.3x | 29.97 dB | 0.1433 |
| 3 | 19.0x | 13.5x | 31.55 dB | 0.2388 |
| 4 | 15.9x | 12.8x | 33.51 dB | 0.3961 |
| 5 | 16.5x | 12.9x | 35.16 dB | 0.5705 |
| 6 | 16.4x | 12.9x | 36.88 dB | 0.7868 |
| **Average** | **17.0x** | **13.2x** | - | - |

### Key Optimizations (V2)

- **torch.searchsorted()**: 18x faster `build_indexes` compared to original loop-based implementation
- **F.unfold()**: Efficient batch crop extraction for diagonal processing
- **scatter_()**: Fast in-place updates for y_hat tensor
- **Diagonal batching**: Process all pixels on same diagonal in parallel

Quality is identical to original implementation (same compressed bitstream when using same processing order).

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

## 🎯 Quick Start

### MBT2018WaveFrontV2

```python
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from wavefront_model import MBT2018WaveFrontV2
from compressai.zoo import mbt2018

# Enable deterministic mode for reproducible results
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True

# Load model with pre-trained weights from CompressAI zoo
base_model = mbt2018(quality=3, pretrained=True)
model = MBT2018WaveFrontV2(N=base_model.N, M=base_model.M)
model.load_state_dict(base_model.state_dict())
model.eval().cuda()
model.update()  # Important: Update entropy model parameters

# Load image
img = Image.open("image.png")
x = to_tensor(img).unsqueeze(0).cuda()

# Compress (16x faster!)
with torch.no_grad():
    compressed = model.compress_wavefront(x)

# Decompress (13x faster!)
with torch.no_grad():
    reconstructed = model.decompress_wavefront(
        compressed["strings"], 
        compressed["shape"]
    )

# Save result
rec_img = to_pil_image(reconstructed["x_hat"].squeeze().cpu().clamp(0, 1))
rec_img.save("reconstructed.png")
```

### Cheng2020WaveFrontV2

```python
from wavefront_model import Cheng2020WaveFrontV2
from compressai.zoo import cheng2020_attn

# Load Cheng2020 model
base_model = cheng2020_attn(quality=3, pretrained=True)
model = Cheng2020WaveFrontV2(N=base_model.N)
model.load_state_dict(base_model.state_dict())
model.eval().cuda()
model.update()

# Same compress/decompress API as MBT2018
with torch.no_grad():
    compressed = model.compress_wavefront(x)
    reconstructed = model.decompress_wavefront(compressed["strings"], compressed["shape"])
```

## 📁 Repository Structure

```
compressai-wavefront/
├── src/
│   └── wavefront_model/
│       ├── __init__.py
│       ├── wavefront_mixin.py        # V2 Mixin with optimizations
│       ├── mbt2018_wavefront.py      # MBT2018 model (V1)
│       ├── mbt2018_wavefront_v2.py   # MBT2018 model (V2, recommended)
│       ├── cheng2020_wavefront.py    # Cheng2020 model (V1)
│       └── cheng2020_wavefront_v2.py # Cheng2020 model (V2, recommended)
├── tests/
│   ├── test_mbt2018_wavefront.py     # MBT2018 tests
│   └── test_cheng2020_wavefront.py   # Cheng2020 tests
├── scripts/
│   └── benchmark.py                  # Benchmarking script
├── examples/
│   └── basic_usage.py                # Usage example
├── README.md
├── setup.py
├── requirements.txt
└── LICENSE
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
