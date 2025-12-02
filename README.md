# CompressAI Wavefront

**Wavefront-parallelized autoregressive image compression for 7x faster encoding/decoding**

This repository provides optimized implementations of autoregressive image compression models that use wavefront parallelization to achieve significant speedups on GPU.

## 🎯 Supported Models

| Model | Description | Reference |
|-------|-------------|-----------|
| **MBT2018WaveFront** | Mean-scale hyperprior with autoregressive context | [Minnen et al., 2018](https://arxiv.org/abs/1809.02736) |
| **Cheng2020WaveFront** | Attention-based model with autoregressive context | [Cheng et al., 2020](https://arxiv.org/abs/2001.01568) |

## 🚀 Performance

Benchmarked on NVIDIA RTX 3080 GPU with 768×512 Kodak images:

### MBT2018WaveFront

| Operation | Original | Wavefront | Speedup |
|-----------|----------|-----------|---------|
| Compress | 2.52s | 0.32s | **7.96x** |
| Decompress | 5.67s | 0.78s | **7.30x** |
| **Total** | 8.19s | 1.09s | **7.49x** |

### Cheng2020WaveFront

| Operation | Original | Wavefront | Speedup |
|-----------|----------|-----------|---------|
| Compress | 2.56s | 0.32s | **8.06x** |
| Decompress | 5.69s | 0.80s | **7.15x** |
| **Total** | 8.25s | 1.11s | **7.41x** |

Quality remains virtually identical for both models:
- PSNR difference: < 0.01 dB
- BPP difference: < 0.1%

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

### MBT2018WaveFront

```python
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from wavefront_model import MBT2018WaveFront
from compressai.zoo.pretrained import load_pretrained

# Set deterministic mode for reproducible results
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Load model with pre-trained weights
model = MBT2018WaveFront(N=192, M=192)
checkpoint = torch.load("mbt2018-checkpoint.pth.tar")
model.load_state_dict(load_pretrained(checkpoint))
model.eval().cuda()
model.update()  # Important: Update entropy model parameters

# Load image
img = Image.open("image.png")
x = to_tensor(img).unsqueeze(0).cuda()

# Compress (7x faster!)
with torch.no_grad():
    compressed = model.compress_wavefront(x)

# Decompress (7x faster!)
with torch.no_grad():
    reconstructed = model.decompress_wavefront(
        compressed["strings"], 
        compressed["shape"]
    )

# Save result
rec_img = to_pil_image(reconstructed["x_hat"].squeeze().cpu())
rec_img.save("reconstructed.png")
```

### Cheng2020WaveFront

```python
from wavefront_model import Cheng2020WaveFront

# Load Cheng2020 model (N varies by quality level)
model = Cheng2020WaveFront(N=128)  # N=128 for quality level 3
checkpoint = torch.load("cheng2020-checkpoint.pth.tar")
model.load_state_dict(load_pretrained(checkpoint))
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
│       ├── mbt2018_wavefront.py      # MBT2018 model
│       └── cheng2020_wavefront.py    # Cheng2020 model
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

2. **Pre-trained Weights**: This implementation uses the same architecture as the original MBT2018, so pre-trained weights from CompressAI can be used directly.

3. **GPU Recommended**: The speedup is most significant on GPU. CPU performance improvement is modest.

4. **Model Update**: Always call `model.update()` after loading weights and before inference to update entropy model parameters.

5. **Deterministic Mode**: For reproducible results, set the following before running:
   ```python
   torch.manual_seed(0)
   torch.cuda.manual_seed_all(0)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False
   ```

## 📚 References

- D. Minnen, J. Ballé, G. Toderici: ["Joint Autoregressive and Hierarchical Priors for Learned Image Compression"](https://arxiv.org/abs/1809.02736), NeurIPS 2018
- Z. Cheng, H. Sun, M. Takeuchi, J. Katto: ["Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"](https://arxiv.org/abs/2001.01568), CVPR 2020
- [CompressAI](https://github.com/InterDigitalInc/CompressAI): A PyTorch library for learned image compression

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
