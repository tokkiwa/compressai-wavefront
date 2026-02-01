# CompressAI Wavefront

**Wavefront-parallelized autoregressive image compression for 10-17x faster encoding/decoding**

This repository provides optimized implementations of autoregressive image compression models that use wavefront parallelization to achieve significant speedups on GPU.

## 📦 Installation

### Requirements
- Python >= 3.8
- PyTorch >= 1.9
- CompressAI >= 1.1

### Install from source

```bash
git clone *this repo url*
cd compressai-wavefront
pip install -e .
```

## 📊 Usage

You can import Cheng2020/MBT2018/InvCompress with wavefront enabled;


```
from compressai-wavefront.wavefront_model import Cheng2020AttentionWaveFrontAll, MBT2018WaveFrontAll, InvCompressWaveFrontAll

model_cheng = Cheng2020AttentionWaveFrontAll(wf_methods = "selective", torch_ans = True)
model_mbt = MBT2018WaveFrontAll(wf_methods = "selective", torch_ans = True)
model_inv = InvCompressWaveFrontAll(wf_methods = "selective", torch_ans = True)

# three options are available: "loop", "batched" and "selective"
# torch_ans corresponds to "tensorized rans" in paper. 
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

5. **Deterministic Mode**: For reproducible results on GPU, enable deterministic mode:
   ```python
   torch.use_deterministic_algorithms(True)
   torch.backends.cudnn.deterministic = True
   ```
## 📄 License

MIT License - see [LICENSE](LICENSE) for details.