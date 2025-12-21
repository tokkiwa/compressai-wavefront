"""Wavefront-parallelized Cheng2020 models.

This module provides wavefront-parallelized versions of the Cheng2020 models:
    - Cheng2020AttentionWaveFrontV1: Legacy diagonal implementation (Attention)
    - Cheng2020AttentionWaveFrontV2: Optimized mixin-based implementation
    - Cheng2020AttentionWaveFrontV3: TorchRans C++ extension for fastest entropy coding
    - Cheng2020AnchorWaveFrontV2: Anchor variant with V2 mixin

Reference:
    Z. Cheng, H. Sun, M. Takeuchi, J. Katto:
    "Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"
    https://arxiv.org/abs/2001.01568

Usage:
    >>> model = Cheng2020AttentionWaveFrontV3(N=192)  # Recommended
    >>> model.load_state_dict(checkpoint)
    >>> model.eval().cuda()
    >>> 
    >>> with torch.no_grad():
    ...     out = model.compress_wavefront(x)
    ...     rec = model.decompress_wavefront(out["strings"], out["shape"])
"""

from compressai.models.waseda import Cheng2020Attention, Cheng2020Anchor

from .wavefront_mixin_v1 import WaveFrontMixinV1
from .wavefront_mixin_v2 import WaveFrontMixinV2
from .wavefront_mixin_v3 import WaveFrontMixinV3


class Cheng2020AttentionWaveFrontV1(WaveFrontMixinV1, Cheng2020Attention):
    """Cheng2020Attention with V1 wavefront parallelization (legacy).
    
    This is the original implementation kept for backward compatibility.
    Consider using V2 or V3 for better performance.
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)


class Cheng2020AttentionWaveFrontV2(WaveFrontMixinV2, Cheng2020Attention):
    """Cheng2020Attention with V2 wavefront parallelization (optimized mixin).
    
    Performance (vs original):
        - Kodak: ~14× faster (0.62s vs 8.7s)
        - Tecnick: ~25× faster (1.2s vs 30s)
        - CLIC: ~33× faster (1.5s vs 50s)
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)


class Cheng2020AttentionWaveFrontV3(WaveFrontMixinV3, Cheng2020Attention):
    """Cheng2020Attention with V3 wavefront parallelization (TorchRans C++ extension).
    
    Uses custom TorchRans C++ extension for ~2.3× faster than V2.
    
    Performance (vs original):
        - Kodak: ~33× faster (0.27s vs 8.7s)
        - Tecnick: ~49× faster (0.63s vs 30s)
        - CLIC: ~57× faster (0.87s vs 50s)
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)


class Cheng2020AnchorWaveFrontV2(WaveFrontMixinV2, Cheng2020Anchor):
    """Cheng2020Anchor with V2 wavefront parallelization.
    
    Uses anchor encoder variant for comparison with attention variant.
    """

    def __init__(self, N: int = 128, **kwargs):
        super().__init__(N=N, **kwargs)


# Backward compatibility aliases
Cheng2020WaveFront = Cheng2020AttentionWaveFrontV1
