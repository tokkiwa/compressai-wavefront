"""Wavefront-parallelized MBT2018 (Joint Autoregressive) models.

This module provides wavefront-parallelized versions of the MBT2018 model:
    - MBT2018WaveFrontV1: Legacy diagonal implementation
    - MBT2018WaveFrontV2: Optimized mixin-based implementation
    - MBT2018WaveFrontV3: TorchRans C++ extension for fastest entropy coding

Reference:
    D. Minnen, J. Ballé, G. Toderici:
    "Joint Autoregressive and Hierarchical Priors for Learned Image Compression"
    https://arxiv.org/abs/1809.02736

Usage:
    >>> model = MBT2018WaveFrontV3(N=192, M=320)  # Recommended
    >>> model.load_state_dict(checkpoint)
    >>> model.eval().cuda()
    >>> 
    >>> with torch.no_grad():
    ...     out = model.compress_wavefront(x)
    ...     rec = model.decompress_wavefront(out["strings"], out["shape"])
"""

from compressai.models.google import JointAutoregressiveHierarchicalPriors

from .wavefront_mixin_v1 import WaveFrontMixinV1
from .wavefront_mixin_v2 import WaveFrontMixinV2
from .wavefront_mixin_v3 import WaveFrontMixinV3


class MBT2018WaveFrontV1(WaveFrontMixinV1, JointAutoregressiveHierarchicalPriors):
    """MBT2018 with V1 wavefront parallelization (legacy diagonal implementation).
    
    This is the original implementation kept for backward compatibility.
    Consider using V2 or V3 for better performance.
    """

    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)


class MBT2018WaveFrontV2(WaveFrontMixinV2, JointAutoregressiveHierarchicalPriors):
    """MBT2018 with V2 wavefront parallelization (optimized mixin).
    
    Performance (vs original):
        - Kodak: ~15× faster (0.55s vs 8.2s)
        - Tecnick: ~25× faster (1.2s vs 30s)
        - CLIC: ~32× faster (1.5s vs 48s)
    """

    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)


class MBT2018WaveFrontV3(WaveFrontMixinV3, JointAutoregressiveHierarchicalPriors):
    """MBT2018 with V3 wavefront parallelization (TorchRans C++ extension).
    
    Uses custom TorchRans C++ extension for ~2.4× faster than V2.
    
    Performance (vs original):
        - Kodak: ~36× faster (0.23s vs 8.2s)
        - Tecnick: ~60× faster (0.50s vs 30s)
        - CLIC: ~72× faster (0.67s vs 48s)
    """

    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)


# Backward compatibility alias
MBT2018WaveFront = MBT2018WaveFrontV1
