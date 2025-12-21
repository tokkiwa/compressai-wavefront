"""Wavefront-parallelized Cheng2020Attention model (V3) using Mixin.

Uses multiple inheritance to combine:
    - WaveFrontMixinV3: Provides wavefront parallelization with TorchRans C++ extension
    - Cheng2020Attention: Original Cheng2020 model with attention

V3 improvements over V2:
    - Uses custom TorchRans C++ extension for ~3.6× faster entropy coding
    - Avoids Python call overhead on RANS encoder/decoder

Reference:
    Z. Cheng, H. Sun, M. Takeuchi, J. Katto:
    "Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"
    https://arxiv.org/abs/2001.01568
"""

from compressai.models.waseda import Cheng2020Attention
from .wavefront_mixin_v3 import WaveFrontMixinV3


class Cheng2020AttentionWaveFrontV3(WaveFrontMixinV3, Cheng2020Attention):
    """Wavefront-parallelized Cheng2020Attention model with V3 TorchRans extension.
    
    Performance (Kodak avg):
        - V2: ~623ms total
        - V3: ~250ms total (2.5× faster)
    
    Args:
        N (int): Number of channels. Default: 192.
        **kwargs: Additional arguments passed to the parent class.
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
