"""Wavefront-parallelized Cheng2020Attention model (V2) using Mixin.

Uses multiple inheritance to combine:
    - WaveFrontMixin: Provides wavefront parallelization
    - Cheng2020Attention: Original Cheng2020 model with attention

Reference:
    Z. Cheng, H. Sun, M. Takeuchi, J. Katto:
    "Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules"
    https://arxiv.org/abs/2001.01568
"""

from compressai.models.waseda import Cheng2020Attention
from .wavefront_mixin import WaveFrontMixin


class Cheng2020WaveFrontV2(WaveFrontMixin, Cheng2020Attention):
    """Wavefront-parallelized Cheng2020Attention model using Mixin pattern.
    
    This class uses multiple inheritance to add wavefront parallelization
    to the original Cheng2020Attention model.
    
    Performance:
        - Compression: ~6x faster on GPU
        - Decompression: ~14x faster on GPU
    
    Args:
        N (int): Number of channels. Default: 192.
        **kwargs: Additional arguments passed to the parent class.
    
    Example:
        >>> model = Cheng2020WaveFrontV2(N=192)
        >>> model.load_state_dict(load_pretrained(checkpoint))
        >>> model.eval().cuda()
        >>> 
        >>> with torch.no_grad():
        ...     out = model.compress_wavefront(x)
        ...     rec = model.decompress_wavefront(out["strings"], out["shape"])
    """

    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
