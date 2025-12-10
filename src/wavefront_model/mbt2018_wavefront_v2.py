"""Wavefront-parallelized MBT2018 model (V2) using Mixin.

Uses multiple inheritance to combine:
    - WaveFrontMixin: Provides wavefront parallelization
    - JointAutoregressiveHierarchicalPriors: Original MBT2018 model

Reference:
    D. Minnen, J. Ballé, G. Toderici:
    "Joint Autoregressive and Hierarchical Priors for Learned Image Compression"
    https://arxiv.org/abs/1809.02736
"""

from compressai.models.google import JointAutoregressiveHierarchicalPriors
from .wavefront_mixin import WaveFrontMixin


class MBT2018WaveFrontV2(WaveFrontMixin, JointAutoregressiveHierarchicalPriors):
    """Wavefront-parallelized MBT2018 model using Mixin pattern.
    
    This class uses multiple inheritance to add wavefront parallelization
    to the original JointAutoregressiveHierarchicalPriors (MBT2018) model.
    
    Performance:
        - Compression: ~11x faster on GPU
        - Decompression: ~13x faster on GPU
    
    Args:
        N (int): Number of channels in the main transform. Default: 192.
        M (int): Number of channels in the latent space. Default: 192.
        **kwargs: Additional arguments passed to the parent class.
    
    Example:
        >>> model = MBT2018WaveFrontV2(N=192, M=192)
        >>> model.load_state_dict(load_pretrained(checkpoint))
        >>> model.eval().cuda()
        >>> 
        >>> with torch.no_grad():
        ...     out = model.compress_wavefront(x)
        ...     rec = model.decompress_wavefront(out["strings"], out["shape"])
    """

    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)
