"""MBT2018 with Wavefront Parallelization V3."""

from compressai.models import JointAutoregressiveHierarchicalPriors
from .wavefront_mixin_v3 import WaveFrontMixinV3


class MBT2018WaveFrontV3(WaveFrontMixinV3, JointAutoregressiveHierarchicalPriors):
    """MBT2018 model with V3 wavefront parallelization.
    
    Improvements over V2:
    - Batched diagonal processing to reduce RANS decoder calls
    - Optimized patch gathering
    """
    pass
