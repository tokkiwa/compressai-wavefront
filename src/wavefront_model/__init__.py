"""CompressAI Wavefront Optimization Module

This module provides wavefront-parallelized implementations of
autoregressive image compression models for faster encoding/decoding.
"""

from .wavefront_mixin import WaveFrontMixin
from .mbt2018_wavefront import MBT2018WaveFront
from .cheng2020_wavefront import Cheng2020WaveFront
from .mbt2018_wavefront_v2 import MBT2018WaveFrontV2
from .cheng2020_wavefront_v2 import Cheng2020AttentionWaveFrontV2, Cheng2020AnchorWaveFrontV2
from .wavefront_mixin_v3 import WaveFrontMixinV3
from .mbt2018_wavefront_v3 import MBT2018WaveFrontV3

__all__ = [
    "WaveFrontMixin",
    "MBT2018WaveFront",
    "Cheng2020WaveFront",
    "MBT2018WaveFrontV2",
    "Cheng2020AttentionWaveFrontV2",
    "Cheng2020AnchorWaveFrontV2",
    "WaveFrontMixinV3",
    "MBT2018WaveFrontV3",
]
__version__ = "0.2.0"
