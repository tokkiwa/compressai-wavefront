"""CompressAI Wavefront Optimization Module

This module provides wavefront-parallelized implementations of
autoregressive image compression models for faster encoding/decoding.

Available models:
    MBT2018WaveFrontV1, V2, V3 - Joint Autoregressive model variants
    Cheng2020AttentionWaveFrontV1, V2, V3 - Cheng2020 Attention model variants
    Cheng2020AnchorWaveFrontV2 - Cheng2020 Anchor variant
    InvCompressWaveFrontV2, V3 - InvCompress model variants
    Cheng2020AttentionTorchRans - Serial AR + TorchRans for faster decompress

Recommended: Use V3 models for best performance (requires TorchRans C++ extension).
"""

from .wavefront_mixin_v1 import WaveFrontMixinV1
from .wavefront_mixin_v2 import WaveFrontMixinV2
from .wavefront_mixin_v3 import WaveFrontMixinV3
from .wavefront_mixin_v4 import WaveFrontMixinV4

from .mbt2018_wavefront import (
    MBT2018WaveFront,
    MBT2018WaveFrontV1,
    MBT2018WaveFrontV2,
    MBT2018WaveFrontV3,
)

from .cheng2020_wavefront import (
    Cheng2020WaveFront,
    Cheng2020AttentionWaveFrontV1,
    Cheng2020AttentionWaveFrontV2,
    Cheng2020AttentionWaveFrontV3,
    Cheng2020AnchorWaveFrontV2,
)

from .cheng2020_torch_ans import (
    Cheng2020AttentionTorchRans,
    Cheng2020AnchorCheckerboardTorchRans,
    GaussianConditionalTorchRans,
)

from .invcompress_wavefront import (
    InvCompressWaveFront,
    InvCompressWaveFrontV2,
    InvCompressWaveFrontV3,
)

__all__ = [
    # Mixins
    "WaveFrontMixinV1",
    "WaveFrontMixinV2",
    "WaveFrontMixinV3",
    "WaveFrontMixinV4",
    # MBT2018
    "MBT2018WaveFront",
    "MBT2018WaveFrontV1",
    "MBT2018WaveFrontV2",
    "MBT2018WaveFrontV3",
    # Cheng2020
    "Cheng2020WaveFront",
    "Cheng2020AttentionWaveFrontV1",
    "Cheng2020AttentionWaveFrontV2",
    "Cheng2020AttentionWaveFrontV3",
    "Cheng2020AnchorWaveFrontV2",
    # Cheng2020 TorchRans (non-wavefront, just faster RANS)
    "Cheng2020AttentionTorchRans",
    "Cheng2020AnchorCheckerboardTorchRans",
    "GaussianConditionalTorchRans",
    # InvCompress
    "InvCompressWaveFront",
    "InvCompressWaveFrontV2",
    "InvCompressWaveFrontV3",
]

__version__ = "0.2.0"
