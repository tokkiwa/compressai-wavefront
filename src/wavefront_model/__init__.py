"""CompressAI Wavefront Optimization Module

This module provides wavefront-parallelized implementations of
autoregressive image compression models for faster encoding/decoding.
"""

from .mbt2018_wavefront import MBT2018WaveFront
from .cheng2020_wavefront import Cheng2020WaveFront

__all__ = ["MBT2018WaveFront", "Cheng2020WaveFront"]
__version__ = "0.1.0"
