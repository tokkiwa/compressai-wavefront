"""Wavefront-parallelized Cheng2020Attention model (V1 diagonal implementation).

Thin wrapper that mixes in the legacy wavefront API.
"""
from compressai.models.waseda import Cheng2020Attention
from .wavefront_mixin_v1 import WaveFrontMixinV1


class Cheng2020WaveFront(WaveFrontMixinV1, Cheng2020Attention):
    def __init__(self, N: int = 192, **kwargs):
        super().__init__(N=N, **kwargs)
