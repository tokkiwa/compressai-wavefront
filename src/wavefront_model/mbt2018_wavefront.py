"""Wavefront-parallelized MBT2018 model (V1 diagonal implementation).

Thin wrapper that mixes in the legacy wavefront API.
"""
from compressai.models.google import JointAutoregressiveHierarchicalPriors
from .wavefront_mixin_v1 import WaveFrontMixinV1


class MBT2018WaveFront(WaveFrontMixinV1, JointAutoregressiveHierarchicalPriors):
    def __init__(self, N: int = 192, M: int = 192, **kwargs):
        super().__init__(N=N, M=M, **kwargs)
