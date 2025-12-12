import torch.nn as nn

from compressai.models.sensetime import Cheng2020AnchorCheckerboard
from compressai.layers import (
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)


class Cheng2020AttentionCheckerboard(Cheng2020AnchorCheckerboard):
    """Attention variant of Cheng2020 with checkerboard context.

    Built by inheriting `Cheng2020AnchorCheckerboard` and replacing the
    encoder/decoder transforms to include `AttentionBlock` instances so
    the network mirrors the attention variant while retaining the
    checkerboard latent codec.
    """

    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)

        # Encoder (g_a) with attention inserted
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            conv3x3(N, N, stride=2),
            AttentionBlock(N),
        )

        # Decoder (g_s) with attention inserted
        self.g_s = nn.Sequential(
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
