import torch.nn as nn

from .wavefront_mixin import WaveFrontMixin
from .invcompress import InvCompress


class _FuncModule(nn.Module):
    """Wraps a plain function so it can live in nn.Module slots."""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

class InvCompressWaveFront(WaveFrontMixin, InvCompress):
    """
    InvCompress に Wavefront 並列化処理を追加したクラス。
    """
    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        
        # InvCompress は g_a / g_s を None に設定しているため、
        # WaveFrontMixin が使用できるように nn.Module でラップしてマッピングする
        self.g_a = _FuncModule(self.g_a_func)
        self.g_s = _FuncModule(self.g_s_func)
