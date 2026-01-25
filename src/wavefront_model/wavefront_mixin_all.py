"""Unified Wavefront mixin that dispatches to V1/V2/V3 implementations.

wf_methods:
  - "loop"      -> V1 legacy diagonal loop
  - "batched"   -> V2 unfold-based batching
  - "selective" -> V3 selective batching (TorchRans optional)
"""

from __future__ import annotations

from typing import Any, Dict

from . import wavefront_mixin_v3 as _v3mod
from .wavefront_mixin_v1 import WaveFrontMixinV1
from .wavefront_mixin_v2 import WaveFrontMixinV2
from .wavefront_mixin_v3 import WaveFrontMixinV3


class WaveFrontMixinAll(WaveFrontMixinV1, WaveFrontMixinV2, WaveFrontMixinV3):
    """Dispatchable wavefront mixin controlled by kwargs.

    Args:
        wf_methods: {"loop", "batched", "selective"}
        torchrans: bool, only meaningful for "selective" (V3). If False and
            torch_ans is available, force the non-TorchRans code path.
    """

    def __init__(self, *args, wf_methods: str = "selective", torchrans: bool = True, **kwargs):
        self.wf_methods = wf_methods
        self.torchrans = bool(torchrans)
        super().__init__(*args, **kwargs)

    def _dispatch(self) -> str:
        method = self.wf_methods
        if method not in {"loop", "batched", "selective"}:
            raise ValueError(f"wf_methods must be one of {{'loop','batched','selective'}}, got {method!r}")
        return method

    def _call_v3(self, fn, *args, **kwargs):
        if self.torchrans or not _v3mod.HAS_TORCH_ANS:
            return fn(self, *args, **kwargs)
        # Force non-TorchRans path when available.
        prev = _v3mod.HAS_TORCH_ANS
        _v3mod.HAS_TORCH_ANS = False
        try:
            return fn(self, *args, **kwargs)
        finally:
            _v3mod.HAS_TORCH_ANS = prev

    # Public API
    def compress_wavefront(self, *args, **kwargs):
        method = self._dispatch()
        if method == "loop":
            return WaveFrontMixinV1.compress_wavefront(self, *args, **kwargs)
        if method == "batched":
            return WaveFrontMixinV2.compress_wavefront(self, *args, **kwargs)
        return self._call_v3(WaveFrontMixinV3.compress_wavefront, *args, **kwargs)

    def decompress_wavefront(self, *args, **kwargs):
        method = self._dispatch()
        if method == "loop":
            return WaveFrontMixinV1.decompress_wavefront(self, *args, **kwargs)
        if method == "batched":
            return WaveFrontMixinV2.decompress_wavefront(self, *args, **kwargs)
        return self._call_v3(WaveFrontMixinV3.decompress_wavefront, *args, **kwargs)

