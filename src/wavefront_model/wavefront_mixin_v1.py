"""Wavefront parallelization mixin (V1, legacy diagonal implementation).

This reuses the original wavefront logic implemented in the legacy
MBT2018WaveFront/Cheng2020WaveFront classes by delegating to their methods.
It keeps behavior identical while allowing models to share the same mixin.
"""

from .archive_mbt2018_wavefront_v1 import MBT2018WaveFront as _LegacyWFV1


class WaveFrontMixinV1:
    """Mixin that forwards wavefront methods to the legacy implementation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._diag_cache = {}
        self._flat_indices_cache = {}
        self._cdf_cache = {}

    # Diagonal helpers
    def _get_diag_indices(self, *args, **kwargs):
        return _LegacyWFV1._get_diag_indices(self, *args, **kwargs)

    def _get_flat_update_indices(self, *args, **kwargs):
        return _LegacyWFV1._get_flat_update_indices(self, *args, **kwargs)

    def _get_cdf_tensors(self, *args, **kwargs):
        return _LegacyWFV1._get_cdf_tensors(self, *args, **kwargs)

    # Public API
    def compress_wavefront(self, *args, **kwargs):
        return _LegacyWFV1.compress_wavefront(self, *args, **kwargs)

    def decompress_wavefront(self, *args, **kwargs):
        return _LegacyWFV1.decompress_wavefront(self, *args, **kwargs)

    # Internal AR routines
    def _compress_ar_wavefront(self, *args, **kwargs):
        return _LegacyWFV1._compress_ar_wavefront(self, *args, **kwargs)

    def _decompress_ar_wavefront(self, *args, **kwargs):
        return _LegacyWFV1._decompress_ar_wavefront(self, *args, **kwargs)

    def _compress_ar_sequential(self, *args, **kwargs):
        return _LegacyWFV1._compress_ar_sequential(self, *args, **kwargs)

    def _decompress_ar_sequential(self, *args, **kwargs):
        return _LegacyWFV1._decompress_ar_sequential(self, *args, **kwargs)
