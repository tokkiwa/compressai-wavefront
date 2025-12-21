"""Minnen2020 Channel-wise Autoregressive Model using CompressAI latent codecs.

This implementation uses CompressAI's ChannelGroupsLatentCodec and HyperpriorLatentCodec
to match the structure of Elic2022Official and Cheng2020AnchorCheckerboard.

Reference:
    D. Minnen, S. Singh: "Channel-wise Autoregressive Entropy Models for
    Learned Image Compression", ICIP 2020.
    https://arxiv.org/abs/2007.08739
"""

import torch
import torch.nn as nn
from itertools import accumulate
from typing import Any, Dict, List, Mapping, Tuple

from compressai.layers import GDN
from compressai.models.utils import conv, deconv
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models.base import SimpleVAECompressionModel
from compressai.latent_codecs import (
    ChannelGroupsLatentCodec,
    GaussianConditionalLatentCodec,
    HyperpriorLatentCodec,
    HyperLatentCodec,
)


class ChannelGroupsLatentCodecFixed(ChannelGroupsLatentCodec):
    """Fixed version of ChannelGroupsLatentCodec for GaussianConditionalLatentCodec.
    
    Fixes:
    1. decompress: Original assumes shape is (C, H, W) but GaussianConditionalLatentCodec
       returns (H, W).
    2. _get_ctx_params: Pass (side_params + previous y_hat) to channel_context.
    """
    
    def _get_ctx_params(
        self, k: int, side_params, y_hat_: List
    ):
        if k == 0:
            # First slice: only side_params (from h_s)
            ctx_input = side_params
        else:
            # Later slices: concatenate (side_params, previous y_hat)
            prev_y_hat = self.merge_y(*y_hat_[:k])
            ctx_input = torch.cat([side_params, prev_y_hat], dim=1)
        
        # Pass through channel_context network
        return self.channel_context[f"y{k}"](ctx_input)
    
    def decompress(
        self,
        strings: List[List[bytes]],
        shape: List[Tuple[int, ...]],
        side_params,
        **kwargs,
    ) -> Dict[str, Any]:
        n = len(strings[0])
        strings_per_group = len(strings) // len(self.groups)
        
        # shape is a list of (H, W) tuples for each group
        h, w = shape[0]
        total_channels = sum(self.groups)
        y_hat = torch.zeros((n, total_channels, h, w), device=side_params.device)
        y_hat_ = y_hat.split(self.groups, dim=1)
        y_out_ = [{}] * len(self.groups)
        
        for k in range(len(self.groups)):
            params = self._get_ctx_params(k, side_params, y_hat_)
            y_out_[k] = self.latent_codec[f"y{k}"].decompress(
                strings[strings_per_group * k : strings_per_group * (k + 1)],
                shape[k],
                params,
            )
            y_hat_[k][:] = y_out_[k]["y_hat"]
        
        return {"y_hat": y_hat}


class ChannelGroupsLatentCodecLRP(ChannelGroupsLatentCodec):
    """ChannelGroupsLatentCodec with Latent Residual Prediction (LRP).
    
    LRP predicts the quantization residual r = y - Q[y] based on hyperprior
    and previously decoded slices. The predicted residual is added to the
    quantized latents slice-by-slice.
    
    Architecture per slice:
    - scale_ep[k]: (hyper_scale + y_hat_0..k-1) -> 224 -> 128 -> 32
    - mean_ep[k]: (hyper_mean + y_hat_0..k-1) -> 224 -> 128 -> 32
    - lrp[k]: (hyper_mean + y_hat_0..k) -> 224 -> 128 -> 32
    """
    
    scale_ep: Mapping[str, nn.Module]
    mean_ep: Mapping[str, nn.Module]
    lrp: Mapping[str, nn.Module]
    
    def __init__(
        self,
        latent_codec: Mapping[str, "LatentCodec"],
        scale_ep: Mapping[str, nn.Module],
        mean_ep: Mapping[str, nn.Module],
        lrp: Mapping[str, nn.Module],
        *,
        groups: List[int],
        **kwargs,
    ):
        # channel_context is not used in LRP version
        super().__init__(
            latent_codec=latent_codec,
            channel_context={},
            groups=groups,
            **kwargs,
        )
        self.scale_ep = nn.ModuleDict(scale_ep)
        self.mean_ep = nn.ModuleDict(mean_ep)
        self.lrp = nn.ModuleDict(lrp)
    
    def forward(self, y, side_params):
        # side_params = (hyper_scale, hyper_mean) concatenated
        hyper_scale, hyper_mean = side_params.chunk(2, dim=1)
        
        y_ = torch.split(y, self.groups, dim=1)
        y_out_ = [{}] * len(self.groups)
        y_hat_ = [torch.Tensor()] * len(self.groups)
        y_likelihoods_ = [torch.Tensor()] * len(self.groups)
        
        y_hat_cumul = torch.Tensor().to(y.device)
        
        for k in range(len(self.groups)):
            # Predict scales and means
            if k == 0:
                scales = self.scale_ep[f"y{k}"](hyper_scale)
                means = self.mean_ep[f"y{k}"](hyper_mean)
            else:
                scales = self.scale_ep[f"y{k}"](torch.cat([hyper_scale, y_hat_cumul], dim=1))
                means = self.mean_ep[f"y{k}"](torch.cat([hyper_mean, y_hat_cumul], dim=1))
            
            # Encode slice with Gaussian conditional
            params = torch.cat([scales, means], dim=1)
            y_out_[k] = self.latent_codec[f"y{k}"](y_[k], params)
            y_hat_slice = y_out_[k]["y_hat"]
            
            # LRP: predict residual and add to y_hat
            lrp_input = torch.cat([hyper_mean, y_hat_cumul, y_hat_slice], dim=1)
            lrp_pred = self.lrp[f"y{k}"](lrp_input)
            y_hat_slice_corrected = y_hat_slice + lrp_pred
            
            y_hat_[k] = y_hat_slice_corrected
            y_likelihoods_[k] = y_out_[k]["likelihoods"]["y"]
            y_hat_cumul = torch.cat([y_hat_cumul, y_hat_slice_corrected], dim=1)
        
        y_hat = torch.cat(y_hat_, dim=1)
        y_likelihoods = torch.cat(y_likelihoods_, dim=1)
        
        return {
            "likelihoods": {"y": y_likelihoods},
            "y_hat": y_hat,
        }
    
    def compress(self, y, side_params):
        hyper_scale, hyper_mean = side_params.chunk(2, dim=1)
        
        y_ = torch.split(y, self.groups, dim=1)
        y_out_ = [{}] * len(self.groups)
        y_hat_cumul = torch.Tensor().to(y.device)
        
        for k in range(len(self.groups)):
            # Predict scales and means
            if k == 0:
                scales = self.scale_ep[f"y{k}"](hyper_scale)
                means = self.mean_ep[f"y{k}"](hyper_mean)
            else:
                scales = self.scale_ep[f"y{k}"](torch.cat([hyper_scale, y_hat_cumul], dim=1))
                means = self.mean_ep[f"y{k}"](torch.cat([hyper_mean, y_hat_cumul], dim=1))
            
            params = torch.cat([scales, means], dim=1)
            y_out_[k] = self.latent_codec[f"y{k}"].compress(y_[k], params)
            y_hat_slice = y_out_[k]["y_hat"]
            
            # LRP
            lrp_input = torch.cat([hyper_mean, y_hat_cumul, y_hat_slice], dim=1)
            lrp_pred = self.lrp[f"y{k}"](lrp_input)
            y_hat_slice_corrected = y_hat_slice + lrp_pred
            
            y_hat_cumul = torch.cat([y_hat_cumul, y_hat_slice_corrected], dim=1)
        
        y_strings_groups = [y_out["strings"] for y_out in y_out_]
        
        return {
            "strings": [s for ss in y_strings_groups for s in ss],
            "shape": [y_out["shape"] for y_out in y_out_],
            "y_hat": y_hat_cumul,
        }
    
    def decompress(self, strings, shape, side_params, **kwargs):
        hyper_scale, hyper_mean = side_params.chunk(2, dim=1)
        
        n = len(strings[0])
        strings_per_group = len(strings) // len(self.groups)
        
        h, w = shape[0]
        y_hat_cumul = torch.Tensor().to(side_params.device)
        y_hat_slices = []
        
        for k in range(len(self.groups)):
            # Predict scales and means
            if k == 0:
                scales = self.scale_ep[f"y{k}"](hyper_scale)
                means = self.mean_ep[f"y{k}"](hyper_mean)
            else:
                scales = self.scale_ep[f"y{k}"](torch.cat([hyper_scale, y_hat_cumul], dim=1))
                means = self.mean_ep[f"y{k}"](torch.cat([hyper_mean, y_hat_cumul], dim=1))
            
            params = torch.cat([scales, means], dim=1)
            y_out = self.latent_codec[f"y{k}"].decompress(
                strings[strings_per_group * k : strings_per_group * (k + 1)],
                shape[k],
                params,
            )
            y_hat_slice = y_out["y_hat"]
            
            # LRP
            lrp_input = torch.cat([hyper_mean, y_hat_cumul, y_hat_slice], dim=1)
            lrp_pred = self.lrp[f"y{k}"](lrp_input)
            y_hat_slice_corrected = y_hat_slice + lrp_pred
            
            y_hat_slices.append(y_hat_slice_corrected)
            y_hat_cumul = torch.cat([y_hat_cumul, y_hat_slice_corrected], dim=1)
        
        return {"y_hat": y_hat_cumul}


class Minnen2020CompressAI(SimpleVAECompressionModel):
    """Channel-wise Autoregressive Model using CompressAI latent codecs.
    
    This is a reimplementation of Minnen2020 using CompressAI's modular
    latent codec architecture (ChannelGroupsLatentCodec, HyperpriorLatentCodec).
    
    The channel_context follows the paper:
        conv3x3,c224,s1 -> relu -> conv3x3,c128,s1 -> relu -> conv3x3,c64,s1
    
    Note: This version does NOT include LRP (Latent Residual Prediction).
    
    Args:
        N (int): Number of channels for hyperprior. Default: 192.
        M (int): Number of channels for latent. Default: 320.
        num_slices (int): Number of channel slices. Default: 10.
    """
    
    def __init__(self, N=192, M=320, num_slices=10, **kwargs):
        super().__init__(**kwargs)
        
        self.N = N
        self.M = M
        self.num_slices = num_slices
        self.slice_size = M // num_slices
        
        assert M % num_slices == 0, f"M={M} must be divisible by num_slices={num_slices}"
        
        # Groups for channel-wise autoregressive
        self.groups = [self.slice_size] * num_slices
        
        # Encoder (g_a)
        self.g_a = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2),
        )
        
        # Decoder (g_s)
        self.g_s = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2),
        )
        
        # Hyperprior analysis (h_a)
        h_a = nn.Sequential(
            conv(M, M, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
            conv(M, (N + M) // 2, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            conv((N + M) // 2, N, stride=2, kernel_size=5),
        )
        
        # Hyperprior synthesis (h_s)
        # Output M channels (shared across all slices as context)
        h_s = nn.Sequential(
            deconv(N, N, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            deconv(N, (M + N) // 2, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            conv((M + N) // 2, M, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
        )
        
        # Channel context for each slice (論文通り: hyper_params + y_hat)
        # Input: hyper_params (M) + previous y_hat slices (k * slice_size)
        # Output: 2 * slice_size (scales + means)
        # Architecture: conv3x3,c224 -> relu -> conv3x3,c128 -> relu -> conv3x3,c64
        channel_context = {}
        for k in range(num_slices):
            in_ch = M + k * self.slice_size  # hyper_params + previous y_hat
            out_ch = self.slice_size * 2  # scales (32) + means (32)
            
            channel_context[f"y{k}"] = nn.Sequential(
                conv(in_ch, 224, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(224, 128, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(128, out_ch, stride=1, kernel_size=3),
            )
        
        # Build the latent codecs for each channel group
        # entropy_parameters is Identity since channel_context already outputs scales+means
        group_latent_codec = {
            f"y{k}": GaussianConditionalLatentCodec(quantizer="ste")
            for k in range(num_slices)
        }
        
        # Build the full latent codec hierarchy
        self.latent_codec = HyperpriorLatentCodec(
            latent_codec={
                "y": ChannelGroupsLatentCodecFixed(
                    groups=self.groups,
                    channel_context=channel_context,
                    latent_codec=group_latent_codec,
                ),
                "hyper": HyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N),
                    h_a=h_a,
                    h_s=h_s,
                    quantizer="ste",
                ),
            },
        )
    
    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from state_dict."""
        N = state_dict["g_a.0.weight"].size(0)
        M = state_dict["g_a.6.weight"].size(0)
        net = cls(N=N, M=M)
        net.load_state_dict(state_dict)
        return net


class Minnen2020LRPCompressAI(SimpleVAECompressionModel):
    """Channel-wise Autoregressive Model with LRP using CompressAI latent codecs.
    
    This implements Minnen2020 WITH Latent Residual Prediction (LRP).
    
    LRP predicts the quantization residual r = y - Q[y] based on hyperprior
    and previously decoded slices. This reduces distortion and entropy.
    
    Architecture per slice k:
    - scale_ep[k]: (hyper_scale + y_hat_0..k-1) -> 224 -> 128 -> 32
    - mean_ep[k]: (hyper_mean + y_hat_0..k-1) -> 224 -> 128 -> 32
    - lrp[k]: (hyper_mean + y_hat_0..k) -> 224 -> 128 -> 32
    
    Args:
        N (int): Number of channels for hyperprior. Default: 192.
        M (int): Number of channels for latent. Default: 320.
        num_slices (int): Number of channel slices. Default: 10.
    """
    
    def __init__(self, N=192, M=320, num_slices=10, **kwargs):
        super().__init__(**kwargs)
        
        self.N = N
        self.M = M
        self.num_slices = num_slices
        self.slice_size = M // num_slices
        
        assert M % num_slices == 0, f"M={M} must be divisible by num_slices={num_slices}"
        
        self.groups = [self.slice_size] * num_slices
        
        # Encoder (g_a)
        self.g_a = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2),
        )
        
        # Decoder (g_s)
        self.g_s = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2),
        )
        
        # Hyperprior analysis (h_a)
        h_a = nn.Sequential(
            conv(M, M, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
            conv(M, (N + M) // 2, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            conv((N + M) // 2, N, stride=2, kernel_size=5),
        )
        
        # Hyperprior synthesis (h_s)
        # Output M channels: M/2 for hyper_scale, M/2 for hyper_mean
        h_s = nn.Sequential(
            deconv(N, N, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            deconv(N, (M + N) // 2, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            conv((M + N) // 2, M, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
        )
        
        # Scale EP for each slice
        # Input: hyper_scale (M/2) + previous y_hat (k * slice_size)
        # Output: slice_size (scales)
        scale_ep = {}
        for k in range(num_slices):
            in_ch = M // 2 + k * self.slice_size
            out_ch = self.slice_size
            
            scale_ep[f"y{k}"] = nn.Sequential(
                conv(in_ch, 224, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(224, 128, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(128, out_ch, stride=1, kernel_size=3),
            )
        
        # Mean EP for each slice
        # Input: hyper_mean (M/2) + previous y_hat (k * slice_size)
        # Output: slice_size (means)
        mean_ep = {}
        for k in range(num_slices):
            in_ch = M // 2 + k * self.slice_size
            out_ch = self.slice_size
            
            mean_ep[f"y{k}"] = nn.Sequential(
                conv(in_ch, 224, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(224, 128, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(128, out_ch, stride=1, kernel_size=3),
            )
        
        # LRP for each slice
        # Input: hyper_mean (M/2) + y_hat_0..k ((k+1) * slice_size)
        # Output: slice_size (residual prediction)
        lrp = {}
        for k in range(num_slices):
            in_ch = M // 2 + (k + 1) * self.slice_size
            out_ch = self.slice_size
            
            lrp[f"y{k}"] = nn.Sequential(
                conv(in_ch, 224, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(224, 128, stride=1, kernel_size=3),
                nn.ReLU(inplace=True),
                conv(128, out_ch, stride=1, kernel_size=3),
            )
        
        # Build the latent codecs
        group_latent_codec = {
            f"y{k}": GaussianConditionalLatentCodec(quantizer="ste")
            for k in range(num_slices)
        }
        
        self.latent_codec = HyperpriorLatentCodec(
            latent_codec={
                "y": ChannelGroupsLatentCodecLRP(
                    groups=self.groups,
                    scale_ep=scale_ep,
                    mean_ep=mean_ep,
                    lrp=lrp,
                    latent_codec=group_latent_codec,
                ),
                "hyper": HyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N),
                    h_a=h_a,
                    h_s=h_s,
                    quantizer="ste",
                ),
            },
        )
    
    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from state_dict."""
        N = state_dict["g_a.0.weight"].size(0)
        M = state_dict["g_a.6.weight"].size(0)
        net = cls(N=N, M=M)
        net.load_state_dict(state_dict)
        return net
