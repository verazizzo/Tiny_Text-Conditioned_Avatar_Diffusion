"""Building blocks of the DDPM U-Net, implemented from scratch.

Only standard PyTorch layers are used (Conv2d, GroupNorm, Linear,
MultiheadAttention); how they are combined is our own code.

- timestep_embedding: sinusoidal encoding of the diffusion step t, the same
  formula as the Transformer positional encoding (Vaswani et al. 2017), used by
  Ho et al. 2020 to tell the network the noise level.
- ResBlock: two 3x3 convolutions with GroupNorm + SiLU and a residual skip.
  The time embedding enters through a scale-shift (FiLM, as in Dhariwal &
  Nichol 2021): h = norm(h) * (1 + scale) + shift, so every channel can be
  amplified or shifted differently at each noise level.
- SelfAttention: global attention over the H*W pixels, only at the lowest
  resolution (where it is cheap) so that far-apart parts of the avatar
  (e.g. hair and chin) stay consistent.
- Downsample / Upsample: change the resolution by a factor 2.

GroupNorm is used instead of BatchNorm: the batch mixes images at very
different noise levels, so batch statistics are not meaningful, and GroupNorm
behaves the same in training and sampling.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of the timesteps: (B,) long -> (B, dim) float.

    Half of the channels are sin(t * f_k), half cos(t * f_k), with frequencies
    f_k geometrically spaced from 1 to 1/max_period: low frequencies separate
    distant steps, high frequencies separate nearby steps.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def zero_module(module):
    """Set all parameters to zero: the block starts as the identity (through
    the residual) and training is more stable at the beginning."""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class TimeMLP(nn.Module):
    """Sinusoidal embedding -> 2-layer MLP, shared by all the ResBlocks."""

    def __init__(self, base_dim, time_dim):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(nn.Linear(base_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.base_dim))


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv -> FiLM(time) -> SiLU-Dropout-Conv, plus residual."""

    def __init__(self, in_ch, out_ch, time_dim, dropout, num_groups):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        # One scale and one shift per output channel
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * out_ch))
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        # 1x1 conv on the skip only when the number of channels changes
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Multi-head self-attention over the pixels of a feature map, residual.

    A CrossAttention block (queries = pixels, keys/values = text tokens) will
    be added next to this one for the text conditioning.
    """

    def __init__(self, ch, num_groups, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)
        self.out = zero_module(nn.Linear(ch, ch))

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)   # (B, H*W, C): one token per pixel
        h, _ = self.attn(h, h, h, need_weights=False)
        h = self.out(h).transpose(1, 2).view(B, C, H, W)
        return x + h


class Downsample(nn.Module):
    """Halve the resolution with a strided 3x3 convolution (learned, unlike max pooling)."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Double the resolution: nearest-neighbour + 3x3 conv (a transposed
    convolution tends to produce checkerboard artifacts)."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))
