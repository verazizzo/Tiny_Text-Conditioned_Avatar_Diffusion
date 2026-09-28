"""Compact U-Net that predicts the noise eps added to x_t (DDPM denoiser).

Structure with the default config (base 64, mult (1, 2, 2), 2 blocks/level),
for a 64x64 input (32x32 works the same, every resolution is halved):

    stem conv 3 -> 64                                    64x64
    level 0: 2 x ResBlock(64)          + Downsample      64x64 -> 32x32
    level 1: 2 x ResBlock(128)         + Downsample      32x32 -> 16x16
    level 2: 2 x (ResBlock(128) + SelfAttention)         16x16
    middle:  ResBlock - SelfAttention - ResBlock         16x16
    decoder: the same levels in reverse; each ResBlock receives the matching
             encoder feature map concatenated (skip connection), which gives
             back the fine details lost by downsampling
    out:     GroupNorm - SiLU - conv 64 -> 3             64x64

Every ResBlock receives the time embedding. The text conditioning is not
implemented yet: `context` is accepted in forward() so that the training loop
will not change when cross-attention is added. Without it, this network is
the unconditional baseline.

Provenance: the encoder/decoder with skip connections is the U-Net of [1].
The diffusion version (levels defined by channel_mult, num_res_blocks
ResBlocks per level in the encoder and num_res_blocks + 1 in the decoder so
that every saved feature map is consumed once, attention only at the chosen
resolutions, middle block ResBlock-Attention-ResBlock, GroupNorm-SiLU-conv
output) follows the U-Net of [2] and UNetModel of [3]; the code is ours and
much reduced (no class conditioning, no multi-head options, no gradient
checkpointing). The segmentation U-Net of github.com/milesial/Pytorch-UNet
(BatchNorm, MaxPool, no time input) was the starting point of the repo but
was replaced, not reused. Details of the blocks and their sources are in
src/unet/unet_parts.py.

References:
[1] Ronneberger, Fischer, Brox, "U-Net: Convolutional Networks for
    Biomedical Image Segmentation", MICCAI 2015.
[2] Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS
    2020; github.com/hojonathanho/diffusion, diffusion_tf/models/unet.py.
[3] Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
    ICML 2021; github.com/openai/improved-diffusion (MIT),
    improved_diffusion/unet.py.
"""

import torch
import torch.nn as nn

from src.config import CFG
from .unet_parts import Downsample, ResBlock, SelfAttention, TimeMLP, Upsample, zero_module


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=CFG.base_channels, channel_mult=CFG.channel_mult,
                 num_res_blocks=CFG.num_res_blocks, attn_levels=CFG.attn_levels,
                 dropout=CFG.dropout, num_groups=CFG.num_groups):
        super().__init__()
        time_dim = 4 * base
        self.time_mlp = TimeMLP(base, time_dim)
        block = lambda i, o: ResBlock(i, o, time_dim, dropout, num_groups)  # noqa: E731
        attn = lambda c: SelfAttention(c, num_groups)                      # noqa: E731

        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)

        # Encoder. skip_chs records the channels of every feature map saved for
        # the decoder (stem output + each ResBlock + each Downsample).
        self.down = nn.ModuleList()
        skip_chs = [base]
        ch = base
        n_levels = len(channel_mult)
        for level, mult in enumerate(channel_mult):
            out = base * mult
            for _ in range(num_res_blocks):
                self.down.append(nn.ModuleList([block(ch, out)] + ([attn(out)] if level in attn_levels else [])))
                ch = out
                skip_chs.append(ch)
            if level < n_levels - 1:
                self.down.append(Downsample(ch))
                skip_chs.append(ch)

        self.mid = nn.ModuleList([block(ch, ch), attn(ch), block(ch, ch)])

        # Decoder: one extra ResBlock per level, so that every saved feature
        # map is consumed exactly once.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(nn.ModuleList([block(ch + skip_chs.pop(), out)]
                                             + ([attn(out)] if level in attn_levels else [])))
                ch = out
            if level > 0:
                self.up.append(Upsample(ch))

        self.out = nn.Sequential(nn.GroupNorm(num_groups, ch), nn.SiLU(),
                                 zero_module(nn.Conv2d(ch, in_ch, 3, padding=1)))

    def forward(self, x, t, context=None, context_mask=None):
        """x: (B, 3, H, W) noisy images x_t; t: (B,) long timesteps.
        Returns the predicted noise, same shape as x."""
        assert context is None, "text conditioning is not implemented yet"
        temb = self.time_mlp(t)

        h = self.stem(x)
        skips = [h]
        for layer in self.down:
            h = layer(h) if isinstance(layer, Downsample) else self._run(layer, h, temb)
            skips.append(h)

        h = self._run(self.mid, h, temb)

        for layer in self.up:
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = self._run(layer, torch.cat([h, skips.pop()], dim=1), temb)

        return self.out(h)

    @staticmethod
    def _run(layers, h, temb):
        """Run a list of ResBlock / SelfAttention in sequence."""
        for layer in layers:
            h = layer(h, temb) if isinstance(layer, ResBlock) else layer(h)
        return h

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
