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
- CrossAttention: the pixels attend to the caption tokens (text conditioning).
- Downsample / Upsample: change the resolution by a factor 2.

GroupNorm is used instead of BatchNorm: the batch mixes images at very
different noise levels, so batch statistics are not meaningful, and GroupNorm
behaves the same in training and sampling.

Provenance: the code is written by us in PyTorch, but the blocks follow the
DDPM reference implementations [2, 3]. Each function/class says in its
docstring ("Source:") what is taken from where and what differs. No code or
weights were copied from any repository; nothing is pretrained.

References:
[1] Vaswani et al., "Attention Is All You Need", NeurIPS 2017 (sec. 3.5,
    sinusoidal encoding).
[2] Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS
    2020. Official code (TensorFlow): github.com/hojonathanho/diffusion,
    file diffusion_tf/models/unet.py (get_timestep_embedding, resnet_block,
    attn_block, downsample, upsample, nonlinearity = swish/SiLU).
[3] Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
    ICML 2021. Official code (PyTorch, MIT license):
    github.com/openai/improved-diffusion, files improved_diffusion/nn.py
    (timestep_embedding, zero_module) and improved_diffusion/unet.py
    (ResBlock, AttentionBlock, Downsample, Upsample).
[4] Dhariwal & Nichol, "Diffusion Models Beat GANs on Image Synthesis",
    NeurIPS 2021 (sec. 3, adaptive group normalization = scale-shift of the
    time embedding; use_scale_shift_norm in the code of [3]).
[5] Perez et al., "FiLM: Visual Reasoning with a General Conditioning
    Layer", AAAI 2018 (feature-wise scale and shift).
[6] Wu & He, "Group Normalization", ECCV 2018.
[7] Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion
    Models", CVPR 2022 (sec. 3.3, conditioning through cross-attention).
[8] Nichol et al., "GLIDE: Towards Photorealistic Image Generation and
    Editing with Text-Guided Diffusion Models", ICML 2022.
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

    Source: formula of [1] (sec. 3.5), applied to t as in [2]
    (get_timestep_embedding). Name, signature (max_period=10000) and the
    [sin, cos] ordering follow timestep_embedding in [3] (nn.py); rewritten
    here without the odd-dim padding, since dim is always even.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def zero_module(module):
    """Set all parameters to zero: the block starts as the identity (through
    the residual) and training is more stable at the beginning.

    Source: same helper as zero_module in [3] (nn.py). [2] obtains the same
    effect with init_scale=0 on the last layer of each block.
    """
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class TimeMLP(nn.Module):
    """Sinusoidal embedding -> 2-layer MLP, shared by all the ResBlocks.

    Source: the temb branch of the U-Net in [2] (two dense layers, width
    4 * base channels) and UNetModel.time_embed in [3]; same structure.
    """

    def __init__(self, base_dim, time_dim):
        super().__init__()
        self.base_dim = base_dim
        # mapping del timestep embedding da 64 a 4*64=256
        self.mlp = nn.Sequential(nn.Linear(base_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.base_dim))


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv -> FiLM(time) -> SiLU-Dropout-Conv, plus residual.

    Source: layer order of resnet_block in [2] and ResBlock in [3]
    (GroupNorm [6], SiLU, dropout before the second conv, 1x1 conv on the
    skip when the channels change). The time enters with the scale-shift
    norm of [4] (use_scale_shift_norm=True in [3]), a FiLM layer [5];
    [2] instead simply adds the projected time embedding.
    Not included from [3]: up/down-sampling inside the block, gradient
    checkpointing, the fp32 GroupNorm32 wrapper.
    """

    def __init__(self, in_ch, out_ch, time_dim, dropout, num_groups):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_ch) # anche se num_groups=32, x resta (B, in_ch, H, W)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        # One scale and one shift per output channel
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * out_ch))
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        # 1x1 conv on the skip only when the number of channels changes
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        # groupNorm -> silu -> conv -> groupNorm -> self + scale and shift -> silu -> dropout -> conv
        h = self.conv1(F.silu(self.norm1(x)))
        # [:, :, None, None] -> aggiunge due dim. vuote
        # Forma: (B, 2 * out_ch, 1, 1), dove .chunk(2, dim=1) divide il tensore
        scale, shift = self.time_proj(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Multi-head self-attention over the pixels of a feature map, residual.

    CrossAttention (below) is the same block with keys/values taken from the
    text tokens instead of the pixels.

    Source: attn_block of [2] / AttentionBlock of [3] (GroupNorm, attention
    over the pixels, zero-initialised output projection, residual). [2] uses
    a single head and [3] writes the QKV products by hand; here the attention
    itself is PyTorch's standard nn.MultiheadAttention (4 heads).
    """

    def __init__(self, ch, num_groups, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, ch) 
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)
        self.out = zero_module(nn.Linear(ch, ch)) # azzera i pesi della NN in attention

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)   # (B, H*W, C): Q,K,V devono avere dim. (B, X, Y)
        h, _ = self.attn(h, h, h, need_weights=False) # attn ritorna calcolo (h) e pesi (_)
        h = self.out(h).transpose(1, 2).view(B, C, H, W)
        return x + h


class CrossAttention(nn.Module):
    """Multi-head attention from the pixels to the text tokens, residual.

    Every pixel (query) looks at the caption tokens (keys/values) and takes
    the information relevant to its position: e.g. the pixels of the hair
    attend to "red" and "hair". Padding tokens are masked out. The output
    projection starts at zero, so at initialization the block is the identity
    and the conditional U-Net computes the same function as the
    unconditional one.

    Source: text conditioning through cross-attention in the U-Net, as in
    Latent Diffusion [7] (sec. 3.3) and GLIDE [8]; the block itself mirrors
    SelfAttention above (GroupNorm, zero-initialised output, residual), with
    nn.MultiheadAttention(kdim=vdim=context_dim) so that the text size can
    differ from the channels.
    """

    def __init__(self, ch, context_dim, num_groups, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, kdim=context_dim, vdim=context_dim, batch_first=True)
        self.out = zero_module(nn.Linear(ch, ch))

    def forward(self, x, context, context_mask):
        """x: (B, C, H, W); context: (B, L, context_dim) text tokens;
        context_mask: (B, L) bool, True on real tokens."""
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)   # (B, H*W, C) queries
        # la cross attention guarda come K,V gli embedding dei token di testo,
        # come maschera (masked attention) diamo la maschera dei <pad>
        h, _ = self.attn(h, context, context, key_padding_mask=~context_mask, need_weights=False)
        h = self.out(h).transpose(1, 2).reshape(B, C, H, W)
        return x + h


class Downsample(nn.Module):
    """Halve the resolution with a strided 3x3 convolution (learned, unlike max pooling).

    Source: downsample(with_conv=True) of [2] / Downsample(use_conv=True) of [3].
    """

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Double the resolution: nearest-neighbour + 3x3 conv (a transposed
    convolution tends to produce checkerboard artifacts).

    Source: upsample(with_conv=True) of [2] / Upsample(use_conv=True) of [3].
    """

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))
