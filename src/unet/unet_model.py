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

Every ResBlock receives the time embedding. Without `context_dim` this network
is the unconditional baseline. With `context_dim` (text conditioning) two
paths bring the caption into the network:
- local: a CrossAttention block after every block of the levels in
  CFG.cross_attn_levels (the two lowest resolutions: 16x16 and 8x8 for a
  32x32 input) and in the middle block, where the pixels attend to the text
  tokens (which word matters for which region); not at full resolution,
  where it would cost the most and the pixels see too little context;
- global: the pooled text vector is projected and added to the time
  embedding, so the FiLM of every ResBlock also depends on the prompt (a
  cheap path for attributes that affect the whole image, such as colors).
  Source: GLIDE [4] (sec. 2.3), which adds the last text token to the time
  embedding in the same way. With use_pooled=False this path is removed and
  cross-attention is the only conditioning (ablation run "cond_nopooled",
  train.py --no-pooled).

TextConditionedUNet wraps the text encoder and the U-Net in a single module
(so EMA, optimizer and checkpoints cover both) and implements classifier-free
guidance [5]: during training the caption is replaced by the null prompt with
probability CFG.p_uncond, so the same network learns both eps(x_t, t, text)
and eps(x_t, t, null); at sampling time
    eps = eps_null + w * (eps_text - eps_null)
with w = guidance_scale > 1 pushes the samples towards the prompt.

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
[4] Nichol et al., "GLIDE: Towards Photorealistic Image Generation and
    Editing with Text-Guided Diffusion Models", ICML 2022.
[5] Ho & Salimans, "Classifier-Free Diffusion Guidance", NeurIPS 2021
    Workshop (Algorithm 1 training with p_uncond, eq. 6 guided eps).
"""

import torch
import torch.nn as nn

from src.config import CFG
from src.tokenizer import BOS, EOS, PAD
from .unet_parts import CrossAttention, Downsample, ResBlock, SelfAttention, TimeMLP, Upsample, zero_module


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=CFG.base_channels, channel_mult=CFG.channel_mult,
                 num_res_blocks=CFG.num_res_blocks, attn_levels=CFG.attn_levels,
                 dropout=CFG.dropout, num_groups=CFG.num_groups,
                 context_dim=None, cross_attn_levels=CFG.cross_attn_levels, use_pooled=True):
        super().__init__() 
        time_dim = 4 * base
        self.time_mlp = TimeMLP(base, time_dim)
        def attn(c, level):
            """Attention layers placed after a ResBlock of `level` (None = middle block)."""
            layers = [SelfAttention(c, num_groups)] if level is None or level in attn_levels else []
            if context_dim is not None and (level is None or level in cross_attn_levels):
                layers.append(CrossAttention(c, context_dim, num_groups))
            return layers

        # Global text path: pooled text vector -> time embedding
        # context_dim = 128, time_dim = 256; use_pooled=False removes it (ablation)
        self.text_to_time = nn.Linear(context_dim, time_dim) if context_dim is not None and use_pooled else None

        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)

        # Encoder. skip_chs records the channels of every feature map saved for
        # the decoder (stem output + each ResBlock + each Downsample)
        self.down = nn.ModuleList()
        skip_chs = [base] # [64]
        ch = base
        n_levels = len(channel_mult) # channel_mult = (x,y,z) => len=3
        # enumerate(channel_mult) = es. (0,1), (1,2), (2,2)
        for level, mult in enumerate(channel_mult): # iteriamo i livelli n_levels
            out = base * mult
            for _ in range(num_res_blocks):
                self.down.append(nn.ModuleList([ResBlock(ch, out, time_dim, dropout, num_groups)]
                                               + attn(out, level)))
                ch = out # ora il num. di canali di ingresso diventa = il num. di canali in uscita
                skip_chs.append(ch)
            if level < n_levels - 1: # se NON siamo all'ultimo livello facciamo downsample
                self.down.append(Downsample(ch))
                skip_chs.append(ch)

        self.mid = nn.ModuleList([ResBlock(ch, ch, time_dim, dropout, num_groups)] + attn(ch, None)
                                 + [ResBlock(ch, ch, time_dim, dropout, num_groups)])

        # Decoder: one extra ResBlock per level, perchè ogni downsample passa una skip connection, 
        # gestita da resblock (gli upsample sono a parte, vedi schema)
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(ch + skip_chs.pop(), out, time_dim, dropout, num_groups)]
                                             + attn(out, level)))
                ch = out
            if level > 0: # non facciamo upsample nell'ultimo layer, nota che i layer decrescono 
                self.up.append(Upsample(ch))

        self.out = nn.Sequential(nn.GroupNorm(num_groups, ch), nn.SiLU(), zero_module(nn.Conv2d(ch, in_ch, 3, padding=1)))

    def forward(self, x, t, context=None, context_mask=None, pooled=None):
        """x: (B, 3, H, W) noisy images x_t; t: (B,) long timesteps.
        context: (B, L, context_dim) text tokens, context_mask: (B, L) bool
        (True on real tokens), pooled: (B, context_dim); all three are needed
        when the network was built with context_dim, and ignored otherwise
        (pooled is also ignored when built with use_pooled=False).
        Returns the predicted noise, same shape as x."""
        temb = self.time_mlp(t)
        if self.text_to_time is not None:
            temb = temb + self.text_to_time(pooled)
        cond = (context, context_mask)

        h = self.stem(x)
        skips = [h] # accumuliamo le skip connection
        for layer in self.down: # self.down è la lista di tutti i blocchi dell'encoder
            # eseguimo layer(h) se siamo in downsample, altrimenti:
            # se siamo in resblock, allora layer(h, temb)
            # se siamo in crossAttention, allora layer(h, *cond)
            if isinstance(layer, Downsample):
                h = layer(h)
            else: 
                h = self._run(layer, h, temb, cond)
            skips.append(h)

        h = self._run(self.mid, h, temb, cond) # self.mid è la lista di tutti i blocchi del middle layer

        for layer in self.up: # self.up è la lista di tutti i blocchi del decoder
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = self._run(layer, torch.cat([h, skips.pop()], dim=1), temb, cond)

        return self.out(h)

    @staticmethod
    def _run(layers, h, temb, cond):
        """Run a list of ResBlock / SelfAttention / CrossAttention in sequence."""
        for layer in layers: # nota che self.down e self.up passano un solo layer; self.mid li passa tutti
            if isinstance(layer, ResBlock):
                h = layer(h, temb)
            elif isinstance(layer, CrossAttention):
                h = layer(h, *cond)
            else:
                h = layer(h)
        return h

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TextConditionedUNet(nn.Module):
    """Text encoder + U-Net in one module, with classifier-free guidance.

    forward(x, t, ids, mask) has the same role as UNet.forward (predict the
    noise) but takes the tokenized caption, so GaussianDiffusion can use it
    unchanged, passing ids/mask as model_kwargs.
    """

    def __init__(self, text_encoder, unet, p_uncond=CFG.p_uncond):
        super().__init__()
        self.text_encoder = text_encoder
        self.unet = unet
        self.p_uncond = p_uncond # per fare CFG

    @staticmethod
    def null_prompt(batch_size, length, device):
        """Tokenized empty caption [<bos>, <eos>, <pad>, ...]: the "no text" condition."""
        ids = torch.full((batch_size, length), PAD, dtype=torch.long, device=device)
        ids[:, 0], ids[:, 1] = BOS, EOS
        return ids, ids != PAD # ritorna ids e mask

    def _eps(self, x, t, ids, mask):
        tokens, pooled = self.text_encoder(ids, mask)
        return self.unet(x, t, context=tokens, context_mask=mask, pooled=pooled)

    def forward(self, x, t, ids, mask, guidance_scale=1.0):
        """x: (B, 3, H, W); t: (B,); ids, mask: (B, L) from the tokenizer.

        Training: each caption is replaced by the null prompt with probability
        p_uncond (Algorithm 1 of [5]). Sampling with guidance_scale w != 1: the
        conditional and null predictions are computed in one batch of 2B and
        combined as eps_null + w * (eps_text - eps_null) (eq. 6 of [5]).
        """
        null_ids, null_mask = self.null_prompt(*ids.shape, ids.device)
        if self.training and self.p_uncond > 0:
            # nota che ids.shape[0] = dimensione batch
            # drop crea una lista di True/False di forma (B, 1)
            drop = (torch.rand(ids.shape[0], device=ids.device) < self.p_uncond)[:, None] # [:,None] aggiunge dimensione
            # come un if: se drop[i]=False => ids[i], mask[i] ; altrimenti null_ids, null_mask
            ids, mask = torch.where(drop, null_ids, ids), torch.where(drop, null_mask, mask)
        if guidance_scale == 1.0:
            return self._eps(x, t, ids, mask)
        # eps_text = [x, t, ids, mask] ; eps_null = [x, t, null_ids, null_mask] 
        # nota che concateniamo a coppie e poi dividiamo in due, per chiamare una sola volta la U-Net
        eps_text, eps_null = self._eps(torch.cat([x, x]), torch.cat([t, t]),
                                       torch.cat([ids, null_ids]), torch.cat([mask, null_mask])).chunk(2)
        return eps_null + guidance_scale * (eps_text - eps_null)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self):
        """Parameter counts of the two parts, for the logs and the report."""
        return (f"text encoder {self.text_encoder.count_parameters():,} + "
                f"U-Net {self.unet.count_parameters():,} = {self.count_parameters():,} parameters")
