"""Compact U-Net that predicts the noise eps added to x_t (DDPM denoiser).

Every ResBlock receives the time embedding. Without `context_dim` this network
is the unconditional baseline. With `context_dim` (text conditioning) two
paths bring the caption into the network:
- local: a CrossAttention block after every block of the levels in CFG.cross_attn_levels;
- global: the pooled text vector is projected and added to the time
  embedding, so the FiLM of every ResBlock also depends on the prompt.

TextConditionedUNet wraps the text encoder and the U-Net in a single module.

References:
[1] Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models", ICML 2021
[2] Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020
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
                ch = out # now the num. of input channels becomes = the num. of output channels
                skip_chs.append(ch)
            if level < n_levels - 1: # if we are NOT at the last level we downsample
                self.down.append(Downsample(ch))
                skip_chs.append(ch)

        self.mid = nn.ModuleList([ResBlock(ch, ch, time_dim, dropout, num_groups)] + attn(ch, None)
                                 + [ResBlock(ch, ch, time_dim, dropout, num_groups)])

        # Decoder: one extra ResBlock per level, because each downsample passes a skip connection, 
        # handled by resblock (the upsamples are separate, see diagram)
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(ch + skip_chs.pop(), out, time_dim, dropout, num_groups)]
                                             + attn(out, level)))
                ch = out
            if level > 0: # no upsample in the last layer, note that the layers go down 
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
        skips = [h] # collect the skip connections
        for layer in self.down: # self.down is the list of all the encoder blocks
            # run layer(h) if we are in downsample, otherwise:
            # if we are in resblock, then layer(h, temb)
            # if we are in crossAttention, then layer(h, *cond)
            if isinstance(layer, Downsample):
                h = layer(h)
            else: 
                h = self._run(layer, h, temb, cond)
            skips.append(h)

        h = self._run(self.mid, h, temb, cond) # self.mid is the list of all the middle layer blocks

        for layer in self.up: # self.up is the list of all the decoder blocks
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = self._run(layer, torch.cat([h, skips.pop()], dim=1), temb, cond)

        return self.out(h)

    @staticmethod
    def _run(layers, h, temb, cond):
        """Run a list of ResBlock / SelfAttention / CrossAttention in sequence."""
        for layer in layers: # note that self.down and self.up pass a single layer; self.mid passes all of them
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
        self.p_uncond = p_uncond # to do CFG

    @staticmethod
    def null_prompt(batch_size, length, device):
        """Tokenized empty caption [<bos>, <eos>, <pad>, ...]: the "no text" condition."""
        ids = torch.full((batch_size, length), PAD, dtype=torch.long, device=device)
        ids[:, 0], ids[:, 1] = BOS, EOS
        return ids, ids != PAD # returns ids and mask

    def _eps(self, x, t, ids, mask):
        tokens, pooled = self.text_encoder(ids, mask)
        return self.unet(x, t, context=tokens, context_mask=mask, pooled=pooled)

    def forward(self, x, t, ids, mask, guidance_scale=1.0):
        """x: (B, 3, H, W); t: (B,); ids, mask: (B, L) from the tokenizer.

        Training: each caption is replaced by the null prompt with probability
        p_uncond. Sampling with guidance_scale w != 1: the
        conditional and null predictions are computed in one batch of 2B and
        combined as eps_null + w * (eps_text - eps_null).
        """
        null_ids, null_mask = self.null_prompt(*ids.shape, ids.device)
        if self.training and self.p_uncond > 0:
            # note that ids.shape[0] = batch size
            # drop creates a list of True/False of shape (B, 1)
            drop = (torch.rand(ids.shape[0], device=ids.device) < self.p_uncond)[:, None] # [:,None] aggiunge dimensione
            # like an if: if drop[i]=False => ids[i], mask[i] ; otherwise null_ids, null_mask
            ids, mask = torch.where(drop, null_ids, ids), torch.where(drop, null_mask, mask)
        if guidance_scale == 1.0:
            return self._eps(x, t, ids, mask)
        # eps_text = [x, t, ids, mask] ; eps_null = [x, t, null_ids, null_mask] 
        # note that we concatenate in pairs and then split in two, to call the U-Net only once
        eps_text, eps_null = self._eps(torch.cat([x, x]), torch.cat([t, t]),
                                       torch.cat([ids, null_ids]), torch.cat([mask, null_mask])).chunk(2)
        return eps_null + guidance_scale * (eps_text - eps_null)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self):
        """Parameter counts of the two parts, for the logs and the report."""
        return (f"text encoder {self.text_encoder.count_parameters():,} + "
                f"U-Net {self.unet.count_parameters():,} = {self.count_parameters():,} parameters")
