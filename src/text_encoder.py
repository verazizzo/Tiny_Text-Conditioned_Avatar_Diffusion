"""Transformer text encoder, trained from scratch together with the U-Net.

It turns the token ids of a caption (src/tokenizer.py) into one vector per
token, which the U-Net reads through cross-attention (src/unet), plus a
pooled vector summarizing the whole prompt.

Structure with the default config (CFG.text_*):

    ids (B, L) -> Embedding(vocab, 128) * sqrt(128) + sinusoidal positions
               -> Dropout
               -> 3 x EncoderBlock:  x = x + Dropout(SelfAttention(LayerNorm(x)))
                                     x = x + Dropout(FeedForward(LayerNorm(x)))
               -> LayerNorm
               -> tokens (B, L, 128), pooled (B, 128) = mean over the real tokens

Design choices (to be justified in the report):
- Encoder only, bidirectional (no causal mask): the whole caption is known
  before generation, so every token may look at every other token. This is
  what binds a color word to its noun ("red" + "hair" vs "red" + "glasses").
- Padding tokens are excluded as keys (key_padding_mask), so the output of a
  caption does not depend on how much padding the batch needs.
- Pre-norm residual blocks (LayerNorm before each sublayer), as in the
  ResidualConnection of the course notebook: more stable than the post-norm
  of the original paper when training from scratch with a constant learning
  rate and no warmup [3].
- Sinusoidal (fixed) positions instead of learned ones: no extra parameters,
  and the captions are short (max_len = 30).
- The embeddings are scaled by sqrt(dim) so that they are not dwarfed by the
  positional encoding (values in [-1, 1]).

Provenance: the blocks follow the Transformer encoder of [1] as written in the
course notebook "1. Transformers from scratch" [2] (InputEmbeddings,
PositionalEncoding, FeedForwardBlock, ResidualConnection, EncoderBlock,
Encoder); the attention itself is PyTorch's standard nn.MultiheadAttention and
the normalization nn.LayerNorm. Using a small Transformer trained jointly with
the diffusion model, with its tokens used for attention and a pooled vector,
is the text conditioning of GLIDE [4]. Nothing is pretrained.

References:
[1] Vaswani et al., "Attention Is All You Need", NeurIPS 2017 (sec. 3.1
    encoder, 3.3 feed-forward, 3.4 embeddings * sqrt(d_model), 3.5
    sinusoidal positional encoding).
[2] Course notebook "1. Transformers from scratch" (V. W. Anelli), based on
    the works of L. F. Torres and U. Jamil.
[3] Xiong et al., "On Layer Normalization in the Transformer Architecture",
    ICML 2020 (pre-LN Transformer).
[4] Nichol et al., "GLIDE: Towards Photorealistic Image Generation and
    Editing with Text-Guided Diffusion Models", ICML 2022 (sec. 2.3 and 4).
"""

import math

import torch
import torch.nn as nn

from src.config import CFG
from src.tokenizer import PAD


def sinusoidal_positions(max_len, dim):
    """Fixed positional encoding (max_len, dim): sin on even channels, cos on
    odd ones, with wavelengths from 2*pi to 10000*2*pi.

    Source: sec. 3.5 of [1], same code as PositionalEncoding in [2].
    """
    position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(d -> d_ff) - ReLU - Dropout - Linear(d_ff -> d).

    Source: sec. 3.3 of [1], FeedForwardBlock of [2].
    """

    def __init__(self, dim, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, dim))

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    """Self-attention + feed-forward, each with a pre-norm residual connection.

    Source: EncoderBlock + ResidualConnection of [2]
    (x + dropout(sublayer(norm(x)))); pre-norm placement as in [3].
    """

    def __init__(self, dim, num_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        """x: (B, L, dim); mask: (B, L) bool, True on real tokens."""
        h = self.norm1(x)
        # key_padding_mask is True where a key must be IGNORED (the padding)
        # Note that h,h,h in self.attn are Q, K, V ; returns output + weights
        h, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        x = x + self.dropout(h) # add the attention output tensor (h) to the input
        return x + self.dropout(self.ff(self.norm2(x))) # encoder = attention + ff


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, dim=CFG.text_dim, num_layers=CFG.text_layers,
                 num_heads=CFG.text_heads, ff_mult=CFG.text_ff_mult, dropout=CFG.text_dropout):
        super().__init__()
        self.dim = dim
        # padding_idx: the <pad> embedding stays at zero and is never updated
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.register_buffer("positions", sinusoidal_positions(max_len, dim), persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(dim, num_heads, ff_mult * dim, dropout)
                                     for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids, mask):
        """ids: (B, L) long; mask: (B, L) bool, True on real tokens.

        Returns tokens (B, L, dim), the keys/values of the U-Net cross-attention,
        and pooled (B, dim), the mean of the real tokens (padding excluded).
        """
        x = self.embedding(ids) * math.sqrt(self.dim) + self.positions[:ids.shape[1]]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, mask)
        tokens = self.norm(x)
        # since tokens has dim. (B,L,dim) and the mask (B,L), we reshape mask to (B,L,1)
        weights = mask.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weights).sum(1) / weights.sum(1).clamp(min=1)
        return tokens, pooled

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
