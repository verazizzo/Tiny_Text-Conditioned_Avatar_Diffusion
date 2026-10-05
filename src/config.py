"""Single source of configuration for the whole pipeline.

Every script imports `CFG` from here instead of defining its own paths, seeds
or sizes, and calls `set_seed()` before doing anything random.
"""

import json
import os
import random
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    # Reproducibility
    seed: int = 123

    # Image resolution used for training (32 for smoke tests, 64 for the main run)
    resolution: int = 64

    # Image preprocessing (see src/preprocessing.py)
    background: str = "white"          # color the transparent background is composited on
    resize_filter: str = "box"         # PIL filter used to downscale 500x500 -> resolution
    normalize_range: tuple = (-1, 1)   # pixel range fed to the model (standard for DDPM)

    # Folder layout
    raw_dir: str = "data/raw"
    images_dir: str = "data/raw/cartoonset100k/cartoonset100k"
    cache_dir: str = "cache"
    legend_path: str = "legend/attribute_legend.json"
    checkpoints_dir: str = "checkpoints"

    # Subfolders of images_dir to use (each holds 10k avatars). Use ("0",)
    # for 10k or tuple(str(i) for i in range(10)) for the full 100k dataset.
    subfolders: tuple = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")

    # Hair in captions: "style" = fine legend name (111 styles),
    # "group" = coarse length category (bald/short/medium-length/long/tied-up)
    caption_hair: str = "style"
    # Training augmentation: shuffle the order of the attribute phrases of the
    # train captions at every access (val/test/OOD keep the canonical order)
    shuffle_caption_parts: bool = True

    # Compositional split: attribute pairs that never appear together in
    # training. Images with any of these pairs form the compositional-OOD test.
    heldout_pairs: tuple = (
        # Coppia 1: Macro-colore + Macro-colore (contrasto globale pelle-capelli)
        # Pelle molto chiara / pallida (10, pale) + Capelli neri (7, black)
        (("face_color", 10), ("hair_color", 7)),

        # Coppia 2: Attributo categorico/accessorio + Colore accessorio
        # Occhiali rotondi (7, round glasses) + Montatura rossa (3, red)
        (("glasses", 7), ("glasses_color", 3)),

        # Coppia 3: Dettaglio macro + Dettaglio fine (benchmark originale rivisto)
        # Capelli rossi (3, red) + Occhi verdi (2, green)
        (("hair_color", 3), ("eye_color", 2)),
    )
    val_frac: float = 0.1
    test_frac: float = 0.1

    # Diffusion (see src/diffusion.py for the justification of each value)
    diffusion_steps: int = 1000        # T, as in Ho et al. 2020
    beta_schedule: str = "cosine"      # "cosine" (Nichol & Dhariwal 2021) or "linear"
    cosine_s: float = 0.008            # offset of the cosine schedule (from the paper)
    max_beta: float = 0.999            # clip of beta_t, avoids beta = 1 at t = T
    linear_beta_start: float = 1e-4    # linear schedule (Ho et al.), only for comparison
    linear_beta_end: float = 0.02

    # U-Net denoiser (see src/unet/unet_model.py). With base 64 and mult
    # (1, 2, 2) the model has 3 resolutions (64 -> 32 -> 16, or 32 -> 16 -> 8)
    # and 64/128/128 channels, inside the envelope of the brief.
    base_channels: int = 64
    channel_mult: tuple = (1, 2, 2)    # channels of each level = base * mult
    num_res_blocks: int = 2            # residual blocks per level
    attn_levels: tuple = (2,)          # levels with self-attention (0 = full resolution)
    dropout: float = 0.1
    num_groups: int = 32               # GroupNorm groups (BatchNorm is unstable with the noisy inputs)

    # Text encoder (see src/text_encoder.py): a small Transformer trained from
    # scratch, inside the envelope of the brief (2-4 layers, hidden 64-128)
    text_dim: int = 128                # hidden size of the tokens
    text_layers: int = 3               # Transformer encoder blocks
    text_heads: int = 4                # attention heads (d_k = 32)
    text_ff_mult: int = 4              # FFN width = 4 * text_dim (Vaswani et al. 2017)
    text_dropout: float = 0.1

    # Text conditioning of the U-Net (see src/unet/unet_model.py)
    cross_attn_levels: tuple = (1, 2)  # levels with cross-attention to the text (+ middle block)
    p_uncond: float = 0.1              # prob. of training on the null prompt (classifier-free guidance)
    guidance_scale: float = 3.0        # guidance weight w at sampling time; 1.0 = no guidance

    # Training (see src/training.py)
    batch_size: int = 64
    lr: float = 2e-4                   # AdamW learning rate, standard for small DDPMs
    weight_decay: float = 0.0
    grad_clip: float = 1.0             # max gradient norm
    ema_decay: float = 0.999           # EMA of the weights, used for sampling
    train_steps: int = 120_000         # hard cap; early stopping may end sooner
    early_stop_min_delta: float = 0.015
    early_stop_patience: int = 3
    log_every: int = 100
    sample_every: int = 2_000
    ckpt_every: int = 1_000
    val_every: int = 2_000             # validation loss on the val split (src/validation.py)
    n_preview_samples: int = 16        # images in the sample grids saved during training
    use_amp: bool = True               # fp16 mixed precision is enabled only on CUDA

    # Smoke test (utils/smoke_test.py): overfit a few train images at 32x32
    smoke_n_images: int = 16
    smoke_steps: int = 1500
    smoke_resolution: int = 32
    smoke_batch_size: int = 16

    # Figures for the report
    figures_dir: str = "figures"

    @property
    def dataset_name(self):
        """Stable dataset-size label used to separate caches and checkpoints."""
        return f"{len(self.subfolders) * 10}k"

    @property
    def dataset_cache_dir(self):
        # Keep the existing 10k cache location usable; larger dataset caches
        # live alongside it without overwriting its captions/tokenizer/splits.
        if self.dataset_name == "10k":
            return self.cache_dir
        return os.path.join(self.cache_dir, self.dataset_name)

    @property
    def index_path(self):
        return os.path.join(self.dataset_cache_dir, "attributes.csv")

    @property
    def variants_path(self):
        return os.path.join(self.dataset_cache_dir, "n_variants.json")

    @property
    def colors_path(self):
        return os.path.join(self.dataset_cache_dir, "color_swatches.json")

    @property
    def captions_path(self):
        return os.path.join(self.dataset_cache_dir, "captions.csv")

    @property
    def image_cache_path(self):
        # Preprocessed uint8 images, in the same order as captions.csv
        return os.path.join(self.dataset_cache_dir, f"images_{self.resolution}.npy")

    @property
    def image_meta_path(self):
        # Preprocessing parameters that produced image_cache_path (checked before reuse)
        return os.path.splitext(self.image_cache_path)[0] + ".json"

    @property
    def config_snapshot_path(self):
        return os.path.join(self.dataset_cache_dir, "config.json")


CFG = Config()


def set_seed(seed=CFG.seed):
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        torch.mps.manual_seed(seed)


def save_config(cfg=CFG):
    """Save the configuration used to build the cached files."""
    os.makedirs(cfg.dataset_cache_dir, exist_ok=True)
    with open(cfg.config_snapshot_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)
