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

    # Subfolders of images_dir to use (each holds 10k avatars). Only "0" is
    # used for now; add "1".."9" to scale up to the full 100k.
    subfolders: tuple = ("0",)

    # Hair in captions: "style" = fine legend name (111 styles),
    # "group" = coarse length category (bald/short/medium-length/long/tied-up)
    caption_hair: str = "group"

    # Compositional split: attribute pairs that never appear together in
    # training. Images with any of these pairs form the compositional-OOD test.
    heldout_pairs: tuple = (
        (("hair_color", 3), ("eye_color", 2)),   # red hair + green eyes
        (("hair_color", 7), ("face_shape", 5)),  # black hair + round face
        (("hair_color", 9), ("eye_color", 1)),   # white hair + blue eyes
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

    # Figures for the report
    figures_dir: str = "figures"

    @property
    def index_path(self):
        return os.path.join(self.cache_dir, "attributes.csv")

    @property
    def variants_path(self):
        return os.path.join(self.cache_dir, "n_variants.json")

    @property
    def colors_path(self):
        return os.path.join(self.cache_dir, "color_swatches.json")

    @property
    def captions_path(self):
        return os.path.join(self.cache_dir, "captions.csv")

    @property
    def image_cache_path(self):
        # Preprocessed uint8 images, in the same order as captions.csv
        return os.path.join(self.cache_dir, f"images_{self.resolution}.npy")

    @property
    def config_snapshot_path(self):
        return os.path.join(self.cache_dir, "config.json")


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


def save_config(cfg=CFG):
    """Save the configuration used to build the cached files."""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    with open(cfg.config_snapshot_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)
