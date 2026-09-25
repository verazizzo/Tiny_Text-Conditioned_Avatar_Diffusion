"""Image preprocessing: background, resize, normalization, cache.

Steps (parameters in src/config.py, saved to cache/config.json):
1. The 500x500 RGBA avatars are composited on a white background: the
   background is transparent and the drawing edges are semi-transparent.
2. Resize to CFG.resolution with a box filter (area average, no aliasing
   when downscaling ~8x).
3. The resized uint8 images are saved once in cache/images_<res>.npy, in the
   same order as cache/captions.csv, so every run uses identical inputs.
4. Normalization to [-1, 1] (x / 127.5 - 1), the standard DDPM range. It is
   fixed, so no statistics are computed on the data (nothing leaks from the
   validation/test images).
No data augmentation: a horizontal flip would change asymmetric attributes
(e.g. hair tucked to one side) and make the caption wrong.
"""

import os

import numpy as np
import torch
from PIL import Image

from src.config import CFG, save_config
from utils.build_legend import load_captions

RESIZE_FILTERS = {"box": Image.BOX, "bilinear": Image.BILINEAR, "lanczos": Image.LANCZOS}


def preprocess_image(path):
    """Load one avatar PNG as a uint8 array (resolution, resolution, 3)."""
    rgba = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", rgba.size, CFG.background)
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    rgb = rgb.resize((CFG.resolution, CFG.resolution), RESIZE_FILTERS[CFG.resize_filter])
    return np.asarray(rgb, dtype=np.uint8)


def normalize(image):
    """uint8 array (H, W, 3) -> float tensor (3, H, W) in CFG.normalize_range."""
    low, high = CFG.normalize_range
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
    return x * (high - low) + low


def preprocess_images():
    """Preprocess every image listed in captions.csv and save the cache.

    Skipped if the cache already exists with the right number of images.
    """
    rows = load_captions()
    path = CFG.image_cache_path
    if os.path.exists(path) and len(np.load(path, mmap_mode="r")) == len(rows):
        print(f"Preprocessed images already in {path}, skipped")
        return

    images = np.empty((len(rows), CFG.resolution, CFG.resolution, 3), dtype=np.uint8)
    for i, row in enumerate(rows):
        images[i] = preprocess_image(os.path.join(CFG.images_dir, row["image"]))
    np.save(path, images)
    save_config()
    print(f"{len(images)} images preprocessed to {CFG.resolution}x{CFG.resolution} -> {path}")


def load_preprocessed_images():
    """uint8 array (N, resolution, resolution, 3), same order as captions.csv."""
    return np.load(CFG.image_cache_path, mmap_mode="r")
