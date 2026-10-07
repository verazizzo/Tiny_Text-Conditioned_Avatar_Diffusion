"""Image preprocessing: background, resize, normalization, cache.

Steps (parameters in src/config.py, saved to cache/config.json):
1. The 500x500 RGBA avatars are composited on a white background: the
   background is transparent and the drawing edges are semi-transparent.
2. Resize to CFG.resolution with a box filter (area average, no aliasing
   when downscaling ~8x).
3. The resized uint8 images are saved once in cache/images_<res>.npy, in the
   same order as cache/captions.csv, so every run uses identical inputs.
   Next to it, cache/images_<res>.json records the parameters that produced it
   (resolution, background, resize filter, number and sha1 of the ordered image
   names). The cache is reused only if they equal the current ones; otherwise
   it is rebuilt (preprocess_images) or refused (load_preprocessed_images).
   cache/config.json alone is not enough: it is rewritten on every run.
4. Normalization to [-1, 1] (x / 127.5 - 1), the standard DDPM range. It is
   fixed, so no statistics are computed on the data (nothing leaks from the
   validation/test images).
No data augmentation: a horizontal flip would change asymmetric attributes
(e.g. hair tucked to one side) and make the caption wrong.
"""

import hashlib
import json
import os
from dataclasses import replace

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
    rgb = Image.alpha_composite(background, rgba).convert("RGB") # Sovrappone avatar e background
    rgb = rgb.resize((CFG.resolution, CFG.resolution), RESIZE_FILTERS[CFG.resize_filter])
    return np.asarray(rgb, dtype=np.uint8)


def normalize(image):
    """uint8 array (H, W, 3) -> float tensor (3, H, W) in CFG.normalize_range."""
    low, high = CFG.normalize_range
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
    return x * (high - low) + low


def image_cache_meta(rows, resolution=CFG.resolution):
    """Parameters that determine cache/images_<res>.npy for the given captions.csv rows."""
    names = "\n".join(row["image"] for row in rows).encode()
    return {"resolution": resolution, "background": CFG.background, "resize_filter": CFG.resize_filter,
            "n_images": len(rows), "images_sha1": hashlib.sha1(names).hexdigest()}


def check_image_cache(rows, resolution=CFG.resolution):
    """None if the image cache at `resolution` matches the current parameters, else the reason."""
    cfg = replace(CFG, resolution=resolution)
    # Controlla se già esiste images_px.npy
    if not os.path.exists(cfg.image_cache_path):
        return f"{cfg.image_cache_path} missing"
    if not os.path.exists(cfg.image_meta_path):
        return f"{cfg.image_meta_path} missing (cache built without its parameters)"
    with open(cfg.image_meta_path) as f:
        saved = json.load(f)
    current = image_cache_meta(rows, resolution)
    # Controlla se i metadati cached sono gli stessi di quelli calcolati attuali (current)
    diff = [f"{k}: cached {saved.get(k)!r}, current {v!r}" for k, v in current.items() if saved.get(k) != v]
    if diff:
        return "image cache built with other parameters (" + "; ".join(diff) + ")"
    # Controlla se images_px.npy è completo
    if len(np.load(cfg.image_cache_path, mmap_mode="r")) != len(rows):
        return f"{cfg.image_cache_path} incomplete"
    return None


def preprocess_images(): 
    """Preprocess every image listed in captions.csv and save the cache.

    Skipped if the cache already exists and was built with the current parameters.
    """
    rows = load_captions()
    path = CFG.image_cache_path
    reason = check_image_cache(rows) # Motivo per cui (ri)costruiamo images_px.npy
    if reason is None:
        print(f"Preprocessed images already in {path}, skipped")
        return
    print(f"Preprocessing images: {reason}")

    # Crea tensori (N, H, W, C)
    images = np.empty((len(rows), CFG.resolution, CFG.resolution, 3), dtype=np.uint8)
    for i, row in enumerate(rows):
        images[i] = preprocess_image(os.path.join(CFG.images_dir, row["image"]))
    if os.path.exists(CFG.image_meta_path):
        os.remove(CFG.image_meta_path)  # remove if partially written .npy
    np.save(path, images)
    with open(CFG.image_meta_path, "w") as f:
        json.dump(image_cache_meta(rows), f, indent=2)
    save_config()
    print(f"{len(images)} images preprocessed to {CFG.resolution}x{CFG.resolution} -> {path}")


def load_preprocessed_images(rows=None, resolution=CFG.resolution):
    """uint8 array (N, resolution, resolution, 3), same order as captions.csv.

    Raises if the cache was built with other preprocessing parameters or captions.
    """
    reason = check_image_cache(load_captions() if rows is None else rows, resolution)
    if reason is not None:
        raise RuntimeError(f"{reason}: run the preprocessing again (src.preprocessing.preprocess_images)")
    return np.load(replace(CFG, resolution=resolution).image_cache_path, mmap_mode="r")
