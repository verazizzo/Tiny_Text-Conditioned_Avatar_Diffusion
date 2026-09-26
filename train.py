"""Training entry point: prepares the data, then trains the model.

Run from the project root:  py train.py
"""

import torch

from src.config import set_seed
from src.data_loading import make_dataloaders
from src.diffusion import GaussianDiffusion, save_forward_preview
from src.download_dataset import download_dataset
from src.preprocessing import preprocess_images
from src.tokenizer import build_tokenizer, make_collate
from utils.build_legend import build_captions, build_index, check_legend


def prepare_data():
    """Download the dataset (if missing), index the attributes, check the legend,
    cache the captions, preprocess the images."""
    download_dataset()
    build_index()
    check_legend()
    build_captions()
    preprocess_images()


def train(loaders, tokenizer, diffusion):
    # The diffusion model is not implemented yet: it will be trained on
    # loaders["train"] and validated on loaders["val"]. Each batch is
    # (images, labels, ids, mask, captions); the text encoder will use
    # len(tokenizer) and tokenizer.max_len.
    images, labels, ids, mask, captions = next(iter(loaders["train"]))

    # Forward diffusion as it will be used at each training step: a random
    # timestep per image, Gaussian noise, noisy images x_t. The U-Net will get
    # (x_t, t, text) and be trained to predict `noise`.
    t = diffusion.sample_timesteps(images.size(0))
    noise = torch.randn_like(images)
    x_t = diffusion.q_sample(images, t, noise)
    print(f"Forward diffusion: x0 {tuple(images.shape)}, t {tuple(t.shape)}, x_t {tuple(x_t.shape)}")

    # Intermediate steps of one image of the batch, saved for inspection
    save_forward_preview(images[0], captions[0])

    print("Training not implemented yet")


if __name__ == "__main__":
    set_seed()
    prepare_data()
    loaders = make_dataloaders()
    print("Split: " + ", ".join(f"{name} {len(loader.dataset)}" for name, loader in loaders.items()))

    # Vocabulary from the train split only; the other splits are just checked
    splits = {name: loader.dataset.indices for name, loader in loaders.items()}
    tokenizer = build_tokenizer(loaders["train"].dataset.dataset.rows, splits)
    collate = make_collate(tokenizer)
    for loader in loaders.values():
        loader.collate_fn = collate
    diffusion = GaussianDiffusion()
    train(loaders, tokenizer, diffusion)
