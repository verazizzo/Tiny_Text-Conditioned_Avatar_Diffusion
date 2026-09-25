"""PyTorch dataset: images with their cached caption and attributes.

Reads the cached master table (cache/captions.csv, built by
`build_legend.py captions`) instead of parsing one CSV per image.
"""

import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from src.config import CFG
from utils.build_legend import load_captions, load_legend


class CartoonDatasetWithAttributes(Dataset):
    """Avatar images with their cached caption and attribute vector."""

    def __init__(self, transform=None):
        self.rows = load_captions()
        self.attributes = [k for k in self.rows[0] if k not in ("image", "caption")]
        self.transform = transform
        # Index -> English name mapping, used to label the attributes
        self.legend = load_legend()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = Image.open(os.path.join(CFG.images_dir, row["image"])).convert("RGB")
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor([row[a] for a in self.attributes], dtype=torch.float32)
        return image, labels, row["caption"]


def make_transform():
    """Resize to the training resolution and convert to a tensor."""
    return transforms.Compose([
        transforms.Resize((CFG.resolution, CFG.resolution)),
        transforms.ToTensor(),
    ])


def split_dataset(dataset):
    """Seeded random train/test split.

    Temporary: the compositional split is built in a later step.
    """
    test_size = int(CFG.test_frac * len(dataset))
    return random_split(
        dataset, [len(dataset) - test_size, test_size],
        generator=torch.Generator().manual_seed(CFG.seed),
    )


def make_dataloaders(batch_size=16):
    """Return (train_loader, test_loader)."""
    full_dataset = CartoonDatasetWithAttributes(transform=make_transform())
    train_dataset, test_dataset = split_dataset(full_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader
