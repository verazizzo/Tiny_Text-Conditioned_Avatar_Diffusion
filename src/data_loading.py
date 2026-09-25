"""Data loading: Dataset, train/test split, DataLoaders.

Reads the cached captions (cache/captions.csv) and the preprocessed images
(cache/images_<res>.npy, see src/preprocessing.py): no PNG is decoded here.
"""

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from src.config import CFG
from src.preprocessing import load_preprocessed_images, normalize
from utils.build_legend import load_captions, load_legend


class CartoonDatasetWithAttributes(Dataset):
    """Avatar images with their cached caption and attribute vector.

    Returns (image, labels, caption): image is a float tensor (3, res, res)
    in CFG.normalize_range.
    """

    def __init__(self):
        self.rows = load_captions()
        self.images = load_preprocessed_images()
        if len(self.images) != len(self.rows):
            raise RuntimeError("preprocessed images out of date: run `py train.py`")
        self.attributes = [k for k in self.rows[0] if k not in ("image", "caption")]
        # Index -> English name mapping, used to label the attributes
        self.legend = load_legend()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = normalize(self.images[idx])
        labels = torch.tensor([row[a] for a in self.attributes], dtype=torch.float32)
        return image, labels, row["caption"]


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
    full_dataset = CartoonDatasetWithAttributes()
    train_dataset, test_dataset = split_dataset(full_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader
