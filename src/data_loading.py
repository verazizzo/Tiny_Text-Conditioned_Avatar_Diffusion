"""Data loading: Dataset, compositional split, DataLoaders.

Reads the cached captions (cache/captions.csv) and the preprocessed images
(cache/images_<res>.npy, see src/preprocessing.py): no PNG is decoded here.
"""

import csv
import os

import torch
from torch.utils.data import DataLoader, Dataset, Subset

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


def has_heldout_pair(row):
    """True if the image contains at least one of CFG.heldout_pairs."""
    return any(all(row[attr] == value for attr, value in pair) for pair in CFG.heldout_pairs)


def split_dataset(dataset):
    """Compositional split into train / val / test / ood.

    - ood: every image with at least one held-out pair (never in training);
    - the other images are shuffled with a fixed seed and divided into
      train / val / test (CFG.val_frac, CFG.test_frac of them).
    The split is saved to cache/split.csv (image, split).
    """
    rows = dataset.rows
    ood = [i for i, r in enumerate(rows) if has_heldout_pair(r)]
    rest = [i for i, r in enumerate(rows) if not has_heldout_pair(r)]

    order = torch.randperm(len(rest), generator=torch.Generator().manual_seed(CFG.seed)).tolist()
    rest = [rest[i] for i in order]
    n_val = int(CFG.val_frac * len(rest))
    n_test = int(CFG.test_frac * len(rest))
    val, test, train = rest[:n_val], rest[n_val:n_val + n_test], rest[n_val + n_test:]

    # Checks: no held-out pair in training, but each single value of the
    # pairs is still seen in training (otherwise the test is not compositional)
    assert not any(has_heldout_pair(rows[i]) for i in train)
    for pair in CFG.heldout_pairs:
        for attr, value in pair:
            if not any(rows[i][attr] == value for i in train):
                raise ValueError(f"{attr}={value} never appears in training")

    splits = {"train": train, "val": val, "test": test, "ood": ood}
    os.makedirs(CFG.splits_dir, exist_ok=True)
    split_of = {i: name for name, indices in splits.items() for i in indices}
    with open(os.path.join(CFG.splits_dir, "split.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split"])
        for i, r in enumerate(rows):
            writer.writerow([r["image"], split_of[i]])

    return {name: Subset(dataset, indices) for name, indices in splits.items()}


def make_dataloaders(batch_size=16):
    """Return a dict of DataLoaders: train, val, test, ood (only train is shuffled)."""
    subsets = split_dataset(CartoonDatasetWithAttributes())
    return {name: DataLoader(subset, batch_size=batch_size, shuffle=(name == "train"), num_workers=0)
            for name, subset in subsets.items()}
