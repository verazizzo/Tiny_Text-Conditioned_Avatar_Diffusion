"""Data loading: Dataset, compositional split, DataLoaders.

Reads the cached captions (cache/captions.csv) and the preprocessed images
(cache/images_<res>.npy, see src/preprocessing.py): no PNG is decoded here.
"""

import csv
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.config import CFG
from src.download_dataset import download_dataset
from src.preprocessing import load_preprocessed_images, normalize, preprocess_images
from src.tokenizer import build_tokenizer, make_collate
from utils.build_legend import build_captions, captioned, build_index, check_legend, load_captions, load_legend, make_caption


class CartoonDatasetWithAttributes(Dataset):
    """Avatar images with their cached caption and attribute vector.

    Returns (image, labels, caption): image is a float tensor (3, res, res)
    in CFG.normalize_range.
    """

    def __init__(self):
        self.rows = load_captions()
        self.images = load_preprocessed_images(self.rows)  # raises if out of date
        self.attributes = [k for k in self.rows[0] if k not in ("image", "caption")]
        # Index -> English name mapping, used to label the attributes
        self.legend = load_legend()
        # Indices whose caption is returned with the attribute phrases in random
        # order (set to the train split by split_dataset); seeded RNG, num_workers=0
        self.shuffle_indices = set()
        self.rng = random.Random(CFG.seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = normalize(self.images[idx])
        labels = torch.tensor([row[a] for a in self.attributes], dtype=torch.float32)
        caption = make_caption(row, self.legend, rng=self.rng) if idx in self.shuffle_indices else row["caption"]
        return image, labels, caption


def has_pair(row, pair, legend):
    """True if `row` has the attribute pair AND both attributes are named in its
    caption. A pair hidden in the image (hair color on the bald head, eye color
    behind sunglasses) is not in the caption either, so it is not held out."""
    return all(row[attr] == value and captioned(legend, row, attr) for attr, value in pair)


def has_heldout_pair(row, legend):
    """True if the image contains at least one visible CFG.heldout_pairs."""
    return any(has_pair(row, pair, legend) for pair in CFG.heldout_pairs)


def split_dataset(dataset):
    """Compositional split into train / val / test / ood.

    - ood: every image with at least one visible held-out pair (never in
      training); a pair that is invisible, and so not captioned, does not count;
    - the other images are shuffled with a fixed seed and divided into
      train / val / test (CFG.val_frac, CFG.test_frac of them).
    Roles: train fits the weights; val is used for every model choice
    (validation loss and best.pt during training, guidance scale in
    tune_guidance.py); test and ood are only measured once, in evaluation.py.
    The split is saved to the active dataset cache (image, split).
    """
    rows, legend = dataset.rows, dataset.legend
    ood = [i for i, r in enumerate(rows) if has_heldout_pair(r, legend)]
    rest = [i for i, r in enumerate(rows) if not has_heldout_pair(r, legend)]

    order = torch.randperm(len(rest), generator=torch.Generator().manual_seed(CFG.seed)).tolist()
    rest = [rest[i] for i in order]
    n_val = int(CFG.val_frac * len(rest))
    n_test = int(CFG.test_frac * len(rest))
    val, test, train = rest[:n_val], rest[n_val:n_val + n_test], rest[n_val + n_test:]

    # Checks: no held-out pair in training, but each single value of the
    # pairs is still seen in training AND named in its caption (an attribute
    # hidden in the image is not captioned, so the model never reads it):
    # otherwise the test is not compositional
    assert not any(has_heldout_pair(rows[i], legend) for i in train)
    for pair in CFG.heldout_pairs:
        for attr, value in pair:
            if not any(has_pair(rows[i], [(attr, value)], legend) for i in train):
                raise ValueError(f"{attr}={value} never appears captioned in training")

    # Caption-order augmentation on the training images only
    if CFG.shuffle_caption_parts:
        dataset.shuffle_indices = set(train)

    splits = {"train": train, "val": val, "test": test, "ood": ood}
    os.makedirs(CFG.dataset_cache_dir, exist_ok=True)
    split_of = {i: name for name, indices in splits.items() for i in indices}
    with open(os.path.join(CFG.dataset_cache_dir, "split.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split"])
        for i, r in enumerate(rows):
            writer.writerow([r["image"], split_of[i]])

    return {name: Subset(dataset, indices) for name, indices in splits.items()}


def load_split(rows):
    """{split: [row indices]} from the saved cache/split.csv (the split the models were trained on)."""
    with open(os.path.join(CFG.dataset_cache_dir, "split.csv"), newline="") as f:
        split_of = {r["image"]: r["split"] for r in csv.DictReader(f)}
    splits = {}
    for i, row in enumerate(rows):
        splits.setdefault(split_of[row["image"]], []).append(i)
    return splits


def make_dataloaders(batch_size=CFG.batch_size):
    """Return a dict of DataLoaders: train, val, test, ood (only train is shuffled)."""
    subsets = split_dataset(CartoonDatasetWithAttributes())
    return {name: DataLoader(subset, batch_size=batch_size, shuffle=(name == "train"), num_workers=0)
            for name, subset in subsets.items()}


def prepare_data():
    """Download the dataset (if missing), index the attributes, check the legend,
    cache the captions, preprocess the images. Every step reuses its cache."""
    download_dataset()
    build_index() # Create attributes.csv and n_variants.json
    check_legend() # Load the legend and check that there are no errors
    build_captions() # Create captions.csv
    preprocess_images() # Create the images_px.npy file with the preprocessed images


def setup_data(batch_size=CFG.batch_size): 
    """Everything needed before training, shared by train.py and the smoke test.

    Prepares the cached data, builds the compositional split and the loaders,
    builds the tokenizer on the train split only and attaches the collate
    function (batches become (images, labels, ids, mask, captions)).
    Returns (loaders, tokenizer).
    """
    prepare_data()
    # Create a dataloader for each split, where each DataLoader can be iterated by batch; 
    # When each image is accessed (__getitem__), it is normalized and turned into a tensor
    loaders = make_dataloaders(batch_size) 
    print("Split: " + ", ".join(f"{name} {len(loader.dataset)}" for name, loader in loaders.items()))

    # splits = dictionary split_name : array of indices of the images in the split
    splits = {name: loader.dataset.indices for name, loader in loaders.items()}
    # create vocab.json and vocab_coverage.json, then build and create a WordTokenizer
    tokenizer = build_tokenizer(loaders["train"].dataset.dataset.rows, splits)
    # get a function that turns a batch into tensors (image, label, caption) and returns it with id, mask
    collate = make_collate(tokenizer)
    # take the DataLoader of each split, and transform each batch with collate
    for loader in loaders.values():
        loader.collate_fn = collate
    return loaders, tokenizer
