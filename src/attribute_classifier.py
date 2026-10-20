"""Attribute classifier used ONLY to evaluate conditioning (never by the generator).
 
Conditioning metric: an image follows its prompt if the attributes written in
the caption can be read back from it. A small CNN, trained from scratch on the
real images of the train split (train_classifier.py), predicts every captioned
attribute; evaluation.py applies it to the generated images and compares the
predictions with the attributes of the caption they were generated from.

Targets = the attributes visible in the caption (see caption_parts in
utils/build_legend.py): hair style, hair color, skin color, face shape, eye
color, glasses (style and color), facial hair. The fine eye/eyebrow attributes
are not in the captions, so they are not scored.
- Classes are the distinct LEGEND NAMES of each attribute, not the raw dataset
  values: values sharing a name (e.g. visually identical hair styles) give the
  same caption, so the prompt cannot distinguish them and neither does the metric.
- Attributes absent from the caption are masked (target -1, see `captioned` in
  utils/build_legend.py): glasses color when there are no glasses, hair color
  for the plain bald head (hair == 0), eye color behind opaque sunglasses
  (legend names ending in "sunglasses"; invisible in the image, measured ~20%
  accuracy, i.e. chance, on real val/test images, so it is not captioned).

Architecture: 4 stages of [conv3x3 - GroupNorm - SiLU] x 2 + max-pool
(64 -> 32 -> 16 -> 8 -> 4 at 64px), adaptive pooling to a 4x4 map that is
flattened (the position of a color matters: hair vs eyes vs glasses), dropout,
one linear head per attribute. Loss = sum of the per-attribute cross-entropies
(masked targets ignored).
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CFG
from utils.build_legend import captioned, legend_name

ATTRIBUTES = ("hair", "hair_color", "face_color", "face_shape", "eye_color", "glasses", "glasses_color",
              "facial_hair")


def class_names(legend):
    """{attribute: [class name]}: distinct legend names, in order of first value."""
    names = {}
    for attr in ATTRIBUTES:
        values = sorted(legend[attr]["values"], key=int)
        names[attr] = list(dict.fromkeys(legend_name(legend, attr, v) for v in values))
    return names


def make_targets(rows, legend, names):
    """Long tensor (N, len(ATTRIBUTES)) of class indices, -1 where the attribute is not in the caption."""
    # loop over the attributes, and for each value take the value-index pair
    index = {attr: {n: k for k, n in enumerate(names[attr])} for attr in ATTRIBUTES}
    # create an N x len_attributes matrix filled with -1, where N = dataset elements
    targets = torch.full((len(rows), len(ATTRIBUTES)), -1, dtype=torch.long)
    for i, row in enumerate(rows):
        for a, attr in enumerate(ATTRIBUTES):
            # take the i-th row and the i-th attribute:
            # if not captioned, leave -1, otherwise take the index of the value for the attribute
            if not captioned(legend, row, attr):
                continue
            targets[i, a] = index[attr][legend_name(legend, attr, row[attr])]
    return targets
    # targets is an N x l_attributes matrix, where each element (i, a) is the value 
    # of the a-th attribute, for a given i-th element of the dataset


def stage(c_in, c_out, groups=8):
    """Singolo blocco: {[Conv 3x3 + GroupNorm + SiLU ] x2 + maxPool}"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(groups, c_out), nn.SiLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(groups, c_out), nn.SiLU(),
        nn.MaxPool2d(2))


class AttributeClassifier(nn.Module):
    """Multi-head CNN: image in CFG.normalize_range (N, 3, H, W) -> {attribute: logits}."""

    def __init__(self, n_classes, channels=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        # by default we have 4 layers, each one halves the resolution and increases (or keeps) the channels
        for c in channels:
            layers.append(stage(c_in, c))
            c_in = c
        # layers + adaptive pooling and flattening into a single vector (3*16 default) + dropout
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(dropout))
        # n_attr linear layers take the vector and project it into n_attr vectors of n_val predictions
        self.heads = nn.ModuleDict({attr: nn.Linear(c_in * 16, n) for attr, n in n_classes.items()})

    def forward(self, x):
        h = self.features(x)
        return {attr: head(h) for attr, head in self.heads.items()}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def classifier_loss(logits, targets):
    """Sum over the attributes of the cross-entropy, masked targets (-1) ignored."""
    return sum(F.cross_entropy(logits[attr], targets[:, a], ignore_index=-1)
               for a, attr in enumerate(ATTRIBUTES))


def to_model_input(images):
    """uint8 (N, 3, H, W) -> float in CFG.normalize_range, as the generator sees images."""
    low, high = CFG.normalize_range
    return images.float() / 255 * (high - low) + low


@torch.no_grad()
def predict(model, images, device, batch=256):
    """Predicted class indices (N, len(ATTRIBUTES)) for uint8 images (N, 3, H, W)."""
    model.eval()
    out = []
    for s in range(0, len(images), batch):
        logits = model(to_model_input(images[s:s + batch].to(device)))
        # logits = object with key=attr, value= matrix (B, n_val)
        # for each attribute, in every row B we pick the index of the most likely value
        out.append(torch.stack([logits[attr].argmax(1) for attr in ATTRIBUTES], dim=1).cpu())
    return torch.cat(out) # vector (N, n_attr)


def accuracy_report(pred, targets, rows=None, heldout_pairs=()):
    """Attribute accuracy of predictions vs caption targets (both (N, A), -1 = not scored).

    Returns per-attribute accuracy, their mean, the exact match (every scored
    attribute of the image right) and, if `rows` is given, for every held-out
    pair present in them: accuracy of both attributes together and of each alone,
    on the images where both attributes are scored (e.g. no sunglasses over the eyes).
    """
    valid = targets >= 0 # it is the total to predict
    correct = (pred == targets) & valid # predizioni corrette
    # rapporto correct / valid
    per_attr = {attr: (correct[:, a].sum() / valid[:, a].sum().clamp(min=1)).item()
                for a, attr in enumerate(ATTRIBUTES)}
    report = {"n": len(targets), "per_attribute": per_attr, "mean": float(np.mean(list(per_attr.values()))),
              "exact_match": (correct == valid).all(1).float().mean().item()} # exact_match = all predictions in the image are correct
    if rows is not None:
        pairs = []
        for pair in heldout_pairs:
            # find the columns of the two attributes of each held out pair
            cols = [ATTRIBUTES.index(attr) for attr, _ in pair]
            # has = boolean mask of N rows, True if it contains the held out pair
            has = torch.tensor([all(r[attr] == v for attr, v in pair) for r in rows]) & valid[:, cols].all(1)
            if not has.any():
                continue
            pairs.append({"pair": [list(p) for p in pair], "n": int(has.sum()),
                          "both": correct[has][:, cols].all(1).float().mean().item(),
                          "each": [correct[has][:, c].float().mean().item() for c in cols]})
        report["heldout_pairs"] = pairs
    return report


def classifier_ckpt(resolution=CFG.resolution):
    """Default checkpoint of train_classifier.py for this dataset and resolution."""
    return os.path.join(CFG.checkpoints_dir, "classifier", CFG.dataset_name, f"{resolution}px", "best.pt")


def load_classifier(path, device):
    """(model, class names, resolution) from a checkpoint saved by train_classifier.py."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = AttributeClassifier({a: len(n) for a, n in ckpt["class_names"].items()})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["class_names"], ckpt["resolution"]
