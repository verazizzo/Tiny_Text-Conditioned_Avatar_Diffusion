"""Interactive preview of the dataset: image, cached caption and attributes.

Reads the cached master table (cache/captions.csv, built by
`python build_legend.py captions`) instead of parsing one CSV per image.
Use the left/right arrow keys to browse the samples.
"""

import os
import textwrap

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from build_legend import legend_name, load_captions, load_legend
from config import CFG, set_seed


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


def dynamic_viewer(dataset, attributes, legend):
    """Show one sample at a time; left/right arrows move through the dataset."""
    fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(10, 5))
    fig.canvas.manager.set_window_title("Preview Dataset")

    # Kept in a dict so the nested callbacks can modify it
    state = {"index": 0}

    def update(idx):
        ax_img.clear()
        ax_txt.clear()

        image, labels, caption = dataset[idx]

        ax_img.imshow(image.permute(1, 2, 0).cpu().numpy())
        ax_img.axis("off")
        ax_img.set_title(f"Sample {idx} of {len(dataset) - 1}")

        # Each line: attribute: index (legend name)
        ax_txt.axis("off")
        text = "\n".join(f"{a}: {int(v)} ({legend_name(legend, a, int(v))})"
                         for a, v in zip(attributes, labels.tolist()))
        ax_txt.text(0.0, 0.78, text, fontsize=9, va="top", ha="left", family="monospace")

        # Caption shown above the attribute list
        ax_txt.text(0.0, 1.0, textwrap.fill(caption, 55), fontsize=11, va="top", ha="left", fontweight="bold")

        fig.canvas.draw()

    def on_key(event):
        if event.key == "right":
            state["index"] = min(state["index"] + 1, len(dataset) - 1)
            update(state["index"])
        elif event.key == "left":
            state["index"] = max(state["index"] - 1, 0)
            update(state["index"])

    fig.canvas.mpl_connect("key_press_event", on_key)

    update(state["index"])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    set_seed()

    transform = transforms.Compose([
        transforms.Resize((CFG.resolution, CFG.resolution)),
        transforms.ToTensor(),
    ])
    full_dataset = CartoonDatasetWithAttributes(transform=transform)

    # Seeded random split, for preview only: the compositional split is built
    # in a later step and saved under splits/.
    test_size = int(CFG.test_frac * len(full_dataset))
    train_dataset, test_dataset = random_split(
        full_dataset, [len(full_dataset) - test_size, test_size],
        generator=torch.Generator().manual_seed(CFG.seed),
    )

    print(f"Total images: {len(full_dataset)}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Test images: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    dynamic_viewer(train_dataset, full_dataset.attributes, full_dataset.legend)
