"""Show the dataset images with their caption and attributes.

Use the left/right arrow keys to browse the samples.
Run from the project root:  py utils/dataset_preview.py
"""

import os
import sys
import textwrap

# Let Python find src/ and utils/ when this file is run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt

from src.config import CFG
from src.data_loading import CartoonDatasetWithAttributes
from utils.build_legend import legend_name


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

        # Map back from the normalized range to [0, 1] for display
        low, high = CFG.normalize_range
        ax_img.imshow(((image - low) / (high - low)).permute(1, 2, 0).cpu().numpy())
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
    dataset = CartoonDatasetWithAttributes()
    dynamic_viewer(dataset, dataset.attributes, dataset.legend)
