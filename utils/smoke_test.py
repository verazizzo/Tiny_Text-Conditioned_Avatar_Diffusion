"""Smoke test: overfit a handful of training images at 32x32.

Before spending GPU hours on the real run, check that the whole pipeline
(data -> forward noising -> U-Net -> loss -> optimizer -> reverse sampling ->
checkpoints) works: on CFG.smoke_n_images images the model must memorise the
data, so the loss has to drop well below its initial value (~1) and the EMA
samples have to look like the training images.

It uses exactly the same code as train.py (src/unet, src/diffusion,
src/training); only the data and the length of the run change:
- the first CFG.smoke_n_images images of the TRAIN split (no val/test/ood);
- 64x64 -> 32x32 with a 2x2 average pooling (= box-resizing to 32, the
  filter of src/preprocessing.py), so no second image cache is needed;
- dropout 0, since the goal is to memorise.

Source: "begin with a 32x32 smoke test and verify that the model can overfit
a very small subset" is a hint of the assignment brief (sec. 6); the same
sanity check is the "overfit one batch" step of A. Karpathy, "A Recipe for
Training Neural Networks" (2019, karpathy.github.io).

Run from the project root:
    py utils/smoke_test.py
    py utils/smoke_test.py --steps 3000 --n-images 32
    py utils/smoke_test.py --resume
"""

import argparse
import os
import sys

# Allow `py utils/smoke_test.py` from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.config import CFG, set_seed
from src.data_loading import setup_data
from src.diffusion import GaussianDiffusion
from src.training import get_device, save_grid, train_loop
from src.unet import UNet


def to_smoke_resolution(images):
    """Downsample a batch from CFG.resolution to CFG.smoke_resolution."""
    factor = images.shape[-1] // CFG.smoke_resolution
    return F.avg_pool2d(images, factor) if factor > 1 else images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=CFG.smoke_steps)
    parser.add_argument("--n-images", type=int, default=CFG.smoke_n_images)
    parser.add_argument("--resume", action="store_true", help="resume from checkpoints/smoke/last.pt")
    args = parser.parse_args()

    set_seed()
    loaders, _ = setup_data()
    train = loaders["train"].dataset  # Subset of the full dataset
    subset = Subset(train.dataset, train.indices[:args.n_images])
    loader = DataLoader(subset, batch_size=min(CFG.smoke_batch_size, args.n_images), shuffle=True,
                        num_workers=0, collate_fn=loaders["train"].collate_fn)

    model = UNet(dropout=0.0)
    diffusion = GaussianDiffusion()
    ema, history = train_loop(model, diffusion, loader, run_name="smoke_test/smoke", steps=args.steps,
                              resolution=CFG.smoke_resolution, resume=args.resume,
                              sample_every=max(args.steps // 3, 1), ckpt_every=max(args.steps // 10, 1),
                              log_every=max(args.steps // 30, 1), prepare_batch=to_smoke_resolution)

    # Training images (top rows) next to EMA samples with different seeds
    # (bottom rows): with a memorised subset every sample should be (close
    # to) one of the training images.
    device = get_device()
    real = to_smoke_resolution(torch.stack([subset[i][0] for i in range(len(subset))]))
    samples, seconds = diffusion.sample(ema.model, len(subset), CFG.smoke_resolution,
                                        seed=CFG.seed + 1, device=device)
    path = os.path.join(CFG.figures_dir, "smoke_train_vs_samples.png")
    n = len(subset)
    save_grid(torch.cat([real, samples.cpu()]), path,
              titles=["train"] * n + [f"sample {i}" for i in range(n)])

    if history:
        print(f"\nLoss: {history[0][1]:.4f} (step {history[0][0]}) -> {history[-1][1]:.4f} (step {history[-1][0]})")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Sampling: {n} images x {diffusion.T} steps in {seconds:.1f}s on {device}")
    print(f"Train images vs samples -> {path}")


if __name__ == "__main__":
    main()
