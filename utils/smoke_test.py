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

With --cond the text-conditioned model (text encoder + cross-attention,
classifier-free guidance) is trained instead, and the samples are generated
from the captions of the same training images: sample i should then look
like train image i, which checks that the text actually steers the output.

Source: "begin with a 32x32 smoke test and verify that the model can overfit
a very small subset" is a hint of the assignment brief (sec. 6); the same
sanity check is the "overfit one batch" step of A. Karpathy, "A Recipe for
Training Neural Networks" (2019, karpathy.github.io).

Run from the project root:
    py utils/smoke_test.py
    py utils/smoke_test.py --steps 3000 --n-images 32
    py utils/smoke_test.py --resume
    py utils/smoke_test.py --cond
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
from src.text_encoder import TextEncoder
from src.training import get_device, save_grid, train_loop
from src.unet import TextConditionedUNet, UNet


def to_smoke_resolution(images):
    """Downsample a batch from CFG.resolution to CFG.smoke_resolution."""
    factor = images.shape[-1] // CFG.smoke_resolution
    return F.avg_pool2d(images, factor) if factor > 1 else images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=CFG.smoke_steps)
    parser.add_argument("--n-images", type=int, default=CFG.smoke_n_images)
    parser.add_argument("--resume", action="store_true",
                        help="resume from checkpoints/smoke_test/<run>/<dataset>/<resolution>px/last.pt")
    parser.add_argument("--cond", action="store_true", help="text-conditioned model instead of the baseline")
    args = parser.parse_args()

    set_seed()
    loaders, tokenizer = setup_data()
    train = loaders["train"].dataset  # Subset of the full dataset
    subset = Subset(train.dataset, train.indices[:args.n_images])
    loader = DataLoader(subset, batch_size=min(CFG.smoke_batch_size, args.n_images), shuffle=True,
                        num_workers=0, collate_fn=loaders["train"].collate_fn)

    n = len(subset)
    captions = [subset.dataset.rows[i]["caption"] for i in subset.indices]
    if args.cond:
        model = TextConditionedUNet(TextEncoder(len(tokenizer), tokenizer.max_len, dropout=0.0),
                                    UNet(dropout=0.0, context_dim=CFG.text_dim))
        print(model.parameter_summary())
    else:
        model = UNet(dropout=0.0)
    # Grids during training: the first n_preview_samples captions of the subset (cycled if fewer)
    preview = [captions[i % n] for i in range(CFG.n_preview_samples)]
    diffusion = GaussianDiffusion()
    ema, history = train_loop(model, diffusion, loader, run_name="smoke_test/" + ("smoke_cond" if args.cond else "smoke"),
                              steps=args.steps, resolution=CFG.smoke_resolution, resume=args.resume,
                              sample_every=max(args.steps // 3, 1), ckpt_every=max(args.steps // 10, 1),
                              log_every=max(args.steps // 30, 1), prepare_batch=to_smoke_resolution,
                              conditional=args.cond, preview_cond=tokenizer(preview) if args.cond else None)

    # Training images (top rows) next to EMA samples with different seeds
    # (bottom rows): with a memorised subset every sample should be (close
    # to) one of the training images. Conditional: sample i is generated from
    # the caption of train image i, so it should match that image.
    device = get_device()
    real = to_smoke_resolution(torch.stack([subset[i][0] for i in range(n)]))
    sample_kwargs = {}
    if args.cond:
        ids, mask = tokenizer(captions)
        sample_kwargs = {"ids": ids.to(device), "mask": mask.to(device), "guidance_scale": CFG.guidance_scale}
    samples, seconds = diffusion.sample(ema.model, n, CFG.smoke_resolution,
                                        seed=CFG.seed + 1, device=device, **sample_kwargs)
    path = os.path.join(CFG.figures_dir, "smoke_cond_train_vs_samples.png" if args.cond
                        else "smoke_train_vs_samples.png")
    save_grid(torch.cat([real, samples.cpu()]), path,
              titles=[f"train {i}" for i in range(n)] + [f"sample {i}" for i in range(n)])

    if history:
        print(f"\nLoss: {history[0][1]:.4f} (step {history[0][0]}) -> {history[-1][1]:.4f} (step {history[-1][0]})")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Sampling: {n} images x {diffusion.T} steps in {seconds:.1f}s on {device}")
    print(f"Train images vs samples -> {path}")


if __name__ == "__main__":
    main()
