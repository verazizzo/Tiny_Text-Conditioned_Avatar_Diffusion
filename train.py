"""Training entry point: prepares the data, then trains the model.

Two models (the two minimum experiments of the brief):
- conditional (default): Transformer text encoder + U-Net with cross-attention,
  trained with classifier-free guidance (run "cond");
- unconditional baseline (--uncond): the same U-Net without text (run "uncond").

Run from the project root with the Python of the venv (venv/Scripts/python.exe
on Windows, venv/bin/python on macOS), which has the GPU build of PyTorch:
    python train.py                 # conditional model, from scratch
    python train.py --uncond        # unconditional baseline
    python train.py --resume        # continue from checkpoints/<run>/<dataset>/<resolution>px/last.pt
    python train.py --steps 20000   # override the step cap CFG.train_steps
    python train.py --allow-cpu     # train even if no CUDA/MPS GPU is found (very slow)
    python train.py --run-name cond_noshuffle   # ablation in its own checkpoint folder
    python train.py --no-pooled     # ablation without the pooled text -> time embedding path (run "cond_nopooled")

Validation: every CFG.val_every steps the EMA model is evaluated on the val
split (src/validation.py) -> val_history.csv; the checkpoint with the lowest
val loss is also saved as best.pt. Test and OOD are never used here.
Training stops early when the val loss stops improving by CFG.early_stop_min_delta
for CFG.early_stop_patience validations in a row (same rule for cond and uncond).

The machine is kept awake during training (see keep_awake in src/training.py);
on a laptop keep it plugged in and do not close the lid.
"""

import argparse
import sys

import torch

from src.config import CFG, set_seed
from src.data_loading import setup_data
from src.diffusion import GaussianDiffusion, save_forward_preview
from src.text_encoder import TextEncoder
from src.training import get_device, train_loop
from src.unet import TextConditionedUNet, UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uncond", action="store_true", help="train the unconditional baseline")
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    parser.add_argument("--steps", type=int, default=CFG.train_steps, help="max total optimizer steps (early stopping may end sooner)")
    parser.add_argument("--allow-cpu", action="store_true", help="train on the CPU if no GPU is available")
    parser.add_argument("--run-name", default=None,
                        help="checkpoint folder (default: cond / uncond), e.g. cond_noshuffle")
    parser.add_argument("--no-pooled", action="store_true",
                        help="ablation: no pooled text vector added to the time embedding (cross-attention only)")
    args = parser.parse_args()
    if args.uncond and args.no_pooled:
        parser.error("--no-pooled only applies to the conditional model")
    run = args.run_name or ("uncond" if args.uncond else "cond_nopooled" if args.no_pooled else "cond")

    # A Python without the GPU build of PyTorch would silently train on the CPU
    if get_device().type == "cpu" and not args.allow_cpu:
        sys.exit(f"No CUDA or MPS GPU available to PyTorch {torch.__version__} of {sys.executable}.\n"
                 "Run with the Python of the venv (venv/Scripts/python.exe on Windows, "
                 "venv/bin/python on macOS), or pass --allow-cpu to train on the CPU.")

    set_seed()

    # Effettua il data loading, fa preprocessing (normalizzazione, sfondo, resize, conversione RGB), costruisce il tokenizer
    loaders, tokenizer = setup_data() 
    # (!) tokenizer serve solo per vocab_size e max_len
    # (!) loaders viene usata per estrarre: images, labels, ids, mask, captions

    # Intermediate forward-diffusion steps of one training image, for the report
    images, labels, ids, mask, captions = next(iter(loaders["train"]))
    save_forward_preview(images[0], captions[0], run_name=run)

    diffusion = GaussianDiffusion()

    if args.uncond:
        model = UNet()
        train_loop(model, diffusion, loaders["train"], run_name=run, steps=args.steps, resume=args.resume,
                   val_loader=loaders["val"])
        return

    # Vocabulary size and max length come from the tokenizer built on the train split
    model = TextConditionedUNet(TextEncoder(len(tokenizer), tokenizer.max_len),
                                UNet(context_dim=CFG.text_dim, use_pooled=not args.no_pooled))
    print(model.parameter_summary())
    # Fixed prompts for the sample grids: the first validation captions
    # (only used to look at the samples, never to train or build the vocabulary)
    val = loaders["val"].dataset
    preview_captions = [val.dataset.rows[i]["caption"] for i in val.indices[:CFG.n_preview_samples]]
    train_loop(model, diffusion, loaders["train"], run_name=run, steps=args.steps, resume=args.resume,
               conditional=True, preview_cond=tokenizer(preview_captions), val_loader=loaders["val"])


if __name__ == "__main__":
    main()
