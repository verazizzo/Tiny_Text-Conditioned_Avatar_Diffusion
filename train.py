"""Training entry point: prepares the data, then trains the model.

Two models (the two minimum experiments of the brief):
- conditional (default): Transformer text encoder + U-Net with cross-attention,
  trained with classifier-free guidance (run "cond");
- unconditional baseline (--uncond): the same U-Net without text (run "uncond").

Run from the project root:
    py train.py                 # conditional model, from scratch
    py train.py --uncond        # unconditional baseline
    py train.py --resume        # continue from checkpoints/<run>/<dataset>/<resolution>px/last.pt
    py train.py --steps 20000   # override CFG.train_steps
"""

import argparse

from src.config import CFG, set_seed
from src.data_loading import setup_data
from src.diffusion import GaussianDiffusion, save_forward_preview
from src.text_encoder import TextEncoder
from src.training import train_loop
from src.unet import TextConditionedUNet, UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uncond", action="store_true", help="train the unconditional baseline")
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    parser.add_argument("--steps", type=int, default=CFG.train_steps, help="total optimizer steps")
    args = parser.parse_args()

    set_seed()
    loaders, tokenizer = setup_data()

    # Intermediate forward-diffusion steps of one training image, for the report
    images, labels, ids, mask, captions = next(iter(loaders["train"]))
    save_forward_preview(images[0], captions[0], run_name="cond" if not args.uncond else "uncond")

    diffusion = GaussianDiffusion()
    if args.uncond:
        model = UNet()
        train_loop(model, diffusion, loaders["train"], run_name="uncond", steps=args.steps, resume=args.resume)
        return

    # Vocabulary size and max length come from the tokenizer built on the train split
    model = TextConditionedUNet(TextEncoder(len(tokenizer), tokenizer.max_len), UNet(context_dim=CFG.text_dim))
    print(model.parameter_summary())
    # Fixed prompts for the sample grids: the first validation captions
    # (only used to look at the samples, never to train or build the vocabulary)
    val = loaders["val"].dataset
    preview_captions = [val.dataset.rows[i]["caption"] for i in val.indices[:CFG.n_preview_samples]]
    train_loop(model, diffusion, loaders["train"], run_name="cond", steps=args.steps, resume=args.resume,
               conditional=True, preview_cond=tokenizer(preview_captions))


if __name__ == "__main__":
    main()
