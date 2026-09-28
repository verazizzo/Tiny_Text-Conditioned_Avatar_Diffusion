"""Training entry point: prepares the data, then trains the model.

For now the model is the unconditional baseline (no text conditioning).

Run from the project root:
    py train.py                 # train from scratch
    py train.py --resume        # continue from checkpoints/uncond/last.pt
    py train.py --steps 20000   # override CFG.train_steps
"""

import argparse

from src.config import CFG, set_seed
from src.data_loading import setup_data
from src.diffusion import GaussianDiffusion, save_forward_preview
from src.training import train_loop
from src.unet import UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    parser.add_argument("--steps", type=int, default=CFG.train_steps, help="total optimizer steps")
    args = parser.parse_args()

    set_seed()
    loaders, tokenizer = setup_data()

    # Intermediate forward-diffusion steps of one training image, for the report
    images, labels, ids, mask, captions = next(iter(loaders["train"]))
    save_forward_preview(images[0], captions[0])

    # The tokenizer (len(tokenizer), tokenizer.max_len) and the batch ids/mask
    # will be used by the text encoder; the unconditional model ignores them.
    model = UNet()
    diffusion = GaussianDiffusion()
    train_loop(model, diffusion, loaders["train"], run_name="uncond", steps=args.steps, resume=args.resume)


if __name__ == "__main__":
    main()
