"""Generate avatars from a free-text prompt with the trained conditional model.

Loads the EMA weights of checkpoints/cond/<dataset>/<resolution>px/best.pt (the
checkpoint with the lowest validation loss; last.pt if there is no best.pt) and
the vocabulary built on that dataset's train split, tokenizes the prompt and
runs the reverse diffusion loop of src/diffusion.py with classifier-free guidance.

Run from the project root:
    py generate.py "a cartoon avatar with short red hair, pale skin, round face, green eyes, no glasses, no facial hair"
    py generate.py "<prompt>" --seed 42 --n 4 --guidance 5
    py generate.py "<prompt>" --ckpt checkpoints/cond/10k/64px/last.pt   # another checkpoint
    py generate.py --gui                                            # Gradio web demo

Prompts: the model was trained on complete captions with a fixed template,
"a cartoon avatar with <hair>, <skin>, <face>, <eyes>, <glasses>, <facial hair>".
Prompts in the same format work best; partial prompts are out of distribution,
and words not in the training vocabulary are mapped to <unk> (a warning is shown).

Reproducibility: the same (prompt, seed, n, guidance) always gives the same
images, because the seed fixes the starting noise and every intermediate noise
(see GaussianDiffusion.sample). Changing n changes the batch, hence the images.
"""

import argparse
import os

import numpy as np
import torch

from src.config import CFG, set_seed
from src.diffusion import GaussianDiffusion, to_display
from src.text_encoder import TextEncoder
from src.tokenizer import WordTokenizer, split_words
from src.training import get_device, save_grid
from src.unet import TextConditionedUNet, UNet



def default_ckpt(run, resolution=CFG.resolution):
    """best.pt of `run` (lowest val loss, see src/validation.py) if it exists, else last.pt."""
    folder = os.path.join(CFG.checkpoints_dir, run, CFG.dataset_name, f"{resolution}px")
    best = os.path.join(folder, "best.pt")
    return best if os.path.exists(best) else os.path.join(folder, "last.pt")


CKPT_PATH = default_ckpt("cond")
DEFAULT_PROMPT = ("a cartoon avatar with short red hair, pale skin, round face, green eyes, "
                  "no glasses, no facial hair")


def load_model(ckpt_path=CKPT_PATH, device=None):
    """Rebuild the conditional model, load its EMA weights.

    Returns (model, tokenizer, diffusion, resolution, device). The vocabulary
    is the one saved by build_tokenizer (train split only), so the token ids
    are the same as during training. The noise schedule and the resolution
    are read from the config saved in the checkpoint, not from the current
    CFG, so that editing config.py after training cannot silently change
    the sampler.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}: train the conditional model "
                                f"(python train.py) or pass another one with --ckpt. "
                                f"Active dataset: {CFG.dataset_name}.")
    device = device or get_device()
    tokenizer = WordTokenizer.load()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # The pooled-text path is absent in the "no pooled" ablation: read it from the weights
    use_pooled = "unet.text_to_time.weight" in ckpt["ema"]
    model = TextConditionedUNet(TextEncoder(len(tokenizer), tokenizer.max_len),
                                UNet(context_dim=CFG.text_dim, use_pooled=use_pooled))
    model.load_state_dict(ckpt["ema"])  # EMA weights: the ones used for sampling
    model.to(device).eval()

    cfg = ckpt["config"]
    resolution = cfg["resolution"]
    diffusion = GaussianDiffusion(kind=cfg["beta_schedule"], T=cfg["diffusion_steps"]).to(device)
    # to_display/save_grid use CFG.normalize_range: warn if training used another range
    if tuple(cfg["normalize_range"]) != tuple(CFG.normalize_range):
        print(f"Warning: checkpoint trained with normalize_range {tuple(cfg['normalize_range'])}, "
              f"current CFG has {tuple(CFG.normalize_range)}: displayed colors will be wrong")
    print(f"Loaded {ckpt_path} (step {ckpt['step']}, {resolution}x{resolution}, "
          f"{cfg['beta_schedule']} schedule T={cfg['diffusion_steps']}, "
          f"{model.count_parameters():,} parameters{'' if use_pooled else ', no pooled text'}) on {device}")
    return model, tokenizer, diffusion, resolution, device


def prompt_warnings(tokenizer, prompt):
    """Problems of a prompt w.r.t. the training vocabulary (list of messages)."""
    warnings = []
    unknown = tokenizer.unknown_words(prompt)
    if unknown:
        warnings.append(f"words not in the training vocabulary (mapped to <unk>): {', '.join(unknown)}")
    n_tokens = len(split_words(prompt)) + 2  # + <bos>, <eos>
    if n_tokens > tokenizer.max_len:
        warnings.append(f"prompt too long ({n_tokens} tokens > max_len {tokenizer.max_len}): truncated")
    return warnings


def generate(model, tokenizer, diffusion, resolution, device, prompt, seed=0, n=8,
             guidance=CFG.guidance_scale):
    """Generate n images for `prompt`. Returns (images (n, 3, H, W) in [-1, 1], seconds, warnings)."""
    warnings = prompt_warnings(tokenizer, prompt)
    ids, mask = tokenizer([prompt] * n)  # same prompt for every image of the batch
    images, seconds = diffusion.sample(model, n, resolution, seed=seed, device=device,
                                       ids=ids.to(device), mask=mask.to(device),
                                       guidance_scale=guidance)
    return images.cpu(), seconds, warnings


def to_uint8(image, upscale=8):
    """(3, H, W) in [-1, 1] -> (H*upscale, W*upscale, 3) uint8, nearest upscaling for display."""
    array = (to_display(image) * 255).round().astype(np.uint8)
    return array.repeat(upscale, axis=0).repeat(upscale, axis=1)


def output_path(prompt, seed, guidance):
    """Default PNG path: the prompt words in the name, so different prompts do not overwrite each other."""
    slug = "_".join(w for w in split_words(prompt) if w != ",")[:60] or "empty"
    return os.path.join(CFG.figures_dir, "generated", f"{slug}_seed{seed}_w{guidance}.png")


def run_cli(args):
    model, tokenizer, diffusion, resolution, device = load_model(args.ckpt)
    images, seconds, warnings = generate(model, tokenizer, diffusion, resolution, device,
                                         args.prompt, args.seed, args.n, args.guidance)
    for warning in warnings:
        print(f"Warning: {warning}")
    path = args.out or output_path(args.prompt, args.seed, args.guidance)
    save_grid(images, path, titles=[f"seed {args.seed} #{i}" for i in range(args.n)],
              ncols=min(args.n, 8))
    print(f"'{args.prompt}': {args.n} images in {seconds:.1f}s -> {path}")


def run_gui(args):
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("Gradio is not installed: pip install gradio (only needed for --gui)")

    model, tokenizer, diffusion, resolution, device = load_model(args.ckpt)

    def demo(prompt, seed, n, guidance):
        images, seconds, warnings = generate(model, tokenizer, diffusion, resolution, device,
                                             prompt, int(seed), int(n), float(guidance))
        info = " | ".join([f"{int(n)} images in {seconds:.1f}s"] + warnings)
        return [to_uint8(img) for img in images], info

    gr.Interface(
        fn=demo,
        inputs=[gr.Textbox(label="Prompt", value=DEFAULT_PROMPT),
                gr.Number(label="Seed", value=123, precision=0),
                gr.Slider(1, 16, value=1, step=1, label="Images"),
                gr.Slider(1.0, 8.0, value=CFG.guidance_scale, step=0.5, label="Guidance scale")],
        outputs=[gr.Gallery(label="Generated avatars", columns=4), gr.Textbox(label="Info")],
        title="Tiny Text-Conditioned Avatar Diffusion",
        description=f"Vocabulary: {len(tokenizer)} tokens, built on the train split only. "
                    f"Best results with complete captions in the dataset format.",
    ).launch(share=args.share)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="?", help="caption to generate from (not needed with --gui)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=8, help="number of images")
    parser.add_argument("--guidance", type=float, default=CFG.guidance_scale, help="CFG weight w (1 = no guidance)")
    parser.add_argument("--ckpt", default=CKPT_PATH)
    parser.add_argument("--out", default=None, help="output PNG path")
    parser.add_argument("--gui", action="store_true", help="launch the Gradio web demo")
    parser.add_argument("--share", action="store_true", help="public Gradio link (useful on Colab)")
    args = parser.parse_args()

    set_seed()
    if args.gui:
        run_gui(args)
    elif args.prompt:
        run_cli(args)
    else:
        parser.error("give a prompt or use --gui")


if __name__ == "__main__":
    main()
