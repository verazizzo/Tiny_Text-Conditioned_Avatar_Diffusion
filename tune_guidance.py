"""Choose the classifier-free guidance scale w on the VALIDATION split.

The guidance scale is a model choice, so it must not be picked by looking at
the test or OOD sets (that would leak them into the final numbers). For each
candidate w, the conditional model generates image i from the caption of val
image i, and the generated set is compared with the real val images:
- KID / FID (same implementation as evaluation.py): quality and match to
  the val distribution; the best w is the one with the lowest KID (the more
  reliable of the two at our sample sizes);
- diversity across seeds (LPIPS, pixel RMS) on a few val prompts: higher w
  pushes towards the prompt but usually reduces diversity, so the trade-off
  is reported next to KID.
Test and OOD are never loaded here. evaluation.py then uses best_guidance by
default, if it was computed for the same checkpoint and step.

Outputs: results/val_guidance_<dataset>_<res>px.json and .md (+ _<tag> with --tag), cached samples
in <checkpoint folder>/eval_samples/ (names <best|last>_s<step>_val_...), grids in figures/eval/<dataset>/.

Run from the project root:
    py tune_guidance.py
    py tune_guidance.py --guidances 1,2,3,5 --n-val 500
    py tune_guidance.py --guidances 1,3 --n-val 64 --batch 32 --n-prompts 1 --seeds 2   # quick check
"""

import argparse
import json
import os

import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from evaluation import (RESULTS_DIR, cached, evaluate_diversity, load_real_images, load_split, mean_of,
                        quality, sample_images, sample_names, val_guidance_path)
from generate import CKPT_PATH, load_model
from src.config import CFG, set_seed
from src.training import get_device
from utils.build_legend import load_captions


def markdown_table(r):
    lines = [f"## Guidance scale on the val split (n = {r['n_val']}, {r['ckpt']}, step {r['step']})", "",
             "| w | FID | KID (x1e3) | LPIPS | pixel RMS |", "|---|---|---|---|---|"]
    for row in r["candidates"]:
        best = " **best**" if row["guidance"] == r["best_guidance"] else ""
        lines.append(f"| {row['guidance']:g}{best} | {row['fid']:.2f} | "
                     f"{1e3 * row['kid']:.2f} +- {1e3 * row['kid_std']:.2f} | "
                     f"{row['diversity']['lpips']:.4f} | {row['diversity']['pixel_rms']:.4f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=CKPT_PATH, help="conditional checkpoint")
    parser.add_argument("--guidances", default="1,2,3,5", help="comma-separated candidate values of w")
    parser.add_argument("--n-val", type=int, default=500, help="val images (and captions) per candidate")
    parser.add_argument("--batch", type=int, default=64, help="sampling batch size")
    parser.add_argument("--n-prompts", type=int, default=4, help="val prompts for the diversity")
    parser.add_argument("--seeds", type=int, default=4, help="seeds per diversity prompt")
    parser.add_argument("--regenerate", action="store_true", help="ignore the cached samples")
    parser.add_argument("--tag", default="",
                        help="suffix of the output files (ablations), read by evaluation.py --tag")
    args = parser.parse_args()
    guidances = [float(g) for g in args.guidances.split(",")]

    set_seed()
    device = get_device()
    rows = load_captions()
    val_idx = load_split(rows)["val"][:args.n_val] # taglia i primi 500 indici
    model, tokenizer, diffusion, resolution, device = load_model(args.ckpt, device)
    step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]
    cache, fig = sample_names(args.ckpt, step)
    real = load_real_images(resolution, val_idx) # load val_idx preprocessed images
    captions = [rows[i]["caption"] for i in val_idx]
    prompts = captions[:args.n_prompts] # take 4 prompts and for each one generate with 4 different seeds
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()

    candidates = []
    for w in guidances:
        print(f"Val samples: {len(val_idx)} captions, guidance {w:g}")
        # gen = val_idx (500) images generated with forward diffusion
        gen = cached(f"{cache}_val_n{len(val_idx)}_w{w:g}",
                     lambda: sample_images(model, diffusion, resolution, device, len(val_idx), args.batch,
                                           tokenizer, captions, w), args.regenerate)
        suffix = f"_val_diversity_p{len(prompts)}_s{args.seeds}_w{w:g}"
        # get the diversity metrics on the 4 prompts x 4 seeds
        per_prompt = evaluate_diversity(model, tokenizer, diffusion, resolution, device, prompts, args.seeds, w,
                                        cache + suffix, fig + suffix, lpips, args.regenerate)
        candidates.append({"guidance": w, **quality(gen, real, device), "diversity": mean_of(per_prompt)})

    # choose the guidance (w) candidate with the lowest KID
    best = min(candidates, key=lambda c: c["kid"])
    results = {"ckpt": args.ckpt, "step": step, "resolution": resolution, "n_val": len(val_idx),
               "seeds": args.seeds, "n_prompts": len(prompts), "criterion": "lowest KID on val",
               "best_guidance": best["guidance"], "candidates": candidates}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = val_guidance_path(resolution, args.tag)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    report = markdown_table(results)
    with open(path.replace(".json", ".md"), "w") as f:
        f.write(report + "\n")
    print("\n" + report + f"\n\nBest guidance on val: {best['guidance']:g} -> {path}")


if __name__ == "__main__":
    main()
