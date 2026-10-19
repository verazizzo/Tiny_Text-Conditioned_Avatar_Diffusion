"""Evaluation of the trained models: image quality, diversity across seeds, cost.

Compares the conditional model (checkpoints/cond/<dataset>/<res>px/best.pt) with the
unconditional baseline (checkpoints/uncond/<dataset>/<res>px/best.pt) on the two test
sets of the compositional split saved in cache/split.csv (best.pt = lowest
validation loss, see src/validation.py; last.pt if there is none):
- ordinary test ("test"): attribute combinations also seen in training;
- compositional OOD ("ood"): images with at least one held-out attribute pair
  (CFG.heldout_pairs), never seen together in training.
The conditional model generates image i from the caption of real image i, so
each generated set should match the real set of the same split. The baseline
cannot follow captions: the same unconditional samples are compared with both.

Metrics (the mandatory ones of the brief, sec. 7, plus conditioning):

1. Image quality: FID and KID with torchmetrics (backend torch-fidelity).
   Features: pool3 layer (2048-d) of Inception-v3 pretrained on ImageNet.
   This pretrained network is used ONLY to measure, never in the generator.
   Images are passed as uint8 (N, 3, H, W) in [0, 255]; torchmetrics resizes
   them to 299x299 internally (bilinear), as in the reference implementation.
   - FID (Heusel et al. 2017): Frechet distance between Gaussians fitted to the
     real and generated features. With fewer images (~1000) than features
     (2048) the covariance estimate is rank-deficient and FID is biased upwards,
     the more the smaller n: FID values are compared only at equal n. By default
     --n-samples covers the whole OOD split (3195 on 100k, above 2048).
   - Common n: every row of the main table (reference, cond, uncond; test and
     OOD) uses the same n_fid = min(test, OOD) images (after --n-samples), so
     the test-vs-OOD gap is not an artefact of the sample size. The larger split
     (test) is subsampled once with a fixed seed (CFG.seed), using the same
     positions for generated and real images so the pairs (generated i, real i)
     are kept. KID is unbiased, but is computed at the same n for consistency.
     The test at its full n is reported apart ("quality_full_n") and must not
     be compared with OOD.
   - KID (Binkowski et al. 2018): unbiased MMD^2 with the polynomial kernel
     (x.y / d + 1)^3, averaged over 50 random subsets of min(1000, n/2) images
     (mean +- std; the std is the spread of one subset estimate, it depends on
     the subset size, not on n, and is not the standard error of the mean); the more
     reliable of the two at our sample sizes. Generated image i and real image i
     share the caption, so they are not independent as the estimator assumes.
     torchmetrics draws the real and generated subsets with two independent
     permutations, so a same-caption pair (i, i) is only a fraction 1/n of the
     cross terms k(x, y): the resulting downward bias is negligible (~0.1% at
     n = 1000) and all images are used.
   - Reference: the same metrics between random REAL train images (same number)
     and the real test / OOD images, i.e. the value of a "perfect" generator
     with this sample size.
   Caveat: avatars are 32/64px upscaled to 299px, far from ImageNet; values are
   meaningful only for comparing our models with each other (same real sets,
   same sample sizes), not with FID values reported for other datasets.

2. Diversity across seeds. For a few test and OOD prompts (the OOD ones cover
   every held-out pair), each prompt is sampled with --seeds seeds. Reported:
   mean pairwise LPIPS (Zhang et al. 2018, AlexNet backbone, via torchmetrics)
   and mean pairwise RMS pixel distance (images in [-1, 1]). The same values on
   groups of random real test images give the diversity of unrelated avatars
   (upper reference). Low values = mode collapse, values close to the
   reference = the prompt barely constrains the image. Images smaller than
   64px are upscaled (nearest) to 64px for LPIPS, otherwise AlexNet reduces
   them to 1x1 maps.

3. Cost: parameter count (total, text encoder, U-Net), checkpoint size,
   sampling time of the full T-step sampler (1 image and a batch, after a
   warm-up pass) and peak GPU memory allocated during sampling (CUDA only).

4. Conditioning: attribute accuracy. An attribute classifier trained from
   scratch on the real train images (src/attribute_classifier.py,
   train_classifier.py) reads the captioned attributes back from each image;
   they are compared with the caption the image was generated from. Reported
   per attribute, as mean accuracy, as exact match (all attributes right) and,
   on OOD, for every held-out pair: both attributes right together (the direct
   answer to the compositional question) and each alone. Rows: the real
   test/OOD images (ceiling: classifier errors), the conditional model, and
   the unconditional samples scored against the same captions (floor: what
   matching a caption by chance gives). Attributes that are not in the caption
   (glasses color without glasses, hair color of the bald head, eye color
   behind sunglasses: invisible, so not captioned) are not scored. Skipped with
   a warning if the classifier checkpoint does not exist.

Model choices are made on the val split, never here: the checkpoint (best.pt,
chosen by val loss during training) and the guidance scale (default: the one
chosen on val by tune_guidance.py for the same checkpoint, else
CFG.guidance_scale). Test and OOD are only measured, once.

Reproducibility: fixed seeds (sampling seed CFG.seed + batch index, random
subsets). Generated images are cached as uint8 in <checkpoint folder>/eval_samples/
(name = checkpoint file, step, split, number of images, guidance: see
sample_names), so the metrics can be
recomputed without sampling again (--regenerate to resample).

Outputs: results/eval_<dataset>_<res>px.json and .md (+ _<tag> with --tag, for ablations),
grids in figures/eval/<dataset>/.

Run from the project root:
    py evaluation.py
    py evaluation.py --n-samples 500 --seeds 4
    py evaluation.py --n-samples 64 --seeds 2 --n-prompts 1 --batch 32   # quick check
"""

import argparse
import gc
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from generate import CKPT_PATH, DEFAULT_PROMPT, default_ckpt, load_model
from src.attribute_classifier import (ATTRIBUTES, accuracy_report, classifier_ckpt, load_classifier,
                                      make_targets, predict)
from src.config import CFG, set_seed
from src.data_loading import has_pair, load_split  # load_split also imported from here by other scripts
from src.diffusion import GaussianDiffusion
from src.preprocessing import load_preprocessed_images
from src.training import get_device, save_grid
from src.unet import UNet
from utils.build_legend import legend_name, load_captions, load_legend

RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(CFG.figures_dir, "eval", CFG.dataset_name)
KID_SUBSETS = 50
# Subset size m = min(KID_SUBSET_SIZE, n // 2), as torch-fidelity's default 1000. Each subset
# estimate uses only its m x m pairs and its std (the reported +-) falls roughly as 1/m, not
# with n: at m = 100 it hid the cond-vs-uncond gap on the test. m <= n/2 keeps the subsets
# different (at m = n all 50 are the same set and the std is 0).
KID_SUBSET_SIZE = 1000
# Default --n-samples: the whole OOD split (it sets the common n of the main table, so more
# test images would only feed quality_full_n), but at least this many: 1000 on 10k (OOD 459,
# test 954 at full n), 3195 on 100k (n > 2048 Inception features: FID out of the
# rank-deficient regime).
MIN_N_SAMPLES = 1000
METRIC_BATCH = 200


def tag_suffix(tag):
    """'' or '_<tag>': output files of an ablation (--tag) never overwrite the main run's."""
    return f"_{tag}" if tag else ""


def val_guidance_path(resolution, tag=""):
    """Results of tune_guidance.py (guidance scale chosen on the val split)."""
    return os.path.join(RESULTS_DIR, f"val_guidance_{CFG.dataset_name}_{resolution}px{tag_suffix(tag)}.json")


def resolve_guidance(cli_value, resolution, ckpt_path, step, tag=""):
    """(guidance, source): the --guidance value, else the one chosen on val for
    this checkpoint by tune_guidance.py, else CFG.guidance_scale."""
    if cli_value is not None:
        return cli_value, "cli"
    path = val_guidance_path(resolution, tag)
    if os.path.exists(path):
        with open(path) as f:
            tuned = json.load(f)
        same = (os.path.abspath(tuned["ckpt"]) == os.path.abspath(ckpt_path) and tuned["step"] == step)
        if same:
            return tuned["best_guidance"], "val"
        print(f"Warning: {path} was computed for another checkpoint ({tuned['ckpt']}, step "
              f"{tuned['step']}): run tune_guidance.py again. Using CFG.guidance_scale")
    return CFG.guidance_scale, "config"


# ---------------------------------------------------------------- data

def load_real_images(resolution, indices, rows=None):
    """Real images as uint8 (N, 3, H, W), from the preprocessed cache at the checkpoint resolution
    (checked against the current preprocessing parameters and captions.csv rows)."""
    images = load_preprocessed_images(rows, resolution)[np.asarray(indices)] # seleziona solo gli indici passati
    # mettili in memoria contigua, converti npy -> tensori, NHWC -> NCHW, rimetti in memoria contigua
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()


def to_uint8(x):
    """float (N, 3, H, W) in CFG.normalize_range -> uint8 (N, 3, H, W)."""
    low, high = CFG.normalize_range
    # minmax in [-1, 1], taglia al di fuori di [0,-1], *255
    # il clamp*255 serve quando restituiamo le immagini in uint8
    return (((x - low) / (high - low)).clamp(0, 1) * 255).round().byte().cpu() 


def to_float(x):
    """uint8 (N, 3, H, W) -> float in CFG.normalize_range (as the model sees images)."""
    low, high = CFG.normalize_range
    return x.float() / 255 * (high - low) + low


# ---------------------------------------------------------------- sampling

def cond_kwargs(tokenizer, captions, device, guidance):
    ids, mask = tokenizer(list(captions))
    return {"ids": ids.to(device), "mask": mask.to(device), "guidance_scale": guidance}


def sample_images(model, diffusion, resolution, device, n, batch, tokenizer=None, captions=None, guidance=1.0):
    """n images as uint8, in batches with seed CFG.seed + batch index; image i from captions[i] if given."""
    out = []
    for b, start in enumerate(range(0, n, batch)):
        k = min(batch, n - start)
        kwargs = cond_kwargs(tokenizer, captions[start:start + k], device, guidance) if captions else {}
        x, seconds = diffusion.sample(model, k, resolution, seed=CFG.seed + b, device=device, **kwargs)
        out.append(to_uint8(x))
        print(f"  {start + k}/{n} images ({seconds:.1f}s)")
    return torch.cat(out)


def cached(path, make, regenerate=False):
    """Load <path>.npy, or build it with make() and save it."""
    path = path + ".npy"
    if os.path.exists(path) and not regenerate:
        print(f"Cached samples {path}")
        return torch.from_numpy(np.load(path))
    images = make()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, images.numpy())
    return images


def sample_names(ckpt_path, step):
    """(cache prefix, figure prefix) for the samples of a checkpoint: the cache
    lives in <checkpoint folder>/eval_samples/, the figure name carries the run
    folder (e.g. cond_10k_64px), so different models never share a file."""
    folder, file = os.path.split(os.path.abspath(ckpt_path))
    stem = f"{os.path.splitext(file)[0]}_s{step}"
    rel = os.path.relpath(folder, os.path.abspath(CFG.checkpoints_dir))
    run = os.path.basename(folder) if rel.startswith("..") else rel.replace(os.sep, "_")
    return os.path.join(folder, "eval_samples", stem), f"{run}_{stem}"


def load_uncond(path, device):
    """Unconditional baseline: UNet without text, EMA weights, schedule from its saved config."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet()
    model.load_state_dict(ckpt["ema"])
    cfg = ckpt["config"]
    diffusion = GaussianDiffusion(kind=cfg["beta_schedule"], T=cfg["diffusion_steps"]).to(device)
    return model.to(device).eval(), diffusion, cfg["resolution"], ckpt["step"]


# ---------------------------------------------------------------- quality

def update(metric, images, real, device):
    for s in range(0, len(images), METRIC_BATCH):
        metric.update(images[s:s + METRIC_BATCH].to(device), real=real)


def kid_subset_size(n):
    return min(KID_SUBSET_SIZE, n // 2)


def quality(gen, real, device):
    """FID and KID between two sets of the same size n. gen, real: uint8 (N, 3, H, W)."""
    # assertion error: se condizione vera continua sotto, altrimenti lancia errore a destra
    assert len(gen) == len(real), f"quality() needs sets of equal size, got {len(gen)} and {len(real)}"
    n = len(gen)
    # MPS does not support float64 (used internally by FID/KID for the covariance and the kernel)
    metric_device = torch.device("cpu") if device.type == "mps" else device
    fid = FrechetInceptionDistance(feature=2048).to(metric_device)
    kid = KernelInceptionDistance(subsets=KID_SUBSETS, subset_size=kid_subset_size(n)).to(metric_device)
    for metric in (fid, kid):
        update(metric, real, True, metric_device)
        update(metric, gen, False, metric_device)
    kid_mean, kid_std = kid.compute()
    return {"n": n, "fid": fid.compute().item(), "kid": kid_mean.item(), "kid_std": kid_std.item(),
            "kid_subset_size": kid_subset_size(n)}


# ---------------------------------------------------------------- diversity

def group_diversity(images, lpips, device):
    """Mean pairwise LPIPS and RMS pixel distance of a group of given uint8 images (S, 3, H, W)."""
    x = to_float(images).to(device)
    # sfrutta matrice triangolare superiore per prendere indici a coppie
    pairs = torch.triu_indices(len(x), len(x), 1) # offset 1 non prende diagonale principale
    # pairs è due array: [[righe], [colonne]], dove indici uguali -> coppie
    rms = (x[pairs[0]] - x[pairs[1]]).pow(2).flatten(1).mean(1).sqrt().mean().item()
    x01 = images.float().to(device) / 255  # LPIPS with normalize=True expects [0, 1]
    if x01.shape[-1] < 64: # controlla risoluzione guardando W
        x01 = F.interpolate(x01, size=64, mode="nearest") # se <64 ingrandisci con interpolazione
    with torch.no_grad():
        # calcola la metrica LPIPS per ogni 'pairs' possibile (i,j)
        values = [lpips(x01[i:i + 1], x01[j:j + 1]).item() for i, j in pairs.T.tolist()]
    return {"lpips": float(np.mean(values)), "pixel_rms": rms}


def pick_prompts(rows, splits, n):
    """n test captions and n OOD captions; the OOD ones go round-robin over the held-out pairs
    (an image is in the pool of a pair only if the pair is visible, i.e. captioned)."""
    legend = load_legend()
    test = [rows[i]["caption"] for i in splits["test"][:n]] # prende n test captions
    # pools = indici immagini OOD, è una lista contenente delle liste di indici con ogni coppia held-out
    pools = [[i for i in splits["ood"] if has_pair(rows[i], pair, legend)] for pair in CFG.heldout_pairs] 
    # prende n OOD captions
    ood = [
        # Estrae la caption dalla riga individuata tramite gli indici calcolati nei pool
        rows[pools[k % len(pools)][k // len(pools)]]["caption"]
        for k in range(n)  # Itera complessivamente per n volte (k da 0 a n-1)
        if (
            # Esegue solo se l'indice interno non supera la lunghezza del pool corrente
            k // len(pools) < len(pools[k % len(pools)])
        )  
    ]
    return test, ood


def evaluate_diversity(model, tokenizer, diffusion, resolution, device, prompts, n_seeds, guidance,
                       cache_path, grid_name, lpips, regenerate):
    """Sample every prompt with n_seeds seeds. Returns per-prompt diversity calling group_diversity() and saves a grid."""
    def make_all():
        groups = []
        for s in range(n_seeds):
            x, _ = diffusion.sample(model, len(prompts), resolution, seed=CFG.seed + s, device=device,
                                    **cond_kwargs(tokenizer, prompts, device, guidance))
            groups.append(to_uint8(x))
        return torch.stack(groups, dim=1)  # (P, S, 3, H, W)

    images = cached(cache_path, make_all, regenerate)
    per_prompt = [{"prompt": p, **group_diversity(g, lpips, device)} for p, g in zip(prompts, images)]
    titles = [f"seed {CFG.seed + s}" if p == 0 else "" for p in range(len(prompts)) for s in range(n_seeds)]
    save_grid(to_float(images.flatten(0, 1)), os.path.join(FIGURES_DIR, grid_name + ".png"), titles, ncols=n_seeds)
    return per_prompt


def mean_of(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in ("lpips", "pixel_rms")}


# ---------------------------------------------------------------- conditioning

def pair_label(pair, legend):
    """Readable name of a held-out pair, e.g. 'red hair_color + green eye_color'."""
    return " + ".join(f"{legend_name(legend, attr, value)} {attr}" for attr, value in pair)


# ---------------------------------------------------------------- cost

def benchmark(model, diffusion, resolution, device, n, tokenizer=None, guidance=None):
    """Time of the full T-step sampler for n images and peak GPU memory (MiB, CUDA only)."""
    kwargs = cond_kwargs(tokenizer, [DEFAULT_PROMPT] * n, device, guidance) if tokenizer else {}
    # Warm-up forward pass: CUDA/cuDNN initialisation is not timed
    with torch.no_grad():
        warm = {k: v[:1] for k, v in kwargs.items() if k != "guidance_scale"}
        model(torch.zeros(1, 3, resolution, resolution, device=device),
              torch.zeros(1, dtype=torch.long, device=device), **warm)
    if device.type == "cuda":
        gc.collect()  # free the metric networks (Inception, AlexNet) left from the quality step
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    _, seconds = diffusion.sample(model, n, resolution, seed=CFG.seed, device=device, **kwargs)
    memory = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    return {"n": n, "seconds": seconds, "seconds_per_image": seconds / n, "peak_memory_mib": memory}


# ---------------------------------------------------------------- report

def markdown_report(r):
    def quality_rows(table):
        rows = ["| model | split | n | FID | KID (x1e3) |", "|---|---|---|---|---|"]
        for label in ("reference", "cond", "uncond"):
            for split, q in table.get(label, {}).items():
                rows.append(f"| {label} | {split} | {q['n']} | {q['fid']:.2f} | "
                            f"{1e3 * q['kid']:.2f} +- {1e3 * q['kid_std']:.2f} |")
        return rows

    lines = ["## Image quality (Inception-v3 features, torchmetrics)", "",
             f"All rows at the same n = {r['settings']['fid_n']} (test subsampled to the OOD size, "
             f"seed {r['settings']['fid_subset_seed']}): test and OOD are comparable.", ""]
    lines += quality_rows(r["quality"])
    lines += ["", "### Test at its full n (NOT comparable with OOD: FID is biased by n)", ""]
    lines += quality_rows(r["quality_full_n"])

    lines += ["", f"## Diversity across {r['settings']['seeds']} seeds (mean pairwise distance)", "",
              "| set | LPIPS | pixel RMS |", "|---|---|---|"]
    for label, d in r["diversity"].items():
        d = d["mean"] if "mean" in d else d
        lines.append(f"| {label} | {d['lpips']:.4f} | {d['pixel_rms']:.4f} |")

    if r.get("conditioning"):
        lines += ["", "## Conditioning: attribute accuracy (attribute classifier trained from scratch)", "",
                  "| model | split | n | mean | exact match | " + " | ".join(ATTRIBUTES) + " |",
                  "|---|---|---|---|---|" + "---|" * len(ATTRIBUTES)]
        for label, per_split in r["conditioning"].items():
            for split, c in per_split.items():
                lines.append(f"| {label} | {split} | {c['n']} | {c['mean']:.3f} | {c['exact_match']:.3f} | "
                             + " | ".join(f"{c['per_attribute'][a]:.3f}" for a in ATTRIBUTES) + " |")
        lines += ["", "### Held-out pairs (OOD captions, images where both attributes are visible)", "",
                  "| model | pair | n | both right | first right | second right |", "|---|---|---|---|---|---|"]
        for label, per_split in r["conditioning"].items():
            for p in per_split.get("ood", {}).get("heldout_pairs", []):
                lines.append(f"| {label} | {p['label']} | {p['n']} | {p['both']:.3f} | "
                             f"{p['each'][0]:.3f} | {p['each'][1]:.3f} |")

    lines += ["", f"## Cost (T = {r['cost']['diffusion_steps']} steps, {r['cost']['device']})", "",
              "| model | parameters | checkpoint (MiB) | n | seconds | s/image | peak memory (MiB) |",
              "|---|---|---|---|---|---|---|"]
    for run, c in r["cost"]["models"].items():
        for b in c["sampling"]:
            mem = "n/a" if b["peak_memory_mib"] is None else f"{b['peak_memory_mib']:.0f}"
            lines.append(f"| {run} | {c['parameters']:,} | {c['checkpoint_mib']:.1f} | {b['n']} | "
                         f"{b['seconds']:.1f} | {b['seconds_per_image']:.3f} | {mem} |")

    trained = {run: c["training"] for run, c in r["cost"]["models"].items() if c.get("training")}
    if trained:
        lines += ["", "### Training cost (training_cost.json of each run, src/training.py)", "",
                  "| model | device | steps (timed) | training h | wall-clock h | steps/s | images/s | "
                  "peak memory allocated / reserved (MiB) |", "|---|---|---|---|---|---|---|---|"]
        fmt = lambda v, spec: "n/a" if v is None else format(v, spec)
        for run, t in trained.items():
            lines.append(f"| {run} | {t['device_name'] or t['device']} | {t['step']} ({t['steps_timed']}) | "
                         f"{t['train_seconds'] / 3600:.2f} | {t['wall_seconds'] / 3600:.2f} | "
                         f"{fmt(t['steps_per_second'], '.2f')} | {fmt(t['images_per_second'], '.0f')} | "
                         f"{fmt(t['peak_memory_allocated_mib'], '.0f')} / {fmt(t['peak_memory_reserved_mib'], '.0f')} |")
    return "\n".join(lines)


def load_training_cost(ckpt_path):
    """training_cost.json written by src/training.py next to the checkpoint, or None."""
    path = os.path.join(os.path.dirname(ckpt_path), "training_cost.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=CKPT_PATH, help="conditional checkpoint")
    parser.add_argument("--uncond-ckpt", default=None,
                        help="baseline (default checkpoints/uncond/<dataset>/<res>px/best.pt, else last.pt)")
    parser.add_argument("--skip-uncond", action="store_true", help="do not evaluate the baseline")
    parser.add_argument("--guidance", type=float, default=None,
                        help="CFG weight w (1 = none); default: chosen on val by tune_guidance.py, "
                             "else CFG.guidance_scale")
    parser.add_argument("--n-samples", type=int, default=None,
                        help=f"max generated images per split (default: the OOD size, at least {MIN_N_SAMPLES})")
    parser.add_argument("--batch", type=int, default=64,
                        help="sampling batch size (64 at 64px with guidance needs ~2 GB of GPU memory)")
    parser.add_argument("--n-prompts", type=int, default=4, help="diversity prompts per split (test, ood)")
    parser.add_argument("--seeds", type=int, default=8, help="seeds per diversity prompt")
    parser.add_argument("--classifier-ckpt", default=None,
                        help="attribute classifier (default checkpoints/classifier/<dataset>/<res>px/best.pt)")
    parser.add_argument("--regenerate", action="store_true", help="ignore the cached samples")
    parser.add_argument("--tag", default="",
                        help="suffix of the output files (ablations), e.g. noshuffle -> eval_<dataset>_<res>px_noshuffle")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    rows = load_captions()
    splits = load_split(rows)
    model, tokenizer, diffusion, resolution, device = load_model(args.ckpt, device)
    ckpt_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = ckpt_meta["step"]
    # The real images are checked against the current CFG: warn if the model was trained on others
    for key in ("background", "resize_filter"):
        trained = ckpt_meta.get("config", {}).get(key)
        if trained is not None and trained != getattr(CFG, key):
            print(f"Warning: checkpoint trained with {key}={trained!r}, current {getattr(CFG, key)!r}")
    del ckpt_meta
    args.guidance, guidance_source = resolve_guidance(args.guidance, resolution, args.ckpt, step, args.tag)
    print(f"Guidance scale {args.guidance:g} ({guidance_source})")
    w = f"w{args.guidance:g}"
    cache, fig = sample_names(args.ckpt, step) # prefissi percorso cache, nome figura

    if args.n_samples is None:
        args.n_samples = max(MIN_N_SAMPLES, len(splits["ood"]))
    eval_idx = {name: splits[name][:args.n_samples] for name in ("test", "ood")}
    # prendiamo indici di eval_idx e li sostituiamo con immagini del datasets
    real = {name: load_real_images(resolution, idx, rows) for name, idx in eval_idx.items()}

    n_fid = min(len(r) for r in real.values()) # prendiamo la lunghezza minore di immagini tra test, ood
    # crea per test e ood degli indici di img real, da 0 a n_fid
    fid_idx = {name: sorted(torch.randperm(len(r), generator=torch.Generator().manual_seed(CFG.seed))[:n_fid]
                            .tolist()) for name, r in real.items()}
    
    print(f"FID/KID at a common n = {n_fid} (sizes: " + ", ".join(f"{k} {len(v)}" for k, v in real.items()) + ")")
    results = {
        "settings": {"resolution": resolution, "cond_ckpt": args.ckpt, "cond_step": step,
                     "guidance": args.guidance, "guidance_source": guidance_source, "n_samples": args.n_samples, "seeds": args.seeds,
                     "n_prompts_per_split": args.n_prompts, "kid_subsets": KID_SUBSETS,
                     "kid_subset_size": KID_SUBSET_SIZE, "heldout_pairs": CFG.heldout_pairs,
                     "split_sizes": {k: len(v) for k, v in splits.items()},
                     "fid_n": n_fid, "fid_subset_seed": CFG.seed},
        "quality": {"reference": {}, "cond": {}}, "quality_full_n": {"reference": {}, "cond": {}},
        "diversity": {}, "conditioning": {},
        "cost": {"device": str(device), "diffusion_steps": diffusion.T, "models": {}},
    }

    # Conditioning: attribute classifier (evaluation only), caption targets of every image
    legend = load_legend()
    clf_path = args.classifier_ckpt or classifier_ckpt(resolution)
    classifier = None
    if not os.path.exists(clf_path):
        print(f"Warning: no attribute classifier at {clf_path} (run train_classifier.py): conditioning skipped")
    else:
        # On CPU: it is small, and on the GPU it would inflate the peak memory measured by benchmark()
        classifier, clf_names, clf_res = load_classifier(clf_path, torch.device("cpu"))
        if clf_res != resolution:
            print(f"Warning: classifier at {clf_res}px, model at {resolution}px: conditioning skipped")
            classifier = None
        else:
            # targets è una matrice N x l_attributes con indici dei valori
            targets = make_targets(rows, legend, clf_names)
            results["settings"]["classifier_ckpt"] = clf_path

    def conditioning(label, images, split):
        """Attribute accuracy of images[k] vs the caption of eval_idx[split][k]."""
        if classifier is None:
            return
        idx = eval_idx[split] # test, ood
        report = accuracy_report(predict(classifier, images[:len(idx)], torch.device("cpu")), targets[idx],
                                 [rows[i] for i in idx], CFG.heldout_pairs)
        for p in report["heldout_pairs"]:
            p["label"] = pair_label(p["pair"], legend) # per ogni heldout_pair aggiungi label leggibile
        results["conditioning"].setdefault(label, {})[split] = report # in caso label:{} non esista già

    for name, r in real.items():
        conditioning("real (ceiling)", r, name)

    def add_quality(label, gen, name):
        """FID/KID of gen[k] vs real[name][k]: at the common n (main table) and, for a split
        larger than n_fid, also at its full n (quality_full_n, not comparable across splits)."""
        pos = fid_idx[name] # prende indici mischiati di un set (test, ood)
        # calcoliamo con quality fid, kid per tutti gli indici in pos, poi metti in results
        results["quality"][label][name] = quality(gen[pos], real[name][pos], device)
        if len(real[name]) > n_fid: # se più immagini reali del subset scelto
            # ricalcoliamo fid e kid con test/ood set estesi
            results["quality_full_n"][label][name] = quality(gen[:len(real[name])], real[name], device)

    # Reference: random real train images vs the real test / OOD images
    generator = torch.Generator().manual_seed(CFG.seed)
    for name, r in real.items():
        # calcola FID, KID da len(r) immagini di train mischiate
        pick = torch.randperm(len(splits["train"]), generator=generator)[:len(r)].tolist()
        add_quality("reference", load_real_images(resolution, [splits["train"][i] for i in pick], rows), name)

    # Conditional model: generate image i from the caption of real image i
    for name, idx in eval_idx.items():
        print(f"Conditional samples: {name}, {len(idx)} captions, guidance {args.guidance:g}")
        captions = [rows[i]["caption"] for i in idx]
        gen = cached(f"{cache}_{name}_n{len(idx)}_{w}",
                     lambda: sample_images(model, diffusion, resolution, device, len(idx), args.batch,
                                           tokenizer, captions, args.guidance), args.regenerate)
        add_quality("cond", gen, name)
        conditioning("cond", gen, name)

    # Diversity across seeds (conditional model) + real reference
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()
    test_prompts, ood_prompts = pick_prompts(rows, splits, args.n_prompts)
    for name, prompts in (("test", test_prompts), ("ood", ood_prompts)):
        suffix = f"_diversity_{name}_p{len(prompts)}_s{args.seeds}_{w}"
        # genera args.seeds immagini per prompts e calcola group_diversity()
        per_prompt = evaluate_diversity(model, tokenizer, diffusion, resolution, device, prompts, args.seeds,
                                        args.guidance, cache + suffix, fig + suffix, lpips, args.regenerate)
        results["diversity"][f"cond, {name} prompts"] = {"mean": mean_of(per_prompt), "per_prompt": per_prompt}
    groups = []
    # Valuta diversità immagini reali casuali (metrica riferimento max)
    for _ in range(len(test_prompts) + len(ood_prompts)):
        # per ogni immagine generiamo args.seeds immagini (solo test set)
        pick = torch.randperm(len(splits["test"]), generator=generator)[:args.seeds].tolist()
        groups.append(group_diversity(load_real_images(resolution, [splits["test"][i] for i in pick], rows),
                                      lpips, device))
    results["diversity"]["random real test images"] = mean_of(groups)
    del lpips

    results["cost"]["models"]["cond"] = {
        "parameters": model.count_parameters(),
        "text_encoder_parameters": model.text_encoder.count_parameters(),
        "unet_parameters": model.unet.count_parameters(),
        "checkpoint_mib": os.path.getsize(args.ckpt) / 2 ** 20,
        "training": load_training_cost(args.ckpt),
        "sampling": [benchmark(model, diffusion, resolution, device, n, tokenizer, args.guidance)
                     for n in (1, args.batch)]}

    # carica checkpoint default unconditioned
    candidates = [args.uncond_ckpt] if args.uncond_ckpt else [
        default_ckpt("uncond", resolution),
        os.path.join(CFG.checkpoints_dir, "uncond", f"{resolution}px", "last.pt"),
        os.path.join(CFG.checkpoints_dir, "uncond", "last.pt")]
    uncond_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    if args.skip_uncond:
        pass
    elif not os.path.exists(uncond_path):
        print(f"Warning: no baseline at {uncond_path}, skipped")
    else:
        u_model, u_diffusion, u_res, u_step = load_uncond(uncond_path, device)
        if u_res != resolution:
            print(f"Warning: baseline at {u_res}px, conditional at {resolution}px: baseline skipped")
        else:
            n = max(len(r) for r in real.values())
            print(f"Unconditional samples: {n}")
            u_cache, _ = sample_names(uncond_path, u_step)
            gen = cached(f"{u_cache}_n{n}",
                         lambda: sample_images(u_model, u_diffusion, resolution, device, n, args.batch),
                         args.regenerate)
            results["quality"]["uncond"], results["quality_full_n"]["uncond"] = {}, {}
            for name in real:
                add_quality("uncond", gen, name)
            for name in real:
                conditioning("uncond (floor)", gen, name)
            results["settings"].update(uncond_ckpt=uncond_path, uncond_step=u_step)
            results["cost"]["models"]["uncond"] = {
                "parameters": u_model.count_parameters(),
                "checkpoint_mib": os.path.getsize(uncond_path) / 2 ** 20,
                "training": load_training_cost(uncond_path),
                "sampling": [benchmark(u_model, u_diffusion, resolution, device, n) for n in (1, args.batch)]}

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"eval_{CFG.dataset_name}_{resolution}px{tag_suffix(args.tag)}")
    with open(path + ".json", "w") as f:
        json.dump(results, f, indent=2)
    report = markdown_report(results)
    with open(path + ".md", "w") as f:
        f.write(report + "\n")
    print("\n" + report + f"\n\nResults -> {path}.json / .md")


if __name__ == "__main__":
    main()
