"""Evaluation of the trained models: quality, diversity and cost.

Compares the conditional model (checkpoints/cond/<res>px/last.pt) with the
unconditional baseline (checkpoints/uncond/<res>px/last.pt) on the two test
sets of the compositional split saved in cache/split.csv:
- ordinary test ("test"): attribute combinations that also occur in training;
- compositional OOD ("ood"): images with at least one held-out attribute pair
  (CFG.heldout_pairs), never seen together in training.
For the conditional model, the prompts are the captions of the real test/OOD
images, so the generated set should match the real set of the same split.

Metrics (the mandatory ones of the brief, sec. 7):

1. Image quality: FID and KID.
   Both compare the distribution of generated and real images in the feature
   space of a network. The standard choice, Inception-v3 pretrained on
   ImageNet, is not used: no pretrained weights appear anywhere in the
   project. Instead a small CNN (AvatarFeatureNet) is trained FROM SCRATCH on
   the real TRAIN images to classify the captioned attributes (hair style,
   hair/skin/eye color, face shape, glasses, glasses color, facial hair). Its
   256-d pooled features therefore encode exactly the factors the captions
   talk about. Its validation accuracy is reported as a sanity check. The
   numbers are NOT comparable with Inception-FID values of other papers, only
   between our models (same features, same real sets, same sample sizes).
   - FID (Heusel et al. 2017): fit a Gaussian to each feature set,
       FID = ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2)).
     Tr((S_r S_g)^(1/2)) is computed as the sum of the square roots of the
     eigenvalues of S_r^(1/2) S_g S_r^(1/2) (a symmetric PSD matrix with the
     same eigenvalues as S_r S_g), in float64 with torch.linalg.eigh.
     FID is biased for small samples: the feature size (256, not 2048) keeps
     the covariances estimable with ~500-1000 images, and every compared pair
     of sets has the same size.
   - KID (Binkowski et al. 2018): unbiased estimate of the squared MMD with the
     polynomial kernel k(x, y) = (x.y / d + 1)^3, averaged over
     KID_SUBSETS random subsets of KID_SUBSET_SIZE images (mean +- std). It is
     unbiased, so it is the more reliable of the two at our sample sizes.
     Generated image i is paired with real image i (same caption), so in each
     subset the generated and real images are taken from disjoint indices,
     which keeps the two samples independent as the estimator requires.
   - Reference: the same metrics between a random subset of REAL train
     images and the real test/OOD images (what a perfect unconditional
     generator would score with this many samples). It is not a strict floor
     for the conditional model: its sets are matched caption by caption to the
     real ones, so their attribute mix is closer than that of a random subset.

2. Diversity across seeds. For a few test and OOD prompts (the OOD ones cover
   every held-out pair), the same prompt is sampled with --seeds different
   seeds. Reported per prompt and on average: mean pairwise RMS pixel
   distance (images in [-1, 1]) and mean pairwise cosine distance of the
   features. The same quantities on groups of random real test images give the
   diversity of unrelated avatars, as an upper reference. Low values = the
   model ignores the noise (mode collapse); values close to the reference =
   the prompt barely constrains the image. The grids (prompt x seed) are
   saved for qualitative inspection.

3. Cost: parameter count (text encoder / U-Net), checkpoint size, sampling
   time of the full T-step sampler (1 image and a batch), with and without
   classifier-free guidance, and peak GPU memory allocated by PyTorch during
   sampling (model weights included; not available on CPU/MPS).

Reproducibility: fixed seeds everywhere (feature-net training, sample seeds
CFG.seed + batch index, KID subsets). Generated images are cached as uint8 in
cache/eval/ (the file name holds run, checkpoint step, split, number of images
and guidance), so the metrics can be recomputed without sampling again.

Outputs: results/eval_<res>px.json (all numbers and settings), a Markdown
table printed at the end, figures in figures/eval/.

Run from the project root:
    py evaluation.py                                # everything
    py evaluation.py --n-samples 500 --seeds 4      # cheaper
    py evaluation.py --skip-uncond --guidance 1 3 5 # guidance ablation
    py evaluation.py --n-samples 64 --seeds 2 --n-prompts 1 --timing-batch 8   # quick check

References:
[1] Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to
    a Local Nash Equilibrium", NeurIPS 2017 (FID).
[2] Binkowski et al., "Demystifying MMD GANs", ICLR 2018 (KID, polynomial
    kernel, unbiased estimator, subsets).
"""

import argparse
import csv
import json
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generate import CKPT_PATH, DEFAULT_PROMPT, load_model
from src.config import CFG, set_seed
from src.diffusion import GaussianDiffusion
from src.training import get_device
from src.unet import UNet
from utils.build_legend import load_captions

# Captioned attributes: the feature net learns to recognise these
FEATURE_ATTRS = ("hair", "hair_color", "face_color", "face_shape", "eye_color",
                 "glasses", "glasses_color", "facial_hair")
FEATURE_DIM = 256
KID_SUBSETS = 50
KID_SUBSET_SIZE = 100

EVAL_CACHE_DIR = os.path.join(CFG.cache_dir, "eval")
RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(CFG.figures_dir, "eval")


# ---------------------------------------------------------------- data

def load_split(rows):
    """{split name: list of row indices} from the saved cache/split.csv.

    The saved file is read (not recomputed) so the evaluation uses exactly
    the split the models were trained on."""
    path = os.path.join(CFG.cache_dir, "split.csv")
    with open(path, newline="") as f:
        split_of = {r["image"]: r["split"] for r in csv.DictReader(f)}
    splits = {}
    for i, row in enumerate(rows):
        splits.setdefault(split_of[row["image"]], []).append(i)
    return splits


def load_real_images(resolution):
    """uint8 (N, res, res, 3) in the order of captions.csv, at the checkpoint resolution."""
    path = os.path.join(CFG.cache_dir, f"images_{resolution}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: preprocess the images at {resolution}px first")
    return np.load(path, mmap_mode="r")


def to_tensor(images):
    """uint8 (N, H, W, 3) -> float (N, 3, H, W) in CFG.normalize_range (as src/preprocessing.normalize)."""
    low, high = CFG.normalize_range
    x = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2).float() / 255.0
    return x * (high - low) + low


def to_uint8(x):
    """float (N, 3, H, W) in CFG.normalize_range -> uint8 (N, H, W, 3)."""
    low, high = CFG.normalize_range
    x = ((x - low) / (high - low)).clamp(0, 1) * 255
    return x.round().byte().permute(0, 2, 3, 1).cpu().numpy()


def has_pair(row, pair):
    return all(row[attr] == value for attr, value in pair)


# ---------------------------------------------------------------- feature network

class AvatarFeatureNet(nn.Module):
    """Small CNN trained from scratch to classify the captioned attributes.

    4 stages of two Conv-GroupNorm-SiLU (stages 2-4 halve the resolution),
    global average pooling -> FEATURE_DIM features, one linear head per
    attribute. Only the pooled features are used for FID/KID.
    """

    def __init__(self, n_classes, width=32):
        super().__init__()
        layers, ch = [], 3
        for i, out in enumerate((width, 2 * width, 4 * width, FEATURE_DIM)):
            layers += [nn.Conv2d(ch, out, 3, stride=1 if i == 0 else 2, padding=1),
                       nn.GroupNorm(8, out), nn.SiLU(),
                       nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(8, out), nn.SiLU()]
            ch = out
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleDict({a: nn.Linear(FEATURE_DIM, n) for a, n in n_classes.items()})

    def features(self, x):
        return self.body(x).mean(dim=(2, 3))

    def forward(self, x):
        f = self.features(x)
        return {a: head(f) for a, head in self.heads.items()}


def attribute_labels(rows, indices):
    return torch.tensor([[rows[i][a] for a in FEATURE_ATTRS] for i in indices], dtype=torch.long)


@torch.no_grad()
def attribute_accuracy(net, images, labels, device, batch=500):
    """Accuracy per attribute of the feature net on (images uint8, labels)."""
    net.eval()
    correct = torch.zeros(len(FEATURE_ATTRS))
    for start in range(0, len(images), batch):
        logits = net(to_tensor(images[start:start + batch]).to(device))
        y = labels[start:start + batch]
        for j, a in enumerate(FEATURE_ATTRS):
            correct[j] += (logits[a].argmax(1).cpu() == y[:, j]).sum()
    return {a: (correct[j] / len(images)).item() for j, a in enumerate(FEATURE_ATTRS)}


def train_feature_net(real, rows, splits, resolution, device, epochs, batch=128, lr=1e-3):
    """Train AvatarFeatureNet on the TRAIN split only; val split for the accuracy."""
    with open(CFG.variants_path) as f:
        n_variants = json.load(f)
    net = AvatarFeatureNet({a: n_variants[a] for a in FEATURE_ATTRS}).to(device)
    x_train = to_tensor(real[splits["train"]]).to(device)
    y_train = attribute_labels(rows, splits["train"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(CFG.seed)

    print(f"Training the feature net on {len(x_train)} train images at {resolution}px, {epochs} epochs")
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(x_train), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            logits = net(x_train[idx])
            loss = sum(F.cross_entropy(logits[a], y_train[idx, j]) for j, a in enumerate(FEATURE_ATTRS))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"  epoch {epoch + 1:2d}  loss {total / len(order):.4f}")

    val_acc = attribute_accuracy(net, real[splits["val"]], attribute_labels(rows, splits["val"]), device)
    return net, val_acc


def get_feature_net(real, rows, splits, resolution, device, epochs, retrain=False):
    """Load the feature net of this resolution, or train and save it."""
    path = os.path.join(CFG.checkpoints_dir, "feature_net", f"{resolution}px", "last.pt")
    if os.path.exists(path) and not retrain:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = AvatarFeatureNet(ckpt["n_classes"])
        net.load_state_dict(ckpt["state_dict"])
        print(f"Loaded feature net {path}")
        info = {"path": path, "epochs": ckpt["epochs"], "val_accuracy": ckpt["val_accuracy"]}
        return net.to(device).eval(), info

    net, val_acc = train_feature_net(real, rows, splits, resolution, device, epochs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "n_classes": {a: h.out_features for a, h in net.heads.items()},
                "epochs": epochs, "val_accuracy": val_acc, "resolution": resolution}, path)
    print(f"Feature net -> {path}")
    return net.eval(), {"path": path, "epochs": epochs, "val_accuracy": val_acc}


@torch.no_grad()
def extract_features(net, images, device, batch=500):
    """Pooled features (N, FEATURE_DIM) in float64 on the CPU, from uint8 images."""
    net.eval()
    out = [net.features(to_tensor(images[s:s + batch]).to(device)).double().cpu()
           for s in range(0, len(images), batch)]
    return torch.cat(out)


# ---------------------------------------------------------------- FID / KID

def psd_sqrt(matrix):
    """Square root of a symmetric PSD matrix through its eigendecomposition."""
    eigvals, eigvecs = torch.linalg.eigh(matrix)
    return (eigvecs * eigvals.clamp(min=0).sqrt()) @ eigvecs.T


def fid(f1, f2):
    """Frechet distance between Gaussians fitted to two feature sets (N, d), float64.

    Source: eq. of sec. 3 of [1]. Tr((S1 S2)^(1/2)) = Tr((S1^(1/2) S2 S1^(1/2))^(1/2)):
    similar matrices, same eigenvalues, but the second is symmetric PSD (stable eigh)."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = torch.cov(f1.T), torch.cov(f2.T)
    root1 = psd_sqrt(s1)
    middle = root1 @ s2 @ root1
    tr_covmean = torch.linalg.eigvalsh((middle + middle.T) / 2).clamp(min=0).sqrt().sum()
    return ((mu1 - mu2) ** 2).sum().item() + (s1.trace() + s2.trace() - 2 * tr_covmean).item()


def kid(f1, f2, n_subsets=KID_SUBSETS, subset_size=KID_SUBSET_SIZE, seed=CFG.seed):
    """Unbiased MMD^2 with kernel (x.y/d + 1)^3 over random subsets: (mean, std).

    Source: sec. 4 and App. of [2] (polynomial kernel, unbiased estimator,
    average over subsets as in their reference implementation)."""
    d = f1.shape[1]
    # Generated image i comes from the caption of real image i, so x_i and y_i
    # are not independent, while the unbiased estimator assumes they are (paired
    # terms in k(x, y) bias the MMD downwards, even below 0). The two subsets are
    # therefore drawn from DISJOINT index sets: one permutation, first m indices
    # for x, the next m for y.
    m = min(subset_size, min(len(f1), len(f2)) // 2)
    generator = torch.Generator().manual_seed(seed)
    values = []
    for _ in range(n_subsets):
        perm = torch.randperm(min(len(f1), len(f2)), generator=generator)
        x, y = f1[perm[:m]], f2[perm[m:2 * m]]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1))
               + (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
               - 2 * kxy.mean())
        values.append(mmd.item())
    values = torch.tensor(values)
    return values.mean().item(), values.std().item()


def quality(f_gen, f_real):
    kid_mean, kid_std = kid(f_gen, f_real)
    return {"n_gen": len(f_gen), "n_real": len(f_real), "fid": fid(f_gen, f_real),
            "kid": kid_mean, "kid_std": kid_std}


# ---------------------------------------------------------------- sampling

def load_uncond(path, device):
    """Unconditional baseline: UNet without text, EMA weights, schedule from its config."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet()
    model.load_state_dict(ckpt["ema"])
    cfg = ckpt["config"]
    diffusion = GaussianDiffusion(kind=cfg["beta_schedule"], T=cfg["diffusion_steps"]).to(device)
    print(f"Loaded {path} (step {ckpt['step']}, {cfg['resolution']}x{cfg['resolution']}, "
          f"{model.count_parameters():,} parameters)")
    return model.to(device).eval(), diffusion, cfg["resolution"], ckpt["step"]


def find_uncond_ckpt(resolution, path=None):
    """Explicit path, else checkpoints/uncond/<res>px/last.pt, else the legacy checkpoints/uncond/last.pt."""
    candidates = [path] if path else [
        os.path.join(CFG.checkpoints_dir, "uncond", f"{resolution}px", "last.pt"),
        os.path.join(CFG.checkpoints_dir, "uncond", "last.pt"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def cond_kwargs(tokenizer, captions, device, guidance):
    ids, mask = tokenizer(list(captions))
    return {"ids": ids.to(device), "mask": mask.to(device), "guidance_scale": guidance}


def sample_images(model, diffusion, resolution, device, n, batch, tokenizer=None, captions=None,
                  guidance=1.0):
    """n images as uint8, in batches with seed CFG.seed + batch index.

    With captions (conditional model), image i is generated from captions[i]."""
    out = []
    for b, start in enumerate(range(0, n, batch)):
        k = min(batch, n - start)
        kwargs = cond_kwargs(tokenizer, captions[start:start + k], device, guidance) if captions else {}
        x, seconds = diffusion.sample(model, k, resolution, seed=CFG.seed + b, device=device, **kwargs)
        out.append(to_uint8(x))
        print(f"  {start + k}/{n} images ({seconds:.1f}s for this batch)")
    return np.concatenate(out)


def cached(name, make, regenerate=False):
    """Load cache/eval/<name>.npy, or build it with make() and save it."""
    path = os.path.join(EVAL_CACHE_DIR, name + ".npy")
    if os.path.exists(path) and not regenerate:
        print(f"Cached samples {path}")
        return np.load(path)
    images = make()
    os.makedirs(EVAL_CACHE_DIR, exist_ok=True)
    np.save(path, images)
    print(f"Samples -> {path}")
    return images


# ---------------------------------------------------------------- diversity

def mean_pairwise(x, metric):
    """Mean distance over the pairs of rows of x (S, D): RMS L2 or cosine distance."""
    if metric == "l2":
        d = torch.cdist(x, x) / x.shape[1] ** 0.5
    else:
        xn = F.normalize(x, dim=1)
        d = 1 - xn @ xn.T
    i, j = torch.triu_indices(len(x), len(x), 1)
    return d[i, j].mean().item()


def group_diversity(images, feats):
    """images uint8 (S, H, W, 3) and features (S, d) of one group -> pixel and feature diversity."""
    pixels = to_tensor(images).flatten(1).double()
    return {"pixel_rms": mean_pairwise(pixels, "l2"), "feature_cosine": mean_pairwise(feats, "cosine")}


def pick_prompts(rows, splits, n_per_split):
    """n test captions and n OOD captions; the OOD ones go round-robin over the held-out pairs."""
    test = [rows[i]["caption"] for i in splits["test"][:n_per_split]]
    ood, pools = [], [[i for i in splits["ood"] if has_pair(rows[i], pair)] for pair in CFG.heldout_pairs]
    for k in range(n_per_split):
        pool = pools[k % len(pools)]
        if k // len(pools) < len(pool):
            ood.append(rows[pool[k // len(pools)]]["caption"])
    return test, ood


def save_prompt_grid(images, prompts, path):
    """Grid (P prompts x S seeds) of uint8 images, with the prompt above each row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_prompts, n_seeds = images.shape[:2]
    fig, axes = plt.subplots(n_prompts, n_seeds, figsize=(1.2 * n_seeds, 1.45 * n_prompts), squeeze=False)
    for p in range(n_prompts):
        for s in range(n_seeds):
            ax = axes[p, s]
            ax.imshow(images[p, s], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if p == 0:
                ax.set_xlabel(f"seed {CFG.seed + s}", fontsize=6)
                ax.xaxis.set_label_position("top")
        axes[p, 0].set_title(prompts[p].replace("a cartoon avatar with ", ""), fontsize=6, loc="left",
                             clip_on=False, x=0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Grid -> {path}")


def evaluate_diversity(model, tokenizer, diffusion, resolution, device, fnet, prompts, n_seeds,
                       guidance, step, regenerate):
    """Sample every prompt with n_seeds seeds (one batch of all prompts per seed).

    Returns (images uint8 (P, S, H, W, 3), list of per-prompt diversity dicts)."""
    def make():
        per_seed = []
        for s in range(n_seeds):
            x, _ = diffusion.sample(model, len(prompts), resolution, seed=CFG.seed + s, device=device,
                                    **cond_kwargs(tokenizer, prompts, device, guidance))
            per_seed.append(to_uint8(x))
        return np.stack(per_seed, axis=1)

    name = f"cond_s{step}_diversity_p{len(prompts)}_s{n_seeds}_w{guidance:g}"
    images = cached(name, make, regenerate)
    per_prompt = []
    for prompt, group in zip(prompts, images):
        per_prompt.append({"prompt": prompt, **group_diversity(group, extract_features(fnet, group, device))})
    return images, per_prompt


def real_diversity(real, indices, n_groups, group_size, fnet, device):
    """Diversity of groups of random real images (unrelated avatars): upper reference."""
    generator = torch.Generator().manual_seed(CFG.seed)
    values = []
    for _ in range(n_groups):
        pick = [indices[i] for i in torch.randperm(len(indices), generator=generator)[:group_size].tolist()]
        group = real[sorted(pick)]
        values.append(group_diversity(group, extract_features(fnet, group, device)))
    return average(values)


def average(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in ("pixel_rms", "feature_cosine")}


# ---------------------------------------------------------------- cost

def benchmark(model, diffusion, resolution, device, n, tokenizer=None, guidance=None):
    """Time of the full T-step sampler for n images and peak GPU memory."""
    kwargs = cond_kwargs(tokenizer, [DEFAULT_PROMPT] * n, device, guidance) if tokenizer else {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    _, seconds = diffusion.sample(model, n, resolution, seed=CFG.seed, device=device, **kwargs)
    memory = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    return {"n": n, "guidance": guidance, "seconds": seconds, "seconds_per_image": seconds / n,
            "peak_memory_mib": memory}


@torch.no_grad()
def warmup(model, resolution, device, tokenizer=None):
    """One forward pass, so that CUDA/cuDNN initialisation is not timed."""
    x = torch.zeros(2, 3, resolution, resolution, device=device)
    t = torch.zeros(2, dtype=torch.long, device=device)
    kwargs = cond_kwargs(tokenizer, [DEFAULT_PROMPT] * 2, device, 1.0) if tokenizer else {}
    model(x, t, **kwargs)


def file_mib(path):
    return os.path.getsize(path) / 2 ** 20


# ---------------------------------------------------------------- report

def fmt(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}"


def markdown_report(results):
    lines = ["## Image quality (features of the from-scratch AvatarFeatureNet)", "",
             "| model | split | n | FID | KID (x1e3) |", "|---|---|---|---|---|"]
    for split, q in results["reference"].items():
        lines.append(f"| real train (reference) | {split} | {q['n_gen']} | {q['fid']:.2f} | "
                     f"{1e3 * q['kid']:.2f} +- {1e3 * q['kid_std']:.2f} |")
    for run, by_guidance in (("cond", results["cond"]), ("uncond", results.get("uncond") or {})):
        for key, splits in by_guidance.items():
            if not isinstance(splits, dict) or "test" not in splits:
                continue
            label = f"{run} ({key})" if run == "cond" else run
            for split in ("test", "ood"):
                q = splits[split]
                lines.append(f"| {label} | {split} | {q['n_gen']} | {q['fid']:.2f} | "
                             f"{1e3 * q['kid']:.2f} +- {1e3 * q['kid_std']:.2f} |")

    lines += ["", "## Diversity across seeds (mean pairwise distance)", "",
              "| set | pixel RMS | feature cosine |", "|---|---|---|"]
    for key, div in results["diversity"].items():
        if key == "real_reference":
            continue
        for split in ("test", "ood"):
            d = div[split]["mean"]
            lines.append(f"| cond {key}, {split} prompts | {d['pixel_rms']:.4f} | {d['feature_cosine']:.4f} |")
    ref = results["diversity"]["real_reference"]
    lines.append(f"| random real test images | {ref['pixel_rms']:.4f} | {ref['feature_cosine']:.4f} |")

    eff = results["efficiency"]
    lines += ["", "## Cost", "", "| model | parameters | checkpoint (MiB) |", "|---|---|---|"]
    for run in ("cond", "uncond"):
        if run in eff:
            lines.append(f"| {run} | {eff[run]['parameters']:,} | {eff[run]['checkpoint_mib']:.1f} |")
    if eff.get("sampling"):
        lines += ["", f"Sampling with the full T = {eff['diffusion_steps']}-step sampler on {eff['device']}:", "",
                  "| model | guidance | n | seconds | s/image | peak memory (MiB) |", "|---|---|---|---|---|---|"]
        for b in eff["sampling"]:
            lines.append(f"| {b['run']} | {b['guidance'] if b['guidance'] is not None else '-'} | {b['n']} | "
                         f"{b['seconds']:.1f} | {b['seconds_per_image']:.3f} | {fmt(b['peak_memory_mib'], 0)} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=CKPT_PATH, help="conditional checkpoint")
    parser.add_argument("--uncond-ckpt", default=None, help="baseline checkpoint (default: found automatically)")
    parser.add_argument("--skip-uncond", action="store_true", help="do not evaluate the baseline")
    parser.add_argument("--guidance", type=float, nargs="+", default=[CFG.guidance_scale],
                        help="guidance weights w to evaluate (1 = no guidance)")
    parser.add_argument("--n-samples", type=int, default=1000, help="max generated images per split")
    parser.add_argument("--batch", type=int, default=250, help="sampling batch size")
    parser.add_argument("--n-prompts", type=int, default=4, help="diversity prompts per split (test, ood)")
    parser.add_argument("--seeds", type=int, default=8, help="seeds per diversity prompt")
    parser.add_argument("--timing-batch", type=int, default=64, help="batch size of the timing benchmark")
    parser.add_argument("--skip-timing", action="store_true", help="no sampling-time benchmark")
    parser.add_argument("--feature-epochs", type=int, default=30, help="epochs of the feature net")
    parser.add_argument("--retrain-features", action="store_true", help="retrain the feature net")
    parser.add_argument("--regenerate", action="store_true", help="ignore the cached samples")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    rows = load_captions()
    splits = load_split(rows)
    model, tokenizer, diffusion, resolution, device = load_model(args.ckpt, device)
    cond_step = torch.load(args.ckpt, map_location="cpu", weights_only=False)["step"]

    real = load_real_images(resolution)
    fnet, fnet_info = get_feature_net(real, rows, splits, resolution, device, args.feature_epochs,
                                      args.retrain_features)
    print("Feature net val accuracy: " + ", ".join(f"{a} {v:.3f}" for a, v in fnet_info["val_accuracy"].items()))

    # Real sets: the first n_samples images of test / ood, and all of train for the floor
    eval_idx = {name: splits[name][:args.n_samples] for name in ("test", "ood")}
    f_real = {name: extract_features(fnet, real[idx], device) for name, idx in eval_idx.items()}
    f_train = extract_features(fnet, real[splits["train"]], device)

    results = {
        "settings": {"resolution": resolution, "cond_ckpt": args.ckpt, "cond_step": cond_step,
                     "guidance": args.guidance, "n_samples": args.n_samples, "seeds": args.seeds,
                     "n_prompts_per_split": args.n_prompts, "feature_dim": FEATURE_DIM,
                     "kid_subsets": KID_SUBSETS, "kid_subset_size": KID_SUBSET_SIZE,
                     "split_sizes": {k: len(v) for k, v in splits.items()},
                     "heldout_pairs": CFG.heldout_pairs, "config": asdict(CFG)},
        "feature_net": fnet_info,
        "reference": {},
        "cond": {},
        "diversity": {},
    }

    # Reference floor: random real train images (same size) vs the real test / ood images
    generator = torch.Generator().manual_seed(CFG.seed)
    for name, f in f_real.items():
        pick = torch.randperm(len(f_train), generator=generator)[:len(f)]
        results["reference"][name] = quality(f_train[pick], f)

    # Conditional model: one image per caption of the real test / ood images
    test_prompts, ood_prompts = pick_prompts(rows, splits, args.n_prompts)
    for g in args.guidance:
        key = f"w{g:g}"
        results["cond"][key] = {}
        for name, idx in eval_idx.items():
            print(f"Conditional samples: {name}, {len(idx)} prompts, guidance {g:g}")
            captions = [rows[i]["caption"] for i in idx]
            images = cached(f"cond_s{cond_step}_{name}_n{len(idx)}_w{g:g}",
                            lambda: sample_images(model, diffusion, resolution, device, len(idx), args.batch,
                                                  tokenizer, captions, g), args.regenerate)
            results["cond"][key][name] = quality(extract_features(fnet, images, device), f_real[name])

        prompts = test_prompts + ood_prompts
        images, per_prompt = evaluate_diversity(model, tokenizer, diffusion, resolution, device, fnet, prompts,
                                                args.seeds, g, cond_step, args.regenerate)
        n_test = len(test_prompts)
        results["diversity"][key] = {
            "test": {"mean": average(per_prompt[:n_test]), "per_prompt": per_prompt[:n_test]},
            "ood": {"mean": average(per_prompt[n_test:]), "per_prompt": per_prompt[n_test:]},
        }
        save_prompt_grid(images[:n_test], test_prompts, os.path.join(FIGURES_DIR, f"diversity_test_{key}.png"))
        save_prompt_grid(images[n_test:], ood_prompts, os.path.join(FIGURES_DIR, f"diversity_ood_{key}.png"))
    results["diversity"]["real_reference"] = real_diversity(real, splits["test"], len(test_prompts) + len(ood_prompts),
                                                            args.seeds, fnet, device)

    efficiency = {"device": str(device), "diffusion_steps": diffusion.T, "sampling": [],
                  "cond": {"parameters": model.count_parameters(),
                           "text_encoder_parameters": model.text_encoder.count_parameters(),
                           "unet_parameters": model.unet.count_parameters(),
                           "checkpoint_mib": file_mib(args.ckpt)}}

    # Unconditional baseline: the same number of images, compared with both real sets
    uncond = None
    uncond_path = None if args.skip_uncond else find_uncond_ckpt(resolution, args.uncond_ckpt)
    if not args.skip_uncond and uncond_path is None:
        print("Warning: no unconditional checkpoint found, baseline skipped")
    if uncond_path:
        u_model, u_diffusion, u_res, u_step = load_uncond(uncond_path, device)
        if u_res != resolution:
            print(f"Warning: baseline trained at {u_res}px, conditional at {resolution}px: baseline skipped")
        else:
            uncond = (u_model, u_diffusion)
            n = max(len(idx) for idx in eval_idx.values())
            print(f"Unconditional samples: {n}")
            images = cached(f"uncond_s{u_step}_n{n}",
                            lambda: sample_images(u_model, u_diffusion, resolution, device, n, args.batch),
                            args.regenerate)
            f_gen = extract_features(fnet, images, device)
            results["uncond"] = {"ckpt": uncond_path, "step": u_step, "all": {
                name: quality(f_gen[:len(f)], f) for name, f in f_real.items()}}
            efficiency["uncond"] = {"parameters": u_model.count_parameters(), "checkpoint_mib": file_mib(uncond_path)}

    if not args.skip_timing:
        print("Timing the sampler")
        warmup(model, resolution, device, tokenizer)
        for n in (1, args.timing_batch):
            for g in sorted({1.0, *args.guidance}):
                efficiency["sampling"].append({"run": "cond", **benchmark(model, diffusion, resolution, device, n,
                                                                         tokenizer, g)})
            if uncond:
                warmup(uncond[0], resolution, device)
                efficiency["sampling"].append({"run": "uncond", **benchmark(*uncond, resolution, device, n)})
    results["efficiency"] = efficiency

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"eval_{resolution}px.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    report = markdown_report(results)
    print("\n" + report)
    with open(os.path.join(RESULTS_DIR, f"eval_{resolution}px.md"), "w") as f:
        f.write(report + "\n")
    print(f"\nResults -> {path}")


if __name__ == "__main__":
    main()
