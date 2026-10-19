"""Figures for the report from the JSON files written by evaluation.py and tune_guidance.py.

Reads (defaults for the current CFG dataset and resolution, + _<tag> with --tag):
    results/eval_<dataset>_<res>px.json          (evaluation.py)
    results/val_guidance_<dataset>_<res>px.json  (tune_guidance.py, optional)
Writes PNG figures (300 dpi) to figures/report/ (name + _<tag> with --tag,
so an ablation never overwrites the main run's figures):
    eval_quality.png         FID and KID (+- std) of reference / cond / uncond on test and OOD
    eval_diversity.png       LPIPS and pixel RMS across seeds, per prompt and mean, vs real reference
    eval_attributes.png      per-attribute accuracy of real (ceiling) / cond / uncond (floor), test and OOD
    eval_heldout_pairs.png   held-out pairs on OOD: both attributes right, first right, second right
    val_guidance.png         KID and LPIPS as a function of the guidance scale w (val split)
    val_curves.png           val loss of cond (text and null prompt) and uncond over training,
                             and the relative gap null vs text (how much the text helps)
Also reads checkpoints/<run>/<dataset>/<res>px/val_history.csv (src/validation.py) for val_curves.
No model is loaded and nothing is sampled: the figures only re-plot saved numbers.

Run from the project root:
    py utils/plot_eval.py
    py utils/plot_eval.py --tag nopooled
    py utils/plot_eval.py --eval results/eval_100k_64px.json --out figures/report
"""

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np

# Let Python find src/ when this file is run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG

DEFAULT_TAG = f"{CFG.dataset_name}_{CFG.resolution}px"

SPLITS = ("test", "ood")
SPLIT_NAMES = {"test": "test ordinario", "ood": "OOD composizionale"}
MODELS = {"reference": "riferimento (reali)", "cond": "condizionato", "uncond": "baseline uncond"}
COND_ROWS = {"real (ceiling)": "reali (tetto)", "cond": "condizionato", "uncond (floor)": "uncond (pavimento)"}
COLORS = {"reference": "#9e9e9e", "real (ceiling)": "#9e9e9e", "cond": "#1f77b4",
          "uncond": "#ff7f0e", "uncond (floor)": "#ff7f0e"}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
                     "savefig.bbox": "tight", "savefig.dpi": 300, "legend.fontsize": 8})


def grouped_bars(ax, groups, series, values, errors=None, colors=None, labels=None, fmt="{:.2f}"):
    """Bars of values[s][g] for every series s, grouped by g. Missing values are skipped."""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for k, s in enumerate(series):
        ys = [values[s].get(g, np.nan) for g in groups]
        err = [errors[s].get(g, 0) for g in groups] if errors else None
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * width, ys, width, yerr=err, capsize=2,
                      color=(colors or {}).get(s), label=(labels or {}).get(s, s))
        for b, y in zip(bars, ys):
            if fmt and not np.isnan(y):
                ax.annotate(fmt.format(y), (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=6, xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(x, groups)


def save(fig, out, name, suffix=""):
    path = os.path.join(out, f"{name}{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"-> {path}")


def plot_quality(r, out, suffix=""):
    q = r["quality"]
    models = [m for m in MODELS if q.get(m)]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    groups = [SPLIT_NAMES[s] for s in SPLITS]
    fid = {m: {SPLIT_NAMES[s]: q[m][s]["fid"] for s in SPLITS if s in q[m]} for m in models}
    kid = {m: {SPLIT_NAMES[s]: 1e3 * q[m][s]["kid"] for s in SPLITS if s in q[m]} for m in models}
    kid_std = {m: {SPLIT_NAMES[s]: 1e3 * q[m][s]["kid_std"] for s in SPLITS if s in q[m]} for m in models}
    grouped_bars(axes[0], groups, models, fid, colors=COLORS, labels=MODELS, fmt="{:.1f}")
    grouped_bars(axes[1], groups, models, kid, kid_std, colors=COLORS, labels=MODELS, fmt="{:.1f}")
    axes[0].set_ylabel("FID $\\downarrow$")
    axes[1].set_ylabel("KID $\\times 10^3$ $\\downarrow$")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f"Qualità delle immagini (n = {r['settings']['fid_n']} per riga)", fontsize=9)
    save(fig, out, "eval_quality", suffix)


def plot_diversity(r, out, suffix=""):
    d = r["diversity"]
    cond = [k for k in d if k.startswith("cond")]
    real = d.get("random real test images")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, metric, label in zip(axes, ("lpips", "pixel_rms"), ("LPIPS medio a coppie", "RMS medio a coppie")):
        names = [k.replace("cond, ", "").replace(" prompts", "") for k in cond]
        means = [d[k]["mean"][metric] for k in cond]
        x = np.arange(len(cond))
        ax.bar(x, means, 0.5, color=COLORS["cond"], label="condizionato (media)")
        for i, k in enumerate(cond):  # one dot per prompt
            ys = [p[metric] for p in d[k]["per_prompt"]]
            ax.scatter(np.full(len(ys), i) + np.linspace(-0.12, 0.12, len(ys)), ys, s=12, color="black",
                       zorder=3, label="singolo prompt" if i == 0 else None)
        if real:
            ax.axhline(real[metric], color=COLORS["reference"], ls="--", label="immagini reali casuali")
        ax.set_xticks(x, [{"test": "prompt test", "ood": "prompt OOD"}.get(n, n) for n in names])
        ax.set_ylabel(label)
        dots = [p[metric] for k in cond for p in d[k]["per_prompt"]]  # the per-prompt dots must fit too
        ax.set_ylim(0, 1.15 * max(([real[metric]] if real else []) + means + dots))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Diversità tra {r['settings']['seeds']} seed per prompt", fontsize=9)
    save(fig, out, "eval_diversity", suffix)


def plot_attributes(r, out, suffix=""):
    c = r.get("conditioning") or {}
    rows = [k for k in COND_ROWS if k in c]
    if not rows:
        print(f"No conditioning results: eval_attributes{suffix}.png skipped")
        return
    attrs = list(next(iter(c[rows[0]].values()))["per_attribute"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.8), sharey=True)
    for ax, split in zip(axes, SPLITS):
        groups = attrs + ["media", "exact match"]
        values = {}
        for k in rows:
            if split not in c[k]:
                continue
            rep = c[k][split]
            values[k] = {**rep["per_attribute"], "media": rep["mean"], "exact match": rep["exact_match"]}
        grouped_bars(ax, groups, [k for k in rows if k in values], values, colors=COLORS, labels=COND_ROWS, fmt=None)
        ax.set_xticks(np.arange(len(groups)), [g.replace("_", " ") for g in groups], rotation=20)
        ax.axvline(len(attrs) - 0.5, color="black", lw=0.6)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("accuratezza")
        ax.set_title(SPLIT_NAMES[split], fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, out, "eval_attributes", suffix)


def plot_heldout(r, out, suffix=""):
    c = r.get("conditioning") or {}
    rows = [k for k in COND_ROWS if c.get(k, {}).get("ood", {}).get("heldout_pairs")]
    if not rows:
        print(f"No held-out pair results: eval_heldout_pairs{suffix}.png skipped")
        return
    pairs = [p["label"] for p in c[rows[0]]["ood"]["heldout_pairs"]]
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.6 * len(pairs), 2.8), sharey=True, squeeze=False)
    for ax, label in zip(axes[0], pairs):
        # 'round glasses glasses' -> 'round glasses\nglasses': the line breaks before the attribute
        # name (last word of each half), since legend names can contain spaces
        groups = ["entrambi"] + ["\n".join(half.rsplit(" ", 1)).replace("_", " ") for half in label.split(" + ")]
        values, n = {}, None
        for k in rows:
            p = next(q for q in c[k]["ood"]["heldout_pairs"] if q["label"] == label)
            values[k] = dict(zip(groups, [p["both"], *p["each"]]))
            n = p["n"]
        grouped_bars(ax, groups, rows, values, colors=COLORS, labels=COND_ROWS, fmt=None)
        ax.set_xticks(np.arange(3), groups, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{label.replace('_', ' ')}\n(n = {n})", fontsize=7)
    axes[0][0].set_ylabel("accuratezza")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, out, "eval_heldout_pairs", suffix)


def plot_guidance(path, out, suffix=""):
    if not os.path.exists(path):
        print(f"No {path}: val_guidance{suffix}.png skipped")
        return
    with open(path) as f:
        g = json.load(f)
    rows = sorted(g["candidates"], key=lambda c: c["guidance"])
    w = [c["guidance"] for c in rows]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.errorbar(w, [1e3 * c["kid"] for c in rows], [1e3 * c["kid_std"] for c in rows], marker="o",
                capsize=2, color=COLORS["cond"], label="KID $\\times 10^3$")
    ax.set_xlabel("guidance scale $w$")
    ax.set_ylabel("KID $\\times 10^3$ $\\downarrow$", color=COLORS["cond"])
    ax.axvline(g["best_guidance"], color="black", ls=":", lw=0.8)
    ax.set_xticks(w)
    ax2 = ax.twinx()
    ax2.plot(w, [c["diversity"]["lpips"] for c in rows], marker="s", color=COLORS["uncond"], label="LPIPS")
    ax2.set_ylabel("LPIPS tra seed", color=COLORS["uncond"])
    ax2.grid(False)
    ax.set_title(f"Scelta di $w$ sulla validazione (n = {g['n_val']}, scelto $w$ = {g['best_guidance']:g})",
                 fontsize=8)
    save(fig, out, "val_guidance", suffix)


def read_val_history(run):
    """(steps, val_loss, val_loss_null) of a run's val_history.csv; None if the run has none."""
    path = os.path.join(CFG.checkpoints_dir, run, CFG.dataset_name, f"{CFG.resolution}px", "val_history.csv")
    if not os.path.exists(path):
        print(f"No {path}: run '{run}' skipped in val_curves")
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    num = lambda v: float(v) if v else np.nan  # val_loss_null is empty for the uncond run
    return (np.array([int(r["step"]) for r in rows]), np.array([num(r["val_loss"]) for r in rows]),
            np.array([num(r["val_loss_null"]) for r in rows]))


def plot_val_curves(cond_run, uncond_run, out, suffix=""):
    cond, uncond = read_val_history(cond_run), read_val_history(uncond_run)
    if cond is None and uncond is None:
        print(f"No val history: val_curves{suffix}.png skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    ax = axes[0]
    for hist, key, label in ((cond, "cond", "condizionato (prompt)"), (uncond, "uncond", "baseline uncond")):
        if hist is None:
            continue
        steps, loss, _ = hist
        ax.plot(steps, loss, color=COLORS[key], label=label)
        best = int(np.nanargmin(loss))  # best.pt = lowest val loss
        ax.scatter(steps[best], loss[best], marker="*", s=60, color=COLORS[key], edgecolor="black",
                   lw=0.5, zorder=3, label="best.pt" if key == "cond" or cond is None else None)
    if cond is not None:
        ax.plot(cond[0], cond[2], color=COLORS["cond"], ls="--", label="condizionato (prompt nullo)")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("val loss (MSE su $\\epsilon$) $\\downarrow$")
    ax.set_title("Loss di validazione (modello EMA)", fontsize=9)

    ax = axes[1]
    if cond is not None:
        steps, loss, null = cond
        ax.plot(steps, 100 * (null - loss) / null, color=COLORS["cond"], marker="o", ms=2)
        ax.axvline(steps[int(np.nanargmin(loss))], color="black", ls=":", lw=0.8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("step")
    ax.set_ylabel("(null $-$ prompt) / null  [%]")
    ax.set_title("Riduzione della loss dovuta al testo", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    save(fig, out, "val_curves", suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="",
                        help="ablation suffix (as in evaluation.py --tag): reads eval_<dataset>_<res>px_<tag>.json "
                             "and writes <figure>_<tag>.png")
    parser.add_argument("--eval", default=None, help="default results/eval_<dataset>_<res>px[_<tag>].json")
    parser.add_argument("--guidance", default=None, help="default results/val_guidance_<dataset>_<res>px[_<tag>].json")
    parser.add_argument("--cond-run", default=None, help="checkpoint run of the conditional model for val_curves "
                                                             "(default cond, cond_<tag> with --tag)")
    parser.add_argument("--uncond-run", default="uncond", help="checkpoint run of the baseline for val_curves")
    parser.add_argument("--out", default=os.path.join("figures", "report"))
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""  # same convention as evaluation.tag_suffix
    args.eval = args.eval or os.path.join("results", f"eval_{DEFAULT_TAG}{suffix}.json")
    args.guidance = args.guidance or os.path.join("results", f"val_guidance_{DEFAULT_TAG}{suffix}.json")
    os.makedirs(args.out, exist_ok=True)
    with open(args.eval) as f:
        r = json.load(f)
    plot_quality(r, args.out, suffix)
    plot_diversity(r, args.out, suffix)
    plot_attributes(r, args.out, suffix)
    plot_heldout(r, args.out, suffix)
    plot_guidance(args.guidance, args.out, suffix)
    plot_val_curves(args.cond_run or f"cond{suffix}", args.uncond_run, args.out, suffix)


if __name__ == "__main__":
    main()