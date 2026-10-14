"""Train the attribute classifier used by evaluation.py to measure conditioning.
 
The classifier (src/attribute_classifier.py) is trained from scratch on the
REAL images of the train split only, and the epoch with the best mean
accuracy on the real val images is kept. Its accuracy on the real test and
OOD images is the ceiling of the conditioning metric: a perfect generator
would score that, not 100%. The real OOD accuracy also checks that the
classifier, which never saw the held-out pairs either, still recognizes
their attributes when they appear together.

Training: AdamW with a cosine learning-rate decay, fixed seed, light Gaussian pixel noise as augmentation so
that small DDPM artifacts do not change the predictions (no flips: they
would change asymmetric hair styles).

Outputs: checkpoints/classifier/<dataset>/<res>px/best.pt and
results/classifier_<dataset>_<res>px.json.

Run from the project root:
    py train_classifier.py
    py train_classifier.py --epochs 5     # quick check
"""

import argparse
import json
import os

import numpy as np
import torch

from evaluation import RESULTS_DIR, load_real_images, load_split
from src.attribute_classifier import (ATTRIBUTES, AttributeClassifier, accuracy_report, class_names,
                                      classifier_ckpt, classifier_loss, make_targets, predict, to_model_input)
from src.config import CFG, set_seed
from src.training import get_device
from utils.build_legend import load_captions, load_legend

NOISE_STD = 0.05  # std of the Gaussian augmentation, in the [-1, 1] pixel range


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resolution", type=int, default=CFG.resolution)
    args = parser.parse_args()

    set_seed()
    device = get_device()
    rows = load_captions()
    splits = load_split(rows)
    legend = load_legend()
    names = class_names(legend) # dizionario {attributo:[valori]}
    targets = make_targets(rows, legend, names)
    # dizionario {split: (immagini, target)}
    data = {name: (load_real_images(args.resolution, idx), targets[idx]) for name, idx in splits.items()}

    model = AttributeClassifier({a: len(n) for a, n in names.items()}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) # LR non lineare
    print(f"Attribute classifier: {model.count_parameters():,} parameters, classes "
          + ", ".join(f"{a} {len(n)}" for a, n in names.items()))

    x_train, y_train = data["train"]
    generator = torch.Generator().manual_seed(CFG.seed)
    path = classifier_ckpt(args.resolution)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        losses = []
        for s in range(0, len(order), args.batch):
            b = order[s:s + args.batch]
            x = to_model_input(x_train[b].to(device))
            x = x + NOISE_STD * torch.randn(x.shape, generator=generator).to(device)
            loss = classifier_loss(model(x), y_train[b].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        # selezioniamo i pesi con l'accuracy migliore in validation
        x_val, y_val = data["val"]
        val = accuracy_report(predict(model, x_val, device), y_val)
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  val mean acc {val['mean']:.4f}  "
              f"exact {val['exact_match']:.4f}")
        if val["mean"] > best:
            best = val["mean"]
            torch.save({"model": model.state_dict(), "class_names": names, "resolution": args.resolution,
                        "epoch": epoch, "val_mean_accuracy": best, "args": vars(args)}, path)

    # Accuracy of the selected checkpoint on the real images of every split
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    results = {"ckpt": path, "parameters": model.count_parameters(),
               "classes": {a: len(n) for a, n in names.items()}, "splits": {}}
    # iteriamo le split, e per ognuna calcoliamo l'accuracy report
    for name in ("train", "val", "test", "ood"):
        x, y = data[name]
        results["splits"][name] = accuracy_report(predict(model, x, device), y,
                                                  [rows[i] for i in splits[name]], CFG.heldout_pairs)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"classifier_{CFG.dataset_name}_{args.resolution}px.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n| split | n | mean | exact | " + " | ".join(ATTRIBUTES) + " |")
    for name, r in results["splits"].items():
        print(f"| {name} | {r['n']} | {r['mean']:.3f} | {r['exact_match']:.3f} | "
              + " | ".join(f"{r['per_attribute'][a]:.3f}" for a in ATTRIBUTES) + " |")
    for p in results["splits"]["ood"]["heldout_pairs"]:
        print(f"held-out pair {p['pair']} (real OOD, n={p['n']}): both {p['both']:.3f}, each {p['each']}")
    print(f"\nCheckpoint -> {path}\nResults -> {out}")


if __name__ == "__main__":
    main()
