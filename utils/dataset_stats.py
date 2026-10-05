"""Statistics of the compositional split, as required by the brief (sec. 4).

Reads the cached files the models were trained on (cache/captions.csv,
cache/split.csv, cache/vocab.json) and writes, for the report:
- the size of the 4 splits (train, val, ordinary test, compositional OOD);
- which individual attribute values appear in training: for every captioned
  attribute, the number of images per caption name in each split, counting
  only the images where the attribute is named in the caption (visible), plus
  how many images have it but not in the caption (invisible: hair color of the
  plain bald head, eye color behind sunglasses, glasses color without glasses).
  Raw counts per dataset value of all 18 attributes are in the JSON;
- every held-out pair (CFG.heldout_pairs): images per split where the pair is
  visible (captioned: these define OOD, so train/val/test must be 0) and where
  it is present but invisible (allowed anywhere: the model never reads it),
  and how many train images name each of its two values alone (both must be
  > 0, otherwise the OOD test is not compositional);
- the vocabulary coverage: the vocabulary is rebuilt from the TRAIN captions
  and compared with the saved one, then unknown words and truncated captions
  are counted on every split (val/test/OOD text is only checked, never used).

Outputs: results/dataset_stats_<dataset>.json and .md.

Run from the project root (after train.py or utils/smoke_test.py has built the
split and the vocabulary):
    py utils/dataset_stats.py
"""

import json
import os
import sys
from collections import Counter

# Let Python find src/ when this file is run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attribute_classifier import ATTRIBUTES
from src.config import CFG
from src.data_loading import has_pair, load_split
from src.tokenizer import VOCAB_PATH, WordTokenizer, vocab_coverage
from utils.build_legend import captioned, legend_name, load_captions, load_legend

RESULTS_DIR = "results"
SPLITS = ("train", "val", "test", "ood")


def attribute_counts(rows, splits, legend):
    """{attr: {caption name: {split: n visible}}} for the captioned attributes,
    {attr: {split: n invisible}} and raw {attr: {value: {split: n}}} for all attributes."""
    named, invisible, raw = {}, {}, {}
    for split in SPLITS:
        for i in splits[split]:
            row = rows[i]
            for attr in ATTRIBUTES:
                if captioned(legend, row, attr):
                    name = legend_name(legend, attr, row[attr])
                    named.setdefault(attr, {}).setdefault(name, Counter())[split] += 1
                else:
                    invisible.setdefault(attr, Counter())[split] += 1
            for attr in rows[0]:
                if attr not in ("image", "caption"):
                    raw.setdefault(attr, {}).setdefault(row[attr], Counter())[split] += 1
    as_dict = lambda c: {s: c.get(s, 0) for s in SPLITS}
    named = {a: {n: as_dict(c) for n, c in sorted(v.items())} for a, v in named.items()}
    invisible = {a: as_dict(invisible.get(a, Counter())) for a in ATTRIBUTES}
    raw = {a: {str(k): as_dict(c) for k, c in sorted(v.items())} for a, v in sorted(raw.items())}
    return named, invisible, raw


def pair_counts(rows, splits, legend):
    """Per held-out pair: visible / invisible images per split, train images of each value alone."""
    out = []
    for pair in CFG.heldout_pairs:
        present = lambda r: all(r[attr] == value for attr, value in pair)
        visible = {s: sum(has_pair(rows[i], pair, legend) for i in splits[s]) for s in SPLITS}
        hidden = {s: sum(present(rows[i]) and not has_pair(rows[i], pair, legend) for i in splits[s])
                  for s in SPLITS}
        single = [sum(has_pair(rows[i], [(attr, value)], legend) for i in splits["train"]) for attr, value in pair]
        out.append({"pair": [[attr, value] for attr, value in pair],
                    "label": " + ".join(f"{legend_name(legend, attr, value)} {attr}" for attr, value in pair),
                    "visible": visible, "invisible": hidden, "train_single_visible": single})
    return out


def markdown(r):
    sizes = r["split_sizes"]
    lines = [f"# Dataset statistics ({CFG.dataset_name}, seed {CFG.seed})", "",
             "## Split sizes", "", "| " + " | ".join(SPLITS) + " | total |", "|---" * (len(SPLITS) + 1) + "|",
             "| " + " | ".join(str(sizes[s]) for s in SPLITS) + f" | {sum(sizes.values())} |"]

    lines += ["", "## Held-out pairs", "",
              "Visible = both attributes named in the caption (defines OOD). Invisible = pair present "
              "but one attribute hidden and not captioned (allowed in every split).", "",
              "| pair | visible train/val/test/ood | invisible train/val/test/ood | train images with each value |",
              "|---|---|---|---|"]
    for p in r["heldout_pairs"]:
        fmt = lambda d: " / ".join(str(d[s]) for s in SPLITS)
        lines.append(f"| {p['label']} | {fmt(p['visible'])} | {fmt(p['invisible'])} | "
                     f"{' / '.join(map(str, p['train_single_visible']))} |")

    lines += ["", "## Vocabulary coverage (vocabulary built from the train captions only)", "",
              f"{r['vocabulary']['size']} tokens, max_len {r['vocabulary']['max_len']}, saved vocabulary "
              f"{'equal to' if r['vocabulary']['matches_train_rebuild'] else 'DIFFERENT from'} "
              "the one rebuilt from the train split.", "",
              "| split | captions | words | distinct words | unknown words | truncated |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        c = r["vocabulary"]["coverage"][s]
        lines.append(f"| {s} | {c['captions']} | {c['words']} | {c['distinct_words']} | "
                     f"{c['unknown_words']} | {c['truncated']} |")

    lines += ["", "## Individual attribute values (images where the value is named in the caption)", ""]
    for attr in ATTRIBUTES:
        values = r["attributes"][attr]
        absent = [n for n, c in values.items() if c["train"] == 0]
        lines += [f"### {attr} ({len(values)} caption names, "
                  f"{len(absent)} absent from train; not captioned: "
                  + ", ".join(f"{s} {r['not_captioned'][attr][s]}" for s in SPLITS) + ")", "",
                  "| name | " + " | ".join(SPLITS) + " |", "|---" * (len(SPLITS) + 1) + "|"]
        for name, c in values.items():
            lines.append(f"| {name} | " + " | ".join(str(c[s]) for s in SPLITS) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    rows = load_captions()
    legend = load_legend()
    splits = load_split(rows)

    named, not_captioned, raw = attribute_counts(rows, splits, legend)
    tokenizer = WordTokenizer.load()
    rebuilt, _ = WordTokenizer.build([rows[i]["caption"] for i in splits["train"]])
    results = {
        "dataset": CFG.dataset_name, "seed": CFG.seed, "caption_hair": CFG.caption_hair,
        "split_sizes": {s: len(splits[s]) for s in SPLITS},
        "heldout_pairs": pair_counts(rows, splits, legend),
        "vocabulary": {"path": VOCAB_PATH, "size": len(tokenizer), "max_len": tokenizer.max_len,
                       "matches_train_rebuild": rebuilt.itos == tokenizer.itos and rebuilt.max_len == tokenizer.max_len,
                       "coverage": vocab_coverage(tokenizer, rows, {s: splits[s] for s in SPLITS})},
        "attributes": named, "not_captioned": not_captioned, "raw_values": raw,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"dataset_stats_{CFG.dataset_name}")
    with open(path + ".json", "w") as f:
        json.dump(results, f, indent=2)
    with open(path + ".md", "w") as f:
        f.write(markdown(results) + "\n")
    print(f"Dataset statistics -> {path}.json / .md")


if __name__ == "__main__":
    main()
