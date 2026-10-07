"""Tools to build and check the attribute legend of the Google Cartoon Set,
and to cache the master attribute table and the captions.

Every avatar comes with a CSV whose rows are `"attribute", value, n_variants`.
The values are bare integers, so a human-readable legend is needed before
captions can be generated. The legend itself (legend/attribute_legend.json) is
written by hand; this script produces the evidence used to write it and checks
it afterwards. Paths, seed and subfolders come from src/config.py.

Usage (from the project root):
    py utils/build_legend.py index               # cache/attributes.csv + cache/n_variants.json
    py utils/build_legend.py colors              # measured RGB of each color value
    py utils/build_legend.py sheets --out DIR    # contact sheets, one per attribute
    py utils/build_legend.py check               # validate legend coverage + sample captions
    py utils/build_legend.py captions            # cache/captions.csv (caption + attributes)
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter

# Let Python find src/ when this file is run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

from src.config import CFG, save_config, set_seed

# Attributes whose values are palette indices, with the minimum number of
# pixels a color must cover in one image to be considered (eyes are small).
COLOR_ATTRIBUTES = {"hair_color": 300, "face_color": 300, "eye_color": 20, "glasses_color": 80}

# Crop boxes (left, top, right, bottom) on the 500x500 image, per attribute,
# so that small features are visible in the contact sheets.
EYE_BOX = (120, 180, 380, 330)
CROP_BOXES = {
    "eye_angle": EYE_BOX, "eye_lashes": EYE_BOX, "eye_lid": EYE_BOX, "eye_color": EYE_BOX,
    "eye_slant": EYE_BOX, "eye_eyebrow_distance": EYE_BOX, "eyebrow_weight": EYE_BOX,
    "eyebrow_shape": EYE_BOX, "eyebrow_thickness": EYE_BOX, "eyebrow_width": EYE_BOX,
    "glasses": EYE_BOX, "glasses_color": EYE_BOX,
    "facial_hair": (100, 220, 400, 480), "chin_length": (100, 220, 400, 480),
}

# Values meaning "no accessory"; used to pick uncluttered examples for the
# eye/face sheets. Verified on the glasses and facial_hair contact sheets.
NEUTRAL = {"glasses": 11, "facial_hair": 14}

THUMB = 140
EXAMPLES_PER_VALUE = 5
VALUES_PER_SHEET = 14


def read_attribute_csv(path):
    """Parse one avatar CSV into {attribute: (value, n_variants)}."""
    attrs = {}
    with open(path, newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if row:
                attrs[row[0]] = (int(row[1]), int(row[2]))
    return attrs


def build_index():
    """Walk the dataset once and cache one row of attribute values per image."""
    os.makedirs(CFG.dataset_cache_dir, exist_ok=True)
    rows, n_variants = [], {}
    # Scorre le sottocartelle del dataset e legge i csv
    for sub in sorted(CFG.subfolders):
        folder = os.path.join(CFG.images_dir, sub)
        # Itera ogni csv di ogni immagine
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".csv"):
                continue
            # attrs = Dizionario chiave (nome_feature) - valore (tupla: valore per quest'avatar, varianti totali)
            attrs = read_attribute_csv(os.path.join(folder, name)) 
            # Controllo coerenza (k,n)
            for key, (_, n) in attrs.items():
                n_variants.setdefault(key, n) # Inserisce (key, n) solo se vuoto, altrimenti non fa nulla
                assert n_variants[key] == n, f"inconsistent n_variants for {key}" # Throw error se false
            # Per ogni immagine crea una riga path + valore di ogni attributo
            rows.append({"image": f"{sub}/{name[:-4]}.png", **{k: v for k, (v, _) in attrs.items()}})

    attributes = sorted(n_variants)
    # Creazione del file attributes.csv con tutte le immagini + valori attributi
    with open(CFG.index_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image"] + attributes)
        writer.writeheader()
        writer.writerows(rows)
    # Creazione del file n_variants.json con attributi : numero di valori possibili
    with open(CFG.variants_path, "w") as f:
        json.dump(n_variants, f, indent=2, sort_keys=True)
    save_config()

    print(f"{len(rows)} images indexed -> {CFG.index_path}")
    # Itera tutti gli attributi, poi controlla che ogni valore sia stato visto almeno una volta
    for key in attributes:
        seen = {r[key] for r in rows}
        missing = sorted(set(range(n_variants[key])) - seen)
        #print(f"  {key:22s} n_variants={n_variants[key]:3d} missing={missing}")


def load_index():
    """Itera e restituise le righe del csv (dopo il casting a int dei valori) + n_variants"""
    with open(CFG.index_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k != "image":
                r[k] = int(r[k])
    with open(CFG.variants_path) as f:
        n_variants = json.load(f)
    return rows, n_variants


def load_rgba(image):
    return Image.open(os.path.join(CFG.images_dir, image)).convert("RGBA")


def frequent_colors(image, min_pixels):
    """Set of opaque exact RGB colors covering at least `min_pixels` pixels."""
    arr = np.asarray(load_rgba(image))
    opaque = arr[arr[..., 3] == 255][:, :3]
    packed = (opaque[:, 0].astype(np.int32) << 16) | (opaque[:, 1].astype(np.int32) << 8) | opaque[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts) if c >= min_pixels}


def measure_colors(sample_size=40, presence=0.7):
    """Find, for every value of every color attribute, the RGB it paints.

    The artwork is flat-shaded, so each palette index maps to one exact RGB.
    For a value we look for colors present in most sampled images with that
    value, then drop colors that are equally common for other values (outline,
    whites of the eyes, ...). The most frequent survivor is the swatch.
    """
    rows, n_variants = load_index()
    rng = random.Random(CFG.seed)
    result = {}
    for attr, min_pixels in COLOR_ATTRIBUTES.items():
        common = {}
        for value in range(n_variants[attr]):
            pool = [r["image"] for r in rows if r[attr] == value]
            if attr == "glasses_color":
                pool = [r["image"] for r in rows if r[attr] == value and r["glasses"] != NEUTRAL["glasses"]]
            sample = rng.sample(pool, min(sample_size, len(pool)))
            presence_count, pixel_count = Counter(), Counter()
            for image in sample:
                for color, n in frequent_colors(image, min_pixels).items():
                    presence_count[color] += 1
                    pixel_count[color] += n
            common[value] = {c: pixel_count[c] for c, k in presence_count.items() if k >= presence * len(sample)}

        result[attr] = {}
        for value, colors in common.items():
            others = set().union(*(set(c) for v, c in common.items() if v != value))
            own = {c: n for c, n in colors.items() if c not in others} or colors
            best = max(own, key=own.get)
            rgb = [(best >> 16) & 255, (best >> 8) & 255, best & 255]
            result[attr][str(value)] = {"rgb": rgb, "hex": "#%02x%02x%02x" % tuple(rgb)}
            print(f"{attr:14s} {value:2d} {result[attr][str(value)]['hex']} {rgb}")

    with open(CFG.colors_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"-> {CFG.colors_path}")


def pick_examples(rows, attr, value, k, rng):
    """Pick k images with attr == value, preferring ones without accessories."""
    pool = [r for r in rows if r[attr] == value]
    if attr == "glasses_color":
        # The color is only visible when glasses are worn.
        pool = [r for r in pool if r["glasses"] != NEUTRAL["glasses"]]
    elif attr in CROP_BOXES and attr not in NEUTRAL:
        clean = [r for r in pool if all(r[a] == v for a, v in NEUTRAL.items() if a != attr)]
        if len(clean) >= k:
            pool = clean
    return [r["image"] for r in rng.sample(pool, min(k, len(pool)))]


def contact_sheet(rows, attr, values, rng):
    """One row per value: its index followed by example thumbnails."""
    label_w = 50
    sheet = Image.new("RGB", (label_w + EXAMPLES_PER_VALUE * THUMB, len(values) * THUMB), "white")
    draw = ImageDraw.Draw(sheet)
    box = CROP_BOXES.get(attr)
    for i, value in enumerate(values):
        y = i * THUMB
        draw.text((10, y + THUMB // 2 - 5), str(value), fill="black")
        draw.line([(0, y), (sheet.width, y)], fill=(200, 200, 200))
        for j, image in enumerate(pick_examples(rows, attr, value, EXAMPLES_PER_VALUE, rng)):
            img = load_rgba(image)
            if box:
                img = img.crop(box)
            img.thumbnail((THUMB, THUMB))
            bg = Image.new("RGBA", img.size, "white")
            sheet.paste(Image.alpha_composite(bg, img).convert("RGB"), (label_w + j * THUMB, y))
    return sheet


def build_sheets(out_dir):
    rows, n_variants = load_index()
    os.makedirs(out_dir, exist_ok=True)
    for attr in sorted(n_variants):
        rng = random.Random(CFG.seed)
        values = list(range(n_variants[attr]))
        for start in range(0, len(values), VALUES_PER_SHEET):
            chunk = values[start:start + VALUES_PER_SHEET]
            name = attr if len(values) <= VALUES_PER_SHEET else f"{attr}_{chunk[0]:03d}-{chunk[-1]:03d}"
            contact_sheet(rows, attr, chunk, rng).save(os.path.join(out_dir, f"{name}.png"))
            print(f"-> {name}.png")


def load_legend(path=CFG.legend_path):
    with open(path) as f:
        return json.load(f)


def legend_name(legend, attr, value):
    return legend[attr]["values"][str(value)]["name"]


def hides_eyes(legend, row):
    """True if the glasses are opaque sunglasses (eye color not visible)."""
    return legend_name(legend, "glasses", row["glasses"]).endswith("sunglasses")


def captioned(legend, row, attr, hair_mode=CFG.caption_hair):
    """True if `attr` is named in the caption of `row` (mirrors caption_parts).

    Not named: glasses color without glasses, hair color when the caption says
    "a bald head", eye color behind opaque sunglasses (invisible in the image).
    """
    if attr == "glasses_color":
        return row["glasses"] != NEUTRAL["glasses"]
    if attr == "hair_color":
        bald_group = legend["hair"]["values"][str(row["hair"])]["group"] == "bald"
        return not (row["hair"] == 0 or (bald_group and hair_mode == "group"))
    if attr == "eye_color":
        return not hides_eyes(legend, row)
    return True


# Caption wording of the coarse hair groups (used when CFG.caption_hair == "group")
HAIR_GROUP_WORDS = {"short": "short", "medium": "medium-length", "long": "long", "updo": "tied-up"}


def caption_parts(attrs, legend, hair_mode=CFG.caption_hair):
    """The attribute phrases of a caption, in the canonical order.

    `attrs` maps attribute name -> integer value (as in the dataset CSV).

    Design choices (to be justified in the report):
    - Only visible attributes are used: hair style and color, skin, face
      shape, eye color, glasses (style + color) and facial hair. The fine
      eye/eyebrow attributes are left out: they are invisible at 32/64 px and
      their legend names are low-confidence.
    - Attributes hidden in the image are not named either: hair color on the
      plain bald head, eye color behind opaque sunglasses (see `captioned`).
    - hair_mode "style" uses the fine legend name of the 111 styles; some
      names are intentionally shared by visually identical styles (listed by
      `check`). "group" uses the coarse length group instead, a smaller and
      more learnable vocabulary.
    """
    hair_value = legend["hair"]["values"][str(attrs["hair"])]
    hair_color = legend_name(legend, "hair_color", attrs["hair_color"])
    if hair_value["group"] == "bald":
        if attrs["hair"] == 0 or hair_mode == "group":
            hair = "a bald head"
        else:
            hair = f"{hair_color} hair, {hair_value['name']}"
    elif hair_mode == "group":
        hair = f"{HAIR_GROUP_WORDS[hair_value['group']]} {hair_color} hair"
    else:
        hair = f"{hair_value['name']} {hair_color} hair"

    if attrs["glasses"] == NEUTRAL["glasses"]:
        glasses = "no glasses"
    else:
        glasses = f"{legend_name(legend, 'glasses_color', attrs['glasses_color'])} {legend_name(legend, 'glasses', attrs['glasses'])}"

    if attrs["facial_hair"] == NEUTRAL["facial_hair"]:
        facial_hair = "no facial hair"
    else:
        facial_hair = legend_name(legend, "facial_hair", attrs["facial_hair"])

    parts = [
        hair,
        f"{legend_name(legend, 'face_color', attrs['face_color'])} skin",
        f"{legend_name(legend, 'face_shape', attrs['face_shape'])} face",
    ]
    if not hides_eyes(legend, attrs):
        parts.append(f"{legend_name(legend, 'eye_color', attrs['eye_color'])} eyes")
    parts += [glasses, facial_hair]
    return parts


def make_caption(attrs, legend, hair_mode=CFG.caption_hair, rng=None):
    """Caption from the attribute phrases of `caption_parts`.

    Without `rng` the phrases keep the canonical order (deterministic caption,
    the one cached in captions.csv). With a `random.Random` they are shuffled:
    used as training augmentation, so the text encoder cannot rely on the
    position of a word (e.g. the first color is always the hair color) and has
    to bind each color word to its noun. Whole phrases are shuffled, so a
    phrase containing a comma (bald styles) stays in one piece.
    """
    parts = caption_parts(attrs, legend, hair_mode)
    if rng is not None:
        rng.shuffle(parts)
    return "a cartoon avatar with " + ", ".join(parts)


def check_legend(n_samples=5, verbose=False):
    """Every attribute value in the dataset must have a non-empty name.

    Raise ValueError if an attribute is missing, its n_variants does not match
    the dataset, or a value has no name. With verbose, also print the shared
    names and a few sample captions.
    """
    rows, n_variants = load_index()
    legend = load_legend() # Buildata prima del training

    errors = []
    for attr, n in n_variants.items():
        entry = legend.get(attr)
        if entry is None:
            errors.append(f"missing attribute {attr}")
            continue
        if entry.get("n_variants") != n:
            errors.append(f"{attr}: n_variants {entry.get('n_variants')} != {n}")
        for value in range(n):
            name = entry.get("values", {}).get(str(value), {}).get("name", "")
            if not name.strip():
                errors.append(f"{attr}={value}: no name")
    if errors:
        raise ValueError(f"invalid legend {CFG.legend_path}:\n" + "\n".join(errors))
    if not verbose:
        return

    for attr, entry in legend.items():
        names = Counter(v["name"] for v in entry["values"].values())
        dup = [n for n, c in names.items() if c > 1]
        if dup:
            print(f"note: {attr} has shared names {dup}")
    print("legend OK: all values named")
    rng = random.Random(CFG.seed)
    for r in rng.sample(rows, n_samples):
        desc = ", ".join(f"{a}={legend[a]['values'][str(r[a])]['name']}" for a in sorted(n_variants))
        print(f"{r['image']}: {desc}")
        print(f"  caption: {make_caption(r, legend)}")


def build_captions():
    """Cache one caption per image, next to its structured attributes."""
    rows, n_variants = load_index()
    legend = load_legend()
    attributes = sorted(n_variants)
    with open(CFG.captions_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "caption"] + attributes)
        writer.writeheader()
        for r in rows:
            writer.writerow({"caption": make_caption(r, legend), **r})
    save_config()

    vocab = {w for r in rows for w in make_caption(r, legend).replace(",", "").split()}
    print(f"{len(rows)} captions -> {CFG.captions_path} (hair={CFG.caption_hair}, {len(vocab)} distinct words)")


def load_captions():
    """Read cache/captions.csv as a list of dicts with integer attributes."""
    with open(CFG.captions_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("image", "caption"):
                r[k] = int(r[k])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["index", "colors", "sheets", "check", "captions"])
    parser.add_argument("--out", help="output directory for contact sheets")
    args = parser.parse_args()

    set_seed()
    if args.command == "index":
        build_index()
    elif args.command == "colors":
        measure_colors()
    elif args.command == "sheets":
        if not args.out:
            parser.error("sheets requires --out")
        build_sheets(args.out)
    elif args.command == "captions":
        build_captions()
    else:
        check_legend(verbose=True)
