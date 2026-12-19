"""Pictures of the top-10 hits per class and variant, marked with their OSM label.

Reads osm_top10.csv (from evaluate_osm.py) and draws one picture per class:
three rows (DOP, LiDAR, DOP + LiDAR), ten DOP thumbnails per row, in rank order.
    green frame  OSM says the patch is relevant (label 1)
    red frame    OSM says it is not (label 0): look at these and decide by eye whether the
                 hit is in fact correct (the OSM label may be missing or the phrase may be
                 understood differently)
Enter the result in the column "visual" of osm_top10.csv (1 = correct, 0 = wrong) for the red
cells; the picture shows rank and variant, the csv line is class + variant + rank.

Input:  data/evaluation/<run>_<split>/osm_top10.csv
        data/patches/thumbs/<tile>/<patch_id>.jpg (or data/patches/images/)
Output: data/evaluation/<run>_<split>/osm_top10_figs/<nn>_<class>.png

Usage:
    python pipeline/05_evaluate/plot_osm_top10.py --run dl_v3 --split val
    python pipeline/05_evaluate/plot_osm_top10.py --run dl_v3 --split val --classes tree_row farmyard river_canal
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
THUMB_DIR = ROOT / "data" / "patches" / "thumbs"
IMG_DIR = ROOT / "data" / "patches" / "images"
EVAL_DIR = ROOT / "data" / "evaluation"
VARIANTS = ("DOP", "LiDAR", "DOP + LiDAR")
TOP_K = 10
CELL = 170          # thumbnail size in pixels
LABEL_W = 110       # width of the variant label column
TITLE_H = 30
INFO_H = 34         # text under each thumbnail
FRAME = 6
GREEN, RED = (40, 160, 70), (210, 50, 50)


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile_of(patch_id: str) -> str:
    """'32_386_5747_15_12' -> '32_386_5747' (patch id = <tile>_<col>_<row>)."""
    return patch_id.rsplit("_", 2)[0]


def cell_image(patch_id: str) -> Image.Image:
    for folder in (THUMB_DIR, IMG_DIR):
        path = folder / tile_of(patch_id) / f"{patch_id}.jpg"
        if path.exists():
            with Image.open(path) as im:
                return im.convert("RGB").resize((CELL, CELL))
    return Image.new("RGB", (CELL, CELL), (200, 200, 200))  # thumbnail missing


def draw_class(path: Path, cls: str, rows: pd.DataFrame) -> None:
    width = LABEL_W + TOP_K * CELL
    height = TITLE_H + len(VARIANTS) * (CELL + INFO_H)
    sheet = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(sheet)
    f_title, f_label, f_info = font(18), font(14), font(12)
    d.text((8, 6), f"{cls}   (green = OSM relevant, red = OSM not relevant: rate by eye)", fill="black", font=f_title)
    for r, variant in enumerate(VARIANTS):
        y = TITLE_H + r * (CELL + INFO_H)
        d.text((8, y + CELL // 2 - 8), variant, fill="black", font=f_label)
        sub = rows[rows["variant"] == variant].sort_values("rank")
        for _, hit in sub.iterrows():
            x = LABEL_W + (int(hit["rank"]) - 1) * CELL
            sheet.paste(cell_image(hit["patch_id"]), (x, y))
            colour = GREEN if int(hit["osm_label"]) == 1 else RED
            d.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=colour, width=FRAME)
            d.text((x + 4, y + CELL + 1), f"#{int(hit['rank'])}  OSM {int(hit['osm_label'])}  {hit['score']:.3f}",
                   fill="black", font=f_info)
        d.line([(0, y + CELL + INFO_H - 1), (width, y + CELL + INFO_H - 1)], fill=(180, 180, 180))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def make_figures(run: str, split: str, only: list | None = None) -> None:
    """One figure per class from data/evaluation/<run>_<split>/osm_top10.csv (also called by evaluate_osm.py)."""
    out_dir = EVAL_DIR / f"{run}_{split}"
    csv = out_dir / "osm_top10.csv"
    if not csv.exists():
        sys.exit(f"{csv} missing: run pipeline/05_evaluate/evaluate_osm.py --run {run} --split {split}")
    tops = pd.read_csv(csv, sep=";")
    classes = list(dict.fromkeys(tops["class"]))
    if only:
        unknown = [c for c in only if c not in classes]
        if unknown:
            sys.exit(f"unknown classes {unknown}, available: {classes}")
        classes = only

    for i, cls in enumerate(classes):
        sub = tops[tops["class"] == cls]
        out = out_dir / "osm_top10_figs" / f"{i:02d}_{cls}.png"
        draw_class(out, cls, sub)
        misses = sub[sub["osm_label"] == 0]
        print(f"wrote {out}  (OSM label 0 in {len(misses)} of {len(sub)} hits)")
    print(f"\nrate the red cells in {csv} (column 'visual': 1 correct, 0 wrong)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="dl_v3")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--classes", nargs="+", default=None, help="only these classes (default: all in the csv)")
    args = ap.parse_args()
    make_figures(args.run, args.split, args.classes)


if __name__ == "__main__":
    main()
