"""Geographic train / val (/ test) split of the patches of a study area (CLAUDE.md rule 3).

Neighbouring patches look alike, so a random split per patch would leak information
from training into the test. Instead, whole square blocks (default 500 m x 500 m =
10 x 10 patches) are assigned to one split.

Stratification: a pure random block assignment can leave val or test without towns
(only fields and forests). Therefore every block gets a "structure" score = share of
points in LAZ class 20 (last return, not ground: buildings, cars, ...; from
data/analysis/laz/patch_stats.parquet). The blocks are cut into strata by quantiles of
this score, and every stratum is divided into train / val / test on its own. So each
split gets about the same mix of open land, settlement and dense structures.
Class 20 is only a proxy for "built-up" (NOT verified against OSM or the DOP): check the
per-split table that the script prints and look at the blocks on a map.

Use:
    train  training of the point cloud encoder (Duelmen prototype)
    val    every choice: CLIP teacher, encoder, hyperparameters, thresholds
    test   only the final evaluation, never for decisions

Area and shares: --area (default duelmen) selects the folders, see pipeline/paths.py. The default
shares are 0.7 0.15 0.15 (train val test) for duelmen and 0.85 0.15 (train val, no test split) for
muenster: Muenster is only used for training, Duelmen is the unseen test area. With two shares the
split column contains only train and val.

The split is written into the column "split" of the patch index and of
data/processed/patch_points/index.parquet (if it exists). An existing split is kept
unless --force is given, so results stay comparable. After a new split, every earlier
training run and embedding is no longer comparable: retrain and re-embed.

Paths below are for duelmen; for another area, e.g. muenster, they are under data/muenster/.

Input:  data/patches/patch_index.parquet
        data/analysis/laz/patch_stats.parquet   (patch_id, n_valid, n_class20; optional)
Output: data/patches/patch_index.parquet        (column split replaced)
        data/processed/patch_points/index.parquet (column split replaced, if present)
        data/patches/split_blocks.csv           (block -> split, for documentation / map)
        data/patches/split_blocks_old.csv       (previous block table, kept on --force)

Usage:
    python pipeline/02_preprocess/make_split.py --force
    python pipeline/02_preprocess/make_split.py --block-m 500 --shares 0.7 0.15 0.15 --seed 42 --force
    python pipeline/02_preprocess/make_split.py --area muenster                     # 85 / 15 train / val
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/ for paths.py
from paths import add_area_argument, get_paths  # noqa: E402

# order matters: it is the order of the --shares arguments (TRAIN VAL [TEST]); with two shares only train, val
SPLITS = ("train", "val", "test")
DEFAULT_SHARES = {"duelmen": [0.7, 0.15, 0.15], "muenster": [0.85, 0.15]}


def assign_stratum(counts: pd.Series, shares: list[float], splits: tuple[str, ...], rng: np.random.Generator) -> dict:
    """Greedy assignment inside one stratum.

    counts: patches per block (index = block id) of this stratum. The shuffled blocks go
    one by one to the split with the largest relative deficit (target - filled) / target,
    so every split gets its share of THIS stratum (matched on patch counts, not on block
    counts, because blocks at the boundary are only partly inside Duelmen).
    Returns {block id: split name}.
    """
    order = counts.index.to_numpy().copy()
    rng.shuffle(order)  # random block order, reproducible through the seed
    total = counts.sum()
    target = {s: share * total for s, share in zip(splits, shares)}
    filled = {s: 0 for s in splits}
    out = {}
    for block in order:
        s = max(splits, key=lambda k: (target[k] - filled[k]) / target[k])
        out[block] = s
        filled[s] += counts[block]
    return out


def structure_score(patches: pd.DataFrame, PATCH_STATS: Path) -> pd.Series:
    """Patch-weighted share of class-20 points per block, or None if the stats are missing."""
    if not PATCH_STATS.exists():
        print(f"WARNING: {PATCH_STATS} not found, no stratification (pure random blocks)")
        return None
    try:
        stats = pd.read_parquet(PATCH_STATS, columns=["patch_id", "n_valid", "n_class20"])
    except Exception as e:  # missing columns / unreadable file
        print(f"WARNING: could not read patch_id, n_valid, n_class20 from {PATCH_STATS} ({e}); "
              "no stratification (pure random blocks)")
        return None
    m = patches[["patch_id", "block"]].merge(stats, on="patch_id", how="left")
    if m["n_valid"].isna().all():
        print("WARNING: no patch_id of the patch index found in patch_stats.parquet; "
              "no stratification (pure random blocks)")
        return None
    g = m.groupby("block")[["n_class20", "n_valid"]].sum()
    return (g["n_class20"] / g["n_valid"].replace(0, np.nan)).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_area_argument(ap)
    ap.add_argument("--block-m", type=int, default=500, help="block edge length in metres, default 500")
    ap.add_argument("--shares", type=float, nargs="+", default=None, metavar="SHARE",
                    help="TRAIN VAL [TEST], must sum to 1; default per area: duelmen 0.7 0.15 0.15, "
                         "muenster 0.85 0.15 (train / val only)")
    ap.add_argument("--strata-quantiles", type=float, nargs="*", default=[0.5, 0.75, 0.9],
                    help="quantiles of the structure score that separate the strata "
                         "(default 0.5 0.75 0.9 = 4 strata; empty = no stratification)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()

    P = get_paths(args.area)
    PATCH_INDEX, BLOCKS_CSV, BLOCKS_CSV_OLD = P.patch_index, P.split_blocks, P.split_blocks_old
    PATCH_STATS, POINTS_INDEX = P.patch_stats, P.points_index
    if args.shares is None:
        args.shares = DEFAULT_SHARES[args.area]
    if len(args.shares) not in (2, 3):
        sys.exit(f"--shares needs 2 (train val) or 3 (train val test) values, got {len(args.shares)}")
    SPLITS_USED = SPLITS[: len(args.shares)]
    print(f"area: {args.area}, splits: {dict(zip(SPLITS_USED, args.shares))}")
    if abs(sum(args.shares) - 1) > 1e-6:
        sys.exit(f"shares must sum to 1, got {sum(args.shares)}")
    if not PATCH_INDEX.exists():
        sys.exit(f"{PATCH_INDEX} not found, run make_patch_grid.py first")

    patches = gpd.read_parquet(PATCH_INDEX)
    # keep an existing split: a changed split would silently invalidate all earlier results
    if "split" in patches.columns and patches["split"].notna().all() and not args.force:
        print("split exists, keeping it (use --force to rebuild):")
        print(patches["split"].value_counts().reindex(SPLITS_USED).to_string())
        return

    # block id from the patch centre (EPSG:25832, metres): floor(x / block), floor(y / block)
    cx, cy = patches.geometry.centroid.x, patches.geometry.centroid.y
    bx = np.floor(cx / args.block_m).astype(int)
    by = np.floor(cy / args.block_m).astype(int)
    patches["block"] = bx.astype(str) + "_" + by.astype(str)
    counts = patches.groupby("block").size()
    if len(counts) < len(SPLITS_USED) * max(1, len(args.strata_quantiles) + 1):
        sys.exit(f"only {len(counts)} blocks, use a smaller --block-m or fewer strata")

    # strata by quantiles of the structure score
    score = structure_score(patches, PATCH_STATS) if args.strata_quantiles else None
    if score is None:
        stratum = pd.Series(0, index=counts.index)
    else:
        edges = np.quantile(score.reindex(counts.index), sorted(args.strata_quantiles))
        stratum = pd.Series(np.searchsorted(edges, score.reindex(counts.index).to_numpy(), side="right"),
                            index=counts.index)

    rng = np.random.default_rng(args.seed)
    mapping = {}
    for st in sorted(stratum.unique()):
        mapping.update(assign_stratum(counts[stratum == st], args.shares, SPLITS_USED, rng))
    patches["split"] = patches["block"].map(mapping)

    # keep the previous block table before it is overwritten
    if BLOCKS_CSV.exists():
        BLOCKS_CSV.replace(BLOCKS_CSV_OLD)
    blocks = pd.DataFrame({"block": counts.index, "n_patches": counts.values,
                           "structure": (score.reindex(counts.index).values if score is not None else np.nan),
                           "stratum": stratum.values,
                           "split": [mapping[b] for b in counts.index]})
    BLOCKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(BLOCKS_CSV, index=False)

    patches = patches.drop(columns="block")  # helper column, not part of the index
    patches.to_parquet(PATCH_INDEX)

    # the point arrays index carries its own copy of the split (used by dataset.py)
    if POINTS_INDEX.exists():
        idx = pd.read_parquet(POINTS_INDEX)
        idx["split"] = idx["patch_id"].map(patches.set_index("patch_id")["split"])
        idx.to_parquet(POINTS_INDEX)
        print(f"updated split in {POINTS_INDEX}")
    else:
        print(f"{POINTS_INDEX} not found: run make_patch_points.py or re-run this script afterwards")

    n = patches["split"].value_counts().reindex(SPLITS_USED)
    print(f"{len(counts)} blocks of {args.block_m} x {args.block_m} m, seed {args.seed}, "
          f"{stratum.nunique()} strata")
    for s in SPLITS_USED:
        print(f"  {s:5s} {n[s]:6d} patches ({n[s] / len(patches):.1%}), "
              f"{sum(v == s for v in mapping.values())} blocks")
    if score is not None:
        # control: does every split contain towns? (blocks per stratum and mean structure score per split)
        print("\nblocks per stratum and split (stratum 0 = least structure, last = most):")
        print(pd.crosstab(blocks["stratum"], blocks["split"]).reindex(columns=list(SPLITS_USED)).to_string())
        print("\nstructure score (class-20 share) per split, patch-weighted blocks:")
        q = blocks.groupby("split")["structure"].describe(percentiles=[0.5, 0.9]).reindex(list(SPLITS_USED))
        print(q[["mean", "50%", "90%", "max"]].round(3).to_string())
    print(f"\nsaved {PATCH_INDEX} and {BLOCKS_CSV}")


if __name__ == "__main__":
    main()
