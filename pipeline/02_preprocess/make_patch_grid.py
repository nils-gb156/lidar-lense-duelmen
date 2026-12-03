"""Build the 50 m x 50 m patch grid for Duelmen and save it as GeoParquet.

The grid is anchored at the lower-left corner of each 1 km tile of the NRW tile
grid, so every patch lies completely inside exactly one tile (and one DOP tile).
Only patches whose area lies at least --min-overlap inside the municipal boundary
are kept.

The point count (n_points) is not known yet because the LAZ files are processed
later; the column is created as null and filled by a later step. Patches with too
few points are dropped in that step.

Input:  pipeline/01_download/tiles_duelmen.csv
        data/raw/boundary/duelmen_boundary.gpkg   (EPSG:25832)
Output: data/patches/patch_index.parquet          (EPSG:25832)

Usage:
    python pipeline/02_preprocess/make_patch_grid.py
    python pipeline/02_preprocess/make_patch_grid.py --force
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import box

# repo root = two levels above this file (pipeline/02_preprocess/<script>)
ROOT = Path(__file__).resolve().parents[2]
TILES_CSV = ROOT / "pipeline" / "01_download" / "tiles_duelmen.csv"
BOUNDARY = ROOT / "data" / "raw" / "boundary" / "duelmen_boundary.gpkg"
OUT = ROOT / "data" / "patches" / "patch_index.parquet"

CRS = "EPSG:25832"  # CLAUDE.md rule 5: everything stays in UTM 32N
TILE_SIZE_M = 1000  # NRW tile grid: 1 km x 1 km


def build_grid(tiles: pd.DataFrame, patch_size: int) -> gpd.GeoDataFrame:
    """Cut every tile into a regular grid of patch_size squares (no boundary filter yet).

    patch_id = <tile_id>_<col>_<row>; col counts eastwards, row northwards,
    both starting at 0 in the lower-left corner of the tile. Other scripts
    (make_patch_points.py, analyse_laz.py) rebuild the grid cell from this id,
    so do not change the format.
    """
    # the grid is only seamless if the patches tile the 1 km tile exactly
    if TILE_SIZE_M % patch_size != 0:
        sys.exit(f"patch size {patch_size} m does not divide the {TILE_SIZE_M} m tile size")
    n = TILE_SIZE_M // patch_size  # patches per tile edge (20 for 50 m)
    idx = np.arange(n)
    # all (col, row) combinations of one tile, flattened to n*n pairs
    col, row = np.meshgrid(idx, idx)
    col, row = col.ravel(), row.ravel()

    # the same n*n pattern is repeated for every tile, shifted to the tile corner
    records = []
    for t in tiles.itertuples(index=False):
        records.append(
            pd.DataFrame(
                {
                    "patch_id": [f"{t.tile_id}_{c:02d}_{r:02d}" for c, r in zip(col, row)],
                    "tile": t.tile_id,
                    "dop_file": t.dop_file,  # DOP tile that covers this LAZ tile (same 1 km grid)
                    "dop_year": t.dop_year,
                    # lower-left corner of the patch in EPSG:25832 metres
                    "minx": t.easting_km * 1000 + col * patch_size,
                    "miny": t.northing_km * 1000 + row * patch_size,
                }
            )
        )
    df = pd.concat(records, ignore_index=True)
    # vectorised shapely 2 box(): one square polygon per row
    geometry = box(df["minx"], df["miny"], df["minx"] + patch_size, df["miny"] + patch_size)
    return gpd.GeoDataFrame(df, geometry=geometry, crs=CRS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch-size", type=int, default=50, help="patch edge length in m (default 50)")
    ap.add_argument(
        "--min-overlap",
        type=float,
        default=0.5,
        help="minimum fraction of a patch inside the boundary (default 0.5)",
    )
    ap.add_argument("--force", action="store_true", help="overwrite an existing patch index")
    args = ap.parse_args()

    # the patch index is the base of split, embeddings and results: never overwrite it by accident
    if OUT.exists() and not args.force:
        print(f"{OUT} exists, skipping (use --force to rebuild)")
        return

    tiles = pd.read_csv(TILES_CSV)
    boundary = gpd.read_file(BOUNDARY)
    if boundary.crs is None or boundary.crs.to_epsg() != 25832:
        boundary = boundary.to_crs(CRS)
    # merge all boundary features into one (multi)polygon for the spatial tests
    boundary_geom = boundary.geometry.union_all()

    grid = build_grid(tiles, args.patch_size)
    print(f"candidate patches: {len(grid)} ({len(tiles)} tiles)")

    # cheap pre-filter: only patches that touch the boundary at all ...
    candidates = grid[grid.intersects(boundary_geom)].copy()
    # ... then the exact test: fraction of the patch area that lies inside the boundary
    overlap = candidates.geometry.intersection(boundary_geom).area / candidates.geometry.area
    patches = candidates[overlap >= args.min_overlap].copy()
    print(f"patches with >= {args.min_overlap:.0%} inside the boundary: {len(patches)}")

    # placeholder column (nullable integer), filled later once the LAZ files are read
    patches["n_points"] = pd.array([pd.NA] * len(patches), dtype="Int64")
    patches = patches[["patch_id", "tile", "n_points", "dop_file", "dop_year", "geometry"]]
    # stable order (by id) so that row order is reproducible
    patches = patches.sort_values("patch_id").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    patches.to_parquet(OUT)
    per_tile = patches.groupby("tile").size()
    print(f"saved {OUT}")
    print(f"patches per tile: min {per_tile.min()}, max {per_tile.max()}")


if __name__ == "__main__":
    main()
