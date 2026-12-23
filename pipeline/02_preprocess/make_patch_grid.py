"""Build the 50 m x 50 m patch grid of a study area (default Duelmen) and save it as GeoParquet.

The grid is anchored at the lower-left corner of each 1 km tile of the NRW tile
grid, so every patch lies completely inside exactly one tile (and one DOP tile).
Only patches whose area lies at least --min-overlap inside the municipal boundary
are kept.

The point count (n_points) is not known yet because the LAZ files are processed
later; the column is created as null and filled by a later step. Patches with too
few points are dropped in that step.

The area (--area, default duelmen) selects tile list, boundary and output folder, see pipeline/paths.py.
--exclude-tiles removes whole tiles from the grid (e.g. tiles whose LiDAR flight year does not match
the DOP year); the excluded tile ids are stored in excluded_tiles.txt next to the patch index.

Input:  pipeline/01_download/tiles_duelmen.csv
        data/raw/boundary/duelmen_boundary.gpkg   (EPSG:25832)
Output: data/patches/patch_index.parquet          (EPSG:25832)
        (for another area e.g. muenster: data/muenster/patches/patch_index.parquet)

Usage:
    python pipeline/02_preprocess/make_patch_grid.py
    python pipeline/02_preprocess/make_patch_grid.py --force
    python pipeline/02_preprocess/make_patch_grid.py --area muenster --exclude-tiles 32_399_5764 32_399_5765 32_399_5766
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/ for paths.py
from paths import add_area_argument, get_paths  # noqa: E402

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
    add_area_argument(ap)
    ap.add_argument("--patch-size", type=int, default=50, help="patch edge length in m (default 50)")
    ap.add_argument(
        "--min-overlap",
        type=float,
        default=0.5,
        help="minimum fraction of a patch inside the boundary (default 0.5)",
    )
    ap.add_argument("--exclude-tiles", nargs="*", default=[], metavar="TILE_ID",
                    help="tile ids (e.g. 32_399_5764) that are left out of the grid")
    ap.add_argument("--force", action="store_true", help="overwrite an existing patch index")
    args = ap.parse_args()

    P = get_paths(args.area)
    TILES_CSV, BOUNDARY, OUT = P.tiles_csv, P.boundary, P.patch_index
    print(f"area: {args.area}, tile list: {TILES_CSV.relative_to(P.root)}, output: {OUT.relative_to(P.root)}")

    # the patch index is the base of split, embeddings and results: never overwrite it by accident
    if OUT.exists() and not args.force:
        print(f"{OUT} exists, skipping (use --force to rebuild)")
        return

    tiles = pd.read_csv(TILES_CSV)
    if args.exclude_tiles:
        unknown = sorted(set(args.exclude_tiles) - set(tiles["tile_id"]))
        if unknown:
            sys.exit(f"--exclude-tiles: not in the tile list: {unknown}")
        tiles = tiles[~tiles["tile_id"].isin(args.exclude_tiles)].reset_index(drop=True)
        print(f"excluded {len(args.exclude_tiles)} tiles: {sorted(args.exclude_tiles)}")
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
    excluded_file = OUT.parent / "excluded_tiles.txt"
    if args.exclude_tiles:
        excluded_file.write_text("\n".join(sorted(args.exclude_tiles)) + "\n", encoding="utf-8")
    elif excluded_file.exists():
        excluded_file.unlink()  # stale list from an earlier run with exclusions
    per_tile = patches.groupby("tile").size()
    print(f"saved {OUT}")
    print(f"patches per tile: min {per_tile.min()}, max {per_tile.max()}")


if __name__ == "__main__":
    main()
