"""Central path definitions per study area.

Dülmen (default) keeps its existing layout directly under data/. Every other area gets the same
layout under data/<area>/. Raw tiles (LAZ, DOP), boundaries, model runs and caches are shared,
because tile file names contain the grid coordinates and are unique across areas.

                       duelmen (default)              muenster
  tile list            pipeline/01_download/          pipeline/01_download/tiles_muenster.csv
                       tiles_duelmen.csv
  boundary             data/raw/boundary/duelmen_boundary.gpkg, data/raw/boundary/muenster_boundary.gpkg
  raw LAZ / DOP        data/raw/laz, data/raw/dop      (shared)
  area data root       data/                           data/muenster/
    patches            data/patches                    data/muenster/patches
    points             data/processed/patch_points     data/muenster/processed/patch_points
    embeddings         data/embeddings                 data/muenster/embeddings
    analysis           data/analysis/laz               data/muenster/analysis/laz
    osm / evaluation   data/osm, data/evaluation       data/muenster/osm, data/muenster/evaluation
  models               data/models                     (shared)
  figures              docs/figures                    docs/figures/muenster

Use in a script (pipeline/ is not on sys.path when a script runs from a numbered folder):

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import add_area_argument, get_paths

    ap = argparse.ArgumentParser(...)
    add_area_argument(ap)
    args = ap.parse_args()
    P = get_paths(args.area)
    P.patch_index  # etc.

Print the paths of an area (to check them):
    python pipeline/paths.py --area muenster
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AREA = "duelmen"
AREAS = ("duelmen", "muenster")


@dataclass(frozen=True)
class AreaPaths:
    area: str
    # shared between areas
    root: Path
    laz_dir: Path
    dop_dir: Path
    models_dir: Path
    cache_dir: Path
    # per area
    tiles_csv: Path
    boundary: Path
    data_dir: Path
    patches_dir: Path
    patch_index: Path
    images_dir: Path
    thumbs_dir: Path
    split_blocks: Path
    split_blocks_old: Path
    points_dir: Path
    points_index: Path
    embeddings_dir: Path
    analysis_dir: Path
    tile_cache_dir: Path
    patch_stats: Path
    osm_dir: Path
    evaluation_dir: Path
    figures_dir: Path


def get_paths(area: str = DEFAULT_AREA) -> AreaPaths:
    if area not in AREAS:
        raise ValueError(f"unknown area {area!r}, known areas: {', '.join(AREAS)}")
    data = ROOT / "data"
    d = data if area == DEFAULT_AREA else data / area  # area data root
    analysis = d / "analysis" / "laz"
    return AreaPaths(
        area=area,
        root=ROOT,
        laz_dir=data / "raw" / "laz",
        dop_dir=data / "raw" / "dop",
        models_dir=data / "models",
        cache_dir=data / "cache",
        tiles_csv=ROOT / "pipeline" / "01_download" / f"tiles_{area}.csv",
        boundary=data / "raw" / "boundary" / f"{area}_boundary.gpkg",
        data_dir=d,
        patches_dir=d / "patches",
        patch_index=d / "patches" / "patch_index.parquet",
        images_dir=d / "patches" / "images",
        thumbs_dir=d / "patches" / "thumbs",
        split_blocks=d / "patches" / "split_blocks.csv",
        split_blocks_old=d / "patches" / "split_blocks_old.csv",
        points_dir=d / "processed" / "patch_points",
        points_index=d / "processed" / "patch_points" / "index.parquet",
        embeddings_dir=d / "embeddings",
        analysis_dir=analysis,
        tile_cache_dir=analysis / "tiles",
        patch_stats=analysis / "patch_stats.parquet",
        osm_dir=d / "osm",
        evaluation_dir=d / "evaluation",
        figures_dir=ROOT / "docs" / "figures" if area == DEFAULT_AREA else ROOT / "docs" / "figures" / area,
    )


def add_area_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--area", choices=AREAS, default=DEFAULT_AREA,
                    help=f"study area (default {DEFAULT_AREA}); selects tile list and data folders, see pipeline/paths.py")


def main() -> None:
    ap = argparse.ArgumentParser(description="Print the paths of a study area.")
    add_area_argument(ap)
    args = ap.parse_args()
    paths = get_paths(args.area)
    for f in fields(AreaPaths):
        v = getattr(paths, f.name)
        if isinstance(v, Path) and v != ROOT:
            v = v.relative_to(ROOT)
        print(f"{f.name:18s} {v}")


if __name__ == "__main__":
    main()
