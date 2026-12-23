"""Quick check of LAZ tiles: flight dates (from GPS time), classes, point density.

Standalone helper for a new study area (e.g. Muenster): tells whether the LiDAR flight year
matches the DOP year before the full download / analysis. Does not write anything.

GPS time: adjusted standard GPS time (t - 1e9), converted to UTC with 18 leap seconds
(same constants as analyse_laz.py).

Usage (inside the activated env):
    python pipeline/02_preprocess/check_laz_dates.py --tile-list pipeline/01_download/tiles_muenster.csv
    python pipeline/02_preprocess/check_laz_dates.py --tile-list pipeline/01_download/tiles_muenster.csv --limit 5
    python pipeline/02_preprocess/check_laz_dates.py --files data/raw/laz/3dm_32_400_5760_1_nw.laz
"""

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAZ_DIR = ROOT / "data" / "raw" / "laz"
GPS_EPOCH_UNIX = 315964800
LEAP_SECONDS = 18
ADJUSTED_GPS_OFFSET = 1_000_000_000
CHUNK = 2_000_000


def to_date(gps_adjusted: float) -> str:
    unix = gps_adjusted + ADJUSTED_GPS_OFFSET + GPS_EPOCH_UNIX - LEAP_SECONDS
    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime("%Y-%m-%d")


def check(path: Path) -> None:
    days, classes = Counter(), Counter()
    n = 0
    with laspy.open(path) as f:
        h = f.header
        crs = h.parse_crs()
        for pts in f.chunk_iterator(CHUNK):
            n += len(pts)
            classes.update(dict(zip(*np.unique(np.asarray(pts.classification), return_counts=True))))
            # whole days: count per integer day of GPS time (86400 s)
            t = np.asarray(pts.gps_time)
            d = np.floor((t + ADJUSTED_GPS_OFFSET + GPS_EPOCH_UNIX - LEAP_SECONDS) / 86400).astype(np.int64)
            days.update(dict(zip(*np.unique(d, return_counts=True))))
        area_km2 = (h.x_max - h.x_min) * (h.y_max - h.y_min) / 1e6
        print(f"{path.name}: LAS {h.version}, format {h.point_format.id}, {n:,} points, "
              f"{n / (area_km2 * 1e6):.1f} pts/m2, CRS: {crs.to_string() if crs else 'none'}")
    flight = {datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).strftime("%Y-%m-%d"): int(c)
              for d, c in sorted(days.items())}
    print(f"  flight days (UTC, share of points): "
          + ", ".join(f"{k} {v / n:.0%}" for k, v in flight.items() if v / n >= 0.01))
    print(f"  classes: " + ", ".join(f"{int(k)}={v / n:.1%}" for k, v in sorted(classes.items())))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile-list", type=Path, help="tile CSV; checks the tiles that are already downloaded")
    ap.add_argument("--files", nargs="*", type=Path, default=[], help="explicit LAZ files")
    ap.add_argument("--limit", type=int, default=3, help="max number of tiles from the tile list (default 3)")
    args = ap.parse_args()

    files = list(args.files)
    if args.tile_list:
        with args.tile_list.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                p = LAZ_DIR / row["laz_file"]
                if p.exists() and p.stat().st_size == int(row["laz_size"]):
                    files.append(p)
                if len(files) >= args.limit:
                    break
    if not files:
        print("No complete LAZ tiles found.", file=sys.stderr)
        return 1
    for p in files:
        check(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
