"""OSM ground truth for the text-search evaluation (precision@k, R-precision, AP).

For each of 20 query classes the script fetches OSM features as of a snapshot date from
Overpass (historical query, `[date:"..."]`), decides for every 50 m patch whether it is
relevant, and counts the positives per split.

Why a snapshot: the LiDAR and the DOP are from 2024. Current OSM contains objects built
later (e.g. new solar parks), which would be false positives. So the labels are taken as of
a date after the 2024 flights. Objects that existed in 2024 but were mapped later are
missing, so the labels are a LOWER BOUND of the true positives.
Check the flight dates first (LiDAR: 2024-03-09 to 03-17 and 2024-12-01; exact DOP 2024
flight dates: dop_meta.zip, open) and pass --date AFTER them.

Which classes: the ones listed in pipeline/05_evaluate/eval_classes.json (single source of truth, also
read by evaluate_osm.py). Only the raw queries they need are downloaded. To add or remove a class, edit
that file (and CLASSES here for a new class).

Relevance rules (per class, see CLASSES):
    "area": polygon features, relevant if they cover at least AREA_FRAC (15 %, the same for every
            area class, not verified against anything) of the 2,500 m2 patch
    "hit":  any feature (point, line, polygon) intersects the patch

The raw OSM download is cached per query in data/osm/<date>/raw_<query>.parquet and reused;
use --refetch to download again. Overpass `[date:...]` is an osmnx setting that I could not
test for this area: if the result looks like current OSM, check the query first.

Input:  data/patches/patch_index.parquet   (needs the column split, see make_split.py)
        data/raw/boundary/duelmen_boundary.gpkg
Output: data/osm/<date>/raw_<query>.parquet   raw OSM features (EPSG:25832)
        data/osm/<date>/labels.parquet        patch_id, tile, split, q_<class> (bool)
        data/osm/<date>/counts.csv            positives per class and split + status

Status per class (thresholds are options): positives in val or test
    < --min-drop   DROP (not usable)
    < --min-p10    R-precision / AP only
    otherwise      ok (P@10 usable)

Usage:
    python pipeline/05_evaluate/make_osm_labels.py --date 2024-12-31T00:00:00Z
    python pipeline/05_evaluate/make_osm_labels.py --date 2024-12-31T00:00:00Z --refetch-only natural building
    # after adding stream/bus_stop/playground (old raw files lack them):
    python pipeline/05_evaluate/make_osm_labels.py --date 2024-12-31T00:00:00Z --refetch-only waterway highway leisure

Current OSM instead of the snapshot: natural=water and building=house (CURRENT_PARTS) are taken
from today's OSM, because the historical query for them runs out of memory on the public
Overpass server. They change slowly, but objects built after the snapshot count as positives.
The classes "water" and "house_area" are marked in the column "source" of counts.csv.
Overpass errors that come as a normal answer (out of memory, timeout) now raise an error
(install_remark_check) and are retried, instead of looking like "no features".

Empty answers: for tags that certainly occur in Duelmen (EXPECT: natural=water, building=house,
landuse=forest/farmland) an empty Overpass answer is retried and then tried cell by cell
(--cell-m); building=house is always downloaded cell by cell. If such a tag stays empty the
script stops (use --allow-empty to accept it).
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
PATCH_INDEX = ROOT / "data" / "patches" / "patch_index.parquet"
BOUNDARY = ROOT / "data" / "raw" / "boundary" / "duelmen_boundary.gpkg"
OUT_ROOT = ROOT / "data" / "osm"
SPLITS = ("train", "val", "test")
CRS = 25832

# OSM keys that are kept from the download (everything else is dropped)
KEEP = ["amenity", "parking", "junction", "landuse", "natural", "waterway", "railway", "highway",
        "power", "plant:source", "generator:source", "leisure", "sport", "building", "bridge", "water"]

# Overpass queries (osmnx tags dict: a feature matches if ANY key/value pair matches)
RAW = {
    "pitch": {"leisure": "pitch"},
    "parking": {"amenity": "parking"},
    "junction": {"junction": "roundabout"},
    "landuse": {"landuse": ["cemetery", "allotments", "industrial", "farmyard", "forest", "farmland"]},
    "natural": {"natural": ["water", "wood", "tree_row"]},
    "waterway": {"waterway": ["river", "stream"]},
    "railway": {"railway": "rail"},
    "highway": {"highway": ["motorway", "trunk", "bus_stop"]},
    "power": {"power": ["plant", "generator", "tower"]},
    "building": {"building": ["apartments", "industrial", "warehouse", "house", "detached",
                               "semidetached_house", "terrace"]},
    "bridge": {"bridge": True},
    "leisure": {"leisure": "playground"},
}
# Tags that certainly occur in Duelmen: an empty answer for them is a server problem, not "no features".
# (Found on 2026-12-11: natural=water and building=house came back empty and were silently accepted.)
EXPECT = {("natural", "water"), ("building", "house"), ("landuse", "farmland"), ("landuse", "forest")}
# Heavy tags that are always downloaded cell by cell (many features)
GRID_PARTS = {("building", "house")}
# Tags that are downloaded from CURRENT OSM, not from the snapshot: the historical query for them
# runs out of memory on the public Overpass server ("Query run out of memory using about 2048 MB of
# RAM", checked 2026-12-11 for natural=water in overpass-turbo). Water bodies and houses change
# slowly, but objects built after the snapshot date count as positives: state this in the report.
# waterway=stream: same out-of-memory remark for the dated query (2026-12-12, 5 retries); streams
# are long-lived, but a stream mapped after the snapshot date also counts as a positive.
# power=tower: same out-of-memory remark for the dated query (2026-12-12, 4 retries). Pylons stand for
# decades, but a pylon built after the snapshot date also counts as a positive.
CURRENT_PARTS = {("natural", "water"), ("building", "house"), ("waterway", "stream"), ("power", "tower")}
# classes with a part from current OSM, for the "source" column of counts.csv
CURRENT_CLASSES = {"water": "current OSM", "house_area": "mixed (building=house: current OSM)",
                   "stream_river": "mixed (waterway=stream: current OSM)",
                   "power_pylon": "current OSM"}


def s(d: pd.DataFrame, col: str) -> pd.Series:
    """Tag column as string (empty string if the key does not occur in the download)."""
    if col in d.columns:
        return d[col].astype("string").fillna("")
    return pd.Series("", index=d.index, dtype="string")


def is_poly(d: gpd.GeoDataFrame) -> pd.Series:
    return d.geom_type.isin(["Polygon", "MultiPolygon"])


# One threshold for every area class: a patch is relevant if the OSM polygons cover at least this
# share of it (15 % of 2,500 m2 = 375 m2, "the object is clearly visible in the patch"). The same value
# for all classes on purpose: no per-class tuning. Decided 2026-12-11 after looking at the val top-10
# of dl_v3 (before: 30-70 % depending on the class, which labelled the edge patches of a pitch or a
# cemetery as not relevant). It applies to all variants; val numbers before and after are not
# comparable. Line and point classes ("hit") need no threshold: any intersection counts.
AREA_FRAC = 0.15
# Decision 2026-12-11 (user): every class is labelled by any intersection of an OSM feature with the
# patch ("hit"); the 15 % area rule (kind="area") is switched off. Set False to restore it.
ANY_INTERSECTION = True

# Each class: raw query, filter (mask over the raw features), kind ("area" or "hit"), frac (AREA_FRAC
# for "area"). Class definitions are the part to adjust.
CLASSES = {
    # flat classes, well mapped
    "solar_park": dict(raw="power", kind="area", frac=AREA_FRAC,
                       filt=lambda d: ((s(d, "plant:source") == "solar") | (s(d, "generator:source") == "solar"))
                       & is_poly(d) & (d.area >= 2000)),
    "wind_turbine": dict(raw="power", kind="hit", frac=None,
                         filt=lambda d: s(d, "generator:source") == "wind"),
    "power_pylon": dict(raw="power", kind="hit", frac=None, filt=lambda d: s(d, "power") == "tower"),
    "roundabout": dict(raw="junction", kind="hit", frac=None,
                       filt=lambda d: s(d, "junction") == "roundabout"),
    "parking_lot": dict(raw="parking", kind="area", frac=AREA_FRAC,
                        filt=lambda d: (s(d, "amenity") == "parking") & (s(d, "parking") != "underground")),
    "football_pitch": dict(raw="pitch", kind="area", frac=AREA_FRAC,
                           filt=lambda d: s(d, "sport").str.contains("soccer")),
    # small objects (one tennis court is about 260 m2, a playground a few hundred): "hit", because they
    # could never reach AREA_FRAC of a patch
    "tennis_courts": dict(raw="pitch", kind="hit", frac=None,
                          filt=lambda d: s(d, "sport").str.contains("tennis")),
    "playground": dict(raw="leisure", kind="hit", frac=None, filt=lambda d: s(d, "leisure") == "playground"),
    "bus_stop": dict(raw="highway", kind="hit", frac=None, filt=lambda d: s(d, "highway") == "bus_stop"),
    "cemetery": dict(raw="landuse", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "landuse") == "cemetery"),
    "allotments": dict(raw="landuse", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "landuse") == "allotments"),
    "water": dict(raw="natural", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "natural") == "water"),
    # stream (Bach) and river (Fluss); canals are not included. Many streams are narrow or under trees
    # and may not be visible in the DOP: check the top-10 pictures
    "stream_river": dict(raw="waterway", kind="hit", frac=None,
                         filt=lambda d: s(d, "waterway").isin(["river", "stream"])),
    "railway": dict(raw="railway", kind="hit", frac=None, filt=lambda d: s(d, "railway") == "rail"),
    "motorway": dict(raw="highway", kind="hit", frac=None,
                     filt=lambda d: s(d, "highway").isin(["motorway", "trunk"])),
    "industrial_area": dict(raw="landuse", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "landuse") == "industrial"),
    "farmyard": dict(raw="landuse", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "landuse") == "farmyard"),
    # classes where 3D information should help
    "apartments": dict(raw="building", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "building") == "apartments"),
    "industrial_hall": dict(raw="building", kind="area", frac=AREA_FRAC,
                            filt=lambda d: s(d, "building").isin(["industrial", "warehouse"])),
    "house_area": dict(raw="building", kind="area", frac=AREA_FRAC,
                       filt=lambda d: s(d, "building").isin(["house", "detached", "semidetached_house", "terrace"])),
    "bridge": dict(raw="bridge", kind="hit", frac=None,
                   filt=lambda d: (s(d, "bridge") != "") & (s(d, "bridge") != "no")),
    "tree_row": dict(raw="natural", kind="hit", frac=None, filt=lambda d: s(d, "natural") == "tree_row"),
    # sanity checks
    "forest": dict(raw="landuse", kind="area", frac=AREA_FRAC,
                   filt=lambda d: (s(d, "landuse") == "forest") | (s(d, "natural") == "wood")),
    "farmland": dict(raw="landuse", kind="area", frac=AREA_FRAC, filt=lambda d: s(d, "landuse") == "farmland"),
}
# "forest" uses natural=wood from the "natural" query as well, so it needs both downloads
EXTRA_RAW = {"forest": ["natural"]}
# Tag that must occur in the raw file of the class (else the raw file is probably an old download made
# before the class existed: --refetch-only <query>)
REQUIRE = {"stream_river": ("waterway", "stream"), "bus_stop": ("highway", "bus_stop"),
           "playground": ("leisure", "playground"), "power_pylon": ("power", "tower")}
# The classes that are labelled are the ones in this file (single source of truth, also used by
# evaluate_osm.py); the other entries of CLASSES are kept but not computed
CLASSES_JSON = ROOT / "pipeline" / "05_evaluate" / "eval_classes.json"


@lru_cache(maxsize=1)
def study_geom():
    """Dülmen boundary, simplified and buffered, in EPSG:25832."""
    b = gpd.read_file(BOUNDARY).to_crs(CRS)
    g = b.geometry.union_all() if hasattr(b.geometry, "union_all") else b.geometry.unary_union
    return g.simplify(25).buffer(100)


def study_polygon_4326():
    """Study area as WGS84 polygon for the Overpass query."""
    return gpd.GeoSeries([study_geom()], crs=CRS).to_crs(4326).iloc[0]


def grid_cells_4326(cell_m: float) -> list:
    """Study area cut into square cells (WGS84 polygons), for heavy queries."""
    g = study_geom()
    minx, miny, maxx, maxy = g.bounds
    cells = []
    for x in np.arange(minx, maxx, cell_m):
        for y in np.arange(miny, maxy, cell_m):
            c = g.intersection(box(x, y, x + cell_m, y + cell_m))
            if c.geom_type in ("Polygon", "MultiPolygon") and c.area > 1e4:
                cells.append(c)
    return list(gpd.GeoSeries(cells, crs=CRS).to_crs(4326))


def tag_parts(tags: dict) -> list[dict]:
    """Split a tags dict with value lists into one small query per value (gentler on Overpass)."""
    parts = []
    for k, v in tags.items():
        if isinstance(v, list):
            parts += [{k: x} for x in v]
        else:
            parts.append({k: v})
    return parts


def empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=4326)


def install_remark_check(ox) -> None:
    """Make osmnx fail on an Overpass "remark" (e.g. out of memory, timeout).

    Overpass sends such errors as a normal answer (HTTP 200) with a remark and no elements, which
    osmnx reports as "no data". The check wraps a private osmnx function; if that does not exist in
    your osmnx version, the script warns and the empty answers must be watched by hand.
    """
    mod = getattr(ox, "_overpass", None)
    orig = getattr(mod, "_overpass_request", None)
    if orig is None:
        print("WARNING: osmnx._overpass._overpass_request not found, Overpass errors cannot be detected")
        return
    if getattr(orig, "_remark_check", False):
        return

    def checked(*args, **kwargs):
        response_json = orig(*args, **kwargs)
        if isinstance(response_json, dict) and response_json.get("remark"):
            raise RuntimeError(f"Overpass remark: {response_json['remark']}")
        return response_json

    checked._remark_check = True
    mod._overpass_request = checked


def download_part(tags: dict, poly, retries: int, expect: bool):
    """One Overpass query with retries and growing waits (the public server is often at capacity).

    An empty answer (osmnx: InsufficientResponseError) is accepted as "no features" only if
    expect is False. For tags that certainly occur in Duelmen (EXPECT) an empty answer is
    treated like a failure and retried; if it stays empty after the retries, None is returned.
    """
    import osmnx as ox

    for attempt in range(retries + 1):
        try:
            return ox.features_from_polygon(poly, tags)
        except Exception as e:
            is_empty = "InsufficientResponse" in type(e).__name__
            if is_empty and not expect:
                return empty_gdf()
            if attempt == retries:
                if is_empty:
                    return None
                raise
            wait = 20 * 2 ** attempt  # 20, 40, 80, 160, 320 s ...
            msg = "empty answer" if is_empty else (str(e).splitlines() or [type(e).__name__])[0][:100]
            print(f"  {tags} failed ({type(e).__name__}: {msg}); retry {attempt + 1}/{retries} in {wait} s",
                  flush=True)
            time.sleep(wait)


def download_grid(tags: dict, retries: int, cell_m: float) -> gpd.GeoDataFrame:
    """The same query cell by cell (smaller queries for heavy tags); empty cells are fine."""
    cells = grid_cells_4326(cell_m)
    frames = []
    for i, cell in enumerate(cells, 1):
        g = download_part(tags, cell, retries, expect=False)
        frames.append(g)
        print(f"  {tags} cell {i}/{len(cells)}: {len(g)} features", flush=True)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return empty_gdf()
    g = pd.concat(frames)
    return g[~g.index.duplicated(keep="first")]  # features that cross cell borders come twice


def fetch(name: str, date: str, out_dir: Path, refetch: bool, endpoint: str | None,
          retries: int, cell_m: float, allow_empty: bool) -> gpd.GeoDataFrame:
    """Raw OSM features of one query as of `date`, cached as GeoParquet in EPSG:25832."""
    path = out_dir / f"raw_{name}.parquet"
    if path.exists() and not refetch:
        return gpd.read_parquet(path)

    import osmnx as ox  # only needed for the download

    # historical Overpass query: the date goes into the global settings of the query
    set_dated = '[out:json][timeout:{timeout}][date:"' + date + '"]{maxsize}'
    set_current = "[out:json][timeout:{timeout}]{maxsize}"
    # osmnx would cache a "runtime error" answer like a normal one and return it again on every retry,
    # so its cache is off (this script caches the finished result per query itself)
    ox.settings.use_cache = False
    ox.settings.log_console = False
    install_remark_check(ox)
    if endpoint:  # default: the osmnx default (overpass-api.de); mirrors may not serve historical data
        ox.settings.overpass_url = endpoint
    print(f"downloading '{name}' {RAW[name]} as of {date} ...", flush=True)
    poly = study_polygon_4326()
    frames = []
    for part in tag_parts(RAW[name]):
        key = next(iter(part.items()))
        if key in CURRENT_PARTS:
            ox.settings.overpass_settings = set_current
            print(f"  {part}: CURRENT OSM (not the {date[:10]} snapshot), see CURRENT_PARTS", flush=True)
        else:
            ox.settings.overpass_settings = set_dated
        g = None
        if key not in GRID_PARTS:  # whole study area at once
            g = download_part(part, poly, retries, expect=key in EXPECT)
            if g is None:
                print(f"  {part}: still empty after {retries} retries, trying cells of {cell_m:.0f} m", flush=True)
        if g is None:  # heavy tag or empty although the tag certainly occurs: cell by cell
            g = download_grid(part, retries, cell_m)
            if g.empty and key in EXPECT and not allow_empty:
                sys.exit(f"{part} returned no features, although it certainly occurs in Duelmen. "
                         "Try again later (server problem?) or use --allow-empty to accept it.")
        frames.append(g)
        print(f"  {part}: {len(g)} features", flush=True)
    frames = [f for f in frames if not f.empty]
    if frames:
        g = pd.concat(frames)
        g = gpd.GeoDataFrame(g[~g.index.duplicated(keep="first")], geometry="geometry", crs=4326)
    else:
        g = empty_gdf()

    g = g.reset_index(drop=True).to_crs(CRS)
    cols = [c for c in KEEP if c in g.columns]
    g = g[cols + ["geometry"]].copy()
    for c in cols:
        g[c] = g[c].astype("string")
    g["geometry"] = g.geometry.make_valid()
    g = g[~g.geometry.is_empty]
    out_dir.mkdir(parents=True, exist_ok=True)
    g.to_parquet(path)
    print(f"  {len(g)} features saved to {path}")
    return g


def label(patches: gpd.GeoDataFrame, feats: gpd.GeoDataFrame, kind: str, frac) -> np.ndarray:
    """Boolean array over the patches: relevant or not."""
    none = np.zeros(len(patches), dtype=bool)
    if feats.empty:
        return none
    if kind == "hit":
        j = gpd.sjoin(patches[["geometry"]], feats[["geometry"]], how="inner", predicate="intersects")
        return patches.index.isin(j.index)
    polys = feats[is_poly(feats)]
    if polys.empty:
        return none
    inter = gpd.overlay(patches[["patch_id", "geometry"]], polys[["geometry"]],
                        how="intersection", keep_geom_type=True)
    if inter.empty:
        return none
    # dissolve per patch so overlapping polygons are not counted twice
    area = inter.dissolve(by="patch_id").area
    patch_area = patches.set_index("patch_id").geometry.area
    share = area / patch_area.reindex(area.index)
    return patches["patch_id"].isin(share[share >= frac].index).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True,
                    help='snapshot date, ISO 8601, e.g. 2024-12-31T00:00:00Z (after the LiDAR and DOP flights)')
    ap.add_argument("--min-drop", type=int, default=5, help="below this many positives in val or test: DROP")
    ap.add_argument("--min-p10", type=int, default=20, help="below this: R-precision / AP only")
    ap.add_argument("--refetch", action="store_true", help="download ALL queries from Overpass again")
    ap.add_argument("--refetch-only", nargs="+", default=[], metavar="QUERY",
                    help="download only these queries again (names of the raw_<query>.parquet files, "
                         "e.g. natural building)")
    ap.add_argument("--cell-m", type=float, default=5000,
                    help="cell size in metres for cell-by-cell downloads of heavy tags (default 5000)")
    ap.add_argument("--allow-empty", action="store_true",
                    help="accept an empty answer for tags that certainly occur (natural=water, building=house, ...)")
    ap.add_argument("--retries", type=int, default=5,
                    help="retries per Overpass query with waits of 20, 40, 80 ... s (default 5)")
    ap.add_argument("--endpoint", default=None,
                    help="Overpass base URL, e.g. https://overpass.kumi.systems/api (default: osmnx default, "
                         "overpass-api.de). Whether a mirror serves historical [date:] queries is NOT verified: "
                         "a mirror may ignore the date and return current data")
    args = ap.parse_args()

    try:
        datetime.strptime(args.date, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        sys.exit("--date must look like 2024-12-31T00:00:00Z")
    if not PATCH_INDEX.exists():
        sys.exit(f"{PATCH_INDEX} not found")

    patches = gpd.read_parquet(PATCH_INDEX)
    if patches.crs is None:
        patches = patches.set_crs(CRS)
    patches = patches.to_crs(CRS).reset_index(drop=True)
    if "split" not in patches.columns or patches["split"].isna().any():
        sys.exit("patch index has no complete split column, run make_split.py first")

    cfg = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    active = [c["class"] for c in cfg["classes"]]
    unknown = [a for a in active if a not in CLASSES]
    if unknown:
        sys.exit(f"{CLASSES_JSON.name}: classes {unknown} are not defined in CLASSES, known: {sorted(CLASSES)}")

    out_dir = OUT_ROOT / args.date[:10]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps({
        "snapshot_date": args.date, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Overpass API via osmnx", "endpoint": args.endpoint or "osmnx default",
        "current_osm_parts": [f"{k}={v}" for k, v in sorted(CURRENT_PARTS)],
        "area_frac": None if ANY_INTERSECTION else AREA_FRAC,
        "any_intersection": ANY_INTERSECTION,
        "classes": active}, indent=2))

    # downloads (one per query, reused by several classes)
    needed = sorted({CLASSES[a]["raw"] for a in active} | {r for a in active for r in EXTRA_RAW.get(a, [])})
    bad = [n for n in args.refetch_only if n not in RAW]
    if bad:
        sys.exit(f"--refetch-only: unknown queries {bad}, choose from {sorted(RAW)}")
    raw = {n: fetch(n, args.date, out_dir, args.refetch or n in args.refetch_only, args.endpoint,
                    args.retries, args.cell_m, args.allow_empty) for n in needed}

    # a class whose key tag is missing in its raw file: the file is from before the class existed
    for name in active:
        if name in REQUIRE:
            key, val = REQUIRE[name]
            raw_name = CLASSES[name]["raw"]
            if not (s(raw[raw_name], key) == val).any():
                msg = (f"class {name}: no {key}={val} in raw_{raw_name}.parquet. Old download? run again with "
                       f"--refetch-only {raw_name}")
                if args.allow_empty:
                    print("WARNING: " + msg)
                else:
                    sys.exit(msg + " (--allow-empty accepts it)")

    labels = patches[["patch_id", "tile", "split"]].copy()
    counts = []
    for name in active:
        c = CLASSES[name]
        feats = raw[c["raw"]]
        if name in EXTRA_RAW:  # forest = landuse=forest OR natural=wood
            feats = pd.concat([feats] + [raw[r] for r in EXTRA_RAW[name]], ignore_index=True)
            feats = gpd.GeoDataFrame(feats, geometry="geometry", crs=CRS)
        feats = feats[c["filt"](feats)] if not feats.empty else feats
        labels[f"q_{name}"] = label(patches, feats, "hit" if ANY_INTERSECTION else c["kind"], c["frac"])
        row = {"class": name, "n_osm_features": len(feats),
               "source": CURRENT_CLASSES.get(name, f"snapshot {args.date[:10]}")}
        for sp in SPLITS:
            row[sp] = int((labels[f"q_{name}"] & (labels["split"] == sp)).sum())
        m = min(row["val"], row["test"])
        row["status"] = "DROP" if m < args.min_drop else ("R-prec/AP only" if m < args.min_p10 else "ok")
        counts.append(row)
        print(f"  {name:16s} features {row['n_osm_features']:6d}  train {row['train']:6d}  "
              f"val {row['val']:5d}  test {row['test']:5d}  {row['status']}", flush=True)

    labels.to_parquet(out_dir / "labels.parquet", index=False)
    table = pd.DataFrame(counts)
    table.to_csv(out_dir / "counts.csv", index=False)
    print("\n" + table.to_string(index=False))
    print(f"\nsnapshot {args.date}; thresholds: DROP < {args.min_drop}, R-prec/AP only < {args.min_p10} "
          f"positives in val or test")
    print(f"saved {out_dir / 'labels.parquet'} and {out_dir / 'counts.csv'}")


if __name__ == "__main__":
    main()
