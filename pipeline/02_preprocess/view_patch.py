"""Interactive 3D view of point cloud patches (Open3D), read from the processed patch arrays.

Reads the files written by make_patch_points.py (so the points are exactly what the training
data is made of: x, y relative to the patch centre in m, z = height above ground in m),
cuts out the rows of a patch with the help of index.parquet and shows them in an Open3D window.

Orientation: x = east, y = north, z = up (HAG). The red / green / blue axes at the lower-left
corner of the patch are x / y / z; the white square is the 50 m patch outline at HAG = 0.
The DOP crop of the patch has the same north-up orientation, so it can be compared directly.

Colour modes (--color):
    hag        height above ground, viridis colour map (default)
    class      LAZ classification (ground brown, class 20 green, ...); same colours as analyse_laz.py
    intensity  laser return intensity, grey scale (clipped at the 99th percentile)

Input:  data/processed/patch_points/index.parquet, <tile>_xyz.npy, _class.npy, _intensity.npy
        data/patches/images/<tile>/<patch_id>.jpg   (only with --dop)
Output: none (interactive); --save-png writes a screenshot per patch.

Needs Open3D (pip install open3d). Mouse: left = rotate, wheel = zoom, ctrl + left = pan,
Q or close the window = next patch.

Usage:
    python pipeline/02_preprocess/view_patch.py 32_378_5745_13_03
    python pipeline/02_preprocess/view_patch.py 32_378_5745_13_03 --color class --dop
    python pipeline/02_preprocess/view_patch.py 32_378_5745_13_03 --sample 10000   # what the model sees
    python pipeline/02_preprocess/view_patch.py --random 5 --split val --color class
    python pipeline/02_preprocess/view_patch.py --random 3 --min-hag-max 30        # tall objects only
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POINTS_DIR = ROOT / "data" / "processed" / "patch_points"
IMG_DIR = ROOT / "data" / "patches" / "images"

PATCH_SIZE = 50  # m, must match make_patch_grid.py

# same colours / names as analyse_laz.py (that module cannot be imported: its folder name starts with a digit)
CLASS_COLORS = {1: "#bbbbbb", 2: "#a6761d", 17: "#e7298a", 18: "#ff0000", 20: "#1b9e77", 24: "#7570b3", 26: "#e6ab02"}
CLASS_NAMES = {1: "unclassified", 2: "ground", 17: "bridge", 18: "noise", 20: "last return not ground",
               24: "basement", 26: "synthetic ground"}
UNKNOWN_CLASS_COLOR = "#000000"  # classes that are not documented (e.g. 9, 14)


def hex_to_rgb(h: str) -> np.ndarray:
    """'#a6761d' -> array([0.65, 0.46, 0.11]) (Open3D wants floats 0..1)."""
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0


def load_patch(row: pd.Series) -> dict:
    """Memory-map the tile arrays and cut out the rows [start, start + count) of one patch."""
    s, c = int(row["start"]), int(row["count"])
    tile = row["tile"]
    sl = slice(s, s + c)
    return {
        "xyz": np.load(POINTS_DIR / f"{tile}_xyz.npy", mmap_mode="r")[sl].astype(np.float32),  # float16 -> float32
        "cls": np.load(POINTS_DIR / f"{tile}_class.npy", mmap_mode="r")[sl].astype(np.int64),
        "intensity": np.load(POINTS_DIR / f"{tile}_intensity.npy", mmap_mode="r")[sl].astype(np.float32),
    }


def colorize(data: dict, mode: str) -> np.ndarray:
    """(N, 3) float colours in 0..1 for the chosen colour mode."""
    n = len(data["xyz"])
    if mode == "hag":
        import matplotlib

        hag = data["xyz"][:, 2]
        # clip to [0, 99th percentile] so that a few tall points do not wash out the colour scale;
        # a minimum span of 5 m avoids a flat colour for flat patches
        hi = max(float(np.percentile(hag, 99)), 5.0)
        t = np.clip(hag / hi, 0, 1)
        return matplotlib.colormaps["viridis"](t)[:, :3]
    if mode == "class":
        colors = np.zeros((n, 3))
        for k in np.unique(data["cls"]):
            colors[data["cls"] == k] = hex_to_rgb(CLASS_COLORS.get(int(k), UNKNOWN_CLASS_COLOR))
        return colors
    # intensity: grey scale, robust against a few very bright returns
    inten = data["intensity"]
    hi = max(float(np.percentile(inten, 99)), 1.0)
    g = np.clip(inten / hi, 0, 1)
    return np.stack([g, g, g], axis=1).astype(np.float64)


def pick_rows(index: pd.DataFrame, args: argparse.Namespace) -> list[pd.Series]:
    """Rows of the patches to show: the given ids, or a random selection with optional filters."""
    if args.patch_ids:
        rows = []
        for pid in args.patch_ids:
            hit = index[index["patch_id"] == pid]
            if hit.empty:
                sys.exit(f"patch {pid} not in index.parquet (outside the boundary or not processed yet)")
            rows.append(hit.iloc[0])
        return rows
    if not args.random:
        sys.exit("give at least one patch id or --random N")

    sel = index[index["count"] > 0]
    if args.split:
        sel = sel[sel["split"] == args.split]
    if args.min_hag_max is not None:
        sel = sel[sel["hag_max"] >= args.min_hag_max]  # e.g. 30 -> buildings / trees / turbines
    if sel.empty:
        sys.exit("no patch matches the filters")
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(sel), size=min(args.random, len(sel)), replace=False)
    return [sel.iloc[i] for i in picks]


def show(row: pd.Series, args: argparse.Namespace) -> None:
    """Print patch statistics and open the Open3D window."""
    import open3d as o3d

    pid = row["patch_id"]
    data = load_patch(row)
    n_total = len(data["xyz"])
    if n_total == 0:
        print(f"{pid}: no points, skipped")
        return

    # optional random subset: the same kind of draw as the training dataset (uniform, without replacement).
    # The exact points differ from a training epoch, because those depend on seed, epoch and patch index.
    if args.sample and n_total > args.sample:
        pick = np.sort(np.random.default_rng(args.seed).choice(n_total, args.sample, replace=False))
        data = {k: v[pick] for k, v in data.items()}
    n = len(data["xyz"])

    xyz, cls = data["xyz"], data["cls"]
    print(f"\n{pid}  split={row.get('split')}  points shown {n:,} of {n_total:,}")
    print(f"  HAG {xyz[:, 2].min():.1f} .. {xyz[:, 2].max():.1f} m, "
          f"x {xyz[:, 0].min():.1f} .. {xyz[:, 0].max():.1f} m, y {xyz[:, 1].min():.1f} .. {xyz[:, 1].max():.1f} m")
    k, c = np.unique(cls, return_counts=True)
    print("  classes: " + ", ".join(f"{int(a)} {CLASS_NAMES.get(int(a), 'undocumented')} {b / n:.0%}" for a, b in zip(k, c)))

    if args.dop:
        # the DOP crop is a normal JPEG: open it in the default image viewer (north up, like the points)
        img = IMG_DIR / row["tile"] / f"{pid}.jpg"
        if img.exists():
            from PIL import Image

            Image.open(img).show(title=pid)
        else:
            print(f"  no DOP crop at {img}")

    # --- geometry: points, patch outline at HAG = 0, axes at the lower-left corner ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colorize(data, args.color))

    h = PATCH_SIZE / 2
    corners = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], dtype=np.float64)
    outline = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector([[0, 1], [1, 2], [2, 3], [3, 0]]),
    )
    outline.paint_uniform_color([1, 1, 1])
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0, origin=[-h, -h, 0])

    # --- window (Visualizer instead of draw_geometries: needed to set point size and background) ---
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"{pid} ({args.color}, {n:,} points)", width=1280, height=800)
    for g in (pcd, outline, axes):
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.point_size = args.point_size
    opt.background_color = np.array([0.08, 0.08, 0.1])
    vis.poll_events()
    vis.update_renderer()
    if args.save_png:
        out = Path(args.save_png)
        out.mkdir(parents=True, exist_ok=True)
        vis.capture_screen_image(str(out / f"{pid}_{args.color}.png"), do_render=True)
        print(f"  screenshot -> {out / f'{pid}_{args.color}.png'}")
    vis.run()  # blocks until the window is closed
    vis.destroy_window()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patch_ids", nargs="*", help="patch ids, e.g. 32_378_5749_10_10 (shown one after the other)")
    ap.add_argument("--random", type=int, default=0, metavar="N", help="show N random patches instead")
    ap.add_argument("--split", choices=["train", "val", "test"], help="with --random: only this split")
    ap.add_argument("--min-hag-max", type=float, default=None,
                    help="with --random: only patches whose highest point is at least this many m above ground")
    ap.add_argument("--color", choices=["hag", "class", "intensity"], default="hag")
    ap.add_argument("--sample", type=int, default=0, metavar="N",
                    help="show only N random points (10000 = size of the training input)")
    ap.add_argument("--dop", action="store_true", help="also open the DOP crop of the patch in the image viewer")
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-png", default=None, metavar="DIR", help="also save a screenshot per patch into DIR")
    args = ap.parse_args()

    try:
        import open3d  # noqa: F401
    except ImportError:
        sys.exit("Open3D is missing: pip install open3d (in the pcsearch environment)")

    index_path = POINTS_DIR / "index.parquet"
    if not index_path.exists():
        sys.exit(f"{index_path} not found, run make_patch_points.py first")
    index = pd.read_parquet(index_path)

    for row in pick_rows(index, args):
        show(row, args)


if __name__ == "__main__":
    main()
