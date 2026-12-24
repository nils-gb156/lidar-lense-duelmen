"""LiDAR embeddings: encode point cloud patches with a fine-tuned checkpoint from train.py.

For every patch of the chosen split, the fine-tuned OpenShape PointBERT encoder turns the
point cloud into a 1024-dim vector in the CLIP space of the teacher it was trained against (read from the
checkpoint). These vectors can be searched with that teacher's text encoder, like its DOP image embeddings.

The point input is built with the settings stored in the checkpoint (number of points, 25 m
scale, RGB value) and the fixed per-patch sampling of the val/test dataset, so the result is
reproducible. Patches with fewer than 1,000 points are skipped (same rule as in training).

Rule 3 (CLAUDE.md): use the val split for development; embed the test split only for the
final evaluation, after all settings are fixed.

Area: --area (default duelmen) is the area of the patches that are embedded (and of their DOP embeddings),
see pipeline/paths.py; the checkpoint is taken from data/models/ for every area. The split "all" embeds
every patch of the area: use it for an area the model was not trained in (e.g. a Muenster-trained model
on Duelmen). The output goes to the embeddings folder of the area that was embedded.

Input:  data/models/<run>/best.pt (or --ckpt)                              from train.py
        data/processed/patch_points/, dop_image_embeddings_<teacher>  (see dataset.py)
Output: data/embeddings/lidar_embeddings_<run>_<split>.npz   ids (patch_id), emb (N x 1024, L2-normalised)
        data/embeddings/lidar_embeddings_<run>_<split>.meta.json

Usage:
    python pipeline/04_embed/embed_lidar.py                         # dl_v1, val split
    python pipeline/04_embed/embed_lidar.py --run dl_v1 --split val --batch-size 8
    python pipeline/04_embed/embed_lidar.py --run dl_v1 --split test  # final evaluation only
    python pipeline/04_embed/embed_lidar.py --run mu_v1 --area duelmen --split all   # Muenster model on Duelmen
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline" / "03_finetune"))
sys.path.insert(0, str(ROOT / "pipeline"))
from dataset import PatchPointDataset  # noqa: E402
from openshape_loader import OPENSHAPE_DIR, build_model  # noqa: E402
from paths import add_area_argument, get_paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_area_argument(ap)
    ap.add_argument("--run", default="dl_v1", help="run folder in data/models/")
    ap.add_argument("--ckpt", default=None, help="checkpoint path (default: data/models/<run>/best.pt)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    ap.add_argument("--points-dir", default=None, help="point arrays (default: of --area)")
    ap.add_argument("--emb", default=None, help="DOP embeddings of the teacher (default: from the checkpoint)")
    ap.add_argument("--openshape-dir", default=str(OPENSHAPE_DIR))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="overwrite existing output")
    args = ap.parse_args()

    P = get_paths(args.area)
    MODELS_DIR, OUT_DIR = P.models_dir, P.embeddings_dir
    ckpt_path = Path(args.ckpt) if args.ckpt else MODELS_DIR / args.run / "best.pt"
    out_npz = OUT_DIR / f"lidar_embeddings_{args.run}_{args.split}.npz"
    out_meta = out_npz.with_suffix(".meta.json")
    if out_npz.exists() and not args.force:
        print(f"{out_npz} exists, skipping (use --force to rebuild)")
        return
    if args.split == "test":
        print("NOTE: test split -> only for the final evaluation (CLAUDE.md rule 3)")
    print(f"area: {args.area}, output: {OUT_DIR.relative_to(P.root)}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cmeta = ck["meta"]
    print(f"checkpoint {ckpt_path} (epoch {ck.get('epoch')}), CLIP {cmeta['clip_arch']} / {cmeta['clip_pretrained']}")

    # same input settings as in training; the dataset checks that the DOP embeddings fit the teacher
    ds = PatchPointDataset(
        args.split,
        points_dir=args.points_dir,
        area=args.area,
        teacher=cmeta["target_backbone"],  # also stored by older checkpoints (dl_v1, dl_v2)
        emb_file=args.emb,
        n_points=cmeta["n_points"],
        scale_m=cmeta["scale_m"],
        rgb_value=cmeta["rgb_value"],
        seed=cmeta.get("seed", 0),
    )
    if ds.emb_meta["clip_pretrained"] != cmeta["clip_pretrained"]:
        sys.exit(f"checkpoint trained against {cmeta['clip_pretrained']}, DOP embeddings are "
                 f"{ds.emb_meta['clip_pretrained']} (CLAUDE.md rule 1)")
    print(f"{args.split}: {ds.stats}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    model = build_model(Path(args.openshape_dir), out_dim=cmeta["target_dim"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                    pin_memory=device.type == "cuda")
    embs, ids = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(dl):
            pts = batch["points"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(pts)
            embs.append(F.normalize(out.float(), dim=1).cpu())
            ids.extend(batch["patch_id"])
            if i % 50 == 0 or i == len(dl) - 1:
                n = len(ids)
                el = time.time() - t0
                print(f"  {n:,}/{len(ds):,} patches | {n / el:.1f} patches/s "
                      f"| eta {(len(ds) - n) / max(n / el, 1e-9) / 60:.0f} min", flush=True)
    emb = torch.cat(embs).numpy().astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.stem + ".part.npz")
    np.savez(tmp, ids=np.array(ids), emb=emb)
    tmp.replace(out_npz)
    meta = {
        "backbone": f"lidar_{args.run}",
        "family": "lidar",
        "area": args.area,
        "split": args.split,
        "trained_in_area": cmeta.get("area", "duelmen"),
        "checkpoint": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_epoch": ck.get("epoch"),
        "checkpoint_val": ck.get("val"),
        "model": cmeta.get("model"),
        "model_version": cmeta.get("model_version"),
        "teacher": cmeta["target_backbone"],
        "clip_arch": cmeta["clip_arch"],
        "clip_pretrained": cmeta["clip_pretrained"],
        "clip_weights_source": cmeta.get("clip_weights_source"),
        "embedding_dim": int(emb.shape[1]),
        "normalized": "L2",
        "n_patches": int(len(ids)),
        "skipped_patches": ds.stats,
        "patch_size_m": cmeta.get("patch_size_m"),
        "data_source": cmeta.get("point_data_source"),
        "acquisition_year": cmeta.get("point_acquisition_year"),
        "input": {k: cmeta.get(k) for k in ("n_points", "scale_m", "rgb_value", "dropped_classes", "seed")},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved {out_npz} {emb.shape} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
