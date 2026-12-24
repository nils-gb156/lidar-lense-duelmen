"""Check DOP image embeddings of one area and backbone before they are used (training targets, search).

Checks (each prints OK / FAIL / WARN):
 1. embedding file, .meta.json and crop meta exist; the CLIP model in the meta is the expected one
 2. ids = patch ids of the patch index, same order, no duplicates; ids_md5 in the meta matches
 3. shape (N, D), float32, all values finite, rows L2-normalised
 4. every crop file of every patch exists
 5. diversity: no duplicate vectors, mean cosine between random pairs (all DOP vectors share a large common
    direction, so this is high, e.g. 0.6-0.9; a value near 1.0 would mean the vectors carry no information)
 6. the *_test file (first patches, from --limit) agrees with the same rows of the full file
 7. --recompute N: N random crops are embedded again with the model and compared with the stored rows. This is
    the decisive test that row i really belongs to crop i (loads the 3.9 GB checkpoint, needs the env of embed_*.py)

Input:  data/embeddings/dop_image_embeddings_<backbone>.npz (+ .meta.json), patch index, crops
        (data/<area>/... for another area, see pipeline/paths.py)
Output: text only, exit code 1 if a check failed

Usage:
    python pipeline/04_embed/check_embeddings.py --area muenster
    python pipeline/04_embed/check_embeddings.py --area muenster --recompute 32
    python pipeline/04_embed/check_embeddings.py --emb path/to/file.npz --area muenster --skip-crops
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/ for paths.py
from paths import add_area_argument, get_paths  # noqa: E402

EXPECTED_CLIP = {"georsclip_vith14": "RS5M_ViT-H-14.pt", "openclip_vith14": "laion2b_s32b_b79k"}
failed = 0


def report(ok: bool | None, text: str) -> None:
    """ok True -> OK, False -> FAIL (counted), None -> WARN."""
    global failed
    tag = {True: "OK  ", False: "FAIL", None: "WARN"}[ok]
    failed += ok is False
    print(f"[{tag}] {text}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_area_argument(ap)
    ap.add_argument("--backbone", default="georsclip_vith14", help="default georsclip_vith14 (the teacher)")
    ap.add_argument("--emb", type=Path, help="embedding file, overrides the default of --area / --backbone")
    ap.add_argument("--recompute", type=int, default=0, metavar="N", help="re-embed N random crops with the model")
    ap.add_argument("--skip-crops", action="store_true", help="do not check that all crop files exist")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    P = get_paths(args.area)
    emb_path = args.emb or P.embeddings_dir / f"dop_image_embeddings_{args.backbone}.npz"
    meta_path = emb_path.with_suffix(".meta.json")
    print(f"area {args.area}, file {emb_path}")
    if not emb_path.exists() or not meta_path.exists():
        report(False, "embedding file or .meta.json missing")
        return 1
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(emb_path)
    ids, emb = data["ids"].astype(str), data["emb"]
    n = len(ids)

    # 1. meta
    exp = EXPECTED_CLIP.get(meta.get("backbone", args.backbone))
    report(exp is not None and meta.get("clip_pretrained") == exp,
           f"CLIP model in meta: {meta.get('clip_arch')} / {meta.get('clip_pretrained')} (expected {exp})")
    if "area" in meta:
        report(meta["area"] == args.area, f"area in meta: {meta['area']}")
    else:
        report(None, "no area in meta (file from before --area)")

    # 2. ids against the patch index
    index = pd.read_parquet(P.patch_index, columns=["patch_id", "tile"])
    is_test = "_test" in emb_path.stem
    expected_ids = index["patch_id"].to_numpy().astype(str)[: n if is_test else None]
    report(len(set(ids)) == n, f"{n:,} ids, no duplicates" if len(set(ids)) == n else f"{n - len(set(ids))} duplicate ids")
    same = len(ids) == len(expected_ids) and bool((ids == expected_ids).all())
    report(same, f"ids equal the patch index ({len(index):,} patches) in the same order"
           if same else f"ids differ from the patch index ({len(index):,} patches)")
    md5 = hashlib.md5("\n".join(ids).encode()).hexdigest()
    if "ids_md5" in meta:
        report(md5 == meta["ids_md5"], "ids_md5 matches the meta")

    # 3. array
    report(emb.ndim == 2 and emb.shape[0] == n, f"shape {emb.shape}")
    report(emb.dtype == np.float32, f"dtype {emb.dtype}")
    finite = bool(np.isfinite(emb).all())
    report(finite, "all values finite" if finite else f"{(~np.isfinite(emb)).sum()} non-finite values")
    norm = np.linalg.norm(np.nan_to_num(emb), axis=1)
    report(float(np.abs(norm - 1).max()) < 1e-2, f"L2 norms: min {norm.min():.4f}, max {norm.max():.4f}")

    # 4. crops
    if not args.skip_crops:
        img_dir = P.images_dir
        tiles = index.set_index("patch_id")["tile"].reindex(ids)
        missing = [p for p in ids if not (img_dir / tiles[p] / f"{p}.jpg").exists()] if not tiles.isna().any() else ["?"]
        report(not missing, "all crops exist" if not missing else f"{len(missing)} crops missing, e.g. {missing[:3]}")

    # 5. diversity
    rng = np.random.default_rng(args.seed)
    sub = emb[rng.choice(n, min(n, 3000), replace=False)]
    sub = sub / np.linalg.norm(sub, axis=1, keepdims=True)
    sim = sub @ sub.T
    off = sim[~np.eye(len(sub), dtype=bool)]
    m = min(n, 20000)
    n_dup = m - len({r.tobytes() for r in emb[:m]})
    report(n_dup == 0, f"no duplicate vectors (first 20,000 rows)" if n_dup == 0 else f"{n_dup} duplicate vectors")
    report(float(off.mean()) < 0.95, f"mean cosine between random pairs {off.mean():.3f} (5th / 95th percentile "
           f"{np.percentile(off, 5):.3f} / {np.percentile(off, 95):.3f})")

    # 6. test file
    test_path = emb_path.with_name(emb_path.stem + "_test.npz")
    if not is_test and test_path.exists():
        t = np.load(test_path)
        m = len(t["ids"])
        cos = (t["emb"] * emb[:m]).sum(1) / (np.linalg.norm(t["emb"], axis=1) * np.linalg.norm(emb[:m], axis=1))
        report(bool((t["ids"].astype(str) == ids[:m]).all()) and float(cos.min()) > 0.99,
               f"_test file ({m} patches) agrees with the full file: min cosine {cos.min():.5f}")

    # 7. recompute
    if args.recompute:
        import torch
        from PIL import Image

        import clip_backbones

        device = "cuda" if torch.cuda.is_available() else "cpu"
        bb = clip_backbones.load(meta["family"], meta["variant"], "image", device)
        pick = rng.choice(n, min(args.recompute, n), replace=False)
        tiles = index.set_index("patch_id")["tile"]
        batch = []
        for i in pick:
            with Image.open(P.images_dir / tiles[ids[i]] / f"{ids[i]}.jpg") as im:
                batch.append(bb.preprocess(im.convert("RGB")))
        new = bb.encode_image(torch.stack(batch)).float().cpu().numpy()
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        stored = emb[pick] / np.linalg.norm(emb[pick], axis=1, keepdims=True)
        own = (new * stored).sum(1)
        other = new @ stored.T
        np.fill_diagonal(other, -1)
        report(float(own.min()) > 0.99 and bool((own > other.max(1)).all()),
               f"{len(pick)} crops re-embedded: cosine to the stored row min {own.min():.5f}, "
               f"best other row {other.max():.3f}")

    print("\nresult:", "ALL CHECKS PASSED" if not failed else f"{failed} CHECK(S) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
