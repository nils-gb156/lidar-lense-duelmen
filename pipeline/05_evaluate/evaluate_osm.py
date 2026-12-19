"""Text-search evaluation against OSM ground truth: DOP vs. LiDAR vs. DOP + LiDAR.

For every class of eval_classes.json (query phrase, fixed before any result was looked at) the
patches of the split are ranked by cosine similarity with the text vector, once per variant:
    DOP            teacher image embedding of the DOP crop (baseline)
    LiDAR          embedding of the point cloud from the fine-tuned encoder (embed_lidar.py)
    DOP + LiDAR    mean of both vectors
The ranking is compared with the OSM labels (make_osm_labels.py, column q_<class>).

Metrics per class and variant (R = number of relevant patches in the split, N = patches):
    P@10         share of relevant patches in the top 10; only meaningful if R >= --min-p10 (20),
                 otherwise the maximum possible value is R/10
    R-prec       P@min(R, 10): precision in the top min(R, 10), so a class with few positives is
                 not punished for having fewer than 10 of them
    AP           average precision over the whole ranking (uses every label; most stable)
    chance       prevalence R / N = expected AP of a random ranking
Classes with R < --min-r (5) are marked DROP and left out of the means.
Forest and farmland are sanity classes (thousands of positives, trivial): if they are among the
classes, the means are given with and without them.

The labels are a lower bound (OSM is incomplete, water and building=house come from current OSM):
absolute values are too low, the comparison of the three variants is fair because all use the
same labels. "osm_top10.csv" lists the top-10 hits with their OSM label; fill the column "visual"
(1/0) for hits with OSM label 0 to estimate how many of them are in fact correct.

Test split: only with --final (CLAUDE.md rule 3: the test split is used once, at the end).

Input:  data/embeddings/lidar_embeddings_<run>_<split>.npz (+ .meta.json)   from embed_lidar.py
        data/embeddings/dop_image_embeddings_<teacher>.npz (+ .meta.json)
        data/embeddings/text_cache/<teacher>.json   (text vectors; filled on first use)
        data/osm/<osm-date>/labels.parquet           from make_osm_labels.py
        pipeline/05_evaluate/eval_classes.json
Output: data/evaluation/<run>_<split>/osm_metrics.csv   one row per class and variant
        data/evaluation/<run>_<split>/osm_top10.csv     top-10 hits per class and variant
        data/evaluation/<run>_<split>/osm_summary.txt   the tables printed below

Usage (defaults: --run dl_v3 --split val; also draws the top-10 figures, --no-plots to skip):
    python pipeline/05_evaluate/evaluate_osm.py
    python pipeline/05_evaluate/evaluate_osm.py --run dl_v3 --split val
    python pipeline/05_evaluate/evaluate_osm.py --run dl_v3 --split test --final
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evaluation"
OSM_ROOT = ROOT / "data" / "osm"
CLASSES_JSON = ROOT / "pipeline" / "05_evaluate" / "eval_classes.json"
EMB_DIR = ROOT / "data" / "embeddings"
VARIANTS = ("DOP", "LiDAR", "DOP + LiDAR")
SANITY = ("forest", "farmland")  # trivial classes, shown separately in the means
TOP_K = 10


def ranking_metrics(scores: np.ndarray, y: np.ndarray) -> dict:
    """P@10, R-prec and AP of one ranking. scores: (N,), y: (N,) bool."""
    order = np.argsort(-scores, kind="stable")
    ys = y[order]
    r = int(ys.sum())
    k = min(r, TOP_K)
    out = {"R": r, "N": len(y), "chance": r / len(y),
           "p10": float(ys[:TOP_K].mean()),
           "rprec": float(ys[:k].mean()) if k > 0 else np.nan}
    if r > 0:
        hits = np.cumsum(ys)
        idx = np.flatnonzero(ys)
        out["ap"] = float((hits[idx] / (idx + 1)).mean())  # precision at the rank of every relevant patch
    else:
        out["ap"] = np.nan
    return out


def evaluate(all_scores: dict, y: np.ndarray, names: list, ids: np.ndarray,
             min_r: int, min_p10: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """all_scores: variant -> (C, N) cosine scores of C class texts and N patches;
    y: (N, C) bool labels; names: C class names; ids: N patch ids.

    Returns the metrics (one row per class and variant) and the top-10 hits.
    """
    rows, tops = [], []
    for variant, scores in all_scores.items():
        for c, name in enumerate(names):
            m = ranking_metrics(scores[c], y[:, c])
            m.update(variant=variant, cls=name,
                     status="DROP" if m["R"] < min_r else ("P@10" if m["R"] >= min_p10 else "R-prec/AP only"))
            rows.append(m)
            top = np.argsort(-scores[c], kind="stable")[:TOP_K]
            for rank, i in enumerate(top, 1):
                tops.append({"class": name, "variant": variant, "rank": rank, "patch_id": ids[i],
                             "score": round(float(scores[c][i]), 4), "osm_label": int(y[i, c]),
                             "visual": ""})
    return pd.DataFrame(rows), pd.DataFrame(tops)


def summary_text(met: pd.DataFrame, split: str, run: str, n: int) -> str:
    """Tables for the report: per class, then means over classes."""
    out = [f"OSM evaluation, run {run}, split {split}, N = {n:,} patches", ""]
    info = met[met["variant"] == VARIANTS[0]].set_index("cls")[["R", "chance", "status"]]
    for metric, label in (("p10", "P@10 (valid only for classes with enough positives)"),
                          ("rprec", "R-prec = P@min(R,10)"), ("ap", "AP (chance = prevalence)")):
        t = met.pivot(index="cls", columns="variant", values=metric).reindex(index=info.index, columns=list(VARIANTS))
        t.insert(0, "R", info["R"])
        t.insert(1, "chance", info["chance"].round(4))
        t["status"] = info["status"]
        if metric == "p10":
            t.loc[t["status"] != "P@10", list(VARIANTS)] = np.nan  # not valid: too few positives
        out += [f"{label}", t.round(3).to_string(), ""]

    out.append("means over classes (DROP classes excluded; P@10 only over classes with status P@10)")
    means = []
    scopes = [("all classes", lambda c: True)]
    if any(c in SANITY for c in met["cls"]):  # only if forest or farmland are among the classes
        scopes.append(("without forest/farmland", lambda c: c not in SANITY))
    for scope, keep in scopes:
        for metric, ok in (("p10", ("P@10",)), ("rprec", ("P@10", "R-prec/AP only")),
                           ("ap", ("P@10", "R-prec/AP only"))):
            sel = met[met["status"].isin(ok) & met["cls"].map(keep)]
            m = sel.groupby("variant")[metric].mean().reindex(list(VARIANTS))
            means.append({"scope": scope, "metric": metric, "n_classes": sel["cls"].nunique(),
                          **{v: round(float(m[v]), 3) for v in VARIANTS}})
    out.append(pd.DataFrame(means).to_string(index=False))
    out += ["", "Few classes, so a difference of a few points between variants is not reliable; "
                "look at the per-class table."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="dl_v3")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for the test split (used once, at the end)")
    ap.add_argument("--osm-date", default="2024-12-31", help="folder data/osm/<date>")
    ap.add_argument("--min-p10", type=int, default=20, help="positives needed for P@10 (default 20)")
    ap.add_argument("--min-r", type=int, default=5, help="below this many positives: DROP (default 5)")
    ap.add_argument("--no-plots", action="store_true", help="do not draw the top-10 figures")
    ap.add_argument("--lidar", default=None, help="LiDAR embeddings (default: lidar_embeddings_<run>_<split>.npz)")
    ap.add_argument("--dop", default=None, help="DOP embeddings (default: those of the LiDAR file's teacher)")
    args = ap.parse_args()

    if args.split == "test" and not args.final:
        sys.exit("the test split is used once, at the end: add --final if all decisions on val are made")

    import torch.nn.functional as F  # only needed for the real run

    import compare_search as cs  # same folder; also puts 03_finetune and 04_embed on sys.path
    from dataset import TEACHERS, teacher_file

    cfg = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    names = [c["class"] for c in cfg["classes"]]
    prompts = [cfg["prompt_template"].format(c["query"]) for c in cfg["classes"]]

    lidar_npz = Path(args.lidar) if args.lidar else EMB_DIR / f"lidar_embeddings_{args.run}_{args.split}.npz"
    if not lidar_npz.exists():
        sys.exit(f"{lidar_npz} missing: run pipeline/04_embed/embed_lidar.py --run {args.run} --split {args.split}")
    l_ids, l_emb, l_meta = cs.load_emb(lidar_npz)
    teachers = [t for t, m in TEACHERS.items() if m["clip_pretrained"] == l_meta["clip_pretrained"]]
    if not teachers:
        sys.exit(f"{lidar_npz.name}: unknown CLIP weights {l_meta['clip_pretrained']!r}")
    d_ids, d_emb, d_meta = cs.load_emb(Path(args.dop) if args.dop else teacher_file(teachers[0]))

    # CLAUDE.md rule 1: LiDAR encoder, DOP embeddings and text encoder must share the CLIP model
    for k in ("clip_arch", "clip_pretrained"):
        if l_meta[k] != d_meta[k]:
            sys.exit(f"{k}: LiDAR {l_meta[k]!r} != DOP {d_meta[k]!r}")
    if l_meta["split"] != args.split:
        sys.exit(f"{lidar_npz.name} is split {l_meta['split']!r}, not {args.split!r}")

    # DOP vectors of exactly the LiDAR patches, same order
    row_of = {p: i for i, p in enumerate(d_ids)}
    missing = [p for p in l_ids if p not in row_of]
    if missing:
        sys.exit(f"{len(missing)} LiDAR patches have no DOP embedding, e.g. {missing[:3]}")
    d_emb = d_emb[[row_of[p] for p in l_ids]]

    # OSM labels of exactly these patches
    labels_path = OSM_ROOT / args.osm_date / "labels.parquet"
    if not labels_path.exists():
        sys.exit(f"{labels_path} missing: run pipeline/05_evaluate/make_osm_labels.py --date ...")
    lab = pd.read_parquet(labels_path).set_index("patch_id")
    gone = [p for p in l_ids if p not in lab.index]
    if gone:
        sys.exit(f"{len(gone)} patches of the embeddings are not in labels.parquet, e.g. {gone[:3]}")
    lab = lab.loc[l_ids]
    wrong = int((lab["split"] != args.split).sum())
    if wrong:
        sys.exit(f"{wrong} patches have another split in labels.parquet than {args.split!r}: the embeddings "
                 "and the labels come from different splits (old embeddings? run make_osm_labels.py again)")
    cols = [f"q_{n}" for n in names]
    absent = [c for c in cols if c not in lab.columns]
    if absent:
        sys.exit(f"labels.parquet has no columns {absent}")
    y = lab[cols].to_numpy(dtype=bool)

    emb = {
        "DOP": F.normalize(d_emb, dim=1),
        "LiDAR": F.normalize(l_emb, dim=1),
    }
    emb["DOP + LiDAR"] = F.normalize(emb["DOP"] + emb["LiDAR"], dim=1)
    txt = F.normalize(cs.cb.text_embeddings(d_meta["backbone"], d_meta, prompts), dim=1)
    print(f"{args.split}: {len(l_ids):,} patches, LiDAR {lidar_npz.name} (epoch {l_meta.get('checkpoint_epoch')}), "
          f"CLIP {l_meta['clip_pretrained']}, labels {labels_path.parent.name}\n")

    # scores in torch, not numpy: numpy's BLAS and torch bring different OpenMP runtimes, which crashed
    # on this machine (OMP error #15); everything after this line needs no BLAS
    scores = {k: (txt @ v.T).numpy() for k, v in emb.items()}
    met, tops = evaluate(scores, y, names, l_ids, args.min_r, args.min_p10)

    out_dir = EVAL_DIR / f"{args.run}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    met.to_csv(out_dir / "osm_metrics.csv", index=False)
    tops.to_csv(out_dir / "osm_top10.csv", sep=";", index=False)
    text = summary_text(met, args.split, args.run, len(l_ids))
    (out_dir / "osm_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nsaved osm_metrics.csv, osm_top10.csv and osm_summary.txt in {out_dir}")
    if not args.no_plots:
        print()
        from plot_osm_top10 import make_figures
        make_figures(args.run, args.split)


if __name__ == "__main__":
    main()
