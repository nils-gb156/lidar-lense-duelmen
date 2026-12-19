"""Text search with DOP, LiDAR and combined embeddings on one split, side by side.

For every query one picture with three rows of top-10 hits:
    DOP            teacher image embedding of the DOP crop (baseline A)
    LiDAR          embedding of the point cloud from the fine-tuned encoder (embed_lidar.py)
    DOP + LiDAR    mean of both vectors (best joint method in LidarCLIP, Tab. 5)
All three search the same patches (the patches of the LiDAR file, i.e. the split without the
patches with < 1,000 points) with the same text vector of the teacher ("an aerial photo of <query>").
The teacher (CLIP model) is taken from the LiDAR embedding file.
The thumbnails are DOP crops in every row, so the hits can be judged by eye.

Precision@10 (manual check, CLAUDE.md "Evaluation"):
1. this script writes scoring.csv: one line per query, variant and rank, column "correct" empty
2. open the pictures, enter 1 (correct) or 0 (wrong) in "correct" (Excel or a text editor;
   ";" or "," as separator both work)
3. python pipeline/05_evaluate/compare_search.py --summarize   -> precision@10 per query and variant
With --blind the rows are labelled A/B/C in random order per query, so the variant is not known
while scoring; the key is in blind_key.json and is only used by --summarize.

Also computed (no manual work): matching recall@k between LiDAR and DOP vectors of the same
patches (check 1 of the evaluation design), written to metrics.json.

Input:  data/embeddings/lidar_embeddings_<run>_<split>.npz (+ .meta.json)   from embed_lidar.py
        data/embeddings/dop_image_embeddings_<teacher>.npz (+ .meta.json)
        data/embeddings/text_cache/<teacher>.json (text vectors; filled on first use)
        data/patches/patch_index.parquet, data/patches/thumbs/
Output: data/evaluation/<run>_<split>/<nn>_<query>.png, scoring.csv, metrics.json (, blind_key.json)

Usage:
    python pipeline/05_evaluate/compare_search.py --blind              # dl_v3, val, the 10 queries in QUERIES
    python pipeline/05_evaluate/compare_search.py --run dl_v3 --split val --blind
    python pipeline/05_evaluate/compare_search.py --queries "solar park" "church"
    python pipeline/05_evaluate/compare_search.py --summarize
"""

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline" / "04_embed"))
import compare_backbones as cb  # noqa: E402  (query list, text cache, contact sheets)
sys.path.insert(0, str(ROOT / "pipeline" / "03_finetune"))
from dataset import TEACHERS, teacher_file  # noqa: E402

EMB_DIR = ROOT / "data" / "embeddings"
EVAL_DIR = ROOT / "data" / "evaluation"
TOP_K = 10
# Fixed list of the manual queries (decided 2026-12-12 before looking at any result; classes that are
# not in OSM, the OSM classes are in eval_classes.json). Do not change after the first scoring: adding a
# query later needs --force, which overwrites scoring.csv and the ratings in it.
QUERIES = [
    "farm with silos", "building near lake", "tree row at street",      # complex queries
    "solar panels on roof", "greenhouse", "construction site", "car park with trees",
    "large warehouse", "church", "sand pit",
]
VARIANTS = ("DOP", "LiDAR", "DOP + LiDAR")


def load_emb(npz: Path) -> tuple[np.ndarray, torch.Tensor, dict]:
    meta = json.loads(npz.with_suffix(".meta.json").read_text(encoding="utf-8"))
    d = np.load(npz)
    return d["ids"], torch.from_numpy(d["emb"]).float(), meta


def slug(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")


def matching_recall(lidar: torch.Tensor, dop: torch.Tensor) -> dict:
    """Rank of the own DOP vector among all DOP vectors of the split, for each LiDAR vector."""
    ln, dn = F.normalize(lidar, dim=1), F.normalize(dop, dim=1)
    own = (ln * dn).sum(1)
    ranks = torch.cat([((ln[s : s + 1024] @ dn.T) > own[s : s + 1024, None]).sum(1)
                       for s in range(0, len(ln), 1024)])
    n = len(ln)
    return {
        "n": n,
        "r1": (ranks < 1).float().mean().item(),
        "r5": (ranks < 5).float().mean().item(),
        "r10": (ranks < 10).float().mean().item(),
        "median_rank": int(ranks.median().item()) + 1,
        "r1_chance": 1 / n,
        "cos_own_mean": own.mean().item(),
    }


def read_scoring(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python", dtype={"correct": "object"})


def summarize(out_dir: Path) -> None:
    sc = read_scoring(out_dir / "scoring.csv")
    if "row" in sc.columns:  # blind: map A/B/C back to the variants
        key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
        sc["variant"] = [key[q][r] for q, r in zip(sc["query"], sc["row"])]
    sc["correct"] = pd.to_numeric(sc["correct"].astype(str).str.replace(",", "."), errors="coerce")
    rated = sc.dropna(subset=["correct"])
    if rated.empty:
        sys.exit(f"no ratings in {out_dir / 'scoring.csv'} yet (column 'correct': 1 or 0)")
    n_open = sc["correct"].isna().sum()
    p = rated.groupby(["query", "variant"])["correct"].agg(["mean", "count"]).reset_index()
    table = p.pivot(index="query", columns="variant", values="mean")
    table = table.reindex(columns=[v for v in VARIANTS if v in table.columns])
    order = list(dict.fromkeys(sc["query"]))
    table = table.reindex([q for q in order if q in table.index])
    print(f"precision@{TOP_K} per query (rated lines: {len(rated)}, still empty: {n_open})\n")
    print(table.round(2).to_string())
    print("\nmean over queries:")
    print(table.mean().round(3).to_string())
    incomplete = p[p["count"] < TOP_K]
    if len(incomplete):
        print(f"\nnote: {len(incomplete)} query/variant pairs have fewer than {TOP_K} ratings (mean over the rated ones)")
    table.to_csv(out_dir / "precision_at_10.csv", sep=";")
    print(f"\nsaved {out_dir / 'precision_at_10.csv'}")

    # Pool: R = patches rated 1 in any of the three rows of a query (a lower bound of the real number of
    # positives in the split). R < 10 caps P@10 at R/10, so R-prec = P@min(R, 10) is given as well.
    rated = rated.assign(rank=pd.to_numeric(rated["rank"], errors="coerce"))
    rows = []
    for q in table.index:
        sub = rated[rated["query"] == q]
        R = int(sub.loc[sub["correct"] == 1, "patch_id"].nunique())
        row = {"query": q, "R_pool": R,
               "status": "no positive found" if R == 0 else ("P@10 capped (R < 10)" if R < TOP_K else "ok")}
        for v in table.columns:
            sv = sub[sub["variant"] == v]
            row[f"P@10 {v}"] = round(float(table.loc[q, v]), 3)
            k = min(R, TOP_K)
            row[f"R-prec {v}"] = round(float(sv[sv["rank"] <= k]["correct"].mean()), 3) if k > 0 else float("nan")
        rows.append(row)
    summ = pd.DataFrame(rows)
    print("\npool positives R per query (patches rated 1 in any row; lower bound) and R-prec = P@min(R,10):\n")
    print(summ.to_string(index=False))
    full = summ[summ["R_pool"] > 0]
    print("\nmean R-prec over queries with R > 0:")
    print(full[[c for c in summ.columns if c.startswith("R-prec")]].mean().round(3).to_string())
    summ.to_csv(out_dir / "manual_summary.csv", sep=";", index=False)
    print(f"\nsaved {out_dir / 'manual_summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="dl_v3")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--lidar", default=None, help="LiDAR embeddings (default: lidar_embeddings_<run>_<split>.npz)")
    ap.add_argument("--dop", default=None, help="DOP embeddings (default: those of the LiDAR file's teacher)")
    ap.add_argument("--queries", nargs="+", default=QUERIES, help="default: QUERIES in this file (10 manual queries)")
    ap.add_argument("--blind", action="store_true", help="rows A/B/C in random order per query")
    ap.add_argument("--force", action="store_true", help="overwrite an existing scoring.csv")
    ap.add_argument("--summarize", action="store_true", help="only compute precision@10 from scoring.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = EVAL_DIR / f"{args.run}_{args.split}"
    if args.summarize:
        summarize(out_dir)
        return

    lidar_npz = Path(args.lidar) if args.lidar else EMB_DIR / f"lidar_embeddings_{args.run}_{args.split}.npz"
    if not lidar_npz.exists():
        sys.exit(f"{lidar_npz} missing: run pipeline/04_embed/embed_lidar.py --run {args.run} --split {args.split}")
    l_ids, l_emb, l_meta = load_emb(lidar_npz)
    teachers = [t for t, m in TEACHERS.items() if m["clip_pretrained"] == l_meta["clip_pretrained"]]
    if not teachers:
        sys.exit(f"{lidar_npz.name}: unknown CLIP weights {l_meta['clip_pretrained']!r}")
    d_ids, d_emb, d_meta = load_emb(Path(args.dop) if args.dop else teacher_file(teachers[0]))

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
    embs = {
        "DOP": F.normalize(d_emb, dim=1),
        "LiDAR": F.normalize(l_emb, dim=1),
        "DOP + LiDAR": F.normalize(F.normalize(d_emb, dim=1) + F.normalize(l_emb, dim=1), dim=1),
    }
    print(f"{args.split}: {len(l_ids):,} patches, LiDAR {lidar_npz.name} (epoch {l_meta.get('checkpoint_epoch')}), "
          f"CLIP {l_meta['clip_pretrained']}")

    prompts = [cb.PROMPT_TEMPLATE.format(q) for q in args.queries]
    txt = F.normalize(cb.text_embeddings(d_meta["backbone"], d_meta, prompts), dim=1)
    tops = {v: (txt @ e.T).topk(TOP_K, dim=1) for v, e in embs.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    scoring_path = out_dir / "scoring.csv"
    write_scoring = args.force or not scoring_path.exists()
    if not write_scoring:
        print(f"{scoring_path} exists (your ratings?) -> not overwritten, use --force to replace it")

    tiles = pd.read_parquet(cb.PATCH_INDEX, columns=["patch_id", "tile"]).set_index("patch_id")["tile"]
    rng = random.Random(args.seed)
    rows, blind_key = [], {}
    for i, (query, prompt) in enumerate(zip(args.queries, prompts)):
        order = list(VARIANTS)
        if args.blind:
            rng.shuffle(order)
            labels = ["A", "B", "C"]
            blind_key[query] = dict(zip(labels, order))
        else:
            labels = order
        per_query = {}
        for label, v in zip(labels, order):
            ids = l_ids[tops[v].indices[i].numpy()]
            scores = tops[v].values[i].numpy()
            per_query[label] = (ids, scores)
            for rank, (pid, s) in enumerate(zip(ids, scores), 1):
                line = {"query": query, "rank": rank, "patch_id": pid, "score": round(float(s), 4), "correct": ""}
                line["row" if args.blind else "variant"] = label
                rows.append(line)
        out = out_dir / f"{i:02d}_{slug(query)}.png"
        cb.draw_query(out, query, prompt, per_query, tiles)
        print(f"wrote {out}")

    if write_scoring:
        cols = ["query", "row" if args.blind else "variant", "rank", "patch_id", "score", "correct"]
        pd.DataFrame(rows)[cols].to_csv(scoring_path, sep=";", index=False)
        if args.blind:
            (out_dir / "blind_key.json").write_text(json.dumps(blind_key, indent=2), encoding="utf-8")
        elif (out_dir / "blind_key.json").exists():
            (out_dir / "blind_key.json").unlink()
        print(f"wrote {scoring_path}: fill in column 'correct' (1/0), then run with --summarize")

    metrics = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "lidar_embeddings": lidar_npz.name,
        "lidar_meta": {k: l_meta.get(k) for k in ("checkpoint", "checkpoint_epoch", "model_version")},
        "clip": f"{d_meta['clip_arch']} / {d_meta['clip_pretrained']}",
        "prompt_template": cb.PROMPT_TEMPLATE,
        "queries": args.queries,
        "matching_recall_lidar_to_dop": matching_recall(l_emb, d_emb),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    m = metrics["matching_recall_lidar_to_dop"]
    print(f"matching LiDAR -> own DOP among {m['n']:,}: r@1 {m['r1']:.4f} (chance {m['r1_chance']:.5f}), "
          f"r@10 {m['r10']:.4f}, median rank {m['median_rank']}")


if __name__ == "__main__":
    main()
