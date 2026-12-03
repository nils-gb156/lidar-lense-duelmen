"""Head-only baseline (linear probe): frozen OpenShape PointBERT + new head on GeoRSCLIP targets.

Purpose: show in the report how much full fine-tuning (train.py, dl_v1) adds over a frozen
CAD-pretrained backbone. Same data, same targets, same loss and same validation metrics as train.py;
only the head LayerNorm(512) + Linear(512, 1024) is trained, the backbone is never updated.

Because the backbone is frozen, its 512-dim features are computed once and cached; training the
head on the cached features takes minutes.

Steps:
1. features: run the frozen backbone over the patches of each split (dataset.py settings: 10,000 points,
   25 m scale, RGB 0.4, fixed sampling for val/test). Train features use the sampling of epoch 0..P-1
   (--train-passes P, default 1); each head-training epoch uses one of the passes.
   Cached in --features-dir (default data/models/probe_features/), re-used by later runs.
2. head: train with the loss of train.py (MSE summed over 1024 dims against the L2-normalised target),
   AdamW + cosine schedule, model selection by val matching recall@1 (as in train.py).
3. outputs, in data/models/<run>/:
       config.json, log.jsonl (one line per epoch, same keys as train.py), head.pt (head weights + metadata)
   and in data/embeddings/:
       lidar_embeddings_<run>_<split>.npz + .meta.json  (same format as embed_lidar.py, so
       compare_search.py --run <run> works unchanged). Test split only with --test (final evaluation).

TensorBoard: curves are written to data/models/<run>/tb/ (needs `pip install tensorboard`; without it the
script runs normally and only prints to the console). View with
    tensorboard --logdir data/models
which shows all runs (dl_v1 is not logged, only runs with a tb/ folder appear). Disable with --no-tensorboard.

CLAUDE.md rule 3: the test split is only touched with --test, after all settings are fixed.
Hyperparameter defaults are starting values, not tuned.

Usage:
    python pipeline/03_finetune/probe_head.py --run-name probe_v1
    python pipeline/03_finetune/probe_head.py --run-name probe_v1 --train-passes 3 --lr 3e-4
    python pipeline/03_finetune/probe_head.py --run-name probe_v1 --test        # final evaluation only
    python pipeline/03_finetune/probe_head.py --run-name smoke --limit-train 64 --limit-val 32 --batch-size 2 --workers 0
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import EMB_FILE, POINTS_DIR, PatchPointDataset  # noqa: E402
from train import BACKBONE_DIM, MODELS_DIR, OPENSHAPE_DIR, OPENSHAPE_MODEL, build_model, loss_fn  # noqa: E402

EMB_DIR = ROOT / "data" / "embeddings"
FEATURES_DIR = MODELS_DIR / "probe_features"


# ---------------------------------------------------------------------------------------------
# step 1: frozen backbone features (cached)
# ---------------------------------------------------------------------------------------------
def feature_file(features_dir: Path, split: str, passes: int, limit: int | None) -> Path:
    # passes and limit are part of the name so that a smoke test never overwrites or reuses a full cache
    tag = f"_limit{limit}" if limit else ""
    return features_dir / f"features_{split}_p{passes}{tag}.npz"


def extract_features(split, passes, limit, args, ds_kw, device, amp_dtype) -> tuple[np.ndarray, np.ndarray]:
    """Returns ids (N,) and features (passes, N, 512) from the frozen backbone (cached)."""
    path = feature_file(Path(args.features_dir), split, passes, limit)
    ds = PatchPointDataset(split, limit=limit, **ds_kw)
    print(f"{split}: {ds.stats}")
    if path.exists():
        z = np.load(path)
        # the cache is only valid for exactly this patch list in this order (dataset sorts by patch_id);
        # it does NOT check n_points / scale / seed, so delete the cache if those settings change
        if len(z["ids"]) == len(ds) and np.array_equal(z["ids"], ds.patch_ids):
            print(f"  features from cache {path}")
            return z["ids"], z["feat"]
        print(f"  cache {path} does not match the patch list, recomputing")

    # build_model gives the pretrained backbone plus a new head; the head is replaced by Identity so that
    # model(points) returns the raw 512-dim backbone feature. The real head is trained later on these features.
    model = build_model(Path(args.openshape_dir), out_dim=1)
    model.proj = nn.Identity()
    model.to(device).eval()  # eval: no dropout / train-mode behaviour in the frozen backbone
    for p in model.parameters():
        p.requires_grad = False  # nothing is trained here; also saves memory (no autograd graph)

    feats = np.zeros((passes, len(ds), BACKBONE_DIM), dtype=np.float32)
    t0 = time.time()
    for p in range(passes):
        ds.set_epoch(p)  # new random 10,000 points per pass (train); no effect for val/test (fixed sampling)
        # shuffle=False keeps the row order identical to ds.patch_ids, which the cache and the targets rely on
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
        pos = 0
        with torch.no_grad():
            for i, batch in enumerate(dl):
                pts = batch["points"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = model(pts)
                if out.shape[1] != BACKBONE_DIM:
                    sys.exit(f"backbone output has {out.shape[1]} dims, expected {BACKBONE_DIM}")
                feats[p, pos : pos + len(out)] = out.float().cpu().numpy()
                pos += len(out)
                if i % 50 == 0 or i == len(dl) - 1:
                    done = p * len(ds) + pos
                    el = time.time() - t0
                    print(f"  {split} pass {p + 1}/{passes}: {pos:,}/{len(ds):,} | {done / el:.1f} patches/s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")  # write to a temp name first: an aborted run leaves no broken cache
    np.savez(tmp, ids=ds.patch_ids, feat=feats)
    tmp.replace(path)
    print(f"  saved {path} {feats.shape}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()  # free the 1+ GB backbone before the next split is extracted
    return ds.patch_ids, feats


# ---------------------------------------------------------------------------------------------
# step 2: head training on cached features
# ---------------------------------------------------------------------------------------------
def make_head(out_dim: int) -> nn.Module:
    # identical to the head in train.py, so probe and fine-tuning differ ONLY in whether the backbone is trained.
    # LayerNorm puts the backbone features (norm ~190) on a fixed scale; the zero-initialised linear layer
    # starts by predicting the zero vector (loss 1.0 for unit targets).
    head = nn.Sequential(nn.LayerNorm(BACKBONE_DIM), nn.Linear(BACKBONE_DIM, out_dim))
    nn.init.zeros_(head[1].weight)
    nn.init.zeros_(head[1].bias)
    return head


@torch.no_grad()
def metrics(pred: torch.Tensor, tgt: torch.Tensor) -> dict:
    """Same quantities and keys as train.evaluate, so probe and dl_v1 logs can be compared directly.

    Matching recall@k: for each patch, its predicted vector is compared (cosine) with the DOP vectors of ALL
    patches of the split; rank 0 means its own DOP vector is the most similar one. Chance for r@1 = 1 / n."""
    pred, tgt = pred.float(), tgt.float()
    mse = loss_fn(pred, tgt).item()
    pn, tn = F.normalize(pred, dim=1), F.normalize(tgt, dim=1)
    own = (pn * tn).sum(1)  # cosine similarity to the own target
    ranks = []
    # chunks of 1024 rows keep the (chunk x n) similarity matrix small
    for s in range(0, len(pn), 1024):
        sim = pn[s : s + 1024] @ tn.T
        # rank = number of targets that are more similar than the own one
        ranks.append((sim > own[s : s + 1024].unsqueeze(1)).sum(1))
    ranks = torch.cat(ranks)
    n = len(pn)
    return {
        "val_mse": mse,
        "val_cos_own": own.mean().item(),
        "val_r1": (ranks < 1).float().mean().item(),
        "val_r5": (ranks < 5).float().mean().item(),
        "val_r10": (ranks < 10).float().mean().item(),
        "val_median_rank": int(ranks.median().item()) + 1,
        "val_n": n,
        "val_r1_chance": 1 / n,
        "pred_norm_mean": pred.norm(dim=1).mean().item(),
    }


def save_embeddings(split, ids, emb, args, meta, ds_meta, ckpt_path, epoch, val, skipped) -> None:
    """Write the embeddings + metadata in exactly the format of embed_lidar.py (CLAUDE.md rule 4), so that
    05_evaluate/compare_search.py can treat the probe like any fine-tuned run."""
    out_npz = EMB_DIR / f"lidar_embeddings_{args.run_name}_{split}.npz"
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.stem + ".part.npz")
    np.savez(tmp, ids=np.array(ids), emb=emb.astype(np.float32))
    tmp.replace(out_npz)
    out_meta = {
        "backbone": f"lidar_{args.run_name}",
        "family": "lidar",
        "split": split,
        "checkpoint": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_epoch": epoch,
        "checkpoint_val": val,
        "model": meta["model"],
        "model_version": meta["model_version"],
        "clip_arch": meta["clip_arch"],
        "clip_pretrained": meta["clip_pretrained"],
        "clip_weights_source": meta.get("clip_weights_source"),
        "embedding_dim": int(emb.shape[1]),
        "normalized": "L2",
        "n_patches": int(len(ids)),
        "skipped_patches": skipped,
        "patch_size_m": ds_meta.get("patch_size_m"),
        "data_source": ds_meta.get("point_data_source"),
        "acquisition_year": ds_meta.get("point_acquisition_year"),
        "input": {k: ds_meta.get(k) for k in ("n_points", "scale_m", "rgb_value", "dropped_classes", "seed")},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_npz.with_suffix(".meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"saved {out_npz} {emb.shape}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True, help="output folder / embedding name, e.g. probe_v1")
    ap.add_argument("--out-dir", default=str(MODELS_DIR))
    ap.add_argument("--features-dir", default=str(FEATURES_DIR))
    ap.add_argument("--points-dir", default=str(POINTS_DIR))
    ap.add_argument("--emb", default=str(EMB_FILE))
    ap.add_argument("--openshape-dir", default=str(OPENSHAPE_DIR))
    ap.add_argument("--train-passes", type=int, default=1, help="feature passes over train with different random points")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256, help="head training batch size")
    ap.add_argument("--extract-batch-size", type=int, default=32, help="batch size of the frozen backbone")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--n-points", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None, help="only the first N train patches (tests)")
    ap.add_argument("--limit-val", type=int, default=None, help="only the first N val patches (tests)")
    ap.add_argument("--test", action="store_true", help="also embed the TEST split (final evaluation only, rule 3)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing run folder")
    ap.add_argument("--no-tensorboard", action="store_true", help="do not write TensorBoard logs")
    args = ap.parse_args()
    # two different batch sizes: the frozen backbone is limited by GPU memory (small), the tiny head is not (large)
    extract_args = argparse.Namespace(**{**vars(args), "batch_size": args.extract_batch_size})

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None

    run_dir = Path(args.out_dir) / args.run_name
    if (run_dir / "head.pt").exists() and not args.force:
        sys.exit(f"{run_dir / 'head.pt'} exists; use --force or another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.test:
        print("NOTE: --test embeds the test split -> only for the final evaluation (CLAUDE.md rule 3)")

    ds_kw = dict(points_dir=args.points_dir, emb_file=args.emb, n_points=args.n_points, seed=args.seed)

    # Step 1: features from the frozen backbone (computed once, then cached). The test split is not touched here.
    train_ids, train_feat = extract_features("train", args.train_passes, args.limit_train, extract_args, ds_kw, device, amp_dtype)
    val_ids, val_feat = extract_features("val", 1, args.limit_val, extract_args, ds_kw, device, amp_dtype)
    # The datasets are created again only to get the targets (GeoRSCLIP DOP vectors) and the metadata;
    # no points are loaded. The assert guarantees that feature row i belongs to target row i.
    train_ds = PatchPointDataset("train", limit=args.limit_train, **ds_kw)
    val_ds = PatchPointDataset("val", limit=args.limit_val, **ds_kw)
    assert np.array_equal(train_ids, train_ds.patch_ids) and np.array_equal(val_ids, val_ds.patch_ids)
    ds_meta = train_ds.metadata()
    out_dim = train_ds.targets.shape[1]

    # everything fits on the GPU (train: ~51k x 512 features + 51k x 1024 targets, a few hundred MB),
    # so head training needs no DataLoader at all
    Xtr = torch.from_numpy(train_feat).to(device)          # (passes, N, 512)
    Ytr = train_ds.targets.to(device)
    Xva = torch.from_numpy(val_feat[0]).to(device)
    Yva = val_ds.targets.to(device)

    # Reference: predict the mean train target for every patch. DOP embeddings share a large common direction,
    # so this already scores a high cosine; a head that does not beat this loss has learned nothing patch-specific.
    mean_t = Ytr.mean(0, keepdim=True)
    mean_baseline = {
        "val_mse_mean_vector": loss_fn(mean_t.expand_as(Yva), Yva).item(),
        "val_cos_mean_vector": F.cosine_similarity(mean_t, Yva).mean().item(),
    }
    print(f"mean-vector reference on val: loss {mean_baseline['val_mse_mean_vector']:.4f}, "
          f"cos {mean_baseline['val_cos_mean_vector']:.3f}, r@1 = chance")

    # Step 2: train the head. Only the head's parameters are in the optimizer; the learning rate is higher
    # than the head LR in train.py (1e-3 vs 1e-4) because no backbone is adapted and the problem is small.
    head = make_head(out_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = len(Ytr)
    steps_per_epoch = max(1, n // args.batch_size)
    total, warm = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)

    def lr_at(step: int) -> float:
        # linear warmup, then cosine decay to 0 (same schedule shape as train.py), stepped once per batch
        if step < warm:
            return (step + 1) / max(1, warm)
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    meta = {
        "model": "OpenShape PointBERT (PointPatchTransformer), FROZEN + new linear head (linear probe)",
        "model_version": f"{OPENSHAPE_MODEL} (huggingface.co/OpenShape/{OPENSHAPE_MODEL}), loader openshape-demo-support",
        "head": f"LayerNorm({BACKBONE_DIM}) + Linear({BACKBONE_DIM}, {out_dim}), new, linear zero-initialised",
        "backbone_trained": False,
        **ds_meta,
        "loss": "MSE to the L2-normalised target, summed over dimensions (= MSE * dim = |y - t|^2)",
        "train_patches": len(train_ds),
        "val_patches": len(val_ds),
        "train_passes": args.train_passes,
        **mean_baseline,
    }
    config = {"args": vars(args), "meta": meta, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "torch": torch.__version__, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "log.jsonl").write_text("", encoding="utf-8")
    print(f"head: {sum(p.numel() for p in head.parameters()) / 1e3:.0f} k parameters, {steps_per_epoch} steps per epoch, "
          f"run folder {run_dir}")

    tb = None
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb = SummaryWriter(str(run_dir / "tb"))
            tb.add_text("config", "```\n" + json.dumps(config["args"], indent=2) + "\n```")
            print(f"TensorBoard: tensorboard --logdir {Path(args.out_dir)}")
        except ImportError:
            print("TensorBoard not installed (pip install tensorboard), continuing with console output only")

    best = {"val_r1": -1.0, "epoch": None}
    best_state, best_val = None, None
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    for epoch in range(args.epochs):
        t0 = time.time()
        head.train()
        perm = torch.randperm(n, generator=g).to(device)  # new shuffle every epoch, reproducible via --seed
        pass_i = epoch % args.train_passes  # cycle through the cached feature passes (different point samples)
        losses = []
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch_size : (s + 1) * args.batch_size]
            loss = loss_fn(head(Xtr[pass_i, idx]), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        head.eval()
        with torch.no_grad():
            val = metrics(head(Xva), Yva)
        rec = {"epoch": epoch, "backbone_frozen": True, "train_mse": float(np.mean(losses)), **val,
               "lr_head": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 2)}
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if tb is not None:
            tb.add_scalar("loss/train", rec["train_mse"], epoch)
            tb.add_scalar("loss/val", val["val_mse"], epoch)
            tb.add_scalar("loss/val_mean_vector_reference", mean_baseline["val_mse_mean_vector"], epoch)
            tb.add_scalar("val/cos_own", val["val_cos_own"], epoch)
            tb.add_scalar("val/recall@1", val["val_r1"], epoch)
            tb.add_scalar("val/recall@5", val["val_r5"], epoch)
            tb.add_scalar("val/recall@10", val["val_r10"], epoch)
            tb.add_scalar("val/median_rank", val["val_median_rank"], epoch)
            tb.add_scalar("lr/head", rec["lr_head"], epoch)
            tb.flush()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch}: train loss {rec['train_mse']:.4f} | val loss {val['val_mse']:.4f} "
                  f"cos {val['val_cos_own']:.3f} r@1 {val['val_r1']:.3f} r@5 {val['val_r5']:.3f} "
                  f"r@10 {val['val_r10']:.3f} median rank {val['val_median_rank']}/{val['val_n']}", flush=True)
        # model selection on val matching recall@1, as in train.py (the test split is never used for this)
        if val["val_r1"] > best["val_r1"]:
            best = {"val_r1": val["val_r1"], "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_val = val

    if tb is not None:
        tb.add_hparams({"lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size,
                        "epochs": args.epochs, "train_passes": args.train_passes},
                       {"hparam/best_val_r1": best["val_r1"], "hparam/best_val_loss": best_val["val_mse"]})
        tb.close()

    ckpt_path = run_dir / "head.pt"
    torch.save({"head": best_state, "meta": meta, "epoch": best["epoch"], "val": best_val}, ckpt_path)
    print(f"done. best val r@1 {best['val_r1']:.4f} in epoch {best['epoch']} "
          f"(val loss {best_val['val_mse']:.4f}, cos {best_val['val_cos_own']:.3f}) -> {ckpt_path}")

    # Step 3: embeddings with the best head (not the last epoch), in the embed_lidar.py format.
    # They are L2-normalised: search uses cosine similarity with the GeoRSCLIP text vectors.
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        emb_val = F.normalize(head(Xva).float(), dim=1).cpu().numpy()
    save_embeddings("val", val_ids, emb_val, args, meta, ds_meta, ckpt_path, best["epoch"], best_val, val_ds.stats)

    if args.test:
        # final evaluation only: head and settings are fixed now, the test features are extracted for the first time
        test_ids, test_feat = extract_features("test", 1, None, extract_args, ds_kw, device, amp_dtype)
        test_ds = PatchPointDataset("test", **ds_kw)
        with torch.no_grad():
            emb_test = F.normalize(head(torch.from_numpy(test_feat[0]).to(device)).float(), dim=1).cpu().numpy()
        save_embeddings("test", test_ids, emb_test, args, meta, ds_meta, ckpt_path, best["epoch"], best_val, test_ds.stats)


if __name__ == "__main__":
    main()
