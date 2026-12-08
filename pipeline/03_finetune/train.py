"""Fine-tune OpenShape PointBERT so that point cloud patches map to CLIP DOP embeddings (issue #22).

LidarCLIP-style distillation:
- teacher: --teacher georsclip_vith14 (default) or openclip_vith14: embedding of the DOP 2024 crop of each
  patch (precomputed, frozen)
- student: OpenShape PointBERT backbone (pretrained) + NEW head LayerNorm(512) -> Linear(512, 1024)
  (model building: openshape_loader.py)
- loss: MSE between student output and the L2-normalised target vector (LidarCLIP, Tab. 4), summed over
  the 1024 dimensions (= MSE * 1024). For unit vectors this is |y - t|^2 = 2 - 2 cos: predicting the zero
  vector gives 1.0, a perfect prediction 0.
- data: pipeline/03_finetune/dataset.py (10,000 points, x, y, HAG / 25 m, RGB 0.4)
- splits: train for training, val for model selection; the test split is never loaded here

Runs that are compared with each other differ in one option only (--teacher or --rot-copies).
Loss and recall of different teachers are NOT directly comparable (different target spaces, each with its
own mean-vector reference); compare teachers by precision@10.

--rot-copies:
    --rot-copies 1   every train patch once per epoch (plain fine-tuning)
    --rot-copies 4   every train patch four times per epoch, turned by 0 / 90 / 180 / 270 degrees
                     (4x the train data, an epoch takes 4x as long; the target stays the same)

Validation after every epoch, on all val patches (fixed points per patch):
- matching recall@k: rank of the patch's own DOP vector among all val DOP vectors
  (cosine similarity of the normalised student output); chance level for recall@1 = 1 / n_val
- mean cosine similarity to the own target, MSE
The checkpoint with the best val recall@1 is kept as best.pt.

Output (one folder per run, default data/models/<run-name>/):
    config.json   all arguments + data/model metadata + git commit
    log.jsonl     one line per epoch (train loss, val metrics, time, peak GPU memory)
    best.pt       model weights + metadata of the best epoch (val recall@1), used by embed_lidar.py

Hyperparameter defaults are starting values, not tuned.

Usage:
    # quick test on the laptop (MX550): few patches, small batch
    python pipeline/03_finetune/train.py --run-name smoke --limit-train 64 --limit-val 32 --batch-size 2 --epochs 2 --workers 0
    # experiments (training PC)
    python pipeline/03_finetune/train.py --run-name dl_v2_openclip --teacher openclip_vith14 --epochs 15 --batch-size 16 --workers 8
    python pipeline/03_finetune/train.py --run-name plain --rot-copies 1 --batch-size 16 --workers 8
    python pipeline/03_finetune/train.py --run-name rot4  --rot-copies 4 --batch-size 16 --workers 8
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import DEFAULT_TEACHER, POINTS_DIR, TEACHERS, PatchPointDataset, teacher_file  # noqa: E402
from openshape_loader import BACKBONE_DIM, OPENSHAPE_DIR, OPENSHAPE_MODEL, build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "data" / "models"


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE summed over the embedding dimensions, mean over the batch (= MSE * dim)."""
    return ((pred.float() - target) ** 2).sum(1).mean()


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> dict:
    """Validation on the whole val split. Besides the loss it measures matching recall: does the
    predicted vector of a patch find ITS OWN DOP vector among all val DOP vectors? That is a retrieval
    test, closer to the real use (text search ranks patches by cosine similarity) than the loss alone."""
    model.eval()
    preds, targets = [], []
    for batch in loader:
        pts = batch["points"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(pts)
        preds.append(out.float().cpu())
        targets.append(batch["target"])
    pred, tgt = torch.cat(preds), torch.cat(targets)
    mse = loss_fn(pred, tgt).item()
    pn, tn = F.normalize(pred, dim=1), F.normalize(tgt, dim=1)
    own = (pn * tn).sum(1)  # cosine similarity of each prediction to its own target
    # rank of the own target among all targets, in chunks (n x n similarity). Rank 0 = own target is the best
    # match = a "hit" for recall@1; recall@k counts ranks < k.
    ranks = []
    for s in range(0, len(pn), 1024):
        sim = pn[s : s + 1024] @ tn.T                       # cosine similarity to ALL targets
        own_s = own[s : s + 1024].unsqueeze(1)
        ranks.append((sim > own_s).sum(1))                  # number of targets that beat the own one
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


def git_state() -> dict:
    """Commit and uncommitted changes of the code, for reproducibility. None if git is not available."""
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (subprocess.CalledProcessError, OSError):
        return {"git_commit": None, "git_uncommitted_changes": None}


def save(path: Path, obj: dict) -> None:
    # write to a temporary file, then rename: a crash during saving never leaves a broken checkpoint
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=None, help="output folder name (default: timestamp)")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER, choices=list(TEACHERS),
                    help=f"CLIP model whose DOP embeddings are the targets (default {DEFAULT_TEACHER})")
    ap.add_argument("--rot-copies", type=int, default=1, choices=[1, 4],
                    help="1 = plain training, 4 = every train patch also turned by 90 / 180 / 270 degrees")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate of the pretrained backbone")
    ap.add_argument("--head-lr", type=float, default=1e-4, help="learning rate of the new head")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None, help="only the first N train patches (tests)")
    ap.add_argument("--limit-val", type=int, default=None, help="only the first N val patches (tests)")
    ap.add_argument("--out-dir", default=str(MODELS_DIR), help="parent folder of the run folders")
    ap.add_argument("--points-dir", default=str(POINTS_DIR))
    ap.add_argument("--emb", default=None, help="DOP embedding file (default: the file of --teacher)")
    ap.add_argument("--openshape-dir", default=str(OPENSHAPE_DIR))
    args = ap.parse_args()
    args.emb = args.emb or str(teacher_file(args.teacher))  # store the path actually used in config.json

    # reproducibility: fixed seeds for model init, shuffling and point sampling
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # mixed precision (bfloat16) where the GPU supports it: less memory, faster. Otherwise plain float32.
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else None

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / run_name
    # never overwrite the checkpoints of an earlier run by accident
    if (run_dir / "best.pt").exists():
        sys.exit(f"{run_dir} already has a checkpoint; use another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)

    # data: train for learning, val for model selection. The test split is never loaded here (CLAUDE.md rule 3).
    # Only the val set is deterministic (fixed points per patch); train gets new random points every epoch.
    ds_kw = dict(points_dir=args.points_dir, teacher=args.teacher, emb_file=args.emb, seed=args.seed)
    train_ds = PatchPointDataset("train", rot_copies=args.rot_copies, limit=args.limit_train, **ds_kw)
    val_ds = PatchPointDataset("val", limit=args.limit_val, **ds_kw)
    print(f"teacher: {args.teacher}")
    print(f"train: {train_ds.stats}\nval:   {val_ds.stats}")
    # reference: predict the mean train target for every patch (DOP embeddings share a large common
    # direction, so this already gives a high cosine; the model must beat it to have learned anything)
    mean_t = train_ds.targets.mean(0, keepdim=True)
    mean_baseline = {
        "val_mse_mean_vector": loss_fn(mean_t.expand_as(val_ds.targets), val_ds.targets).item(),
        "val_cos_mean_vector": F.cosine_similarity(mean_t, val_ds.targets).mean().item(),
    }
    print(f"mean-vector reference on val: loss {mean_baseline['val_mse_mean_vector']:.4f}, "
          f"cos {mean_baseline['val_cos_mean_vector']:.3f}, r@1 = chance")
    pin = device.type == "cuda"  # pinned memory speeds up CPU -> GPU copies of the batches
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    # model: pretrained backbone + new head; out_dim = size of the teacher's target vectors
    model = build_model(Path(args.openshape_dir), out_dim=train_ds.targets.shape[1]).to(device)
    # two learning rates: the pretrained backbone is changed carefully (small LR), the new head, which
    # starts from zero, learns faster
    opt = torch.optim.AdamW(
        [{"params": model.ppat.parameters(), "lr": args.lr}, {"params": model.proj.parameters(), "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = len(train_ds) // args.batch_size  # drop_last=True below: the last incomplete batch is skipped
    if steps_per_epoch == 0:
        sys.exit("fewer train patches than one batch")
    n_params = sum(p.numel() for p in model.parameters())

    # metadata stored in best.pt and read by embed_lidar.py (CLAUDE.md rule 4): embeddings must be computed
    # with exactly the input settings and CLIP model the checkpoint was trained with (rule 1)
    meta = {
        "model": "OpenShape PointBERT (PointPatchTransformer) + new linear head",
        "model_version": f"{OPENSHAPE_MODEL} (huggingface.co/OpenShape/{OPENSHAPE_MODEL}), loader openshape-demo-support",
        "head": f"LayerNorm({BACKBONE_DIM}) + Linear({BACKBONE_DIM}, {train_ds.targets.shape[1]}), new, linear zero-initialised",
        "n_params": n_params,
        **train_ds.metadata(),
        "loss": "MSE to the L2-normalised target, summed over dimensions (= MSE * dim = |y - t|^2)",
        "train_patches": len(train_ds),
        "val_patches": len(val_ds),
        "split_source": "data/patches/patch_index.parquet (make_split.py)",
        "amp": "bf16" if use_bf16 else "off",
        **mean_baseline,
    }
    config = {"args": vars(args), "meta": meta, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "torch": torch.__version__, "device": torch.cuda.get_device_name() if pin else "cpu", **git_state()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"device {config['device']}, amp {meta['amp']}, {n_params / 1e6:.1f} M parameters, "
          f"{steps_per_epoch} steps per epoch, run folder {run_dir}")

    best = {"val_r1": -1.0, "epoch": None}
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)  # draw new random points per patch (a different "view" every epoch)
        # DataLoader is created per epoch so that the workers see the new epoch number; the generator makes
        # the shuffling reproducible from (seed, epoch)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=pin, drop_last=True,
                              generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        model.train()
        if pin:
            torch.cuda.reset_peak_memory_stats()
        t0, losses = time.time(), []
        for step, batch in enumerate(train_dl):
            pts = batch["points"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            # one training step: forward pass -> loss -> backward -> optimizer step
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(pts)
            loss = loss_fn(out, tgt)  # MSE to the teacher vector of the patch's DOP crop
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if step % 10 == 0 or step == steps_per_epoch - 1:
                # allocated = tensors in use, reserved = held by PyTorch's allocator (nvidia-smi shows even more)
                mem = (f" | GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB allocated, "
                       f"{torch.cuda.max_memory_reserved() / 1e9:.1f} GB reserved") if pin else ""
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} loss {np.mean(losses[-50:]):.4f} "
                      f"| {(step + 1) * args.batch_size / (time.time() - t0):.1f} patches/s{mem}", flush=True)
        t_train = time.time() - t0
        gpu_mem = {"gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)} if pin else {}

        # validation after every epoch; one JSON line per epoch goes to log.jsonl (used for plots / docs)
        t1 = time.time()
        val = evaluate(model, val_dl, device, amp_dtype)
        rec = {"epoch": epoch, "train_mse": float(np.mean(losses)), **val,
               "train_seconds": round(t_train, 1), "val_seconds": round(time.time() - t1, 1), **gpu_mem}
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch}: train loss {rec['train_mse']:.4f} | val loss {val['val_mse']:.4f} "
              f"cos {val['val_cos_own']:.3f} r@1 {val['val_r1']:.3f} r@5 {val['val_r5']:.3f} "
              f"r@10 {val['val_r10']:.3f} median rank {val['val_median_rank']}/{val['val_n']} "
              f"| {t_train / 60:.1f} + {rec['val_seconds'] / 60:.1f} min", flush=True)

        # model selection: best.pt = epoch with the highest val matching recall@1 (not necessarily the lowest
        # loss or the last epoch); embed_lidar.py uses best.pt
        if val["val_r1"] > best["val_r1"]:
            best = {"val_r1": val["val_r1"], "epoch": epoch}
            save(run_dir / "best.pt", {"model": model.state_dict(), "meta": meta, "epoch": epoch, "val": val})
            print(f"  new best -> {run_dir / 'best.pt'}")

    print(f"done. best val r@1 {best['val_r1']:.4f} in epoch {best['epoch']} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
