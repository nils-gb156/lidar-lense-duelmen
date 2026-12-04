"""Fine-tune OpenShape PointBERT (bigG) so that point cloud patches map to GeoRSCLIP DOP embeddings (issue #22).

LidarCLIP-style distillation:
- teacher: GeoRSCLIP ViT-H/14 embedding of the DOP 2024 crop of each patch (precomputed, frozen)
- student: OpenShape PointBERT ViT-bigG/14 backbone (pretrained) + NEW head LayerNorm(512) -> Linear(512, 1024)
  (the pretrained 512 -> 1280 head maps into OpenCLIP bigG space, which is not the GeoRSCLIP space).
  The backbone features have a norm of about 190; the LayerNorm brings them to a fixed scale and the
  linear layer starts at zero (first prediction = zero vector), so the new head does not send large
  random gradients into the pretrained backbone.
- loss: MSE between student output and the L2-normalised target vector (LidarCLIP, Tab. 4), summed over
  the 1024 dimensions (= MSE * 1024). For unit vectors this is |y - t|^2 = 2 - 2 cos: predicting the zero
  vector gives 1.0, a perfect prediction 0.
- data: pipeline/03_finetune/dataset.py (10,000 points, x, y, HAG / 25 m, RGB 0.4)
- splits: train for training, val for model selection; the test split is never loaded here

Validation after every epoch, on all val patches (fixed points per patch):
- matching recall@k: rank of the patch's own DOP vector among all val DOP vectors
  (cosine similarity of the normalised student output); chance level for recall@1 = 1 / n_val
- mean cosine similarity to the own target, MSE
The checkpoint with the best val recall@1 is kept as best.pt.

Output (one folder per run, default data/models/<run-name>/):
    config.json   all arguments + data/model metadata
    log.jsonl     one line per epoch (train loss, val metrics, learning rate, time)
    best.pt       model weights + metadata of the best epoch (val recall@1)
    last.pt       model, optimizer, scheduler, scaler, epoch -> resume with --resume

Requirements (besides torch): torch.redstone, einops, huggingface_hub (see environment.yml).
The OpenShape loader (https://huggingface.co/OpenShape/openshape-demo-support, MIT) is cloned to
~/.cache/openshape-demo-support if missing. dgl is replaced by a PyTorch farthest point sampler.
Weights: huggingface.co/OpenShape/openshape-pointbert-vitg14-rgb (no licence stated on the model page: open,
check before redistributing checkpoints, CLAUDE.md rule 8).

Hyperparameter defaults are starting values, not tuned.

Usage:
    # quick test on the laptop (MX550): few patches, small batch
    python pipeline/03_finetune/train.py --run-name smoke --limit-train 64 --limit-val 32 --batch-size 2 --epochs 2 --workers 0
    # training PC
    python pipeline/03_finetune/train.py --run-name dl_v1 --batch-size 32 --workers 8
    python pipeline/03_finetune/train.py --run-name dl_v1 --resume      # continue from last.pt
    python pipeline/03_finetune/train.py --points-dir D:/data/patch_points --emb D:/data/dop_image_embeddings_georsclip_vith14.npz
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import EMB_FILE, POINTS_DIR, ROTATIONS, PatchPointDataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "data" / "models"
OPENSHAPE_DIR = Path.home() / ".cache" / "openshape-demo-support"
OPENSHAPE_REPO = "https://huggingface.co/OpenShape/openshape-demo-support"
OPENSHAPE_MODEL = "openshape-pointbert-vitg14-rgb"
BACKBONE_DIM = 512


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
def farthest_point_sampler(pos: torch.Tensor, npoints: int, start_idx: int | None = 0) -> torch.Tensor:
    """Same interface as dgl.geometry.farthest_point_sampler: pos (B, N, C) -> indices (B, npoints).

    Starts at point 0. The dataset shuffles the points, so point 0 is a random point in training
    and a fixed point for val/test (deterministic validation)."""
    # Farthest point sampling (FPS): PointBERT first picks `npoints` "centre" points that cover the patch evenly
    # (each new centre is the point farthest from all centres chosen so far), then builds a local group of
    # neighbouring points around every centre. OpenShape's original code uses dgl for this; dgl is hard to
    # install on Windows, so this pure-PyTorch version replaces it.
    B, N, _ = pos.shape
    idx = torch.zeros(B, npoints, dtype=torch.long, device=pos.device)
    dist = torch.full((B, N), float("inf"), device=pos.device)  # distance of every point to its nearest chosen centre
    if start_idx is None:
        far = torch.randint(0, N, (B,), device=pos.device)
    else:
        far = torch.full((B,), int(start_idx), dtype=torch.long, device=pos.device)
    bidx = torch.arange(B, device=pos.device)
    for i in range(npoints):
        idx[:, i] = far                                    # choose the current farthest point as the next centre
        c = pos[bidx, far].unsqueeze(1)                    # its coordinates (B, 1, C)
        dist = torch.minimum(dist, ((pos - c) ** 2).sum(-1))  # update nearest-centre distances
        far = dist.argmax(-1)                              # the point farthest from all centres becomes the next one
    return idx


def import_openshape(loader_dir: Path):
    """Make the OpenShape model code importable (it is a plain Python repo, not a pip package)."""
    # clone the repo with the model definition + weight loader once; later runs use the local copy
    if not loader_dir.is_dir():
        print(f"cloning the OpenShape loader to {loader_dir}")
        subprocess.run(["git", "clone", "-q", OPENSHAPE_REPO, str(loader_dir)], check=True)
    sys.path.insert(0, str(loader_dir))
    try:
        import dgl.geometry  # noqa: F401  (use the real dgl if it happens to be installed)
    except Exception:
        # otherwise register a fake "dgl" module that only offers farthest_point_sampler, so that
        # `import dgl` inside the OpenShape code succeeds and uses the PyTorch version above
        dgl = types.ModuleType("dgl")
        geom = types.ModuleType("dgl.geometry")
        geom.farthest_point_sampler = farthest_point_sampler
        dgl.geometry = geom
        sys.modules["dgl"] = dgl
        sys.modules["dgl.geometry"] = geom
    import openshape

    return openshape


def fp32_forward(module: nn.Module) -> None:
    """Run a module in float32 under autocast. The ball query compares squared distances
    (|a|^2 + |b|^2 - 2ab) with radius^2 = 0.04; in float16 that is too coarse."""
    # wrap the module's forward: switch autocast off inside, and cast all tensor inputs to float32.
    # (Mixed precision is used for the rest of the network to save memory and time.)
    orig = module.forward

    def forward(*args, **kwargs):
        with torch.autocast(device_type="cuda", enabled=False):
            args = [a.float() if torch.is_tensor(a) else a for a in args]
            return orig(*args, **kwargs)

    module.forward = forward


def build_model(loader_dir: Path, out_dim: int) -> nn.Module:
    """Pretrained OpenShape PointBERT (backbone `ppat`) with a new head `proj` for the GeoRSCLIP space.

    The model is: points (B, 6, N) -> ppat (point patch transformer) -> 512-dim feature -> proj -> out_dim.
    """
    openshape = import_openshape(loader_dir)
    # newer PyTorch versions load checkpoints with weights_only=True, which rejects the OpenShape file;
    # allow full unpickling only while loading this one trusted file, then restore the original function
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})  # trusted file from OpenShape on HF
    try:
        model = openshape.load_pc_encoder(OPENSHAPE_MODEL)
    finally:
        torch.load = _load
    # replace the pretrained head (512 -> 1280, maps into OpenCLIP bigG space) by a new one into the
    # GeoRSCLIP space (1024). Zero-init: the first prediction is the zero vector, so the freshly created layer
    # does not send large random gradients into the pretrained backbone at the start of training.
    head = nn.Sequential(nn.LayerNorm(BACKBONE_DIM), nn.Linear(BACKBONE_DIM, out_dim))
    nn.init.zeros_(head[1].weight)
    nn.init.zeros_(head[1].bias)
    model.proj = head
    fp32_forward(model.ppat.sa)  # the grouping step (ball query) needs full float32 precision
    return model.cpu()


# ---------------------------------------------------------------------------------------------
# training helpers
# ---------------------------------------------------------------------------------------------
def make_scheduler(opt, warmup_steps: int, total_steps: int):
    """Learning-rate factor per step: linear warmup from ~0 to 1, then cosine decay to 0.
    Multiplies the base LR of each parameter group (backbone / head)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps  # warmup: avoids large first steps on the pretrained weights
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # progress 0..1 after warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE summed over the embedding dimensions, mean over the batch (= MSE * dim)."""
    return ((pred.float() - target) ** 2).sum(1).mean()


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze / unfreeze the pretrained backbone. Epoch 0 trains only the new head (backbone frozen), so the
    head first learns a sensible mapping before the backbone is changed."""
    for p in model.ppat.parameters():
        p.requires_grad = trainable


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> dict:
    """Validation on the whole val split. Besides the training loss it measures matching recall: does the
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


def save(path: Path, obj: dict) -> None:
    # write to a temporary file, then rename: a crash during saving never leaves a broken checkpoint
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=None, help="output folder name (default: timestamp)")
    ap.add_argument("--out-dir", default=str(MODELS_DIR), help="parent folder of the run folders")
    ap.add_argument("--points-dir", default=str(POINTS_DIR))
    ap.add_argument("--emb", default=str(EMB_FILE))
    ap.add_argument("--openshape-dir", default=str(OPENSHAPE_DIR))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate of the backbone")
    ap.add_argument("--head-lr", type=float, default=1e-4, help="learning rate of the new head")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0, help="linear LR warmup, then cosine decay")
    ap.add_argument("--freeze-backbone-epochs", type=int, default=1, help="train only the new head first")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--rotate", default="none", choices=ROTATIONS, help="train augmentation (see dataset.py)")
    ap.add_argument("--rot-copies", type=int, default=1, choices=[1, 2, 4],
                    help="expand the train set: each patch appears N times per epoch, turned by 360/N degrees "
                         "(4 = 0/90/180/270 deg, 50k -> 200k samples; an epoch takes N times longer). Use with --rotate none")
    ap.add_argument("--jitter-m", type=float, default=0.0)
    ap.add_argument("--n-points", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None, help="only the first N train patches (tests)")
    ap.add_argument("--limit-val", type=int, default=None, help="only the first N val patches (tests)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt")
    args = ap.parse_args()

    # reproducibility: fixed seeds for model init, shuffling and point sampling
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # mixed precision: bf16 where the GPU supports it (no loss scaling needed), else fp16 (needs the GradScaler
    # below), else full float32. Halves memory and speeds up training; sensitive parts stay in float32.
    if args.amp == "auto":
        amp = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if device.type == "cuda" else "off")
    else:
        amp = args.amp
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[amp]

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / run_name
    # never overwrite the checkpoints of an earlier run by accident
    if run_dir.exists() and (run_dir / "last.pt").exists() and not args.resume:
        sys.exit(f"{run_dir} already has a checkpoint; use --resume or another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)

    # data: train for learning, val for model selection. The test split is never loaded here (CLAUDE.md rule 3).
    # Only the val set is deterministic (fixed points per patch); train gets new random points every epoch.
    ds_kw = dict(points_dir=args.points_dir, emb_file=args.emb, n_points=args.n_points, seed=args.seed)
    train_ds = PatchPointDataset("train", rotate=args.rotate, rot_copies=args.rot_copies, jitter_m=args.jitter_m,
                                 limit=args.limit_train, **ds_kw)
    val_ds = PatchPointDataset("val", limit=args.limit_val, **ds_kw)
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

    # model: pretrained backbone + new head; out_dim = 1024 = size of the GeoRSCLIP target vectors
    model = build_model(Path(args.openshape_dir), out_dim=train_ds.targets.shape[1]).to(device)
    head_params = list(model.proj.parameters())
    backbone_params = list(model.ppat.parameters())
    # two parameter groups with different learning rates: the pretrained backbone is changed carefully
    # (small LR, 2e-5), the new head, which starts from zero, learns faster (1e-4)
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = len(train_ds) // args.batch_size  # drop_last=True below: the last incomplete batch is skipped
    if steps_per_epoch == 0:
        sys.exit("fewer train patches than one batch")
    # the schedule is stepped once per batch, so warmup and total length are counted in steps
    sched = make_scheduler(opt, int(args.warmup_epochs * steps_per_epoch), args.epochs * steps_per_epoch)
    # GradScaler is only needed for fp16 (small gradients would underflow); with bf16 or float32 it does nothing
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
    n_params = sum(p.numel() for p in model.parameters())

    # metadata stored in best.pt / last.pt and read by embed_lidar.py (CLAUDE.md rule 4): embeddings must be
    # computed with exactly the input settings and CLIP model the checkpoint was trained with (rule 1)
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
        "amp": amp,
        **mean_baseline,
    }
    config = {"args": vars(args), "meta": meta, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "torch": torch.__version__, "device": torch.cuda.get_device_name() if pin else "cpu"}

    start_epoch, best = 0, {"val_r1": -1.0, "epoch": None}
    if args.resume:
        # continue an interrupted run: restores weights, optimizer, LR schedule, scaler and the best-so-far record
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {ck['epoch']}, best val_r1 {best['val_r1']:.4f} (epoch {best['epoch']})")
    else:
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"device {config['device']}, amp {amp}, {n_params / 1e6:.1f} M parameters, "
          f"{steps_per_epoch} steps per epoch, run folder {run_dir}")

    for epoch in range(start_epoch, args.epochs):
        # first epoch(s): only the head is trained (backbone frozen), then everything
        frozen = epoch < args.freeze_backbone_epochs
        set_backbone_trainable(model, not frozen)
        train_ds.set_epoch(epoch)  # draw new random points per patch (a different "view" every epoch)
        # DataLoader is created per epoch so that the workers see the new epoch number; the generator makes
        # the shuffling reproducible from (seed, epoch)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=pin, drop_last=True,
                              generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        model.train()
        t0, losses, n_seen = time.time(), [], 0
        for step, batch in enumerate(train_dl):
            pts = batch["points"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            # one training step: forward pass (mixed precision) -> loss -> backward -> clip -> optimizer step
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(pts)
            loss = loss_fn(out, tgt)  # MSE to the GeoRSCLIP vector of the patch's DOP crop
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip:
                scaler.unscale_(opt)  # gradients back to their true scale before clipping
                # limit the global gradient norm: protects the pretrained weights from rare huge updates
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()  # LR schedule advances per batch
            losses.append(loss.item())
            if step == 0:
                # first step includes the start of the DataLoader workers (slow on Windows): time it separately
                t_run, n_seen = time.time(), 0
                print(f"  epoch {epoch} step 1/{steps_per_epoch} loss {losses[0]:.4f} "
                      f"| first batch after {t_run - t0:.0f} s (worker start)", flush=True)
                continue
            n_seen += len(pts)
            if step % 10 == 0 or step == steps_per_epoch - 1:
                el = time.time() - t_run
                mem = f", GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if pin else ""
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} loss {np.mean(losses[-50:]):.4f} "
                      f"| {n_seen / el:.1f} patches/s{mem}", flush=True)
        t_train = time.time() - t0

        # validation after every epoch; one JSON line per epoch goes to log.jsonl (used for plots / docs)
        t1 = time.time()
        val = evaluate(model, val_dl, device, amp_dtype)
        rec = {
            "epoch": epoch,
            "backbone_frozen": frozen,
            "train_mse": float(np.mean(losses)),
            **val,
            "lr_backbone": opt.param_groups[0]["lr"],
            "lr_head": opt.param_groups[1]["lr"],
            "train_seconds": round(t_train, 1),
            "val_seconds": round(time.time() - t1, 1),
        }
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch}: train loss {rec['train_mse']:.4f} | val loss {val['val_mse']:.4f} "
              f"cos {val['val_cos_own']:.3f} r@1 {val['val_r1']:.3f} r@5 {val['val_r5']:.3f} "
              f"r@10 {val['val_r10']:.3f} median rank {val['val_median_rank']}/{val['val_n']} "
              f"| {t_train / 60:.1f} + {rec['val_seconds'] / 60:.1f} min", flush=True)

        # model selection: best.pt = epoch with the highest val matching recall@1 (not necessarily the lowest
        # loss or the last epoch); embed_lidar.py uses best.pt. last.pt is always the latest state, for --resume.
        if val["val_r1"] > best["val_r1"]:
            best = {"val_r1": val["val_r1"], "epoch": epoch}
            save(run_dir / "best.pt", {"model": model.state_dict(), "meta": meta, "epoch": epoch, "val": val})
            print(f"  new best -> {run_dir / 'best.pt'}")
        save(run_dir / "last.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                   "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                                   "epoch": epoch, "best": best, "meta": meta})

    print(f"done. best val r@1 {best['val_r1']:.4f} in epoch {best['epoch']} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
