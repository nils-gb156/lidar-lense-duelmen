"""Load the pretrained OpenShape PointBERT and give it a new head for the teacher's CLIP space.

This file only contains the glue needed to run OpenShape's research code on current PyTorch. It has nothing to do
with the training itself (see train.py); embed_lidar.py uses it as well to rebuild the model before loading
the fine-tuned weights.

    build_model(loader_dir, out_dim)  ->  nn.Module   points (B, 6, N) -> vector (B, out_dim)

The OpenShape loader (https://huggingface.co/OpenShape/openshape-demo-support, MIT) is cloned to
~/.cache/openshape-demo-support if missing. If the clone fails, there is an error (no fallback).
Weights: huggingface.co/OpenShape/openshape-pointbert-vitg14-rgb (no licence stated on the model page: open,
check before redistributing checkpoints, CLAUDE.md rule 8).
Requirements (besides torch): torch.redstone, einops, huggingface_hub (see environment.yml).
"""

import subprocess
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

OPENSHAPE_DIR = Path.home() / ".cache" / "openshape-demo-support"
OPENSHAPE_REPO = "https://huggingface.co/OpenShape/openshape-demo-support"
OPENSHAPE_MODEL = "openshape-pointbert-vitg14-rgb"
BACKBONE_DIM = 512  # size of the PointBERT feature, input of the head


def farthest_point_sampler(pos: torch.Tensor, npoints: int, start_idx: int | None = 0) -> torch.Tensor:
    """Same interface as dgl.geometry.farthest_point_sampler: pos (B, N, C) -> indices (B, npoints).

    Farthest point sampling (FPS): PointBERT first picks `npoints` "centre" points that cover the patch evenly
    (each new centre is the point farthest from all centres chosen so far), then builds a local group of
    neighbouring points around every centre. OpenShape's code imports dgl for this; dgl is hard to install on
    Windows, so this pure-PyTorch version replaces it (see import_openshape).

    Starts at point 0. The dataset shuffles the points, so point 0 is a random point in training
    and a fixed point for val/test (deterministic validation)."""
    B, N, _ = pos.shape
    idx = torch.zeros(B, npoints, dtype=torch.long, device=pos.device)
    dist = torch.full((B, N), float("inf"), device=pos.device)  # distance of every point to its nearest chosen centre
    if start_idx is None:
        far = torch.randint(0, N, (B,), device=pos.device)
    else:
        far = torch.full((B,), int(start_idx), dtype=torch.long, device=pos.device)
    bidx = torch.arange(B, device=pos.device)
    for i in range(npoints):
        idx[:, i] = far                                       # the current farthest point becomes the next centre
        c = pos[bidx, far].unsqueeze(1)                       # its coordinates (B, 1, C)
        dist = torch.minimum(dist, ((pos - c) ** 2).sum(-1))  # update nearest-centre distances
        far = dist.argmax(-1)                                 # the point farthest from all centres is the next one
    return idx


def import_openshape(loader_dir: Path):
    """Make the OpenShape model code importable (it is a plain Python repo, not a pip package)."""
    # clone the repo with the model definition + weight loader once; later runs use the local copy
    if not loader_dir.is_dir():
        print(f"cloning the OpenShape loader to {loader_dir}")
        try:
            subprocess.run(["git", "clone", "-q", OPENSHAPE_REPO, str(loader_dir)], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(f"cloning {OPENSHAPE_REPO} to {loader_dir} failed: {e}") from e
    sys.path.insert(0, str(loader_dir))
    # OpenShape's code runs `import dgl.geometry` and calls dgl.geometry.farthest_point_sampler. Register a fake
    # "dgl" module that only offers our PyTorch version, so that this import succeeds.
    dgl = types.ModuleType("dgl")
    geom = types.ModuleType("dgl.geometry")
    geom.farthest_point_sampler = farthest_point_sampler
    dgl.geometry = geom
    sys.modules["dgl"] = dgl
    sys.modules["dgl.geometry"] = geom
    import openshape

    return openshape


def fp32_forward(module: nn.Module) -> None:
    """Run a module in float32 even under autocast. The ball query compares squared distances
    (|a|^2 + |b|^2 - 2ab) with radius^2 = 0.04; in float16/bfloat16 that is too coarse."""
    orig = module.forward

    def forward(*args, **kwargs):
        with torch.autocast(device_type="cuda", enabled=False):
            args = [a.float() if torch.is_tensor(a) else a for a in args]
            return orig(*args, **kwargs)

    module.forward = forward


def build_model(loader_dir: Path, out_dim: int) -> nn.Module:
    """Pretrained OpenShape PointBERT (backbone `ppat`) with a new head `proj` for the teacher's CLIP space.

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
    # teacher's space (1024 for both ViT-H/14 teachers). Zero-init: the first prediction is the zero vector, so the freshly created layer
    # does not send large random gradients into the pretrained backbone at the start of training.
    head = nn.Sequential(nn.LayerNorm(BACKBONE_DIM), nn.Linear(BACKBONE_DIM, out_dim))
    nn.init.zeros_(head[1].weight)
    nn.init.zeros_(head[1].bias)
    model.proj = head
    fp32_forward(model.ppat.sa)  # the grouping step (ball query) needs full float32 precision
    return model.cpu()
