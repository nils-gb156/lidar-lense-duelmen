"""PyTorch dataset: point cloud patch -> CLIP DOP embedding of the chosen teacher (issue #15).

One item = one 50 m patch:
    points   float32 (6, N)  x, y, HAG divided by 25 m, then RGB = 0.4 constant
                             (OpenShape PointBERT input layout (B, 6, N), z up)
    target   float32 (1024,) teacher embedding of the DOP 2024 crop (L2-normalised)
    patch_id str

Input settings (see CLAUDE.md "Points per patch"):
- N = 10,000 points drawn at random from all stored points, in random order
  (OpenShape's ball query takes the first points in list order)
- patches with fewer than N points: all points plus random repeats up to N
- patches with fewer than 1,000 points are skipped
- no DOP colours: they would leak image information into the LiDAR branch

Sampling:
- train: new random points every epoch (call set_epoch(e) at the start of each epoch), reproducible
- val / test: fixed points per patch (same every call), so scores are comparable

rot_copies (train only): 1 = every patch once. 4 = every patch four times per epoch, turned by
0 / 90 / 180 / 270 degrees around the vertical axis, each copy with its own random draw of the 10,000
points (4x the train data). The target is the same for all copies. val / test always use one unrotated copy.

The image itself is not loaded: the CLIP teacher is frozen, so its embeddings are computed once
(pipeline/04_embed/embed_<family>.py) and only the vectors are needed.

Teachers (see TEACHERS): georsclip_vith14 (default), openclip_vith14.

Area: --area / area= (default duelmen) selects the study area whose point arrays and DOP embeddings are
used, see pipeline/paths.py. Duelmen: data/..., other areas: data/<area>/... The split "all" returns every patch
of the area regardless of its split column (deterministic points, like val/test); it is meant for embedding
an area the model was never trained on (embed_lidar.py), not for training.

Input:  data/processed/patch_points/  (index.parquet, <tile>_xyz.npy, meta.json)  from make_patch_points.py
        data/embeddings/dop_image_embeddings_<teacher>.npz (+ .meta.json)  from embed_<family>.py
        (paths for duelmen; data/<area>/... for another area)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/ for paths.py
from paths import DEFAULT_AREA, get_paths  # noqa: E402

# teacher name -> CLIP model its embeddings must come from (checked when loading, CLAUDE.md rule 1)
TEACHERS = {
    "georsclip_vith14": {"clip_arch": "ViT-H-14", "clip_pretrained": "RS5M_ViT-H-14.pt"},
    "openclip_vith14": {"clip_arch": "ViT-H-14", "clip_pretrained": "laion2b_s32b_b79k"},
}
DEFAULT_TEACHER = "georsclip_vith14"
N_POINTS = 10_000
SCALE_M = 25.0
RGB_VALUE = 0.4
MIN_POINTS = 1_000


def teacher_file(teacher: str, area: str = DEFAULT_AREA) -> Path:
    """Default DOP embedding file of a teacher in an area."""
    return get_paths(area).embeddings_dir / f"dop_image_embeddings_{teacher}.npz"


class PatchPointDataset(Dataset):
    """One item = (point cloud of one 50 m patch, teacher vector of the same patch's DOP crop).

    Each tile has one big .npy file with the points of all its patches. It is memory-mapped, and __getitem__
    reads only the rows (start, count) of its patch. Which patches belong to train / val / test comes from the
    geographic split in index.parquet (make_split.py)."""

    def __init__(
        self,
        split: str,
        points_dir: Path | str | None = None,
        teacher: str = DEFAULT_TEACHER,
        emb_file: Path | str | None = None,
        n_points: int = N_POINTS,
        scale_m: float = SCALE_M,
        rgb_value: float = RGB_VALUE,
        rot_copies: int = 1,
        seed: int = 0,
        limit: int | None = None,
        area: str = DEFAULT_AREA,
    ):
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be train, val, test or all, got {split!r}")
        if rot_copies not in (1, 4):
            raise ValueError(f"rot_copies must be 1 or 4, got {rot_copies!r}")
        if teacher not in TEACHERS:
            raise ValueError(f"teacher must be one of {list(TEACHERS)}, got {teacher!r}")
        self.split = split
        self.area = area
        self.teacher = teacher
        self.points_dir = Path(points_dir) if points_dir else get_paths(area).points_dir
        self.n_points = n_points
        self.scale_m = scale_m
        self.rgb_value = rgb_value
        self.train = split == "train"
        self.rot_copies = rot_copies if self.train else 1  # val/test: one unrotated copy per patch
        self.seed = seed
        self.epoch = 0
        self._mmaps: dict[str, np.ndarray] = {}  # opened lazily, per DataLoader worker

        # targets (teacher vectors) + CLIP consistency check (CLAUDE.md rule 1): refuse to start if the
        # embedding file was not made with the chosen teacher, so the student can never learn a mixed-up target space
        emb_file = Path(emb_file) if emb_file else teacher_file(teacher, area)
        self.emb_meta = json.loads(emb_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
        for k, v in TEACHERS[teacher].items():
            if self.emb_meta.get(k) != v:
                raise ValueError(f"{emb_file.name}: {k} = {self.emb_meta.get(k)!r}, expected {v!r} (CLIP consistency)")
        emb = np.load(emb_file)
        row_of = {pid: i for i, pid in enumerate(emb["ids"])}  # patch_id -> row in the embedding matrix

        # patches of this split with enough points and a target. index.parquet has, for every patch, the tile
        # file, the start row and the number of points in that file, and the split
        index = pd.read_parquet(self.points_dir / "index.parquet")
        self.points_meta = json.loads((self.points_dir / "meta.json").read_text(encoding="utf-8"))
        sel = index if split == "all" else index[index["split"] == split]
        n_split = len(sel)
        sel = sel[sel["count"] >= MIN_POINTS]
        n_few = n_split - len(sel)
        sel = sel[sel["patch_id"].isin(row_of)]
        n_no_target = n_split - n_few - len(sel)
        sel = sel.sort_values("patch_id").reset_index(drop=True)  # fixed, reproducible patch order
        if limit:
            sel = sel.head(limit)

        self.patch_ids = sel["patch_id"].to_numpy()
        self.tiles = sel["tile"].to_numpy()
        self.starts = sel["start"].to_numpy(np.int64)
        self.counts = sel["count"].to_numpy(np.int64)
        self.targets = torch.from_numpy(emb["emb"][[row_of[p] for p in self.patch_ids]].astype(np.float32))
        self.stats = {"area": area, "split": split, "patches_in_split": n_split, "skipped_few_points": n_few,
                      "skipped_no_target": n_no_target, "used": len(sel),
                      "rot_copies": self.rot_copies, "samples_per_epoch": len(sel) * self.rot_copies}

    def __len__(self) -> int:
        # samples per epoch = patches x copies. Index i < n is copy 0 of patch i, n <= i < 2n is copy 1, ...
        return len(self.patch_ids) * self.rot_copies

    def set_epoch(self, epoch: int) -> None:
        """New random points per epoch (train). Call before the DataLoader workers are created."""
        self.epoch = epoch

    def _xyz(self, tile: str) -> np.ndarray:
        # memory-map the tile file on first use (the OS loads only the pages that are read). Done lazily so every
        # DataLoader worker process opens its own handles instead of inheriting them from the parent.
        if tile not in self._mmaps:
            self._mmaps[tile] = np.load(self.points_dir / f"{tile}_xyz.npy", mmap_mode="r")
        return self._mmaps[tile]

    def __getitem__(self, i: int) -> dict:
        # i runs over patches x copies; b = which patch, copy = which rotated copy of it (always 0 without rot_copies)
        b, copy = i % len(self.patch_ids), i // len(self.patch_ids)
        # random generator seeded from (seed, epoch, i): random, but reproducible and independent of the number of
        # workers. Every copy has its own i, so it gets its own point sample. val/test: fixed per patch.
        rng = np.random.default_rng([self.seed, self.epoch, i] if self.train else [self.seed, i])

        # 1. read the patch's points: rows start .. start+count of the tile file (x, y rel. to patch centre, HAG)
        start, count = int(self.starts[b]), int(self.counts[b])
        # 2. sample exactly n_points: a patch has ~23,000 points on average, the model needs a fixed size
        if count >= self.n_points:
            pick = np.sort(rng.choice(count, self.n_points, replace=False))  # sorted = faster mmap read
        else:
            # rare small patches: use all points and fill up with random repeats
            pick = np.concatenate([np.arange(count), rng.integers(0, count, self.n_points - count)])
        xyz = np.asarray(self._xyz(self.tiles[b])[start + pick], dtype=np.float32)
        xyz = xyz[rng.permutation(self.n_points)]  # random order for the ball query

        # 3. rotate copy c by c quarter turns around the vertical axis (z = HAG), so only x, y change.
        #    The target is NOT rotated: the encoder learns that orientation does not matter.
        for _ in range(copy):
            xyz[:, [0, 1]] = np.stack([-xyz[:, 1], xyz[:, 0]], axis=1)  # (x, y) -> (-y, x) = 90 degrees

        # 4. build the model input. Fixed scale (25 m = half the patch size), NOT a unit-ball normalisation: heights
        #    and sizes keep their real meaning. OpenShape expects 6 channels (xyz + rgb); rgb is a constant grey.
        xyz /= self.scale_m
        rgb = np.full_like(xyz, self.rgb_value)
        points = torch.from_numpy(np.concatenate([xyz, rgb], axis=1).T.copy())  # (6, N)
        return {"points": points, "target": self.targets[b], "patch_id": self.patch_ids[b]}

    def metadata(self) -> dict:
        """Settings to store in checkpoints and embedding files (CLAUDE.md rule 4)."""
        return {
            "area": self.area,
            "teacher": self.teacher,
            "clip_arch": self.emb_meta.get("clip_arch"),
            "clip_pretrained": self.emb_meta.get("clip_pretrained"),
            "clip_weights_source": self.emb_meta.get("weights_source"),
            "target_backbone": self.emb_meta.get("backbone"),
            "target_dim": int(self.targets.shape[1]),
            "patch_size_m": self.points_meta.get("patch_size_m"),
            "point_data_source": self.points_meta.get("data_source"),
            "point_acquisition_year": self.points_meta.get("acquisition_year"),
            "dop_years": self.emb_meta.get("dop_years"),
            "dropped_classes": self.points_meta.get("dropped_classes"),
            "n_points": self.n_points,
            "scale_m": self.scale_m,
            "rgb_value": self.rgb_value,
            "rot_copies": self.rot_copies,
            "seed": self.seed,
        }
