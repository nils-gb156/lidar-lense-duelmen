"""Plot the training curves of one or more fine-tuning runs (data/models/<run>/log.jsonl from train.py).

Panels:
  1. loss: train MSE (dashed) vs. val MSE (solid). The dotted line is the mean-vector reference
     (a model that always predicts the average target), see CLAUDE.md.
  2. val matching recall@1 and @10 (log axis) with the chance level; recall@1 is the model-selection metric
  3. val cosine similarity of each prediction to its own DOP vector
A star marks the best epoch of each run (highest val recall@1 = the epoch saved as best.pt).

Loss and recall of runs with different teachers are NOT directly comparable (different target spaces).

Usage (in the pcsearch env, from the repo root):
    python pipeline/03_finetune/plot_training.py                    # all runs found in data/models
    python pipeline/03_finetune/plot_training.py dl_v2 dl_v2_rot4   # selected runs
Output: docs/figures/training_<runs>.png (or --out), plus a summary table in the terminal.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "data" / "models"
MEAN_VECTOR_LOSS = 0.164  # val loss of the mean-vector prediction (CLAUDE.md, GeoRSCLIP teacher)


def load_log(run_dir: Path) -> list[dict]:
    lines = (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run names in data/models (default: all with a log.jsonl)")
    ap.add_argument("--models-dir", type=Path, default=MODELS)
    ap.add_argument("--out", type=Path, default=None, help="PNG path (default docs/figures/training_<runs>.png)")
    ap.add_argument("--mean-vector-loss", type=float, default=MEAN_VECTOR_LOSS,
                    help="reference line in the loss panel (0 = off)")
    args = ap.parse_args()

    runs = args.runs or sorted(p.parent.name for p in args.models_dir.glob("*/log.jsonl"))
    if not runs:
        raise SystemExit(f"no runs with log.jsonl in {args.models_dir}")
    logs = {}
    for r in runs:
        f = args.models_dir / r / "log.jsonl"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        logs[r] = load_log(args.models_dir / r)

    fig, (a_loss, a_rec, a_cos) = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    print(f"{'run':<16}{'epochs':>7}{'best ep':>8}{'val loss':>10}{'cos':>8}{'r@1 %':>8}{'r@10 %':>8}")
    for i, (run, log) in enumerate(logs.items()):
        c = colors[i % len(colors)]
        ep = [r["epoch"] + 1 for r in log]  # 1-based for display
        b = max(range(len(log)), key=lambda k: log[k]["val_r1"])
        star = dict(marker="*", ms=14, ls="none", color=c, mec="black", zorder=5)

        a_loss.plot(ep, [r["train_mse"] for r in log], "--", color=c, label=f"{run} train")
        a_loss.plot(ep, [r["val_mse"] for r in log], "-", color=c, label=f"{run} val")
        a_loss.plot(ep[b], log[b]["val_mse"], **star)

        a_rec.plot(ep, [100 * r["val_r1"] for r in log], "-", color=c, label=f"{run} r@1")
        a_rec.plot(ep, [100 * r["val_r10"] for r in log], ":", color=c, label=f"{run} r@10")
        a_rec.plot(ep[b], 100 * log[b]["val_r1"], **star)

        a_cos.plot(ep, [r["val_cos_own"] for r in log], "-", color=c, label=run)
        a_cos.plot(ep[b], log[b]["val_cos_own"], **star)

        r = log[b]
        print(f"{run:<16}{len(log):>7}{b + 1:>8}{r['val_mse']:>10.4f}{r['val_cos_own']:>8.3f}"
              f"{100 * r['val_r1']:>8.2f}{100 * r['val_r10']:>8.2f}")

    # chance level of recall@1 (same val set for all runs of one teacher; draw the first run's value)
    first = next(iter(logs.values()))[0]
    a_rec.axhline(100 * first["val_r1_chance"], color="grey", lw=1, ls="-.", label=f"chance r@1 (n={first['val_n']})")
    if args.mean_vector_loss:
        a_loss.axhline(args.mean_vector_loss, color="grey", lw=1, ls=":", label="mean-vector reference")

    a_loss.set_title("Loss (MSE to teacher vector)")
    a_rec.set_title("Val matching recall in % (higher = better)")
    a_rec.set_ylabel("%")
    a_rec.set_yscale("log")
    # plain percent labels (0.1, 0.5, 1, 5, 10 ...) instead of 10^-1 on the log axis
    lo, hi = a_rec.get_ylim()
    a_rec.set_yticks([t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= t <= hi])
    a_rec.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a_rec.yaxis.set_minor_locator(NullLocator())
    a_cos.set_title("Val cosine similarity to own DOP vector")
    for ax in (a_loss, a_rec, a_cos):
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Fine-tuning runs: " + ", ".join(logs) + "   (star = best epoch by val recall@1)")
    fig.tight_layout()

    out = args.out or ROOT / "docs" / "figures" / f"training_{'_'.join(logs)}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
