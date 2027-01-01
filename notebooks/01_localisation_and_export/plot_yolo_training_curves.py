"""Training curves for the 2-class YOLOv8-nano router (custom board + WeMos D1 R32).

Data: yolo_router_results.csv = Ultralytics results.csv from router/board2_yolo_out.zip
(train_plots/results.csv), the run that produced router/board2_yolo.pt on 2026-10-09.
Run:  python plot_yolo_training_curves.py   (from this folder)
Writes three PNGs (300 dpi) next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "yolo_router_results.csv")
df.columns = df.columns.str.strip()
ep = df["epoch"]

# Ultralytics picks best.pt by fitness = 0.1 * mAP50 + 0.9 * mAP50-95
fitness = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
best = int(df.loc[fitness.idxmax(), "epoch"])
last = int(ep.iloc[-1])

# Reference categorical palette, slots 1-4 in fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2,
})


def mark_best(ax):
    ax.axvline(best, color=TEXT2, lw=1, ls="--", zorder=0)


def loss_panel(ax, key, title, clip=None):
    tr, va = df[f"train/{key}"], df[f"val/{key}"]
    ax.plot(ep, tr, color=BLUE, label="Train")
    ax.plot(ep, va, color=ORANGE, label="Validation")
    mark_best(ax)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xlim(0, last + 1)
    if clip is not None:
        ax.set_ylim(0, clip)
        hi = max(tr.max(), va.max())
        n_off = int(((tr > clip) | (va > clip)).sum())
        ax.text(0.66, 0.70, f"first {n_off} epochs above {clip}\ncut off (peak {hi:.2f})",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT2)
    ax.legend(loc="upper right")


def metric_panel(ax):
    series = [("metrics/precision(B)", "Precision", BLUE),
              ("metrics/recall(B)", "Recall", ORANGE),
              ("metrics/mAP50(B)", "mAP@0.5", AQUA),
              ("metrics/mAP50-95(B)", "mAP@0.5:0.95", YELLOW)]
    for key, name, c in series:
        ax.plot(ep, df[key], color=c, label=name)
    mark_best(ax)
    m = df.loc[df["epoch"] == best].iloc[0]
    ax.annotate(f"best epoch {best}\nmAP@0.5:0.95 = {m['metrics/mAP50-95(B)']:.3f}\n"
                f"P = {m['metrics/precision(B)']:.3f}, R = {m['metrics/recall(B)']:.3f}",
                xy=(best, m["metrics/mAP50-95(B)"]), xytext=(-140, -70), textcoords="offset points",
                fontsize=8, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_title("Validation metrics", color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_xlim(0, last + 1)
    lo = 0.75
    ax.set_ylim(lo, 1.01)
    p1 = df["metrics/precision(B)"].iloc[0]
    if p1 < lo:
        ax.text(0.04, 0.03, f"precision at epoch 1 = {p1:.3f} (below axis)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=TEXT2)
    ax.legend(loc="lower right")


# 1) Combined 2x2 figure
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
loss_panel(axs[0, 0], "box_loss", "Box loss")
loss_panel(axs[0, 1], "cls_loss", "Classification loss", clip=1.5)
loss_panel(axs[1, 0], "dfl_loss", "Distribution focal loss")
metric_panel(axs[1, 1])
fig.suptitle(f"YOLOv8n router training (2 classes, stopped early at epoch {last}; dashed line = best epoch {best})",
             color=TEXT, fontsize=12, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(HERE / "yolo_training_curves.png", dpi=300)

# 2) Loss only
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
loss_panel(axs[0], "box_loss", "Box loss")
loss_panel(axs[1], "cls_loss", "Classification loss", clip=1.5)
loss_panel(axs[2], "dfl_loss", "Distribution focal loss")
fig.tight_layout()
fig.savefig(HERE / "yolo_loss_curves.png", dpi=300)

# 3) Accuracy metrics only
fig, ax = plt.subplots(figsize=(6.5, 4.2))
metric_panel(ax)
fig.tight_layout()
fig.savefig(HERE / "yolo_metric_curves.png", dpi=300)

print(f"best epoch {best}, last epoch {last}; saved 3 PNGs to {HERE}")
