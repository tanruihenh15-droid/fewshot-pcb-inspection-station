"""All final result figures for the thesis / IEEE paper (matplotlib).

Run from this folder:  python plot_all_results.py
Every number below is copied from a final source, named in the comment above it:
  - Thesis v4 Ch4 draft (Thesis_v4_Ch4_Results_Draft.md), Tables 4.1, 4.2, 4.6-4.9, 4.11
  - mvtec_pa_patchcore_5shot.ipynb (MVTec per category, headline 0.9749)
  - mvtec_backbone_funnel_rot.ipynb (7 backbones on MVTec, 6 trials)
  - visa_pcb_fewshot_gate.ipynb (VisA PCB1-PCB4, 5 draws)
  - board_backbone_comparison.ipynb (13 backbones on the custom board, 10 draws)
Writes PNG files (300 dpi) and metrics CSV files into ./png and ./csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PNG, CSV = HERE / "png", HERE / "csv"
PNG.mkdir(exist_ok=True)
CSV.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY_BAR = "#b9c4d0"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed colour per entity in every figure
C_DINO, C_WRN, C_EFF = BLUE, ORANGE, AQUA

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "axes.titlesize": 11, "axes.titlelocation": "left",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PNG / name, dpi=300)
    plt.close(fig)
    print("saved", name)


def bar_labels(ax, bars, fmt="{:.3f}", inside=False, size=7.5, rot=0):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=size,
                    color=TEXT, rotation=rot)


def heat(ax, data, rows, cols, vmin, vmax, fmt="{:.3f}", cmap="Blues", cbar_label=None, fig=None):
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    mid = vmin + 0.6 * (vmax - vmin)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7.5, color=TEXT2)
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                    color="white" if v > mid else TEXT)
    if fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.outline.set_visible(False)
        if cbar_label:
            cb.set_label(cbar_label)
    return im


def metrics(tp, fn, fp, tn):
    acc = (tp + tn) / (tp + fn + fp + tn)
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, spec, f1


# =====================================================================================
# 1. MVTec AD
# =====================================================================================
# mvtec_pa_patchcore_5shot.ipynb, cell with "MVTec AD 5-shot I-AUROC": B0 = global no rotation,
# Grot = global + 8 rotations x hflip (the fallback of the gate, headline 0.9749). 6 draws of 5 shots.
cats = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
        "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
mv_b0 = [0.9997, 0.9766, 0.9506, 1.0000, 0.9964, 0.9935, 1.0000, 0.9989, 0.9769, 0.6911, 0.9968,
         0.9991, 0.9049, 0.9898, 0.9814]
mv_rot = [0.9999, 0.9517, 0.9633, 0.9992, 0.9922, 0.9992, 1.0000, 0.9983, 0.9757, 0.8818, 0.9980,
          1.0000, 0.8908, 0.9885, 0.9857]
mv = pd.DataFrame({"category": cats, "no_rotation": mv_b0, "with_rotation": mv_rot})
mv.loc[len(mv)] = ["MEAN", 0.9637, 0.9749]
mv.to_csv(CSV / "mvtec_dinov3_5shot_per_category.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4.6))
d = mv.iloc[:-1].sort_values("with_rotation", ascending=False)
x = np.arange(len(d))
w = 0.38
b1 = ax.bar(x - w / 2, d.no_rotation, w, color=GREY_BAR, label="Global, no rotation (mean 0.9637)")
b2 = ax.bar(x + w / 2, d.with_rotation, w, color=C_DINO, label="Global + rotation, deployed fallback (mean 0.9749)")
ax.axhline(0.95, color=TEXT2, ls="--", lw=1)
ax.text(len(d) - 0.4, 0.952, "0.95 target", ha="right", va="bottom", fontsize=8, color=TEXT2)
ax.set_xticks(x, d.category, rotation=35, ha="right")
ax.set_ylim(0.6, 1.02)
ax.set_ylabel("Image AUROC")
ax.set_title("MVTec AD, DINOv3-S/16, exactly 5 normal images (mean of 6 draws)", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
for i, v in enumerate(d.with_rotation):
    if v < 0.95:
        ax.annotate(f"{v:.3f}", (x[i] + w / 2, v), xytext=(0, 2), textcoords="offset points",
                    ha="center", fontsize=7.5)
save(fig, "1a_mvtec_per_category.png")

# mvtec_backbone_funnel_rot.ipynb cell 7: mean I-AUROC over 15 categories, same supports, 6 trials
bb = ["DINOv3-S/16", "DINOv2-S/14", "WRN50 l2+l3", "R50 l2+l3", "R18 l2+l3", "WRN50 l3", "DINOv3 ConvNeXt-T"]
bb_norot = [0.9637, 0.9539, 0.9317, 0.9283, 0.9266, 0.9235, 0.8754]
bb_rot = [0.9776, 0.9719, 0.9518, 0.9471, 0.9435, 0.9399, 0.8925]
pd.DataFrame({"backbone": bb, "no_rotation": bb_norot, "with_rotation": bb_rot}).to_csv(
    CSV / "mvtec_7backbones_5shot.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(bb))
bars1 = ax.bar(x - w / 2, bb_norot, w, color=GREY_BAR, label="No rotation")
bars2 = ax.bar(x + w / 2, bb_rot, w, color=[C_DINO if i == 0 else "#7fa9d9" for i in range(len(bb))],
               label="With rotation")
bar_labels(ax, bars1, size=7)
bar_labels(ax, bars2, size=7)
ax.set_xticks(x, bb, rotation=20, ha="right")
ax.set_ylim(0.85, 1.0)
ax.set_ylabel("Mean image AUROC (15 categories)")
ax.set_title("MVTec AD, 5 shots: seven frozen backbones (DINOv3-S/16 ranks first in both settings)")
ax.legend(loc="upper right")
save(fig, "1b_mvtec_7_backbones.png")

# same notebook, "Per category with rotation"
bb_cat = np.array([
    [1.0000, 1.0000, 0.9979, 0.9980, 0.9985, 0.9979, 0.9866],
    [0.9791, 0.9256, 0.9821, 0.9777, 0.9663, 0.9781, 0.7444],
    [0.9553, 0.9269, 0.8851, 0.8898, 0.8789, 0.8290, 0.7406],
    [1.0000, 1.0000, 0.9621, 0.9238, 0.9137, 0.9699, 0.9955],
    [0.9954, 0.9997, 0.7591, 0.7398, 0.7877, 0.7412, 0.9787],
    [0.9989, 0.9998, 1.0000, 1.0000, 1.0000, 1.0000, 0.9150],
    [1.0000, 1.0000, 0.9980, 0.9732, 0.9866, 0.9990, 1.0000],
    [0.9987, 0.9999, 0.9979, 0.9982, 0.9875, 0.9947, 0.9162],
    [0.9802, 0.9729, 0.9529, 0.9333, 0.9578, 0.9417, 0.7592],
    [0.8783, 0.8713, 0.8552, 0.9153, 0.8036, 0.7982, 0.7599],
    [0.9973, 0.9989, 1.0000, 0.9995, 0.9984, 0.9999, 0.9381],
    [1.0000, 0.9708, 0.9625, 0.9495, 0.9718, 0.9389, 0.9259],
    [0.9089, 0.9383, 0.9592, 0.9527, 0.9406, 0.9653, 0.8153],
    [0.9901, 0.9879, 0.9861, 0.9917, 0.9893, 0.9803, 0.9944],
    [0.9826, 0.9868, 0.9793, 0.9642, 0.9719, 0.9651, 0.9178],
])
bb_cat = np.vstack([bb_cat, bb_rot])
pd.DataFrame(bb_cat, index=cats + ["MEAN"], columns=bb).to_csv(CSV / "mvtec_7backbones_per_category.csv")
fig, ax = plt.subplots(figsize=(9.5, 7))
heat(ax, bb_cat, cats + ["MEAN"], bb, 0.70, 1.0, cbar_label="Image AUROC", fig=fig)
ax.set_xticklabels(bb, rotation=25, ha="right")
ax.axhline(len(cats) - 0.5, color="white", lw=3)
ax.set_title("MVTec AD, 5 shots with rotation: image AUROC per category and backbone")
save(fig, "1c_mvtec_backbone_heatmap.png")

# Thesis v4 Table 4.1 (published values, each method's own number of shots)
pub = [("PaDiM (5-shot)", 81.0), ("RegAD (4-shot)", 88.2), ("PatchCore (5-shot)", 91.0),
       ("InCTRL (4-shot)", 94.5), ("WinCLIP+ (4-shot)", 95.2), ("PromptAD (4-shot)", 96.6),
       ("This work (5-shot)", 97.5), ("AnomalyDINO (4-shot)", 97.7)]
fig, ax = plt.subplots(figsize=(7.5, 4))
names, vals = zip(*pub)
cols = [C_DINO if n.startswith("This work") else GREY_BAR for n in names]
bars = ax.barh(names, vals, color=cols, height=0.6)
for b, v in zip(bars, vals):
    ax.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.5)
ax.set_xlim(75, 100)
ax.set_xlabel("Image AUROC (%)")
ax.grid(axis="y", visible=False)
ax.set_title("MVTec AD few-shot: this work against published methods")
save(fig, "1d_mvtec_vs_published.png")

# =====================================================================================
# 2. VisA PCB1-PCB4  (visa_pcb_fewshot_gate.ipynb, mean over 5 draws of 5 shots, rule A3)
# =====================================================================================
pcbs = ["PCB1", "PCB2", "PCB3", "PCB4", "Mean"]
visa_img = {
    "Gate, DINOv3 (proposed)": [0.920, 0.888, 0.937, 0.983, 0.932],
    "Positional registered, DINOv3": [0.932, 0.897, 0.943, 0.990, 0.941],
    "Global + rotation, DINOv3": [0.880, 0.918, 0.931, 0.971, 0.925],
    "Global, DINOv3": [0.902, 0.912, 0.936, 0.988, 0.934],
    "Positional raw, DINOv3": [0.838, 0.883, 0.904, 0.987, 0.903],
    "Gate, WRN50": [0.679, 0.800, 0.872, 0.834, 0.796],
    "Global + rotation, WRN50": [0.904, 0.889, 0.917, 0.989, 0.925],
    "Global, WRN50": [0.901, 0.875, 0.911, 0.988, 0.919],
    "Positional registered, WRN50": [0.745, 0.749, 0.746, 0.898, 0.785],
    "PatchCore (WRN50)": [0.808, 0.880, 0.844, 0.981, 0.878],
    "PA-PatchCore (WRN50)": [0.789, 0.879, 0.837, 0.986, 0.873],
}
visa_pix = {  # pixel AUROC exists for the non-fused rows only
    "Positional registered, DINOv3": [0.998, 0.991, 0.994, 0.983, 0.992],
    "Global, DINOv3": [0.993, 0.983, 0.986, 0.969, 0.983],
    "Positional raw, DINOv3": [0.991, 0.982, 0.988, 0.965, 0.982],
    "Global, WRN50": [0.991, 0.972, 0.987, 0.983, 0.983],
    "Positional registered, WRN50": [0.989, 0.965, 0.981, 0.966, 0.975],
    "PatchCore (WRN50)": [0.993, 0.980, 0.982, 0.972, 0.982],
    "PA-PatchCore (WRN50)": [0.992, 0.979, 0.981, 0.969, 0.980],
}
visa_fp = {
    "Gate, DINOv3 (proposed)": [0.248, 0.188, 0.184, 0.077, 0.174],
    "Global + rotation, DINOv3": [0.180, 0.080, 0.087, 0.046, 0.098],
    "Gate, WRN50": [0.156, 0.110, 0.194, 0.382, 0.211],
    "PatchCore (WRN50)": [0.004, 0.050, 0.125, 0.050, 0.057],
}
visa_rec = {
    "Gate, DINOv3 (proposed)": [0.894, 0.722, 0.798, 0.742, 0.789],
    "Global + rotation, DINOv3": [0.748, 0.622, 0.612, 0.470, 0.613],
    "Gate, WRN50": [0.434, 0.574, 0.744, 0.814, 0.641],
    "PatchCore (WRN50)": [0.108, 0.436, 0.530, 0.796, 0.468],
}
pd.DataFrame(visa_img, index=pcbs).T.to_csv(CSV / "visa_image_auroc.csv")
pd.DataFrame(visa_pix, index=pcbs).T.to_csv(CSV / "visa_pixel_auroc.csv")
op = pd.concat({"specificity": 1 - pd.DataFrame(visa_fp, index=pcbs).T,
                "recall": pd.DataFrame(visa_rec, index=pcbs).T}, axis=1)
op.round(3).to_csv(CSV / "visa_operating_point_A3.csv")

fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
r = list(visa_img)
heat(axs[0], np.array([visa_img[k] for k in r]), r, pcbs, 0.65, 1.0, fig=fig)
axs[0].axvline(3.5, color="white", lw=3)
axs[0].set_title("(a) Image AUROC")
r2 = list(visa_pix)
heat(axs[1], np.array([visa_pix[k] for k in r2]), r2, pcbs, 0.95, 1.0, fig=fig)
axs[1].axvline(3.5, color="white", lw=3)
axs[1].set_title("(b) Pixel AUROC")
fig.suptitle("VisA PCB1 to PCB4, 5 shots, mean of 5 draws (DINOv3 vs WideResNet-50-2 and published baselines)",
             x=0.01, ha="left", fontsize=11.5)
save(fig, "2a_visa_auroc_heatmaps.png")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
series = list(visa_fp)
scol = [C_DINO, "#7fa9d9", C_WRN, GREY_BAR]
x = np.arange(len(pcbs))
w = 0.2
for k, (name, c) in enumerate(zip(series, scol)):
    axs[0].bar(x + (k - 1.5) * w, visa_rec[name], w, color=c, label=name)
    axs[1].bar(x + (k - 1.5) * w, 1 - np.array(visa_fp[name]), w, color=c, label=name)
for ax, t in zip(axs, ["(a) Recall at rule A3", "(b) Specificity at rule A3 (1 - false-alarm rate)"]):
    ax.set_xticks(x, pcbs)
    ax.set_ylim(0, 1.05)
    ax.set_title(t)
axs[0].set_ylabel("Rate")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=4, fontsize=8.5, bbox_to_anchor=(0.995, 0.995))
fig.suptitle("VisA PCBs: operating point of the 5-shot pass line", x=0.01, ha="left", fontsize=11.5)
save(fig, "2b_visa_operating_point.png")

# =====================================================================================
# 3. Custom board, days 0-15
# =====================================================================================
# Thesis v4 Table 4.7, Raspberry Pi 5, rule A3, defective = positive, 103 normal / 335 defective.
pi_rows = [  # name, TP, FN, FP, TN, AUROC
    ("DINOv3-S/16 (CPU fp32)", 335, 0, 16, 87, 0.983),
    ("EfficientNet-B4 (CPU int8)", 300, 35, 7, 96, 0.969),
    ("WRN50-2 l3 (Hailo-8 int8)", 295, 40, 21, 82, 0.917),
]
d15_rows = [  # Table 4.7, day 15 only, 35 normal / 76 defective
    ("DINOv3-S/16 (CPU fp32)", 76, 0, 6, 29, 0.987),
    ("EfficientNet-B4 (CPU int8)", 68, 8, 3, 32, 0.934),
    ("WRN50-2 l3 (Hailo-8 int8)", 67, 9, 9, 26, 0.912),
]
bcol = [C_DINO, C_EFF, C_WRN]
mnames = ["I-AUROC", "Accuracy", "Precision", "Recall", "Specificity", "F1-score"]


def board_table(rows):
    out = []
    for n, tp, fn, fp, tn, au in rows:
        acc, prec, rec, spec, f1 = metrics(tp, fn, fp, tn)
        out.append([n, tp, fn, fp, tn, au, acc, prec, rec, spec, f1])
    return pd.DataFrame(out, columns=["backbone", "TP", "FN", "FP", "TN"] + mnames)


tab_all, tab_15 = board_table(pi_rows), board_table(d15_rows)
tab_all.round(4).to_csv(CSV / "board_days0-15_metrics_pi.csv", index=False)
tab_15.round(4).to_csv(CSV / "board_day15_metrics_pi.csv", index=False)


def metric_bars(ax, tab, title, ylim=(0.6, 1.03)):
    x = np.arange(len(mnames))
    w = 0.26
    for k, (_, row) in enumerate(tab.iterrows()):
        bars = ax.bar(x + (k - 1) * w, row[mnames].astype(float), w, color=bcol[k], label=row.backbone)
        bar_labels(ax, bars, size=6.5, rot=90)
    ax.set_xticks(x, mnames)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Score")
    ax.set_title(title, pad=26)


fig, ax = plt.subplots(figsize=(10.5, 4.8))
metric_bars(ax, tab_all, "Custom board, days 0 to 15 total (103 normal, 335 defective), Raspberry Pi 5, rule A3", (0.6, 1.08))
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, ncol=3)
save(fig, "3a_board_days0-15_metrics.png")

fig, ax = plt.subplots(figsize=(10.5, 4.8))
metric_bars(ax, tab_15, "Custom board, unseen day 15 only (35 normal, 76 defective), pre-registered", (0.6, 1.08))
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, ncol=3)
save(fig, "3b_board_day15_metrics.png")

# confusion matrices, days 0-15
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (n, tp, fn, fp, tn, _), c in zip(axs, pi_rows, bcol):
    m = np.array([[tn, fp], [fn, tp]])
    ax.imshow(m, cmap="Blues", vmin=0, vmax=335)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                color="white" if v > 200 else TEXT)
    ax.set_xticks([0, 1], ["Pred. normal", "Pred. defective"])
    ax.set_yticks([0, 1], ["Normal", "Defective"])
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(n, fontsize=10, color=TEXT)
fig.suptitle("Confusion matrices, custom board days 0 to 15 (Raspberry Pi 5)", x=0.01, ha="left", fontsize=11.5)
save(fig, "3c_board_confusion_matrices.png")

# Thesis v4 Table 4.8, per day, fp32 reproduction with the deployed references
days = ["Day 0", "Day 1", "Day 3", "Day 7", "Day 15\n(unseen)"]
n_norm = np.array([12, 18, 20, 18, 35])
n_def = np.array([48, 62, 72, 77, 76])
fa = {"DINOv3-S/16": [0, 0, 7, 3, 6], "EfficientNet-B4": [0, 0, 0, 1, 1], "WRN50-2 l3": [0, 1, 8, 3, 8]}
caught = {"DINOv3-S/16": [48, 62, 72, 77, 76], "EfficientNet-B4": [46, 45, 57, 66, 68],
          "WRN50-2 l3": [48, 57, 62, 60, 67]}
rows = []
for b in fa:
    for i, dname in enumerate(days):
        tp, fp = caught[b][i], fa[b][i]
        fn, tn = n_def[i] - tp, n_norm[i] - fp
        acc, prec, rec, spec, f1 = metrics(tp, fn, fp, tn)
        rows.append([b, dname.replace("\n", " "), tp, fn, fp, tn, acc, prec, rec, spec, f1])
pd.DataFrame(rows, columns=["backbone", "day", "TP", "FN", "FP", "TN"] + mnames[1:]).round(4).to_csv(
    CSV / "board_per_day_fp32.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
x = np.arange(len(days))
for b, c in zip(fa, bcol):
    rec = np.array(caught[b]) / n_def
    spec = 1 - np.array(fa[b]) / n_norm
    tp, fp = np.array(caught[b]), np.array(fa[b])
    f1 = 2 * tp / (2 * tp + fp + (n_def - tp))
    axs[0].plot(x, rec, marker="o", ms=6, color=c, label=b)
    axs[1].plot(x, spec, marker="o", ms=6, color=c, label=b)
    axs[2].plot(x, f1, marker="o", ms=6, color=c, label=b)
for ax, t in zip(axs, ["(a) Recall", "(b) Specificity", "(c) F1-score"]):
    ax.set_xticks(x, days)
    ax.set_ylim(0.55, 1.03)
    ax.set_title(t)
axs[0].legend(loc="lower left", fontsize=8.5)
fig.suptitle("Custom board day by day (fp32 reproduction of the deployed detectors, rule A3)",
             x=0.01, ha="left", fontsize=11.5)
save(fig, "3d_board_per_day.png")

# Thesis v4 Table 4.9, defects caught by type, days 0-15, fp32 reproduction
types = ["Missing resistor\n(64)", "Missing IC\n(56)", "Reversed IC\n(77)", "Extra resistor\n(62)", "Hair\n(76)"]
n_type = np.array([64, 56, 77, 62, 76])
by_type = {"DINOv3-S/16": [64, 56, 77, 62, 76], "EfficientNet-B4": [64, 56, 61, 62, 39],
           "WRN50-2 l3": [64, 56, 72, 62, 40]}
pd.DataFrame(by_type, index=[t.split("\n")[0] for t in types]).assign(boards=n_type).to_csv(
    CSV / "board_recall_by_defect_type.csv")
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(types))
w = 0.26
for k, (b, c) in enumerate(zip(by_type, bcol)):
    bars = ax.bar(x + (k - 1) * w, np.array(by_type[b]) / n_type, w, color=c, label=b)
    bar_labels(ax, bars, fmt="{:.2f}", size=7)
ax.set_xticks(x, types)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Recall")
ax.set_title("Custom board, recall by defect type, days 0 to 15 (fp32 reproduction, rule A3)")
ax.legend(loc="lower left", fontsize=8.5, ncol=3)
save(fig, "3e_board_recall_by_defect_type.png")

# board_backbone_comparison.ipynb, RANKING table: 13 frozen backbones, 10 draws of 5 refs
bb13 = pd.DataFrame([
    ["DINOv3-S/16", "ViT, self-sup", 0.978, 0.074, 0.890, 1.000, 1.000, 0.946, 0.984, 0.980],
    ["EfficientNet-B4", "CNN, ImageNet", 0.943, 0.014, 0.637, 1.000, 0.994, 0.901, 0.958, 0.918],
    ["DINOv2-S/14 reg", "ViT, self-sup", 0.925, 0.002, 0.568, 0.983, 0.960, 0.850, 0.957, 0.932],
    ["DINOv2-S/14", "ViT, self-sup", 0.924, 0.027, 0.554, 0.997, 0.988, 0.848, 0.932, 0.926],
    ["WRN50-2 l3", "CNN, ImageNet", 0.899, 0.158, 0.710, 1.000, 0.976, 0.828, 0.893, 0.898],
    ["MobileNetV3-L", "CNN, ImageNet", 0.890, 0.084, 0.633, 0.995, 0.978, 0.781, 0.897, 0.904],
    ["ResNet-18 l3", "CNN, ImageNet", 0.889, 0.093, 0.666, 0.978, 0.954, 0.844, 0.874, 0.886],
    ["WRN50-2 l2+l3", "CNN, ImageNet", 0.887, 0.173, 0.802, 1.000, 0.982, 0.776, 0.880, 0.910],
    ["ResNet-50 l3", "CNN, ImageNet", 0.882, 0.160, 0.649, 1.000, 0.963, 0.811, 0.876, 0.878],
    ["DINOv3 ConvNeXt-T", "CNN, self-sup", 0.722, 0.178, 0.392, 0.852, 0.823, 0.618, 0.776, 0.670],
    ["ConvNeXt-T", "CNN, ImageNet", 0.711, 0.123, 0.350, 0.889, 0.814, 0.604, 0.729, 0.698],
    ["CLIP ViT-B/16", "ViT, image-text", 0.649, 0.079, 0.139, 0.735, 0.759, 0.530, 0.673, 0.633],
    ["ViT-S/16 (supervised)", "ViT, ImageNet-21k", 0.628, 0.176, 0.272, 0.714, 0.711, 0.526, 0.672, 0.605],
], columns=["backbone", "family", "AUROC_days1-15", "FP_rate", "recall",
            "AUROC_d0", "AUROC_d1", "AUROC_d3", "AUROC_d7", "AUROC_d15"])
bb13.to_csv(CSV / "board_13_backbones.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.1]})
d = bb13.iloc[::-1]
ccol = [C_DINO if n == "DINOv3-S/16" else C_EFF if n == "EfficientNet-B4" else C_WRN if n == "WRN50-2 l3"
        else GREY_BAR for n in d.backbone]
bars = axs[0].barh(d.backbone, d["AUROC_days1-15"], color=ccol, height=0.65)
for b, v in zip(bars, d["AUROC_days1-15"]):
    axs[0].text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
axs[0].set_xlim(0.55, 1.02)
axs[0].grid(axis="y", visible=False)
axs[0].set_xlabel("Image AUROC, days 1, 3, 7, 15 pooled (mean of 10 draws)")
axs[0].set_title("(a) Ranking of 13 frozen backbones")
heat(axs[1], bb13[["AUROC_d0", "AUROC_d1", "AUROC_d3", "AUROC_d7", "AUROC_d15"]].to_numpy(),
     list(bb13.backbone), ["Day 0", "Day 1", "Day 3", "Day 7", "Day 15"], 0.5, 1.0, fig=fig)
axs[1].set_title("(b) Image AUROC per day")
fig.suptitle("Custom board, backbone selection (5 references, deployed positional scoring)",
             x=0.01, ha="left", fontsize=11.5)
save(fig, "3f_board_13_backbones.png")

# Thesis v4 Table 4.6, published methods on days 0-15 (5 refs, rule A3, 103 normal / 335 defective)
sota = pd.DataFrame([
    ["This work, DINOv3-S/16", 16, 335, 0.983],
    ["This work, EfficientNet-B4", 2, 282, 0.969],
    ["This work, WRN50-2", 20, 294, 0.915],
    ["PA-PatchCore, border mask", 17, 290, 0.923],
    ["PA-PatchCore", 38, 297, 0.889],
    ["PatchCore 768 px", 69, 314, 0.621],
    ["AnomalyDINO", 47, 279, 0.660],
    ["STFPM (anomalib)", 79, 299, 0.474],
    ["PatchCore 768 px, registered", 43, 249, 0.760],
    ["WinCLIP+", 61, 216, 0.525],
    ["InCTRL", 56, 149, 0.442],
    ["PaDiM, registered", 5, 77, 0.685],
    ["Golden template", 23, 88, 0.635],
    ["SSIM autoencoder", 29, 60, 0.417],
    ["RegAD", 11, 24, 0.456],
    ["FastFlow (anomalib)", 0, 0, 0.443],
], columns=["method", "FP", "TP", "I-AUROC"])
sota["FN"] = 335 - sota.TP
sota["TN"] = 103 - sota.FP
sota["errors"] = sota.FP + sota.FN
m = sota.apply(lambda r: metrics(r.TP, r.FN, r.FP, r.TN), axis=1, result_type="expand")
sota[["Accuracy", "Precision", "Recall", "Specificity", "F1-score"]] = m
sota.round(4).to_csv(CSV / "board_sota_comparison.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
d = sota.iloc[::-1]
y = np.arange(len(d))
axs[0].barh(y, d.FP, color=ORANGE, height=0.65, label="False alarms")
axs[0].barh(y, d.FN, left=d.FP, color=C_DINO, height=0.65, label="Missed defects")
for yi, e in zip(y, d.errors):
    axs[0].text(e + 4, yi, str(e), va="center", fontsize=8)
axs[0].set_yticks(y, d.method)
axs[0].grid(axis="y", visible=False)
axs[0].set_xlabel("Errors out of 438 boards")
axs[0].set_title("(a) Errors = false alarms + missed defects")
axs[0].legend(loc="upper right")
heat(axs[1], sota[mnames].to_numpy(), list(sota.method), mnames, 0.0, 1.0, fig=fig)
axs[1].set_xticklabels(mnames, rotation=20, ha="right")
axs[1].set_title("(b) Metrics at rule A3")
fig.suptitle("Custom board, days 0 to 15: this work against published methods (5 references, fp32 on GPU)",
             x=0.01, ha="left", fontsize=11.5)
save(fig, "3g_board_vs_published_methods.png")

# =====================================================================================
# 4. WeMos D1 R32, round 4 (Thesis v4 Table 4.11): ref5a and ref5b banks
# =====================================================================================
cfg = ["WRN50 768, original", "DINOv3 768, original", "WRN50 2x2 tiles + presence",
       "DINOv3 768 + smoothing + presence"]
cols_w = ["Unseen normals OK", "R (0402)", "C (tantalum)", "222", "M7", "TR", "Foreign objects"]
den = np.array([25, 10, 10, 10, 10, 10, 10])
ref5a = np.array([[24, 0, 0, 0, 0, 0, 10], [21, 0, 4, 0, 10, 7, 7], [25, 10, 10, 10, 10, 10, 10],
                  [24, 10, 10, 10, 10, 10, 7]])
ref5b = np.array([[25, 0, 0, 0, 0, 0, 10], [22, 0, 3, 0, 10, 10, 7], [24, 10, 6, 10, 10, 10, 10],
                  [24, 10, 10, 10, 10, 10, 7]])
t_board = [1.7, 6.2, 3.8, 5.3]
w_rows = []
for i, c in enumerate(cfg):
    for bank, arr in (("ref5a", ref5a), ("ref5b", ref5b)):
        w_rows.append([c, bank] + list(arr[i]) + [t_board[i]])
pd.DataFrame(w_rows, columns=["configuration", "bank"] + [f"{c} (of {n})" for c, n in zip(cols_w, den)]
             + ["s/board"]).to_csv(CSV / "wemos_d1r32_round4.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [2.4, 1]})
rate = np.vstack([np.vstack([ref5a[i] / den, ref5b[i] / den]) for i in range(len(cfg))])
rlab = [f"{c}  [{b}]" for c in cfg for b in ("ref5a", "ref5b")]
im = axs[0].imshow(rate, cmap="Blues", vmin=0, vmax=1, aspect="auto")
raw = np.vstack([np.vstack([ref5a[i], ref5b[i]]) for i in range(len(cfg))])
for (i, j), v in np.ndenumerate(rate):
    axs[0].text(j, i, f"{raw[i, j]}/{den[j]}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 else TEXT)
axs[0].set_xticks(range(len(cols_w)), cols_w, rotation=15, ha="right")
axs[0].set_yticks(range(len(rlab)), rlab)
axs[0].grid(False)
axs[0].tick_params(length=0)
for s in axs[0].spines.values():
    s.set_visible(False)
for k in range(1, len(cfg)):
    axs[0].axhline(2 * k - 0.5, color="white", lw=3)
cb = fig.colorbar(im, ax=axs[0], fraction=0.03, pad=0.02)
cb.outline.set_visible(False)
cb.set_label("Rate")
axs[0].set_title("(a) Detected at own location / unseen normals accepted")
bars = axs[1].barh(cfg[::-1], t_board[::-1], color=[C_DINO, C_WRN, C_DINO, C_WRN], height=0.55)
for b, v in zip(bars, t_board[::-1]):
    axs[1].text(v + 0.1, b.get_y() + b.get_height() / 2, f"{v:.1f} s", va="center", fontsize=8.5)
axs[1].set_yticks([])
axs[1].grid(axis="y", visible=False)
axs[1].set_xlim(0, 7.2)
axs[1].set_xlabel("Seconds per board (Pi 5)")
axs[1].set_title("(b) Time per board, same row order")
fig.suptitle("WeMos D1 R32, pre-registered round 4 (10 photos per removed part, 25 unseen normal photos)",
             x=0.01, ha="left", fontsize=11.5)
save(fig, "4a_wemos_d1r32_round4.png")

print("done")
