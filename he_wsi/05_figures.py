#!/usr/bin/env python3
"""
05_figures.py
Generates clean, publication-quality multi-method comparison figures in he_wsi/figures/:
1. fig1_side_by_side_zooms.png     — Raw H&E + 5 methods across 3 matched zoom regions
2. fig2_counts_and_runtime.png      — TME compartment counts & compute throughput
3. fig3_agreement_heatmaps.png      — Detection Jaccard & phenotypic cross-tabulations
4. fig4_histoplus_highlight.png     — Detailed HistoPLUS full-crop & 3-ROI showcase
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly, Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from utils_he import CLASS_RGB, HARMONIZED_RGB

Image.MAX_IMAGE_PIXELS = None

METHODS = ["watershed", "cellpose", "hovernet", "phikon_probe", "histoplus"]
TITLES = {
    "watershed": "Hematoxylin Watershed\n(Classical Nuclei Only)",
    "cellpose": "Cellpose-SAM (cpsam_v2)\n(Deep Nuclei Only)",
    "hovernet": "HoVer-Net (PanNuke)\n(5 Supervised Classes)",
    "phikon_probe": "Phikon-v2 + PanNuke Probe\n(ViT-L SSL + Linear Head)",
    "histoplus": "HistoPLUS (CellViT + H0-mini)\n(14 TME Classes, Joint)",
}


def load_gj(out_dir: Path, method_id: str):
    p = out_dir / method_id / f"{method_id}_cells.geojson"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)["features"]


def make_fig1_zooms(img_np, cfg_all, out_dir: Path, fig_dir: Path):
    zooms = cfg_all["zoom_regions"]
    avail = [m for m in METHODS if (out_dir / m / f"{m}_cells.geojson").exists()]
    gjs = {m: load_gj(out_dir, m) for m in avail}

    ncols = 1 + len(avail)
    nrows = len(zooms)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.8 * nrows), dpi=180)
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    short_labels = {
        "Zoom1_Tumor_Nest": "Zoom 1:\nInvasive Tumor Nest",
        "Zoom2_Invasive_TIL_Front": "Zoom 2:\nInvasive TIL Margin",
        "Zoom3_Stroma_Vessels": "Zoom 3:\nStroma & Microvessels",
    }
    legend_seen = {}

    for r_i, z in enumerate(zooms):
        zx, zy, zw, zh = int(z["x"]), int(z["y"]), int(z["w"]), int(z["h"])
        patch = img_np[zy:zy + zh, zx:zx + zw]

        ax0 = axes[r_i, 0]
        ax0.imshow(patch)
        if r_i == 0:
            ax0.set_title("Original H&E\n(40x, 0.2456 um/px)", fontsize=10, fontweight="bold")
        ax0.set_ylabel(short_labels.get(z["name"], z["title"]), fontsize=10, fontweight="bold", labelpad=8)
        ax0.set_xticks([]); ax0.set_yticks([])

        for c_i, m in enumerate(avail, start=1):
            ax = axes[r_i, c_i]
            ax.imshow(patch)
            cnt = 0
            for feat in gjs[m]:
                meas = feat["properties"]["measurements"]
                cx, cy = float(meas["Centroid X px"]), float(meas["Centroid Y px"])
                if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                    cname = feat["properties"]["classification"]["name"]
                    rgb = CLASS_RGB.get(cname, (200, 200, 200))
                    col = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
                    pts = np.array(feat["geometry"]["coordinates"][0]) - [zx, zy]
                    ax.add_patch(MplPoly(pts, closed=True, edgecolor=col, facecolor="none", linewidth=1.35))
                    legend_seen[cname] = col
                    cnt += 1
            if r_i == 0:
                ax.set_title(TITLES[m], fontsize=10, fontweight="bold")
            ax.text(0.02, 0.03, f"n={cnt}", transform=ax.transAxes, fontsize=8.5,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65))
            ax.set_xticks([]); ax.set_yticks([])

    fig.subplots_adjust(left=0.05, right=0.99, top=0.90, bottom=0.10, wspace=0.04, hspace=0.08)
    handles = [Patch(edgecolor=col, facecolor="none", linewidth=2.4, label=k) for k, col in sorted(legend_seen.items())]
    fig.legend(handles=handles, loc="lower center", ncol=min(7, len(handles)),
               fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Side-by-Side Comparison Across Three Histological Compartments (TCGA-F7-A50J)",
                 fontsize=13.5, fontweight="bold", y=0.97)
    fig.savefig(fig_dir / "fig1_side_by_side_zooms.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_counts_runtime(out_dir: Path, fig_dir: Path):
    sum_df = pd.read_csv(out_dir / "summary_table.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: Stacked bar chart of harmonized compartments
    comp_cols = [
        ("tumor_epithelial", "Tumor / Epithelial", (0/255, 220/255, 70/255)),
        ("immune", "Immune", (0/255, 215/255, 255/255)),
        ("stromal_vascular_muscle", "Stromal / Vascular / Muscle", (255/255, 140/255, 0/255)),
        ("dead_apoptotic", "Dead / Apoptotic", (75/255, 75/255, 75/255)),
        ("red_blood_cell", "Red Blood Cell", (255/255, 20/255, 20/255)),
        ("unclassified_nucleus", "Unclassified (Nuclei Only)", (148/255, 163/255, 184/255)),
    ]
    x = np.arange(len(sum_df))
    bottom = np.zeros(len(sum_df))
    for col, lbl, rgb in comp_cols:
        vals = sum_df[col].values
        if vals.sum() > 0:
            ax1.bar(x, vals, bottom=bottom, label=lbl, color=rgb, edgecolor="white", linewidth=0.5)
            bottom += vals
    for xi, tot in zip(x, sum_df["total_cells"].values):
        ax1.text(xi, tot + 250, f"{int(tot):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sum_df["method_id"], rotation=15, ha="right", fontsize=9.5)
    ax1.set_ylabel("Detected Cells in 4096×4096 Crop", fontsize=10, fontweight="bold")
    ax1.set_title("A. Total Detections & Harmonized TME Breakdown", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(sum_df["total_cells"].max() * 1.32, 1000))
    ax1.legend(fontsize=8, loc="upper left", ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Runtime & Throughput
    rts = sum_df["runtime_sec"].values
    tps = sum_df["cells_per_sec"].values
    bars = ax2.barh(x, rts, color="#2563eb", alpha=0.85)
    for yi, (rt, tp) in enumerate(zip(rts, tps)):
        ax2.text(rt + max(rts) * 0.02, yi, f"{rt:.1f}s ({tp:,.0f} cells/s)", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(x)
    ax2.set_yticklabels(sum_df["method_id"], fontsize=9.5)
    ax2.set_xlabel("Wall-Clock Runtime (seconds)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Crop Inference Runtime & Throughput (16.78 MP)", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, max(rts) * 1.38)
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_counts_and_runtime.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_agreement(out_dir: Path, fig_dir: Path):
    det_df = pd.read_csv(out_dir / "pairwise_agreement.csv")
    methods = sorted(set(det_df["method_a"]).union(det_df["method_b"]), key=lambda x: METHODS.index(x) if x in METHODS else 99)
    n = len(methods)
    jacc = np.eye(n)
    for _, row in det_df.iterrows():
        i, j = methods.index(row["method_a"]), methods.index(row["method_b"])
        jacc[i, j] = jacc[j, i] = row["jaccard"]

    # Check available cross-tabs
    ct_hv = out_dir / "crosstab_hovernet_vs_histoplus.csv"
    ct_ph = out_dir / "crosstab_phikon_probe_vs_histoplus.csv"

    fig, axes = plt.subplots(1, 3 if (ct_hv.exists() and ct_ph.exists()) else 1, figsize=(18, 5.5), dpi=160)
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    ax = axes[0]
    im = ax.imshow(jacc, vmin=0.3, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(n)); ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(n)); ax.set_yticklabels(methods, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{jacc[i,j]:.2f}", ha="center", va="center",
                    color="white" if jacc[i,j] > 0.7 else "black", fontsize=9, fontweight="bold")
    ax.set_title("A. Spatial Detection Overlap (Jaccard <=12 px)", fontsize=10.5, fontweight="bold")

    def _plot_ct(ax_t, path_csv, title_t):
        ct = pd.read_csv(path_csv, index_col=0)
        # Normalize columns (fraction of each HistoPLUS class assigned to each row class)
        ct_norm = ct.div(ct.sum(axis=0).replace(0, 1), axis=1)
        im2 = ax_t.imshow(ct_norm.values, vmin=0, vmax=1.0, cmap="Blues", aspect="auto")
        ax_t.set_xticks(range(ct_norm.shape[1]))
        ax_t.set_xticklabels(ct_norm.columns, rotation=40, ha="right", fontsize=8)
        ax_t.set_yticks(range(ct_norm.shape[0]))
        ax_t.set_yticklabels(ct_norm.index, fontsize=8.5)
        for i in range(ct_norm.shape[0]):
            for j in range(ct_norm.shape[1]):
                v = ct_norm.values[i, j]
                if v >= 0.05:
                    ax_t.text(j, i, f"{v:.2f}", ha="center", va="center",
                              color="white" if v > 0.55 else "black", fontsize=7.5)
        ax_t.set_title(title_t, fontsize=10.5, fontweight="bold")

    if len(axes) == 3:
        _plot_ct(axes[1], ct_hv, "B. HoVer-Net vs. HistoPLUS (Col-Norm Agreement)")
        _plot_ct(axes[2], ct_ph, "C. Phikon-v2 Probe vs. HistoPLUS (Col-Norm Agreement)")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_agreement_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_histoplus_highlight(img_np, cfg_all, out_dir: Path, fig_dir: Path):
    feats = load_gj(out_dir, "histoplus")
    zooms = cfg_all["zoom_regions"]
    H, W = img_np.shape[:2]

    fig = plt.figure(figsize=(15, 10), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    # Top row spanning full width: Thumb with zoom boxes + bar breakdown
    ax_top = fig.add_subplot(gs[0, :2])
    scale = 1024.0 / max(W, H)
    thumb = np.array(Image.fromarray(img_np).resize((int(W * scale), int(H * scale)), Image.LANCZOS))
    ax_top.imshow(thumb)
    by_cls = {}
    for feat in feats:
        ct = feat["properties"]["classification"]["name"]
        meas = feat["properties"]["measurements"]
        by_cls.setdefault(ct, []).append((meas["Centroid X px"] * scale, meas["Centroid Y px"] * scale))
    for ct, pts in sorted(by_cls.items(), key=lambda x: -len(x[1])):
        rgb = CLASS_RGB.get(ct, (200, 200, 200))
        arr = np.array(pts)
        ax_top.scatter(arr[:, 0], arr[:, 1], s=1.8, color=(rgb[0]/255, rgb[1]/255, rgb[2]/255), alpha=0.8, edgecolors="none")
    for idx, z in enumerate(zooms, start=1):
        rect = Rectangle((z["x"]*scale, z["y"]*scale), z["w"]*scale, z["h"]*scale,
                         fill=False, edgecolor="white", linewidth=2.2, linestyle="--")
        ax_top.add_patch(rect)
        ax_top.text(z["x"]*scale + 8, z["y"]*scale + 22, f"Zoom {idx}", color="white",
                    fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=1.5))
    ax_top.set_title(f"HistoPLUS Full-Crop Cell Atlas (TCGA-F7-A50J, n={len(feats):,} cells)", fontsize=12, fontweight="bold")
    ax_top.axis("off")

    ax_bar = fig.add_subplot(gs[0, 2])
    items = sorted(by_cls.items(), key=lambda x: len(x[1]))
    names = [k for k, _ in items]
    counts = [len(v) for _, v in items]
    cols = [(CLASS_RGB.get(k, (180,180,180))[0]/255, CLASS_RGB.get(k, (180,180,180))[1]/255, CLASS_RGB.get(k, (180,180,180))[2]/255) for k in names]
    ax_bar.barh(range(len(names)), counts, color=cols, edgecolor="black", linewidth=0.4)
    for i, c in enumerate(counts):
        ax_bar.text(c + max(counts)*0.02, i, f"{c:,}", va="center", fontsize=8.5, fontweight="bold")
    ax_bar.set_yticks(range(len(names))); ax_bar.set_yticklabels(names, fontsize=8.5)
    ax_bar.set_xlim(0, max(counts)*1.25)
    ax_bar.set_title("HistoPLUS 14-Class Counts", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)

    # Bottom row: 3 high-res contour zoom panels
    for idx, z in enumerate(zooms):
        ax_z = fig.add_subplot(gs[1, idx])
        zx, zy, zw, zh = int(z["x"]), int(z["y"]), int(z["w"]), int(z["h"])
        ax_z.imshow(img_np[zy:zy+zh, zx:zx+zw])
        cnt_z = 0
        for feat in feats:
            meas = feat["properties"]["measurements"]
            cx, cy = float(meas["Centroid X px"]), float(meas["Centroid Y px"])
            if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                ct = feat["properties"]["classification"]["name"]
                rgb = CLASS_RGB.get(ct, (200, 200, 200))
                pts = np.array(feat["geometry"]["coordinates"][0]) - [zx, zy]
                ax_z.add_patch(MplPoly(pts, closed=True, edgecolor=(rgb[0]/255, rgb[1]/255, rgb[2]/255),
                                       facecolor="none", linewidth=1.45))
                cnt_z += 1
        ax_z.set_title(f"{z['title']} (n={cnt_z})", fontsize=10, fontweight="bold")
        ax_z.axis("off")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_histoplus_highlight.png", bbox_inches="tight")
    plt.close(fig)


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate summary comparison figures.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    parser.add_argument("--fig-dir", default=str(he_dir / "figures"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    out_dir = Path(args.output_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    img_np = np.array(Image.open(he_dir / cfg_all["crop_image"]).convert("RGB"))
    make_fig1_zooms(img_np, cfg_all, out_dir, fig_dir)
    make_fig2_counts_runtime(out_dir, fig_dir)
    make_fig3_agreement(out_dir, fig_dir)
    make_fig4_histoplus_highlight(img_np, cfg_all, out_dir, fig_dir)
    print(f"Generated all 4 publication figures in {fig_dir}")


if __name__ == "__main__":
    main()
