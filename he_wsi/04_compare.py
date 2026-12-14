#!/usr/bin/env python3
"""
04_compare.py
Quantifies inter-method detection overlap, polygon IoU, class distributions,
harmonized TME phenotypic agreement (Cohen's kappa), and cross-method confusion matrices.

Note: Because manual ground-truth labels are unavailable for this open TCGA crop,
all metrics are strictly framed as inter-method agreement and spatial overlap, not accuracy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from shapely.geometry import Polygon
from sklearn.metrics import cohen_kappa_score

from utils_he import HARMONIZED_TAXONOMY

METHODS = ["watershed", "cellpose", "hovernet", "phikon_probe", "histoplus"]
TYPED_METHODS = ["hovernet", "phikon_probe", "histoplus"]


def load_method(out_dir: Path, method_id: str):
    mdir = out_dir / method_id
    df = pd.read_csv(mdir / f"{method_id}_cells.csv")
    with open(mdir / f"{method_id}_benchmark.json", "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(mdir / f"{method_id}_cells.geojson", "r", encoding="utf-8") as f:
        gj = json.load(f)
    polys = [Polygon(feat["geometry"]["coordinates"][0]) for feat in gj["features"]]
    return df, bench, polys


def compute_pair_overlap(df_a, polys_a, df_b, polys_b, max_dist=12.0, iou_sample=1500):
    if df_a.empty or df_b.empty:
        return 0, 0.0, 0.0
    pts_a = df_a[["x", "y"]].values
    pts_b = df_b[["x", "y"]].values
    tree_b = KDTree(pts_b)
    dists, idxs = tree_b.query(pts_a)

    # Enforce 1-to-1 greedy nearest match within max_dist
    cand = [(float(d), int(ia), int(ib)) for ia, (d, ib) in enumerate(zip(dists, idxs)) if d <= max_dist]
    cand.sort()
    used_a, used_b, matched = set(), set(), []
    for d, ia, ib in cand:
        if ia not in used_a and ib not in used_b:
            used_a.add(ia)
            used_b.add(ib)
            matched.append((ia, ib))

    n_match = len(matched)
    union = len(df_a) + len(df_b) - n_match
    jaccard = n_match / max(union, 1)

    # Compute polygon IoU over a deterministic sample of matched pairs
    ious = []
    step = max(1, n_match // iou_sample)
    for ia, ib in matched[::step]:
        pa, pb = polys_a[ia], polys_b[ib]
        if pa.is_valid and pb.is_valid:
            inter = pa.intersection(pb).area
            uni = pa.area + pb.area - inter
            if uni > 0:
                ious.append(inter / uni)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return matched, jaccard, mean_iou


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare cell detection & classification across methods.")
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    parser.add_argument("--max-dist", type=float, default=12.0, help="Centroid match radius in pixels (~3 um)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    loaded = {}
    summary_rows = []

    for m in METHODS:
        csv_p = out_dir / m / f"{m}_cells.csv"
        if not csv_p.exists():
            print(f"[WARN] Skipping missing method: {m}")
            continue
        df, bench, polys = load_method(out_dir, m)
        loaded[m] = (df, bench, polys)
        harm_counts = df["harmonized_type"].value_counts().to_dict() if not df.empty else {}
        summary_rows.append({
            "method_id": m,
            "total_cells": len(df),
            "median_area_um2": round(float(df["area_um2"].median()), 2) if not df.empty else 0.0,
            "mean_conf": round(float(df["confidence"].mean()), 3) if not df.empty else 0.0,
            "runtime_sec": bench["runtime_sec"],
            "cells_per_sec": bench["cells_per_sec"],
            "device": bench["hardware"].get("gpu_name") or bench["hardware"].get("device", "unknown"),
            "tumor_epithelial": harm_counts.get("Tumor / Epithelial", 0),
            "immune": harm_counts.get("Immune", 0),
            "stromal_vascular_muscle": harm_counts.get("Stromal / Vascular / Muscle", 0),
            "dead_apoptotic": harm_counts.get("Dead / Apoptotic", 0),
            "red_blood_cell": harm_counts.get("Red Blood Cell", 0),
            "unclassified_nucleus": harm_counts.get("Nucleus", 0),
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "summary_table.csv", index=False)
    print("\n=== SUMMARY TABLE ===")
    print(sum_df.to_string(index=False))

    # Pairwise Detection Overlap & IoU
    avail = list(loaded.keys())
    det_rows = []
    for i, ma in enumerate(avail):
        df_a, _, pa = loaded[ma]
        for j, mb in enumerate(avail):
            if j < i:
                continue
            df_b, _, pb = loaded[mb]
            if ma == mb:
                det_rows.append({"method_a": ma, "method_b": mb, "matched_cells": len(df_a),
                                 "recall_a": 1.0, "recall_b": 1.0, "jaccard": 1.0, "mean_poly_iou": 1.0})
                continue
            matched, jaccard, mean_iou = compute_pair_overlap(df_a, pa, df_b, pb, max_dist=args.max_dist)
            nm = len(matched)
            det_rows.append({
                "method_a": ma,
                "method_b": mb,
                "matched_cells": nm,
                "recall_a": round(nm / max(len(df_a), 1), 4),
                "recall_b": round(nm / max(len(df_b), 1), 4),
                "jaccard": round(jaccard, 4),
                "mean_poly_iou": round(mean_iou, 4),
            })

            # Phenotypic Agreement if both methods predict cell types
            if ma in TYPED_METHODS and mb in TYPED_METHODS and nm > 0:
                idx_a = [x[0] for x in matched]
                idx_b = [x[1] for x in matched]
                ya_raw = df_a.iloc[idx_a]["cell_type"].values
                yb_raw = df_b.iloc[idx_b]["cell_type"].values
                ya_h = df_a.iloc[idx_a]["harmonized_type"].values
                yb_h = df_b.iloc[idx_b]["harmonized_type"].values

                # Cross-tabulation on raw classes
                ct_raw = pd.crosstab(pd.Series(ya_raw, name=ma), pd.Series(yb_raw, name=mb))
                ct_raw.to_csv(out_dir / f"crosstab_{ma}_vs_{mb}.csv")

                # Harmonized agreement (both all matched & excluding RBCs when one method is nuclear-only)
                pct_all = float(np.mean(ya_h == yb_h))
                kap_all = float(cohen_kappa_score(ya_h, yb_h))
                non_rbc_mask = (ya_h != "Red Blood Cell") & (yb_h != "Red Blood Cell")
                pct_nuc = float(np.mean(ya_h[non_rbc_mask] == yb_h[non_rbc_mask])) if non_rbc_mask.any() else 0.0
                kap_nuc = float(cohen_kappa_score(ya_h[non_rbc_mask], yb_h[non_rbc_mask])) if non_rbc_mask.any() else 0.0

                det_rows[-1]["harm_agree_all"] = round(pct_all, 4)
                det_rows[-1]["harm_kappa_all"] = round(kap_all, 4)
                det_rows[-1]["harm_agree_nucleated"] = round(pct_nuc, 4)
                det_rows[-1]["harm_kappa_nucleated"] = round(kap_nuc, 4)

    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(out_dir / "pairwise_agreement.csv", index=False)
    print("\n=== PAIRWISE DETECTION & PHENOTYPE AGREEMENT ===")
    print(det_df.to_string(index=False))


if __name__ == "__main__":
    main()
