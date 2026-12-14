#!/usr/bin/env python3
"""
utils_he.py
Shared geometry, GeoJSON export, midpoint tile-grid partitioning, taxonomy harmonization,
and consistent visualization utilities for the H&E cell benchmark.
"""

import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly, Patch
from PIL import Image
from scipy.spatial import KDTree
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid


def to_colorRGB(r: int, g: int, b: int, a: int = 255) -> int:
    """Packs RGBA channels into a signed 32-bit integer compatible with QuPath GeoJSON."""
    val = (a << 24) | (r << 16) | (g << 8) | b
    if val >= 0x80000000:
        val -= 0x100000000
    return int(val)


# Consistent, high-contrast color palette across ALL methods & figures
CLASS_RGB = {
    # Unclassified / Segmentation-only
    "Nucleus": (0, 215, 255),
    "Unclassified": (255, 215, 0),

    # Harmonized / PanNuke 5-class taxonomy
    "Neoplastic": (0, 220, 70),                 # Vivid Emerald Green
    "Inflammatory": (0, 215, 255),              # Electric Cyan
    "Connective": (255, 140, 0),                # Vivid Orange
    "Dead": (60, 60, 60),                       # Charcoal
    "Non-Neoplastic Epithelial": (170, 255, 40),# Spring Lime

    # HistoPLUS 14-class granular taxonomy
    "Cancer cell": (0, 220, 70),                # Vivid Emerald Green
    "Epithelial": (170, 255, 40),               # Spring Lime
    "Lymphocytes": (0, 215, 255),               # Electric Cyan
    "Plasmocytes": (255, 0, 210),               # Hot Magenta
    "Macrophages": (255, 240, 0),               # Bright Lemon Yellow
    "Neutrophils": (185, 90, 15),               # Copper Bronze
    "Eosinophils": (165, 55, 255),              # Bright Violet
    "Fibroblasts": (255, 140, 0),               # Vivid Orange
    "Minor Stromal Cell": (255, 195, 110),      # Soft Peach
    "Endothelial Cell": (0, 255, 175),          # Bright Mint Aqua
    "Muscle Cell": (20, 95, 255),               # Royal Cobalt Blue
    "Red blood cell": (255, 20, 20),            # Crimson Red
    "Apoptotic Body": (60, 60, 60),             # Charcoal
    "Mitotic Figures": (255, 255, 255),         # Pure White

    # Additional harmonized group name
    "Erythrocyte (RBC)": (255, 20, 20),
}

# Maps method-specific labels onto a common 5-compartment coarse TME taxonomy for fair agreement checks
HARMONIZED_TAXONOMY = {
    "Neoplastic": "Tumor / Epithelial",
    "Non-Neoplastic Epithelial": "Tumor / Epithelial",
    "Cancer cell": "Tumor / Epithelial",
    "Epithelial": "Tumor / Epithelial",
    "Mitotic Figures": "Tumor / Epithelial",

    "Inflammatory": "Immune",
    "Lymphocytes": "Immune",
    "Plasmocytes": "Immune",
    "Macrophages": "Immune",
    "Neutrophils": "Immune",
    "Eosinophils": "Immune",

    "Connective": "Stromal / Vascular / Muscle",
    "Fibroblasts": "Stromal / Vascular / Muscle",
    "Minor Stromal Cell": "Stromal / Vascular / Muscle",
    "Endothelial Cell": "Stromal / Vascular / Muscle",
    "Muscle Cell": "Stromal / Vascular / Muscle",

    "Dead": "Dead / Apoptotic",
    "Apoptotic Body": "Dead / Apoptotic",

    "Red blood cell": "Red Blood Cell",
}

HARMONIZED_RGB = {
    "Tumor / Epithelial": (0, 220, 70),
    "Immune": (0, 215, 255),
    "Stromal / Vascular / Muscle": (255, 140, 0),
    "Dead / Apoptotic": (60, 60, 60),
    "Red Blood Cell": (255, 20, 20),
}


def compute_midpoint_tiles(width: int, height: int, tile_size: int, overlap: int):
    """
    Generates regular overlapping tiles paired with non-overlapping midpoint ownership bounds.
    Guarantees zero clipped/sliced nuclei along internal tile borders.
    """
    stride = tile_size - overlap

    def _axis(span):
        if span <= tile_size:
            return [0], [(0.0, float(span))]
        starts = list(range(0, span - tile_size + 1, stride))
        if starts[-1] + tile_size < span:
            last = max(0, span - tile_size)
            if last > starts[-1]:
                starts.append(last)
        owns = []
        for i, b in enumerate(starts):
            o0 = 0.0 if i == 0 else (b + (starts[i - 1] + tile_size)) / 2.0
            o1 = float(span) if i == len(starts) - 1 else (starts[i + 1] + (b + tile_size)) / 2.0
            owns.append((o0, o1))
        return starts, owns

    xs, x_owns = _axis(width)
    ys, y_owns = _axis(height)
    tiles = []
    for by, (oy0, oy1) in zip(ys, y_owns):
        for bx, (ox0, ox1) in zip(xs, x_owns):
            tiles.append({
                "bx": int(bx),
                "by": int(by),
                "own_x0": float(ox0),
                "own_y0": float(oy0),
                "own_x1": float(ox1),
                "own_y1": float(oy1),
            })
    return tiles


def clean_polygon_pts(pts, bx: float = 0.0, by: float = 0.0, min_area: float = 16.0):
    """Validates, repairs topology, filters micro-debris, and simplifies contours."""
    if len(pts) < 3:
        return None
    coords = [(float(bx + p[0]), float(by + p[1])) for p in pts]
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = make_valid(poly)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        elif hasattr(poly, "geoms"):
            polys = [g for g in poly.geoms if isinstance(g, Polygon)]
            poly = max(polys, key=lambda g: g.area) if polys else None
    if poly is None or not isinstance(poly, Polygon) or poly.area < min_area:
        return None
    poly_s = poly.simplify(0.35, preserve_topology=True)
    if poly_s.is_empty or poly_s.area < min_area or not isinstance(poly_s, Polygon):
        poly_s = poly
    ext = [[round(x, 1), round(y, 1)] for x, y in poly_s.exterior.coords]
    if len(ext) < 4:
        return None
    if ext[0] != ext[-1]:
        ext.append(ext[0])
    return ext, float(poly.area), float(poly.length)


def dedup_cells(records, radius: float = 6.0):
    """Removes rare residual near-boundary duplicates via spatial KDTree."""
    if len(records) <= 1:
        return records
    pts = np.array([[c["x"], c["y"]] for c in records])
    tree = KDTree(pts)
    pairs = tree.query_pairs(r=radius)
    if not pairs:
        return records
    to_rm = set()
    for i, j in pairs:
        if i in to_rm or j in to_rm:
            continue
        si = records[i]["area_px"] * max(records[i].get("confidence", 0.5), 0.1)
        sj = records[j]["area_px"] * max(records[j].get("confidence", 0.5), 0.1)
        if si >= sj:
            to_rm.add(j)
        else:
            to_rm.add(i)
    return [c for idx, c in enumerate(records) if idx not in to_rm]


def export_method_outputs(
    method_id: str,
    records: list,
    out_dir: Path,
    mpp: float = 0.2456,
    runtime_sec: float = 0.0,
    hardware_info: dict = None,
    config_used: dict = None,
    img_path: Path = None,
    zoom_regions: list = None,
):
    """Saves GeoJSON, per-cell CSV, summary telemetry JSON, and overlay PNGs."""
    out_dir = Path(out_dir)
    method_dir = out_dir / method_id
    method_dir.mkdir(parents=True, exist_ok=True)

    gj_path = method_dir / f"{method_id}_cells.geojson"
    csv_path = method_dir / f"{method_id}_cells.csv"
    bench_path = method_dir / f"{method_id}_benchmark.json"

    csv_rows = []
    class_counts = {}

    with open(gj_path, "w", encoding="utf-8") as fj:
        fj.write('{"type":"FeatureCollection","features":[')
        for cid, rec in enumerate(records):
            ctype = rec["cell_type"]
            class_counts[ctype] = class_counts.get(ctype, 0) + 1
            r, g, b = CLASS_RGB.get(ctype, (200, 200, 200))
            area_px = round(float(rec["area_px"]), 1)
            perim_px = max(float(rec["perim_px"]), 1.0)
            circ = round(min(1.0, (4.0 * math.pi * area_px) / (perim_px * perim_px)), 3)
            conf = round(float(rec.get("confidence", 1.0)), 4)
            cx = round(float(rec["x"]), 2)
            cy = round(float(rec["y"]), 2)

            feat = {
                "type": "Feature",
                "id": f"{method_id}_{cid:06d}",
                "geometry": {"type": "Polygon", "coordinates": [rec["contour"]]},
                "properties": {
                    "objectType": "detection",
                    "name": ctype,
                    "classification": {
                        "name": ctype,
                        "colorRGB": to_colorRGB(r, g, b),
                    },
                    "isLocked": False,
                    "measurements": {
                        "Area px^2": area_px,
                        "Area um^2": round(area_px * mpp * mpp, 2),
                        "Perimeter um": round(perim_px * mpp, 2),
                        "Circularity": circ,
                        "Confidence": conf,
                        "Centroid X px": cx,
                        "Centroid Y px": cy,
                    },
                },
            }
            if cid > 0:
                fj.write(",")
            fj.write(json.dumps(feat, separators=(",", ":")))

            csv_rows.append({
                "cell_id": cid,
                "x": cx,
                "y": cy,
                "cell_type": ctype,
                "harmonized_type": HARMONIZED_TAXONOMY.get(ctype, ctype),
                "confidence": conf,
                "area_px": area_px,
                "area_um2": round(area_px * mpp * mpp, 2),
                "perim_px": round(perim_px, 1),
                "circularity": circ,
            })
        fj.write("]}")

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    bench = {
        "method_id": method_id,
        "total_cells": len(records),
        "runtime_sec": round(float(runtime_sec), 2),
        "cells_per_sec": round(len(records) / max(runtime_sec, 1e-3), 1),
        "class_counts": dict(sorted(class_counts.items(), key=lambda x: -x[1])),
        "hardware": hardware_info or {"host": platform.node()},
        "config": config_used or {},
    }
    with open(bench_path, "w", encoding="utf-8") as fb:
        json.dump(bench, fb, indent=2)

    if img_path is not None and Path(img_path).exists():
        render_method_overlays(method_id, records, Path(img_path), method_dir, zoom_regions or [])

    print(f"[{method_id}] Exported {len(records):,} cells in {runtime_sec:.2f}s -> {method_dir}")
    return bench


def render_method_overlays(method_id: str, records: list, img_path: Path, method_dir: Path, zoom_regions: list):
    """Generates a full-crop thumbnail overlay and zoomed sub-region contour overlays."""
    img = np.array(Image.open(img_path).convert("RGB"))
    H, W = img.shape[:2]

    # 1. Full crop overview (downsampled scatter for readability at 1024x1024)
    scale = 1024.0 / max(W, H)
    thumb = np.array(Image.fromarray(img).resize((int(W * scale), int(H * scale)), Image.LANCZOS))
    fig, ax = plt.subplots(figsize=(9, 8.5), dpi=150)
    ax.imshow(thumb)
    by_cls = {}
    for rec in records:
        by_cls.setdefault(rec["cell_type"], []).append((rec["x"] * scale, rec["y"] * scale))
    for ctype, pts in sorted(by_cls.items(), key=lambda x: -len(x[1])):
        r, g, b = CLASS_RGB.get(ctype, (200, 200, 200))
        arr = np.array(pts)
        ax.scatter(arr[:, 0], arr[:, 1], s=2.2, color=(r/255, g/255, b/255), alpha=0.8,
                   edgecolors="none", label=f"{ctype} ({len(pts):,})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, markerscale=3.5, frameon=True)
    ax.set_title(f"{method_id} — Full 4096×4096 Crop Overview (n={len(records):,})", fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(method_dir / f"{method_id}_full_overlay.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Zoomed polygon contour overlays
    for z in zoom_regions:
        zx, zy, zw, zh = int(z["x"]), int(z["y"]), int(z["w"]), int(z["h"])
        fig, ax = plt.subplots(figsize=(7.5, 7), dpi=160)
        ax.imshow(img[zy:zy+zh, zx:zx+zw])
        present = {}
        count_z = 0
        for rec in records:
            if zx <= rec["x"] <= zx + zw and zy <= rec["y"] <= zy + zh:
                ct = rec["cell_type"]
                r, g, b = CLASS_RGB.get(ct, (200, 200, 200))
                col = (r / 255.0, g / 255.0, b / 255.0)
                pts = np.array(rec["contour"]) - [zx, zy]
                ax.add_patch(MplPoly(pts, closed=True, edgecolor=col, facecolor="none", linewidth=1.6))
                present[ct] = col
                count_z += 1
        handles = [Patch(edgecolor=col, facecolor="none", linewidth=2.2, label=k) for k, col in sorted(present.items())]
        if handles:
            ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, frameon=True)
        ax.set_title(f"{method_id} | {z['title']} (n={count_z})", fontsize=11, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        fig.savefig(method_dir / f"{method_id}_{z['name']}.png", bbox_inches="tight")
        plt.close(fig)


def get_hardware_info() -> dict:
    info = {"host": platform.node(), "cpu_count": os.cpu_count()}
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        else:
            info["device"] = "cpu"
    except Exception:
        info["device"] = "cpu"
    return info
