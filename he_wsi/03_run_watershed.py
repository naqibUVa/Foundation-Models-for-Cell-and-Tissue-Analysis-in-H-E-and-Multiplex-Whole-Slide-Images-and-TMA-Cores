#!/usr/bin/env python3
"""
03_run_watershed.py
Classical nuclei-only segmentation baseline:
Beer-Lambert RGB->Hematoxylin optical density deconvolution, Gaussian smoothing,
per-tile Otsu thresholding, Euclidean distance transform peaks, and seeded watershed.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import binary_opening, disk, remove_small_objects
from skimage.segmentation import watershed

from utils_he import (
    clean_polygon_pts,
    compute_midpoint_tiles,
    dedup_cells,
    export_method_outputs,
    get_hardware_info,
)

Image.MAX_IMAGE_PIXELS = None


def _process_tile(args):
    tile_rgb, tmeta, sigma, min_dist, min_area = args
    th, tw = tile_rgb.shape[:2]
    if tile_rgb.mean() > 245.0 and tile_rgb.std() < 8.0:
        return []

    hed = rgb2hed(tile_rgb)
    hema = hed[:, :, 0].astype(np.float32)
    # Self-verify polarity: dark nuclei must have higher signal than bright glass/cytoplasm
    lum = tile_rgb.mean(axis=2)
    if np.any(lum < 120) and np.any(lum > 210):
        if hema[lum < 120].mean() < hema[lum > 210].mean():
            hema = -hema

    smooth = ndi.gaussian_filter(hema, sigma=sigma)
    try:
        thresh = threshold_otsu(smooth)
    except Exception:
        return []

    mask = smooth > thresh
    mask = binary_opening(mask, disk(2))
    mask = ndi.binary_fill_holes(mask)
    mask = remove_small_objects(mask, min_size=int(min_area))
    if not mask.any():
        return []

    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=min_dist, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for idx, (ry, rx) in enumerate(coords, start=1):
        markers[ry, rx] = idx
    labels = watershed(-dist, markers, mask=mask)

    bx, by = tmeta["bx"], tmeta["by"]
    ox0, oy0, ox1, oy1 = tmeta["own_x0"], tmeta["own_y0"], tmeta["own_x1"], tmeta["own_y1"]
    recs = []
    for prop in regionprops(labels, intensity_image=smooth):
        cy_l, cx_l = prop.centroid
        gx, gy = bx + float(cx_l), by + float(cy_l)
        if not (ox0 <= gx < ox1 and oy0 <= gy < oy1):
            continue
        if prop.area < min_area or prop.area > 3500:
            continue
        r0, c0, r1, c1 = prop.bbox
        sub_m = (labels[r0:r1, c0:c1] == prop.label).astype(np.uint8)
        cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        pts = np.squeeze(cnt, axis=1)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        cleaned = clean_polygon_pts(pts, bx=bx + c0, by=by + r0, min_area=min_area)
        if cleaned is None:
            continue
        ext, area_px, perim_px = cleaned
        # Confidence proxy from normalized hematoxylin stain intensity
        conf = float(np.clip((prop.mean_intensity - thresh) / max(abs(thresh), 0.1) * 0.5 + 0.5, 0.5, 0.99))
        recs.append({
            "x": gx,
            "y": gy,
            "cell_type": "Nucleus",
            "confidence": conf,
            "area_px": area_px,
            "perim_px": perim_px,
            "contour": ext,
        })
    return recs


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run Classical Hematoxylin-OD Watershed baseline.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    cfg = cfg_all["watershed"]
    img_path = he_dir / cfg_all["crop_image"]

    t0 = time.perf_counter()
    img_np = np.array(Image.open(img_path).convert("RGB"))
    H, W = img_np.shape[:2]

    tiles = compute_midpoint_tiles(W, H, cfg["patch_size"], cfg["overlap"])
    tasks = []
    for t in tiles:
        bx, by = t["bx"], t["by"]
        ps = cfg["patch_size"]
        crop = img_np[by:min(H, by + ps), bx:min(W, bx + ps)]
        tasks.append((crop, t, cfg["gaussian_sigma"], cfg["min_peak_distance_px"], cfg_all["min_nucleus_area_px"]))

    workers = min(cfg.get("num_workers", 8), os.cpu_count() or 4)
    raw_recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_process_tile, tasks):
            raw_recs.extend(res)

    recs = dedup_cells(raw_recs, radius=6.0)
    elapsed = time.perf_counter() - t0
    hw = get_hardware_info()
    hw["device"] = f"cpu ({workers} workers)"

    export_method_outputs(
        method_id="watershed",
        records=recs,
        out_dir=Path(args.output_dir),
        mpp=cfg_all["mpp"],
        runtime_sec=elapsed,
        hardware_info=hw,
        config_used=cfg,
        img_path=img_path,
        zoom_regions=cfg_all["zoom_regions"],
    )


import os
if __name__ == "__main__":
    main()
