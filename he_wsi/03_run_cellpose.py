#!/usr/bin/env python3
"""
03_run_cellpose.py
Generalist deep nuclear segmentation baseline using Cellpose-SAM (cpsam_v2).
Outputs QuPath GeoJSON polygons, calibrated cell-probability confidence,
and benchmark telemetry on the shared 4096x4096 H&E crop.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from cellpose import models

from utils_he import (
    clean_polygon_pts,
    compute_midpoint_tiles,
    dedup_cells,
    export_method_outputs,
    get_hardware_info,
)

Image.MAX_IMAGE_PIXELS = None


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run Cellpose-SAM nuclear segmentation baseline.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    cfg = cfg_all["cellpose"]
    img_path = he_dir / cfg_all["crop_image"]

    use_gpu = torch.cuda.is_available()
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    img_np = np.array(Image.open(img_path).convert("RGB"))
    H, W = img_np.shape[:2]

    model = models.CellposeModel(gpu=use_gpu)
    tiles = compute_midpoint_tiles(W, H, cfg["patch_size"], cfg["overlap"])
    print(f"[cellpose] Processing {len(tiles)} tiles on {'CUDA GPU' if use_gpu else 'CPU'} (batch_size={cfg['batch_size']})...")

    raw_recs = []
    ps = cfg["patch_size"]
    min_area = cfg_all["min_nucleus_area_px"]

    for idx, t in enumerate(tiles):
        bx, by = t["bx"], t["by"]
        tile_crop = img_np[by:min(H, by + ps), bx:min(W, bx + ps)]
        if tile_crop.mean() > 246.0 and tile_crop.std() < 8.0:
            continue

        masks, flows, _ = model.eval(
            tile_crop,
            diameter=cfg["diameter"],
            flow_threshold=cfg["flow_threshold"],
            cellprob_threshold=cfg["cellprob_threshold"],
            batch_size=cfg["batch_size"],
            bsize=cfg.get("bsize", 256),
        )
        n_inst = int(masks.max())
        if n_inst == 0:
            continue

        cellprob_map = flows[2] if len(flows) > 2 and flows[2] is not None else None
        ox0, oy0, ox1, oy1 = t["own_x0"], t["own_y0"], t["own_x1"], t["own_y1"]

        # Vectorized bounding boxes per instance using scipy/numpy slices
        from scipy.ndimage import find_objects
        slices = find_objects(masks)
        for mid, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            r0, r1 = slc[0].start, slc[0].stop
            c0, c1 = slc[1].start, slc[1].stop
            sub_m = (masks[r0:r1, c0:c1] == mid)
            area_raw = int(sub_m.sum())
            if area_raw < min_area:
                continue
            ys, xs = np.where(sub_m)
            cx_l = c0 + float(xs.mean())
            cy_l = r0 + float(ys.mean())
            gx, gy = bx + cx_l, by + cy_l
            if not (ox0 <= gx < ox1 and oy0 <= gy < oy1):
                continue

            cnts, _ = cv2.findContours(sub_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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

            if cellprob_map is not None:
                logits = float(cellprob_map[r0:r1, c0:c1][sub_m].mean())
                conf = float(1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0))))
            else:
                conf = 0.85

            raw_recs.append({
                "x": gx,
                "y": gy,
                "cell_type": "Nucleus",
                "confidence": conf,
                "area_px": area_px,
                "perim_px": perim_px,
                "contour": ext,
            })

    recs = dedup_cells(raw_recs, radius=6.0)
    elapsed = time.perf_counter() - t0
    hw = get_hardware_info()

    export_method_outputs(
        method_id="cellpose",
        records=recs,
        out_dir=Path(args.output_dir),
        mpp=cfg_all["mpp"],
        runtime_sec=elapsed,
        hardware_info=hw,
        config_used=cfg,
        img_path=img_path,
        zoom_regions=cfg_all["zoom_regions"],
    )


if __name__ == "__main__":
    main()
