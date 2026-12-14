#!/usr/bin/env python3
"""
03_run_hovernet.py
Supervised nuclear instance segmentation and 5-class PanNuke phenotyping
using HoVer-Net (TIAToolbox pretrained 'hovernet_fast-pannuke').
Uses batched GPU forward inference + multi-core CPU watershed postprocessing.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor

from utils_he import (
    clean_polygon_pts,
    dedup_cells,
    export_method_outputs,
    get_hardware_info,
)

Image.MAX_IMAGE_PIXELS = None

PANNUKE_TYPE_MAP = {
    0: "Neoplastic",  # fallback if unlabeled
    1: "Neoplastic",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Non-Neoplastic Epithelial",
}

_WORKER_MODEL = None


def _init_worker():
    global _WORKER_MODEL
    from tiatoolbox.models.architecture.hovernet import HoVerNet
    _WORKER_MODEL = HoVerNet(num_types=6, mode="fast")


def _postproc_tile(task):
    np_map, hv_map, tp_map, bx, by, margin, W, H, min_area = task
    off_x = bx + margin
    off_y = by + margin
    out = _WORKER_MODEL.postproc([np_map, hv_map, tp_map], offset=(off_x, off_y))
    info = out[0]["info_dict"]
    cents = info.get("centroid", [])
    if len(cents) == 0:
        return []
    cnts = info["contour"] if "contour" in info else info["contours"]
    types = info["type"]
    probs = info["prob"]
    recs = []
    for cent, pts, t_id, prob in zip(cents, cnts, types, probs):
        cx, cy = float(cent[0]), float(cent[1])
        if not (0.0 <= cx < W and 0.0 <= cy < H):
            continue
        if pts is None or len(pts) < 3:
            continue
        cleaned = clean_polygon_pts(pts, bx=0.0, by=0.0, min_area=min_area)
        if cleaned is None:
            continue
        ext, area_px, perim_px = cleaned
        ctype = PANNUKE_TYPE_MAP.get(int(t_id), "Neoplastic")
        recs.append({
            "x": cx,
            "y": cy,
            "cell_type": ctype,
            "confidence": float(prob),
            "area_px": area_px,
            "perim_px": perim_px,
            "contour": ext,
        })
    return recs


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run HoVer-Net (PanNuke weights) on H&E crop.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    cfg = cfg_all["hovernet"]
    img_path = he_dir / cfg_all["crop_image"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    img_np = np.array(Image.open(img_path).convert("RGB"))
    H, W = img_np.shape[:2]

    seg = NucleusInstanceSegmentor(model="hovernet_fast-pannuke", batch_size=cfg["batch_size"], device=device, verbose=False)
    model = seg.model.to(device).eval()

    ps_in = cfg["patch_size"]        # 256
    ps_out = cfg["patch_output_size"] # 164
    margin = (ps_in - ps_out) // 2    # 46

    # Pad image cleanly so 164x164 output windows tile [0..W) x [0..H) without truncation
    pad_w = (ps_out - (W % ps_out)) % ps_out
    pad_h = (ps_out - (H % ps_out)) % ps_out
    padded = np.pad(img_np, ((margin, margin + pad_h), (margin, margin + pad_w), (0, 0)), mode="reflect")

    coords = []
    patches = []
    for out_y in range(0, H, ps_out):
        for out_x in range(0, W, ps_out):
            # In padded coords, output window starts at (out_x + margin, out_y + margin);
            # input patch starts at (out_x, out_y) in padded array -> corresponds to bx = out_x - margin in original coords
            patch = padded[out_y:out_y + ps_in, out_x:out_x + ps_in]
            if patch.shape[:2] != (ps_in, ps_in):
                continue
            patches.append(patch)
            coords.append((out_x - margin, out_y - margin))

    patches_arr = np.stack(patches, axis=0)
    bs = cfg["batch_size"]
    print(f"[hovernet] Running {len(patches_arr)} patches on {device} (batch_size={bs})...")

    raw_tasks = []
    min_area = cfg_all["min_nucleus_area_px"]
    for i in range(0, len(patches_arr), bs):
        batch = torch.from_numpy(patches_arr[i:i + bs])
        np_maps, hv_maps, tp_maps = model.infer_batch(model, batch, device=device)
        for j, (bx, by) in enumerate(coords[i:i + bs]):
            raw_tasks.append((np_maps[j], hv_maps[j], tp_maps[j], bx, by, margin, W, H, min_area))

    workers = cfg.get("postproc_workers", 12)
    print(f"[hovernet] Post-processing {len(raw_tasks)} tiles across {workers} CPU workers...")
    raw_recs = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for res in ex.map(_postproc_tile, raw_tasks, chunksize=8):
            raw_recs.extend(res)

    recs = dedup_cells(raw_recs, radius=5.0)
    elapsed = time.perf_counter() - t0
    hw = get_hardware_info()

    export_method_outputs(
        method_id="hovernet",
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
