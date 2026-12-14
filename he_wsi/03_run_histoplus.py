#!/usr/bin/env python3
"""
03_run_histoplus.py
Joint nuclear segmentation and 13/14-class TME cell phenotyping using
HistoPLUS (CellViT decoder + Bioptimus H0-mini foundation model backbone).

Note: Requires accepting the HuggingFace license for `owkin/histoplus` and
`bioptimus/H0-mini` and setting `HF_TOKEN` (or logged-in `~/.cache/huggingface/token`).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

# Allow using preinstalled package or local histoplus checkout if set
if os.environ.get("HISTOPLUS_REPO"):
    sys.path.insert(0, os.environ["HISTOPLUS_REPO"])
elif os.path.exists("/scratch/qpb3vt/celltype_fm/code/histoplus"):
    sys.path.insert(0, "/scratch/qpb3vt/celltype_fm/code/histoplus")

from histoplus.helpers.segmentor import CellViTSegmentor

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
    parser = argparse.ArgumentParser(description="Run HistoPLUS (CellViT + H0-mini) on H&E crop.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    args = parser.parse_args()

    # Load HF token if present in default HF location
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if not os.environ.get("HF_TOKEN") and tok_file.exists():
        tok = tok_file.read_text(encoding="utf-8").strip()
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    cfg = cfg_all["histoplus"]
    img_path = he_dir / cfg_all["crop_image"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    ps = cfg["patch_size"]
    segmentor = CellViTSegmentor.from_histoplus(
        mixed_precision=(device == "cuda"),
        mpp=0.25,
        inference_image_size=ps,
    )
    segmentor.model.to(device)

    tiles = compute_midpoint_tiles(W, H, ps, cfg["overlap"])
    bs = cfg["batch_size"]
    min_area = cfg_all["min_nucleus_area_px"]
    print(f"[histoplus] Processing {len(tiles)} tiles on {device} (batch_size={bs})...")

    raw_recs = []
    for i in range(0, len(tiles), bs):
        batch_meta = tiles[i:i + bs]
        batch_imgs = []
        valid_meta = []
        for t in batch_meta:
            bx, by = t["bx"], t["by"]
            crop = img.crop((bx, by, min(W, bx + ps), min(H, by + ps)))
            arr = np.asarray(crop)
            if arr.mean() > 246.0 and arr.std() < 8.0:
                continue
            if crop.size != (ps, ps):
                padded = Image.new("RGB", (ps, ps), (255, 255, 255))
                padded.paste(crop, (0, 0))
                crop = padded
            batch_imgs.append(segmentor.transform(crop))
            valid_meta.append(t)

        if not batch_imgs:
            continue

        batch_tensor = torch.stack(batch_imgs).to(device)
        with torch.inference_mode():
            outputs = segmentor.forward(batch_tensor)
            np_out = {
                "np": outputs["np"].cpu().numpy(),
                "tp": outputs["tp"].cpu().numpy(),
                "hv": outputs["hv"].cpu().numpy(),
            }
            tile_preds = segmentor.postprocessor.postprocess(np_out)

        for t, pred in zip(valid_meta, tile_preds):
            bx, by = t["bx"], t["by"]
            ox0, oy0, ox1, oy1 = t["own_x0"], t["own_y0"], t["own_x1"], t["own_y1"]
            for cnt, cent, ctype, prob in zip(pred.contours, pred.centroids, pred.cell_types, pred.cell_type_probabilities):
                gx = bx + float(cent[0])
                gy = by + float(cent[1])
                if not (ox0 <= gx < ox1 and oy0 <= gy < oy1):
                    continue
                cleaned = clean_polygon_pts(cnt, bx=bx, by=by, min_area=min_area)
                if cleaned is None:
                    continue
                ext, area_px, perim_px = cleaned
                raw_recs.append({
                    "x": gx,
                    "y": gy,
                    "cell_type": str(ctype),
                    "confidence": float(prob),
                    "area_px": area_px,
                    "perim_px": perim_px,
                    "contour": ext,
                })

    recs = dedup_cells(raw_recs, radius=6.0)
    elapsed = time.perf_counter() - t0
    hw = get_hardware_info()

    export_method_outputs(
        method_id="histoplus",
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
