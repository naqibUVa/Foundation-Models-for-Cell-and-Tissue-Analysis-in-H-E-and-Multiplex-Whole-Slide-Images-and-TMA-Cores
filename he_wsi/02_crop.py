#!/usr/bin/env python3
"""
02_crop.py
Extracts a representative 4,096 x 4,096 px Level-0 (40x, 0.2456 um/px) region
from TCGA-F7-A50J-01Z-00-DX1.svs containing invasive squamous cell carcinoma
nests, dense tumor-infiltrating lymphocytes, desmoplastic stroma, and microvessels.

Outputs:
- data/crop_tcga_hnsc_4096.png (working full-res RGB crop; gitignored or kept local)
- data/crop_metadata.json (exact WSI coordinates, MPP, dimensions)
- data/slide_thumb_preview.png (committed small preview showing crop location on WSI)
- data/crop_preview.png (committed 1024x1024 preview of the selected crop)
"""

import argparse
import json
from pathlib import Path

import openslide
from PIL import Image, ImageDraw


def main():
    repo_he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Crop Level-0 ROI from TCGA-HNSC WSI.")
    parser.add_argument("--config", default=str(repo_he_dir / "configs" / "data_config.json"))
    parser.add_argument("--raw-dir", default=str(repo_he_dir / "data" / "raw"))
    parser.add_argument("--out-dir", default=str(repo_he_dir / "data"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    svs_path = Path(args.raw_dir) / cfg["file_name"]
    if not svs_path.exists():
        raise FileNotFoundError(f"Raw slide not found: {svs_path}. Run 01_download.py first.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slide = openslide.OpenSlide(str(svs_path))
    w_wsi, h_wsi = slide.dimensions
    mpp_x = float(slide.properties.get("openslide.mpp-x", cfg["mpp_x"]))
    mpp_y = float(slide.properties.get("openslide.mpp-y", cfg["mpp_y"]))
    app_mag = slide.properties.get("aperio.AppMag") or slide.properties.get("openslide.objective-power", "40")

    x0, y0 = int(cfg["crop_x0"]), int(cfg["crop_y0"])
    cw, ch = int(cfg["crop_width"]), int(cfg["crop_height"])

    print(f"Slide dimensions: {w_wsi} x {h_wsi} px | AppMag: {app_mag}x | MPP: ({mpp_x:.4f}, {mpp_y:.4f}) um/px")
    print(f"Extracting crop at (x0={x0}, y0={y0}), size=({cw} x {ch})...")

    crop_img = slide.read_region((x0, y0), 0, (cw, ch)).convert("RGB")
    crop_path = out_dir / "crop_tcga_hnsc_4096.png"
    crop_img.save(crop_path)
    print(f"Saved full-res crop -> {crop_path}")

    # Small committed previews (< 2 MB each)
    preview_img = crop_img.resize((1024, 1024), Image.LANCZOS)
    preview_img.save(out_dir / "crop_preview.png")

    thumb = slide.get_thumbnail((1200, 1200)).convert("RGB")
    tw, th = thumb.size
    draw = ImageDraw.Draw(thumb)
    rx0, ry0 = int(x0 / w_wsi * tw), int(y0 / h_wsi * th)
    rx1, ry1 = int((x0 + cw) / w_wsi * tw), int((y0 + ch) / h_wsi * th)
    draw.rectangle([rx0, ry0, rx1, ry1], outline=(220, 38, 38), width=4)
    thumb.save(out_dir / "slide_thumb_preview.png")

    meta = {
        **cfg,
        "wsi_width_px": w_wsi,
        "wsi_height_px": h_wsi,
        "measured_mpp_x": mpp_x,
        "measured_mpp_y": mpp_y,
        "objective_power": app_mag,
        "crop_area_mm2": round((cw * mpp_x / 1000.0) * (ch * mpp_y / 1000.0), 4),
        "crop_megapixels": round(cw * ch / 1e6, 2),
        "crop_file": str(crop_path.name),
    }
    with open(out_dir / "crop_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved previews and metadata -> {out_dir / 'crop_metadata.json'}")


if __name__ == "__main__":
    main()
