#!/usr/bin/env python3
"""
01_download.py
Downloads the open-access TCGA-HNSC diagnostic H&E whole-slide image
(TCGA-F7-A50J-01Z-00-DX1.svs) from the NCI Genomic Data Commons (GDC) API.
No authentication or gated tokens are required.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def sha256_or_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    repo_he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Download public TCGA-HNSC WSI from GDC.")
    parser.add_argument("--config", default=str(repo_he_dir / "configs" / "data_config.json"))
    parser.add_argument("--out-dir", default=str(repo_he_dir / "data" / "raw"))
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["file_name"]

    if out_path.exists() and not args.force:
        size_mb = out_path.stat().st_size / 1e6
        print(f"[SKIP] Slide already exists: {out_path} ({size_mb:.1f} MB)")
        return

    url = cfg["source_url"]
    print(f"Downloading {cfg['slide_id']} from NCI GDC...")
    print(f"  URL: {url}")
    print(f"  Destination: {out_path}")

    t0 = time.time()
    tmp_path = out_path.with_suffix(".svs.part")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0 and block_num % 200 == 0:
            pct = min(100.0, 100.0 * downloaded / total_size)
            print(f"  Progress: {downloaded/1e6:6.1f} / {total_size/1e6:6.1f} MB ({pct:5.1f}%)", flush=True)

    urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
    tmp_path.rename(out_path)
    dt = time.time() - t0
    md5 = sha256_or_md5(out_path)
    print(f"[DONE] Downloaded {out_path.stat().st_size/1e6:.1f} MB in {dt:.1f}s (MD5: {md5})")


if __name__ == "__main__":
    main()
