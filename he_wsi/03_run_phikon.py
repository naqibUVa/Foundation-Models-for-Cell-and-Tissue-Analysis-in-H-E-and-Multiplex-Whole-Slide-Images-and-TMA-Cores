#!/usr/bin/env python3
"""
03_run_phikon.py
Foundation-model embedding + lightweight classifier pipeline:
1. Extracts 1024-dim [CLS] embeddings from owkin/phikon-v2 (ViT-L/16, DINOv2 on PANCAN-XL, public/un-gated).
2. Trains a balanced Logistic Regression linear probe on public RationAI/PanNuke (fold1 + fold2)
   and logs held-out fold3 evaluation metrics to configs/phikon_probe_metrics.json.
3. Classifies Cellpose-segmented nuclei on the TCGA-HNSC crop using 64x64 px contextual patches.
"""

import argparse
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

from utils_he import export_method_outputs, get_hardware_info

Image.MAX_IMAGE_PIXELS = None

PANNUKE_CATS = {
    0: "Neoplastic",
    1: "Inflammatory",
    2: "Connective",
    3: "Dead",
    4: "Non-Neoplastic Epithelial",
}


def extract_phikon_embeddings(patches_pil, processor, model, device, batch_size=256):
    feats = []
    model.eval()
    for i in range(0, len(patches_pil), batch_size):
        batch = patches_pil[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(pixel_values=pixel_values)
            else:
                out = model(pixel_values=pixel_values)
            cls_emb = out.last_hidden_state[:, 0, :].float()
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
        feats.append(cls_emb.cpu().numpy())
    return np.concatenate(feats, axis=0)


def sample_pannuke_nuclei(folds, max_per_class=3000, ctx_size=64, seed=42):
    rng = np.random.default_rng(seed)
    by_class = {k: [] for k in PANNUKE_CATS}

    for fold in folds:
        pq_path = hf_hub_download("RationAI/PanNuke", f"data/{fold}-00000-of-00001.parquet", repo_type="dataset")
        tbl = pq.read_table(pq_path)
        n_rows = tbl.num_rows
        order = rng.permutation(n_rows)
        imgs_col = tbl["image"]
        inst_col = tbl["instances"]
        cats_col = tbl["categories"]

        for r_idx in order:
            cats = cats_col[int(r_idx)].as_py()
            if not cats:
                continue
            # Check if we already saturated all classes
            if all(len(v) >= max_per_class for v in by_class.values()):
                break
            img_bytes = imgs_col[int(r_idx)].as_py()["bytes"]
            img_arr = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
            H, W = img_arr.shape[:2]
            insts = inst_col[int(r_idx)].as_py()
            half = ctx_size // 2

            for mask_obj, cid in zip(insts, cats):
                if cid not in by_class or len(by_class[cid]) >= max_per_class:
                    continue
                m_arr = np.array(Image.open(io.BytesIO(mask_obj["bytes"])).convert("L")) > 0
                ys, xs = np.where(m_arr)
                if len(ys) < 12:
                    continue
                cy, cx = int(round(ys.mean())), int(round(xs.mean()))
                x0 = max(0, min(W - ctx_size, cx - half))
                y0 = max(0, min(H - ctx_size, cy - half))
                patch = img_arr[y0:y0 + ctx_size, x0:x0 + ctx_size]
                by_class[cid].append((Image.fromarray(patch), cid))

    patches, labels = [], []
    for cid in sorted(by_class.keys()):
        for p, y in by_class[cid]:
            patches.append(p)
            labels.append(y)
    return patches, np.array(labels, dtype=np.int64)


def train_or_load_probe(probe_path: Path, metrics_path: Path, processor, model, device, cfg):
    if probe_path.exists():
        print(f"[phikon_probe] Loading cached linear probe: {probe_path}")
        with open(probe_path, "rb") as f:
            return pickle.load(f)

    t_train = time.perf_counter()
    print("[phikon_probe] Extracting balanced PanNuke fold1+fold2 nucleus contexts (public RationAI/PanNuke)...")
    tr_patches, tr_y = sample_pannuke_nuclei(["fold1", "fold2"], max_per_class=cfg["probe_max_per_class_train"], ctx_size=64, seed=42)
    print(f"[phikon_probe] Embedding {len(tr_patches)} training nuclei with Phikon-v2...")
    tr_X = extract_phikon_embeddings(tr_patches, processor, model, device, batch_size=cfg["batch_size"])

    scaler = StandardScaler()
    tr_Xs = scaler.fit_transform(tr_X)
    clf = LogisticRegression(C=cfg.get("probe_C", 1.0), max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(tr_Xs, tr_y)

    # Evaluate on held-out PanNuke fold3
    print("[phikon_probe] Evaluating probe on held-out RationAI/PanNuke fold3...")
    val_patches, val_y = sample_pannuke_nuclei(["fold3"], max_per_class=1000, ctx_size=64, seed=123)
    val_X = extract_phikon_embeddings(val_patches, processor, model, device, batch_size=cfg["batch_size"])
    val_pred = clf.predict(scaler.transform(val_X))

    metrics = {
        "dataset": "RationAI/PanNuke (public)",
        "train_folds": ["fold1", "fold2"],
        "eval_fold": "fold3",
        "n_train": int(len(tr_y)),
        "n_eval": int(len(val_y)),
        "train_time_sec": round(time.perf_counter() - t_train, 2),
        "fold3_accuracy": round(float(accuracy_score(val_y, val_pred)), 4),
        "fold3_balanced_accuracy": round(float(balanced_accuracy_score(val_y, val_pred)), 4),
        "fold3_macro_f1": round(float(f1_score(val_y, val_pred, average="macro")), 4),
        "classes": PANNUKE_CATS,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as fm:
        json.dump(metrics, fm, indent=2)
    print(f"[phikon_probe] Held-out PanNuke fold3 -> acc={metrics['fold3_accuracy']:.3f}, bal_acc={metrics['fold3_balanced_accuracy']:.3f}, macro_F1={metrics['fold3_macro_f1']:.3f}")

    probe_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"scaler": scaler, "clf": clf, "metrics": metrics}
    with open(probe_path, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def main():
    he_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run Phikon-v2 + PanNuke linear probe on Cellpose nuclei.")
    parser.add_argument("--config", default=str(he_dir / "configs" / "methods_config.json"))
    parser.add_argument("--output-dir", default=str(he_dir / "outputs"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    cfg = cfg_all["phikon_probe"]
    img_path = he_dir / cfg_all["crop_image"]
    out_dir = Path(args.output_dir)

    cp_gj = out_dir / "cellpose" / "cellpose_cells.geojson"
    if not cp_gj.exists():
        raise FileNotFoundError(f"Cellpose output required first: {cp_gj}. Run 03_run_cellpose.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained("owkin/phikon-v2").to(device)

    probe_path = he_dir / "data" / "cache" / "phikon_pannuke_probe.pkl"
    metrics_path = he_dir / "configs" / "phikon_probe_metrics.json"
    bundle = train_or_load_probe(probe_path, metrics_path, processor, model, device, cfg)

    # Time only inference on our TCGA crop (fair comparison with pretrained methods)
    t0 = time.perf_counter()
    img_np = np.array(Image.open(img_path).convert("RGB"))
    H, W = img_np.shape[:2]

    with open(cp_gj, "r", encoding="utf-8") as fg:
        feats = json.load(fg)["features"]

    ctx = 64
    half = ctx // 2
    patches_pil = []
    base_recs = []

    for feat in feats:
        meas = feat["properties"]["measurements"]
        cx, cy = float(meas["Centroid X px"]), float(meas["Centroid Y px"])
        ix, iy = int(round(cx)), int(round(cy))
        x0 = max(0, min(W - ctx, ix - half))
        y0 = max(0, min(H - ctx, iy - half))
        crop_p = img_np[y0:y0 + ctx, x0:x0 + ctx]
        patches_pil.append(Image.fromarray(crop_p))
        base_recs.append({
            "x": cx,
            "y": cy,
            "area_px": float(meas["Area px^2"]),
            "perim_px": float(meas["Perimeter um"]) / cfg_all["mpp"],
            "contour": feat["geometry"]["coordinates"][0],
        })

    print(f"[phikon_probe] Extracting Phikon-v2 embeddings for {len(patches_pil):,} Cellpose nuclei (batch_size={cfg['batch_size']})...")
    embs = extract_phikon_embeddings(patches_pil, processor, model, device, batch_size=cfg["batch_size"])
    probs = bundle["clf"].predict_proba(bundle["scaler"].transform(embs))
    pred_ids = bundle["clf"].classes_[np.argmax(probs, axis=1)]
    max_probs = np.max(probs, axis=1)

    recs = []
    for rec, cid, conf in zip(base_recs, pred_ids, max_probs):
        rec["cell_type"] = PANNUKE_CATS[int(cid)]
        rec["confidence"] = float(conf)
        recs.append(rec)

    elapsed = time.perf_counter() - t0
    hw = get_hardware_info()

    export_method_outputs(
        method_id="phikon_probe",
        records=recs,
        out_dir=out_dir,
        mpp=cfg_all["mpp"],
        runtime_sec=elapsed,
        hardware_info=hw,
        config_used=cfg,
        img_path=img_path,
        zoom_regions=cfg_all["zoom_regions"],
    )


if __name__ == "__main__":
    main()
