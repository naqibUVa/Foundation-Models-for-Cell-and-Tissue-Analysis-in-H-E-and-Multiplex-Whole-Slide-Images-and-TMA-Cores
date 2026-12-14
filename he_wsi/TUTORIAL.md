# Step-by-Step Reproducibility Tutorial (`he_wsi/`)

This tutorial walks through reproducing the entire H&E cell detection and classification benchmark end-to-end—either on the default public TCGA-HNSC slide or on your own whole-slide image (`.svs`, `.ndpi`, `.tif`, `.ome.tif`).

---

## 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate patho_cell_fm
```

Or install into an existing Python 3.10+ environment:

```bash
pip install -r requirements.txt
```

### Model Weight Access Notes
- **Zero-Auth Public Weights (Run Out-of-the-Box):**
  - `watershed`: deterministic image processing (no weights).
  - `cellpose`: downloads public `cpsam_v2` weights automatically.
  - `hovernet`: downloads public `TIACentre/TIAToolbox_pretrained_weights` (`hovernet_fast-pannuke.pth`) automatically.
  - `phikon_probe`: downloads un-gated `owkin/phikon-v2` and public `RationAI/PanNuke` parquet folds automatically.
- **Hugging Face Access Acceptance Required (HistoPLUS):**
  - Visit [owkin/histoplus](https://huggingface.co/owkin/histoplus) and [bioptimus/H0-mini](https://huggingface.co/bioptimus/H0-mini) on Hugging Face, accept their terms, and authenticate:
    ```bash
    export HF_TOKEN=hf_your_token_here
    ```
- **Gated Models Not Included:** `MahmoodLab/UNI`, `MahmoodLab/CONCH`, and `paige-ai/Virchow` require separate gated authorization on Hugging Face and are omitted from the automated pipeline so every runnable baseline remains open and verifiable.

---

## 2. Step-by-Step Execution (Default TCGA-HNSC Slide)

Run from inside `he_wsi/`:

### Step 1 — Download Open-Access WSI
```bash
cd he_wsi
python 01_download.py
```
Downloads `TCGA-F7-A50J-01Z-00-DX1.D754F90E-8C16-4EFB-97A4-27591CBC250D.svs` (`390.6 MB`) from the NCI GDC Open-Access API to `data/raw/`.

### Step 2 — Extract `4096 × 4096` Level-0 ROI Crop
```bash
python 02_crop.py
```
Extracts `data/crop_tcga_hnsc_4096.png` (`40×`, `0.2456 µm/px`, coordinates `x0=8128, y0=24386`) and updates `data/crop_metadata.json` and preview PNGs.

### Step 3 — Run All 5 Cell Detection / Phenotyping Methods
Run sequentially on a single workstation GPU (or in parallel via `bash run_all_hpc.sh` on a SLURM GPU cluster):

```bash
python 03_run_watershed.py   # Classical Hematoxylin-OD + Watershed baseline (~3s CPU)
python 03_run_cellpose.py    # Cellpose-SAM cpsam_v2 nuclei segmentation (~32s GPU)
python 03_run_hovernet.py    # HoVer-Net PanNuke supervised 5-class model (~20s GPU)
python 03_run_phikon.py      # Phikon-v2 DINOv2 embeddings + PanNuke linear probe (~23s inference on GPU)
python 03_run_histoplus.py   # HistoPLUS CellViT + H0-mini 14-class model (~17s GPU)
```

> **Note:** On its first run, `03_run_phikon.py` downloads `RationAI/PanNuke` (`fold1`, `fold2`, `fold3`), fits the balanced `LogisticRegression` probe on `13,800` balanced PanNuke `fold1+2` nuclei, logs held-out `fold3` metrics to `configs/phikon_probe_metrics.json`, and caches `data/cache/phikon_pannuke_probe.pkl` (~5 minutes one-time setup, then ~23 seconds per crop).

### Step 4 — Compute Agreement Metrics & Figures
```bash
python 04_compare.py
python 05_figures.py
```
Outputs `outputs/summary_table.csv`, `outputs/pairwise_agreement.csv`, cross-tabulation matrices, and all figures in `figures/`.

---

## 3. Running on Your Own Whole-Slide Image or ROI

1. Place your cropped PNG/TIFF (`<= 10,000 × 10,000 px` at ~`40×` / `0.25 µm/px`) inside `he_wsi/data/`, **or** point `02_crop.py` at your `.svs`/`.ndpi` slide by editing `configs/data_config.json`:
   ```json
   {
     "file_name": "my_slide.svs",
     "mpp_x": 0.25,
     "mpp_y": 0.25,
     "crop_x0": 10000,
     "crop_y0": 15000,
     "crop_width": 4096,
     "crop_height": 4096
   }
   ```
2. Update `crop_image` and `mpp` inside `configs/methods_config.json`.
3. Note on **Magnification**: `HoVer-Net (PanNuke)` and `HistoPLUS` expect ~`40×` (`0.25 µm/px`). If your slide is `20×` (`0.50 µm/px`), pass `mpp=0.5` in `03_run_histoplus.py` (`CellViTSegmentor.from_histoplus(..., mpp=0.5)`).

---

## 4. Inspecting Outputs in QuPath (v0.5–v0.7+)

1. Open `he_wsi/data/crop_tcga_hnsc_4096.png` in QuPath (`Brightfield (H&E)`).
2. Drag and drop any method's GeoJSON onto the image canvas:
   - `he_wsi/outputs/histoplus/histoplus_cells.geojson`
   - `he_wsi/outputs/hovernet/hovernet_cells.geojson`
   - `he_wsi/outputs/phikon_probe/phikon_probe_cells.geojson`
   - `he_wsi/outputs/cellpose/cellpose_cells.geojson`
   - `he_wsi/outputs/watershed/watershed_cells.geojson`
3. Press **`D`** to toggle cell detections, **`F`** to toggle semi-transparent fill, or open **`Measure > Show detection measurements`** / **`Measure > Show measurement maps`** to visualize `Confidence`, `Area um^2`, or `Circularity`.
