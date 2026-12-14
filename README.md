# Foundation Models for Cell and Tissue Analysis in H&E and Multiplex Whole-Slide Images and TMA Cores

A self-contained, reproducible computational pathology benchmark comparing **classical nuclei segmentation**, **Cellpose-SAM**, **supervised PanNuke HoVer-Net**, **pathology foundation-model embeddings (`Phikon-v2` + PanNuke linear probe)**, and **HistoPLUS (`CellViT` + `Bioptimus H0-mini`)** on a representative 40× H&E whole-slide image (WSI) crop of oral tongue squamous cell carcinoma (`TCGA-HNSC`).

> [!NOTE]
> **Evaluation Framing (No Manual Ground Truth):** This benchmark evaluates models on an unlabeled open-access TCGA diagnostic WSI crop. Accordingly, all cross-model metrics quantify **inter-method detection agreement** (centroid Hungarian matching Jaccard, polygon IoU) and **class concordance** (harmonized accuracy and Cohen's $\kappa$), **not** ground-truth biological accuracy.

---

## Repository Structure

```text
.
├── README.md                  # Benchmark overview, methods, parameters, results, and analysis
├── LICENSE                    # MIT License (code & benchmark documentation; TCGA WSI follows GDC terms)
├── requirements.txt           # Pinned Python dependencies (exact HPC environment export)
├── environment.yml            # Conda/Mamba environment specification
├── .gitignore                 # Excludes raw WSIs, full-crop PNGs, weights, caches, and logs
├── he_wsi/                    # Module 1: H&E Whole-Slide Image cell detection & phenotyping
│   ├── configs/
│   │   ├── data_config.json           # Explicit slide ID, GDC URL, crop coordinates, MPP
│   │   ├── methods_config.json        # Complete inference & tiling parameters for all 5 methods
│   │   └── phikon_probe_metrics.json  # Held-out PanNuke fold 3 evaluation of the Phikon-v2 linear probe
│   ├── data/
│   │   ├── slide_thumb_preview.png    # Whole-slide thumbnail with crop bounding box
│   │   └── crop_preview.png           # Downsampled preview of the 4096 x 4096 px benchmark ROI
│   ├── outputs/                       # Per-method GeoJSON (QuPath), cell CSVs, overlays, & comparison tables
│   ├── figures/                       # Publication-ready multi-panel comparison figures
│   ├── 01_download.py                 # Downloads TCGA-HNSC SVS from NCI GDC Open-Access API
│   ├── 02_crop.py                     # Extracts 4096 x 4096 px region & generates preview thumbnails
│   ├── 03_run_watershed.py            # Baseline 1: Hematoxylin-OD Otsu + distance watershed
│   ├── 03_run_cellpose.py             # Baseline 2: Cellpose-SAM (cpsam_v2) nuclei segmentation
│   ├── 03_run_hovernet.py             # Baseline 3: HoVer-Net (TIAToolbox PanNuke weights)
│   ├── 03_run_phikon.py               # Foundation Model Probe: owkin/phikon-v2 + PanNuke LogReg probe
│   ├── 03_run_histoplus.py            # Highlighted Model: owkin/histoplus (CellViT + H0-mini)
│   ├── 04_compare.py                  # Spatial matching, IoU, harmonized kappa, & summary CSV generation
│   ├── 05_figures.py                  # Generates figures 1-4 from saved CSVs & GeoJSONs
│   ├── run_all_hpc.sh                 # Parallel multi-GPU SLURM launcher for UVA Rivanna/Afton HPC
│   └── TUTORIAL.md                    # Step-by-step guide to reproduce on any custom H&E slide
├── multiplex/                 # Module 2 (Roadmap): Multiplex IF/IMC cell phenotyping & spatial profiling
│   └── README.md
└── tma/                       # Module 3 (Roadmap): Tissue Microarray (TMA) de-arraying & core-level analysis
    └── README.md
```

---

## Data Source & Benchmark Region

All five methods were run on the exact same uncompressed `4096 × 4096 px` RGB PNG crop (`16.78 MP`, `1.006 × 1.006 mm` physical tissue area) extracted at native **40×** base magnification.

| Field | Value |
| :--- | :--- |
| **Dataset** | TCGA-HNSC (The Cancer Genome Atlas — Head and Neck Squamous Cell Carcinoma) |
| **Portal / API** | NCI Genomic Data Commons (GDC) Open-Access Tier |
| **Exact Source URL** | `https://api.gdc.cancer.gov/data/4a1d3e85-21a8-493f-bc5a-663e3299113c` |
| **GDC File UUID** | `4a1d3e85-21a8-493f-bc5a-663e3299113c` |
| **Case / Sample / Slide ID** | `TCGA-F7-A50J` / `TCGA-F7-A50J-01Z-00-DX1` |
| **Raw File Name** | `TCGA-F7-A50J-01Z-00-DX1.D754F90E-8C16-4EFB-97A4-27591CBC250D.svs` (`390.6 MB`, excluded via `.gitignore`) |
| **Primary Site / Histopathology** | Oral Tongue (`C02.9`), moderately differentiated keratinizing squamous cell carcinoma |
| **License** | TCGA / NCI GDC Open-Access Tier (permissive research use and derivatives with attribution) |
| **Download Date** | `2026-12-06` |
| **Full Slide Dimensions & Resolution** | `64,736 × 64,399 px`, `40×` objective power, `0.2456 µm/px` (`mpp_x = mpp_y = 0.2456`) |
| **Benchmark Crop Coordinates (Level 0)** | `x0 = 8128`, `y0 = 24386`, `width = 4096 px`, `height = 4096 px` |

| Whole-Slide Overview (`TCGA-F7-A50J-01Z-00-DX1`) | Selected `4096 × 4096 px` Benchmark Crop (`1.01 × 1.01 mm`) |
| :---: | :---: |
| ![WSI Thumbnail](he_wsi/data/slide_thumb_preview.png) | ![Crop Preview](he_wsi/data/crop_preview.png) |

Three `640 × 640 px` (`157 × 157 µm`) zoom regions were pre-registered in `he_wsi/configs/methods_config.json` to inspect diverse microenvironments side-by-side:
1. **`Zoom1_Tumor_Nest`** (`x=350, y=350`): Invasive squamous carcinoma nests with large, pale, pleomorphic nuclei and central keratinization.
2. **`Zoom2_Invasive_TIL_Front`** (`x=2050, y=1450`): Invasive tumor–stroma interface enriched with dense tumor-infiltrating lymphocytes (TILs) and plasmocytes.
3. **`Zoom3_Stroma_Vessels`** (`x=2550, y=2450`): Desmoplastic stroma containing elongated fibroblasts, endothelial-lined microvessels, and intravascular red blood cells.

---

## Models Benchmarked & Training Provenance

1. **Hematoxylin-OD Watershed (Classical Baseline)**
   - **Architecture & Method:** Deterministic color-deconvolution and mathematical morphology baseline (no learned weights). Converts RGB tiles to Hematoxylin-Eosin-DAB (HED) optical density space via Beer-Lambert stain deconvolution (`skimage.color.rgb2hed`), isolates the hematoxylin nuclear channel, applies Gaussian smoothing ($\sigma = 1.2$), per-tile Otsu thresholding, morphological hole filling, and Euclidean distance-transform local-maxima (`min_distance = 7 px`) watershed splitting ([van der Walt et al., 2014](https://doi.org/10.7717/peerj.453)).

2. **Cellpose-SAM (`cellpose==4.2.1.1`, `cpsam_v2`)**
   - **Training & Architecture:** Cellpose-SAM adapts a pretrained **Segment Anything Model (SAM)** Vision Transformer (ViT) image encoder (~305M of 312M total parameters; original SAM mask decoder removed) fine-tuned end-to-end on the Cellpose multi-domain cellular and nuclear segmentation dataset to predict horizontal/vertical spatial gradient flow fields and per-pixel cell probabilities, reconstructed into instances via gradient tracking ([Pachitariu & Stringer, *Nat. Methods*, 2021](https://doi.org/10.1038/s41592-020-01018-x); [Cellpose v4](https://github.com/MouseLand/cellpose)). Weights (`cpsam_v2`) are publicly built-in and detect nuclei only (single `Nucleus` class).

3. **HoVer-Net (`TIAToolbox 2.0.1`, `hovernet_fast-pannuke`)**
   - **Training & Architecture:** Supervised panoptic multi-branch CNN built on a pre-activated ResNet-50 encoder (ImageNet-initialized) feeding three decoder branches: **NP** (nuclear pixel binary segmentation), **HV** (horizontal and vertical distances from pixels to nuclear centers of mass to split touching nuclei), and **NC** (5-class nuclear classification). The PanNuke checkpoint (`TIACentre/TIAToolbox_pretrained_weights`, public Hugging Face) was trained at `40×` (`0.25 µm/px`) on **PanNuke** (~189,744–205,343 semi-automatically verified nuclei across 19 organ types and 5 classes: *Neoplastic*, *Inflammatory*, *Connective*, *Dead*, *Non-Neoplastic Epithelial*) ([Graham et al., *Med. Image Anal.*, 2019](https://doi.org/10.1016/j.media.2019.101563); [Gamper et al., *arXiv:2003.10778*](https://arxiv.org/abs/2003.10778); [Pocock et al., *Commun. Med.*, 2022](https://www.nature.com/articles/s43856-022-00186-5)).

4. **Phikon-v2 + PanNuke Linear Probe (`owkin/phikon-v2` + Logistic Regression)**
   - **Training & Architecture:** `owkin/phikon-v2` is a fully public (`gated=False`) **ViT-Large/16** (~307M parameters, 1024-dimensional `[CLS]` embedding) pretrained via **DINOv2** self-supervised learning (DINO image-level self-distillation, iBOT masked patch prediction, and KoLeo regularization) on **PANCAN-XL** (~456 million `224 × 224` tiles at `20×` extracted from >60,000 TCGA, CPTAC, and GTEx WSIs) ([Filiot et al., `owkin/phikon-v2`](https://huggingface.co/owkin/phikon-v2)). Because Phikon-v2 is a frozen patch encoder rather than an instance segmenter, here we couple **Cellpose-SAM** nuclear centroids with a **regularized multinomial logistic regression probe** (`C = 1.0`) trained purely on **public `RationAI/PanNuke` folds 1 + 2** (`n = 13,800` balanced `64 × 64 px` centered nuclear crops resized to `224 × 224 px`). On held-out **PanNuke fold 3** (`n = 5,000`), this frozen linear probe achieved **66.38% accuracy** and **0.6637 macro-F1** (`322.1 s` end-to-end training; see `he_wsi/configs/phikon_probe_metrics.json`).

5. **HistoPLUS (`histoplus==1.0.0`: `CellViT` + `Bioptimus H0-mini`)** *(Highlighted)*
   - **Training & Architecture:** HistoPLUS pairs a **CellViT** multi-task U-Net/HoVer panoptic decoder ([Hörst et al., *Med. Image Anal.*, 2024](https://doi.org/10.1016/j.media.2023.103143)) with the **Bioptimus `H0-mini`** (~86M-parameter ViT distilled from the 1.1B-parameter `H-Optimus-0` pathology foundation model trained via DINO/iBOT on >500,000 proprietary WSIs). The panoptic segmentation and fine-grained phenotyping heads were trained on **HistoTRAIN**—**108,722** expert-curated, active-learning annotated nuclei across **739 TCGA WSIs** spanning six cancer indications (`BLCA`, `COAD`, `LUAD`, `LUSC`, `MESO`, `PAAD`)—to segment and classify **14 tumor-microenvironment cell types** (`Cancer cell`, `Lymphocytes`, `Fibroblasts`, `Macrophages`, `Plasmocytes`, `Neutrophils`, `Eosinophils`, `Endothelial Cell`, `Epithelial`, `Red blood cell`, `Apoptotic Body`, `Mitotic Figures`, `Muscle Cell`, and `Minor Stromal Cell`) ([Kerdraon et al., *arXiv:2508.09926*, 2025](https://arxiv.org/abs/2508.09926); [`owkin/histoplus`](https://huggingface.co/owkin/histoplus)).

> [!IMPORTANT]
> **Model Weight Access & Gated Models:**
> - **Fully Public (zero token needed):** Watershed, Cellpose-SAM (`cpsam_v2`), HoVer-Net (`TIACentre/TIAToolbox_pretrained_weights`), and Phikon-v2 + PanNuke Probe (`owkin/phikon-v2` + `RationAI/PanNuke`).
> - **Free Gated Approval Required (`HF_TOKEN`):** `owkin/histoplus` and `bioptimus/H0-mini` require accepting free Hugging Face model terms before downloading weights.
> - **Skipped Gated Models:** `MahmoodLab/UNI`, `MahmoodLab/CONCH`, `paige-ai/Virchow`, `paige-ai/Virchow2`, `prov-gigapath/prov-gigapath`, and `zhihuanglab/CytoFormer` require per-repo gated approval and do not include standalone single-cell PanNuke/TME panoptic segmentation heads out of the box; they were therefore omitted cleanly rather than approximated.

---

## Inference & Preprocessing Parameters

All methods operated on the identical `4096 × 4096 px` image (`0.2456 µm/px`, minimum nucleus area filter `16 px²` ≈ `0.96 µm²`). Complete machine-readable settings are saved in [`he_wsi/configs/methods_config.json`](he_wsi/configs/methods_config.json).

| Method | Weights / Checkpoint | Target Mag. | Patch Size | Overlap / Stride | Thresholds & Filters | Stain Normalization | Batch / Precision |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Watershed** | None (classical) | `40×` (`0.2456 µm/px`) | `1024 px` | `160 px` / `864 px` | Otsu (HED H-channel), `sigma=1.2`, `min_peak_dist=7 px`, `area>=16 px²` | Beer-Lambert RGB2HED + per-tile Otsu | `batch=1`, 8 CPU workers |
| **Cellpose-SAM** | `cpsam_v2` (v4.2.1.1) | `40×` (`0.2456 µm/px`) | `1024 px` | `160 px` / `864 px` | `diameter=None` (auto), `flow_threshold=0.4`, `cellprob_threshold=0.0`, `bsize=256`, `area>=16 px²` | Per-tile 1–99 percentile norm | `batch=32`, FP32 (A6000) |
| **HoVer-Net** | `hovernet_fast-pannuke.pth` | `40×` (`0.25 µm/px` spec) | `256 px` (`164` out) | `92 px` / `164 px` | Default PanNuke NP/HV/NC postproc, `area>=16 px²` | None (`RGB [0,255]`, HoVer-Net spec) | `batch=64`, FP32 (A40), 12 postproc workers |
| **Phikon-v2 Probe** | `owkin/phikon-v2` + PanNuke LogReg | `40×` `64×64` ROI $\rightarrow$ `224×224` | `64×64 px` centered crop | `N/A` (Cellpose centroids) | Seg from `Cellpose-SAM`; LogReg `C=1.0`, `max_per_class=3000` | `AutoImageProcessor` ImageNet mean/std | `batch=256`, `FP16` (A6000) |
| **HistoPLUS** | `owkin/histoplus` + `bioptimus/H0-mini` | `40×` (`mpp=0.25` cfg) | `784 px` | `160 px` / `624 px` | `np_threshold=0.5`, `min_instance_pixels=10`, `area>=16 px²` | `H0-mini` transform (`cellvit_pp`) | `batch=16`, `FP16 AMP` (A40) |

---

## Quantitative Benchmark Summary

Executed on UVA Rivanna/Afton HPC across parallel GPU jobs (`he_wsi/run_all_hpc.sh`). Harmonized super-classes map both PanNuke's 5 classes and HistoPLUS's 13 observed classes into shared biological compartments (`Tumor/Epithelial`, `Immune`, `Stromal/Vascular`, `Dead/Apoptotic`, `Red Blood Cell`, or `Unclassified Nucleus`).

| Method | Total Cells | Median Area ($\mu m^2$) | Mean Conf. | Runtime (s) | Throughput (cells/s) | Hardware Used | Peak VRAM (GB) | Tumor / Epith. | Immune | Stromal / Vasc. | Dead / Apopt. | RBC | Unclass. |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Watershed** | 7,808 | 9.86 | 0.629 | **2.72** | **2,874.4** | CPU (8 workers) | 0.00 | 0 | 0 | 0 | 0 | 0 | 7,808 |
| **Cellpose-SAM** | 8,454 | 11.91 | 0.884 | 31.71 | 266.6 | NVIDIA RTX A6000 | 3.62 | 0 | 0 | 0 | 0 | 0 | 8,454 |
| **HoVer-Net (PanNuke)** | 9,406 | 12.97 | 0.864 | 20.14 | 467.1 | NVIDIA A40 | 14.64 | 1,610 | 4,622 | 2,385 | 789 | 0 | 0 |
| **Phikon-v2 + Probe** | 8,454 | 11.91 | 0.859 | 23.40 | 361.2 | NVIDIA RTX A6000 | 4.26 | 839 | 4,802 | 2,794 | 19 | 0 | 0 |
| **HistoPLUS (CellViT + H0-mini)** | 8,223 | 14.24 | **0.965** | 16.84 | 488.2 | NVIDIA A40 | 20.71 | 1,589 | 5,735 | 793 | 51 | 55 | 0 |

<details>
<summary><strong>Full Raw Class Breakdown Per Method</strong></summary>

- **Watershed (`7,808`):** `Nucleus`: 7,808
- **Cellpose-SAM (`8,454`):** `Nucleus`: 8,454
- **HoVer-Net (`9,406`):** `Inflammatory`: 4,622 · `Connective`: 2,385 · `Neoplastic`: 1,550 · `Dead`: 789 · `Non-Neoplastic Epithelial`: 60
- **Phikon-v2 Probe (`8,454`):** `Inflammatory`: 4,802 · `Connective`: 2,794 · `Neoplastic`: 576 · `Non-Neoplastic Epithelial`: 263 · `Dead`: 19
- **HistoPLUS (`8,223`):** `Lymphocytes`: 4,768 · `Cancer cell`: 1,557 · `Fibroblasts`: 737 · `Macrophages`: 572 · `Plasmocytes`: 235 · `Eosinophils`: 107 · `Red blood cell`: 55 · `Neutrophils`: 53 · `Apoptotic Body`: 51 · `Endothelial Cell`: 50 · `Epithelial`: 25 · `Mitotic Figures`: 7 · `Minor Stromal Cell`: 6

</details>

---

## Visual Highlight: HistoPLUS Fine-Grained TME Phenotyping

HistoPLUS simultaneously predicts nuclear instances and 13 distinct cell states across tumor parenchyma, immune infiltrate, desmoplastic stroma, and microvasculature on the `TCGA-F7-A50J` oral tongue squamous cell carcinoma crop (`488.2 cells/s`, `16.84 s` total on one A40 GPU):

![HistoPLUS Highlight](he_wsi/figures/fig4_histoplus_highlight.png)

---

## Side-by-Side Comparison Across Benchmark Regions

### 1. Identical Zoomed Microenvironments (All 5 Methods + Original H&E)

![Side-by-Side Zooms](he_wsi/figures/fig1_side_by_side_zooms.png)

### 2. Cell Counts, Runtime, and Throughput Scaling

![Counts and Runtime](he_wsi/figures/fig2_counts_and_runtime.png)

### 3. Spatial Segmentation Overlap & Harmonized Class Concordance

![Agreement Heatmaps](he_wsi/figures/fig3_agreement_heatmaps.png)

| Method Pair (`max_dist = 12 px`) | Matched Cells | Centroid Jaccard | Mean Polygon IoU | Harmonized Class Agreement | Harmonized Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cellpose-SAM vs HoVer-Net | 8,094 | **0.8288** | 0.7691 | *N/A* (nuclei-only vs 5-class) | *N/A* |
| Cellpose-SAM vs HistoPLUS | 7,493 | 0.8159 | 0.7795 | *N/A* (nuclei-only vs 13-class) | *N/A* |
| HoVer-Net vs HistoPLUS | 7,572 | 0.7529 | **0.7876** | **72.98%** | **0.5014** |
| HoVer-Net vs Phikon-v2 Probe | 8,093 | 0.8286 | 0.7689 | 63.82% | 0.3939 |
| Phikon-v2 Probe vs HistoPLUS | 7,493 | 0.8159 | 0.7795 | 65.98% | 0.3560 |
| Watershed vs Cellpose-SAM | 6,598 | 0.6827 | 0.7019 | *N/A* | *N/A* |
| Watershed vs HistoPLUS | 6,155 | 0.6232 | 0.7059 | *N/A* | *N/A* |

---

## Evidence-Based Failure Mode & Agreement Analysis

Without manual pathologist annotations on `TCGA-F7-A50J`, inspection of the matched cross-tabulations (`he_wsi/outputs/crosstab_*.csv`) and the `Zoom1`–`Zoom3` overlays reveals specific, concrete mechanisms behind each method's divergences:

1. **Why Classical Hematoxylin-OD Watershed Breaks on Crowded & Pale Nuclei**
   - In `Zoom1_Tumor_Nest` (large, open-chromatin squamous carcinoma nuclei with prominent nucleoli), Watershed fragments pale/chromatin-heterogeneous nuclei into multiple smaller peaks (`n = 110` vs Cellpose-SAM `n = 51` and HistoPLUS `n = 56`, reflected in the smallest overall median area `9.86 µm²`).
   - Conversely, in `Zoom2_Invasive_TIL_Front`, Watershed under-splits tightly touching dark lymphocyte clusters (`n = 409` vs Cellpose-SAM `n = 441` and HistoPLUS `n = 458`), yielding the lowest spatial Jaccard against deep segmenters (`0.623`–`0.683`).

2. **Why `HoVer-Net (PanNuke)` Over-Calls `Dead` and Confuses Squamous `Cancer cell` with `Connective`**
   - Total cell count (`9,406`) is `11%–14%` higher than Cellpose-SAM (`8,454`) and HistoPLUS (`8,223`), driven heavily by `789` `Dead` predictions (`8.4%` of all detections) versus `51` `Apoptotic Body` cells in HistoPLUS (`0.6%`) and `19` `Dead` cells in Phikon-v2 (`0.2%`). In `crosstab_hovernet_vs_histoplus.csv`, of those matched to HistoPLUS (`n = 504`), `437` fall inside HistoPLUS `Immune` classes (`275` `Lymphocytes`, `62` `Eosinophils`, `56` `Plasmocytes`, `23` `Macrophages`, `21` `Neutrophils`) and `41` inside `Tumor/Epithelial`, indicating dense chromatin-rich lymphocytes and fragments trigger PanNuke `Dead` over-calls.
   - More critically, among `1,361` matched HistoPLUS `Cancer cell` nuclei, HoVer-Net labels **`501` (`36.8%`) as `Connective`**. Visually in `Zoom1_Tumor_Nest`, elongated/spindle-like or pale keratinizing oral squamous tumor nuclei inside desmoplastic nests resemble stromal nuclei more than the glandular adenocarcinoma morphologies predominant in PanNuke.

3. **Why `Phikon-v2 + PanNuke Linear Probe` Suffers a Magnified Domain & Field-of-View Gap**
   - Although `Phikon-v2` is a strong patch foundation model, freezing it and classifying upsampled **`64 × 64 px` (`15.7 × 15.7 µm`) single-nucleus crops at `40×`** resized to `224 × 224` induces two compounding mismatches: `Phikon-v2` was pretrained on **`20×` (`~112 × 112 µm`) multi-cellular tissue context**, and a single linear probe on top of `fold1+2` of PanNuke inherits PanNuke's domain gap while losing wider stromal/epithelial architectural context.
   - As a result, `Phikon-v2 Probe` assigns only `576` cells to `Neoplastic` (versus `1,550` in HoVer-Net and `1,557` `Cancer cell` in HistoPLUS) and mislabels **`793` of `1,331` (`59.6%`)** matched HistoPLUS `Cancer cell` nuclei as `Connective` (`crosstab_phikon_probe_vs_histoplus.csv`).

4. **Why `HistoPLUS` Produces Cleaner Morphological Concordance — and Its Observed Trade-Offs**
   - In `Zoom1_Tumor_Nest`, HistoPLUS consistently keeps nearly all cohesive pale epithelial nest nuclei as `Cancer cell` while restricting `Fibroblasts` to the surrounding collagenous septa (`737` `Fibroblasts` total vs `2,385` `Connective` in HoVer-Net). It also separates cell lineages collapsed by 5-class schemes: `572` `Macrophages`, `235` `Plasmocytes`, `50` `Endothelial Cell` lining vessels in `Zoom3`, and `55` anucleate intravascular `Red blood cell` objects.
   - **Trade-offs observed:** (a) Peak GPU memory reached **`20.71 GB` VRAM** at `batch_size=16` (`784 × 784` CellViT + `H0-mini`), requiring `>=24 GB` GPUs unless batch size is lowered to `4–8`; (b) slightly larger segmented areas (`median 14.24 µm²` vs `11.91 µm²` for Cellpose-SAM); and (c) requires accepting two free gated Hugging Face licenses (`owkin/histoplus` and `bioptimus/H0-mini`), whereas Cellpose-SAM, HoVer-Net, and Phikon-v2 run without Hugging Face approval.

---

## Quick Start

```bash
# 1. Clone and create environment
git clone https://github.com/naqibUVa/Foundation-Models-for-Cell-and-Tissue-Analysis-in-H-E-and-Multiplex-Whole-Slide-Images-and-TMA-Cores.git
cd Foundation-Models-for-Cell-and-Tissue-Analysis-in-H-E-and-Multiplex-Whole-Slide-Images-and-TMA-Cores
conda env create -f environment.yml && conda activate celltype_fm_demo
cd he_wsi

# 2. Authenticate Hugging Face (only required for 03_run_histoplus.py after accepting owkin/histoplus & bioptimus/H0-mini)
export HF_TOKEN="hf_..."

# 3. Download TCGA-HNSC open-access WSI and extract exact 4096 x 4096 crop
python 01_download.py
python 02_crop.py

# 4. Run all 5 methods (or submit parallel GPUs on SLURM via ./run_all_hpc.sh)
python 03_run_watershed.py
python 03_run_cellpose.py
python 03_run_hovernet.py
python 03_run_phikon.py
python 03_run_histoplus.py

# 5. Compute agreement metrics and regenerate figures
python 04_compare.py
python 05_figures.py
```

For adapting this pipeline to your own `.svs`/`.ndpi`/`.tiff` slide, opening the exported GeoJSON overlays in **QuPath**, and submitting parallel multi-GPU array jobs on SLURM, see **[`he_wsi/TUTORIAL.md`](he_wsi/TUTORIAL.md)**.

---

## Limitations & License Notes

- **No Ground-Truth Validation on Target Slide:** TCGA-HNSC does not provide cell-level pathologist annotations for `TCGA-F7-A50J`; inter-method differences should be verified against expert review before biological claims.
- **Single-Region Scope:** Benchmarks reflect one `1.01 × 1.01 mm` oral tongue SCC ROI (`~8.2k–9.4k` cells); runtime and class mix will vary on hypocellular stroma, necrotic cores, or non-squamous histologies.
- **Licensing:** All scripts, configs, and original benchmark documentation in this repository are released under the **MIT License** ([`LICENSE`](LICENSE)). Underlying TCGA imaging data follows NCI GDC Open-Access terms, and pre-trained model weights retain their respective upstream licenses (`Cellpose BSD-3`, `TIAToolbox BSD-3`, `owkin/phikon-v2` & `owkin/histoplus` non-commercial/research terms, `bioptimus/H0-mini` CC-BY-NC-ND-4.0).

---

## Roadmap

1. **[`he_wsi/`](he_wsi/)** *(Complete)* — Multi-method H&E WSI cell detection, foundation-model probing, and HistoPLUS comparison.
2. **[`multiplex/`](multiplex/README.md)** *(Planned)* — CODEX / mIF nuclear + cytoplasmic segmentation (Cellpose/MESMER), marker-gating phenotype ground truth, and cross-modality label transfer back to matched H&E.
3. **[`tma/`](tma/README.md)** *(Planned)* — Automated TMA grid de-arraying, core QC/folding artifact filtering, and cohort-scale immune/stromal spatial scoring.

---

## Citations

- **HistoPLUS:** Kerdraon et al., *HistoPLUS: Cell-level panoptic segmentation and phenotyping in H&E pathology* (`arXiv:2508.09926`, 2025).
- **CellViT:** Hörst et al., *CellViT: Vision Transformers for precise cell segmentation and classification*, *Med. Image Anal.* 94:103143 (2024).
- **Phikon-v2:** Filiot et al., *Phikon-v2: A large and public feature extractor for biomarker prediction*, `huggingface.co/owkin/phikon-v2` (2024).
- **HoVer-Net:** Graham et al., *HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images*, *Med. Image Anal.* 58:101563 (2019).
- **PanNuke:** Gamper et al., *PanNuke Dataset Extension, Insights and Baselines*, `arXiv:2003.10778` (2020).
- **Cellpose:** Stringer et al., *Cellpose: a generalist algorithm for cellular segmentation*, *Nat. Methods* 18:100–106 (2021).
- **TCGA-HNSC:** The Cancer Genome Atlas Network, *Comprehensive genomic characterization of head and neck squamous cell carcinomas*, *Nature* 517:576–582 (2015).
