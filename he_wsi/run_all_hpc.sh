#!/bin/bash
# Maximum-parallelism UVA HPC (Rivanna) runner for the H&E cell detection & phenotyping benchmark.
# Usage:
#   bash run_all_hpc.sh
# Runs:
#   1. Open TCGA-HNSC download + 4096x4096 crop
#   2. 3-GPU concurrent SLURM array (Cellpose+Watershed | HoVer-Net PanNuke | HistoPLUS)
#      plus Phikon-v2 PanNuke probe training & inference right after Cellpose completes
#   3. Spatial comparison metrics (04_compare.py) & publication figures (05_figures.py)

set -euo pipefail
REPO_HE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="${PY_BIN:-/scratch/qpb3vt/miniconda3/envs/ct_histoplus/bin/python}"
LOG_DIR="${REPO_HE_DIR}/logs"
mkdir -p "${LOG_DIR}"

echo "=== [1/4] Downloading open TCGA-HNSC slide & cropping 4096x4096 ROI ==="
${PY_BIN} "${REPO_HE_DIR}/01_download.py"
${PY_BIN} "${REPO_HE_DIR}/02_crop.py"

echo "=== [2/4] Launching 3 parallel GPU jobs via SLURM array ==="
cat > "${LOG_DIR}/run_parallel_methods.slurm" << EOF
#!/bin/bash
#SBATCH --job-name=he_fm_bench
#SBATCH --partition=gpu
#SBATCH --account=rohdelab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --array=0-2
#SBATCH --output=${LOG_DIR}/he_fm_bench_%A_%a.out

set -euo pipefail
if [ -f "\$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=\$(cat "\$HOME/.cache/huggingface/token")
    export HUGGING_FACE_HUB_TOKEN="\$HF_TOKEN"
fi

if [ "\${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    echo "[Task 0] Running Classical Watershed + Cellpose-SAM + Phikon-v2 Probe..."
    ${PY_BIN} "${REPO_HE_DIR}/03_run_watershed.py"
    ${PY_BIN} "${REPO_HE_DIR}/03_run_cellpose.py"
    ${PY_BIN} "${REPO_HE_DIR}/03_run_phikon.py"
elif [ "\${SLURM_ARRAY_TASK_ID}" -eq 1 ]; then
    echo "[Task 1] Running HoVer-Net (PanNuke)..."
    ${PY_BIN} "${REPO_HE_DIR}/03_run_hovernet.py"
elif [ "\${SLURM_ARRAY_TASK_ID}" -eq 2 ]; then
    echo "[Task 2] Running HistoPLUS (CellViT + H0-mini)..."
    ${PY_BIN} "${REPO_HE_DIR}/03_run_histoplus.py"
fi
EOF

sbatch --wait "${LOG_DIR}/run_parallel_methods.slurm"

echo "=== [3/4] Running cross-method spatial comparison (04_compare.py) ==="
${PY_BIN} "${REPO_HE_DIR}/04_compare.py"

echo "=== [4/4] Generating comparison & highlight figures (05_figures.py) ==="
${PY_BIN} "${REPO_HE_DIR}/05_figures.py"

echo "=== ALL BENCHMARK STAGES COMPLETE ==="
