#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0"
cd ~/lamaria/mast3r-fusion
pip install --no-build-isolation -e . || { echo "FIX5_DONE rc=1"; exit 1; }
python -c "import numpy, gtsam, mast3r, mast3r_fusion, torch, cv2; print(\"ALL_IMPORTS_OK\")" || { echo "FIX5_DONE rc=1"; exit 1; }
echo "FIX5_DONE rc=0"
# Smoke run: R_01_easy (controlled, easy) — validates adapter + full pipeline
~/lamaria/run_lamaria_vi.sh R_01_easy
