#!/bin/bash
# Run MASt3R-Fusion (V+I, causal) on downloaded LaMAria training sequences
source ~/miniforge3/etc/profile.d/conda.sh
RESULTS=~/lamaria/results; mkdir -p $RESULTS
cd ~/lamaria/mast3r-fusion
for seq in "$@"; do
  d=~/lamaria/data/training/$seq
  [ -d "$d/$seq/aria" ] || [ -f "$d/$seq.zip" ] || { echo "SKIP $seq (no data)"; continue; }
  conda activate lamaria
  [ -f "$d/imu.txt" ] || python ~/lamaria/prepare_seq.py "$d" || { echo "PREP_FAIL $seq"; continue; }
  conda activate mast3r_fusion
  export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  echo "=== RUN $seq $(date) ==="
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout 6h python main.py \
    --dataset "$d/$seq/aria/cam0/data" \
    --config config/base_lamaria.yaml \
    --calib "$d/calib_cam0.yaml" \
    --imu_path "$d/imu.txt" \
    --imu_dt 0.0 \
    --stamp_path "$d/camstamp_cam0.txt" \
    --result_path "$RESULTS/${seq}_vi.txt" \
    --no-viz
  echo "=== DONE $seq rc=$? $(date) ==="
done
echo "BATCH_COMPLETE"
