#!/bin/bash
set +u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_11_5cp
python main.py --dataset "$d/R_11_5cp/aria/cam0/data" --config config/sweep_mems03_s2_cam0.yaml --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 --stamp_path "$d/camstamp_cam0.txt" --result_path ~/lamaria/phase1/R_11_5cp.txt --no-viz
echo "R11_EXIT=$?"
