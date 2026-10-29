#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
cd ~/lamaria/mast3r-fusion
# Stash ONLY python edits; keep compiled CUDA kernels (.cu changes stay in built .so)
git stash push -- mast3r_fusion/global_opt.py mast3r_fusion/main.py mast3r_fusion/tracker.py mast3r_fusion/dataloader.py 2>&1 | tail -1
echo "--- py files reverted to pristine ---"
d=~/lamaria/data/training/R_11_5cp
timeout 200 python main.py --dataset "$d/R_11_5cp/aria/cam0/data" --config config/sweep_mems03_s2_cam0.yaml --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 --stamp_path "$d/camstamp_cam0.txt" --result_path /tmp/rev.txt --end_at 300 --no-viz > /tmp/rev_full.out 2>&1
echo "REVERT_EXIT=$? traj=$(grep -ac . /tmp/rev.txt 2>/dev/null||echo 0)"
git stash pop 2>&1 | tail -1
