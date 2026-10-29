#!/bin/bash
e=$HOME/miniforge3/envs/mast3r_fusion
export PATH=$e/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export CONDA_PREFIX=$e CUDA_HOME=$e
# Full CUDA/cudnn lib path from pip nvidia packages + env lib
export LD_LIBRARY_PATH=$e/lib:$(echo $e/lib/python3.11/site-packages/nvidia/*/lib | tr ' ' ':')
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_11_5cp
timeout 200 python main.py --dataset "$d/R_11_5cp/aria/cam0/data" --config config/sweep_mems03_s2_cam0.yaml --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 --stamp_path "$d/camstamp_cam0.txt" --result_path /tmp/byp.txt --end_at 300 --no-viz > /tmp/byp_full.out 2>&1
echo "BYPASS_EXIT=$? traj=$(grep -ac . /tmp/byp.txt 2>/dev/null||echo 0)"
