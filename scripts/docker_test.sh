#!/bin/bash
# Run R_11 inside CUDA 12.8 container, mounting conda env at identical path (env-bypass)
e=/home/hari/miniforge3/envs/mast3r_fusion
LDP=$e/lib:$(echo $e/lib/python3.11/site-packages/nvidia/*/lib | tr ' ' ':')
docker run --rm --gpus all \
  -v /home/hari/miniforge3:/home/hari/miniforge3 \
  -v /home/hari/lamaria:/home/hari/lamaria \
  -w /home/hari/lamaria/mast3r-fusion \
  -e PATH=$e/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e LD_LIBRARY_PATH=$LDP \
  -e CUDA_HOME=$e \
  -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  -e PYTHONUNBUFFERED=1 \
  nvidia/cuda:12.8.0-devel-ubuntu24.04 \
  bash -c 'd=/home/hari/lamaria/data/training/R_11_5cp; timeout 240 python main.py --dataset "$d/R_11_5cp/aria/cam0/data" --config config/sweep_mems03_s2_cam0.yaml --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 --stamp_path "$d/camstamp_cam0.txt" --result_path /home/hari/lamaria/phase1/R_11_docker.txt --end_at 400 --no-viz 2>&1 | tail -25; echo "INNER_EXIT=${PIPESTATUS[0]}"'
echo "DOCKER_EXIT=$? traj=$(grep -ac . /home/hari/lamaria/phase1/R_11_docker.txt 2>/dev/null||echo 0)"
