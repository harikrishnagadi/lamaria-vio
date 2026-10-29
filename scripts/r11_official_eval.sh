#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_11_5cp
for name in mems02 mems03_s2_cam0; do
  cfg=config/sweep_$name.yaml; [ -f $cfg ] || cfg=config/sweep_${name%.yaml}.yaml
  timeout 60m python main.py --dataset "$d/R_11_5cp/aria/cam0/data" --config $cfg \
    --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 \
    --stamp_path "$d/camstamp_cam0.txt" --result_path ~/lamaria/sweep/r11_$name.txt --no-viz > ~/lamaria/sweep/r11_$name.log 2>&1
  echo "R11_DONE $name rc=$?"
done
conda activate lamaria
cd ~/lamaria/repo
for name in mems02 mems03_s2_cam0; do
  # TUM with ns timestamps for official parser
  LC_ALL=C awk "\$NF==0 {printf \"%.0f %s %s %s %s %s %s %s\n\", \$1*1e9, \$2, \$3, \$4, \$5, \$6, \$7, \$8}" ~/lamaria/sweep/r11_$name.txt > /tmp/r11_$name.est
  out=~/lamaria/sweep/eval_r11_$name; mkdir -p $out
  python evaluate_wrt_control_points.py --estimate /tmp/r11_$name.est \
    --cp_json_file ~/lamaria/data/training/R_11_5cp/control_points.json \
    --device_calibration_json ~/lamaria/data/training/R_11_5cp/aria_calibration.json \
    --output_path $out --corresponding_sensor cam0 2>&1 | tail -5
  echo "=== $name official CP eval done ==="
  ls $out
done
echo R11_EVAL_DONE
