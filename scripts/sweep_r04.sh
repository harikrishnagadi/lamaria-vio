#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_04_medium
mkdir -p ~/lamaria/sweep
run_variant() {
  name=$1; noise=$2; sub=$3; cam=$4
  cfg=config/sweep_$name.yaml
  sed "s/  imu_noise: \[ 0.002, 0.00017, 0.003, 0.000019\]/  imu_noise: [ $noise]/; s/  subsample: 2/  subsample: $sub/" config/base_lamaria_mems.yaml > $cfg
  timeout 45m python main.py --dataset "$d/R_04_medium/aria/$cam/data" --config $cfg \
    --calib "$d/calib_$cam.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 \
    --stamp_path "$d/camstamp_$cam.txt" --result_path ~/lamaria/sweep/$name.txt --no-viz > ~/lamaria/sweep/$name.log 2>&1
  echo "VARIANT_DONE $name rc=$?"
}
run_variant mems_s2_cam0    "0.002, 0.00017, 0.003, 0.000019" 2 cam0
run_variant mems3x_s2_cam0  "0.006, 0.00051, 0.009, 0.000057" 2 cam0
run_variant mems03_s2_cam0  "0.0007, 0.00006, 0.001, 0.000006" 2 cam0
run_variant mems_s1_cam0    "0.002, 0.00017, 0.003, 0.000019" 1 cam0
run_variant mems_s2_cam1    "0.002, 0.00017, 0.003, 0.000019" 2 cam1
run_variant mems3x_s1_cam0  "0.006, 0.00051, 0.009, 0.000057" 1 cam0
conda activate lamaria
echo "=== SWEEP RESULTS (R_04, ATE SE3 / Sim3 rmse) ==="
for f in ~/lamaria/sweep/*.txt; do
  n=$(basename $f .txt)
  LC_ALL=C awk "\$NF==0 {print \$1, \$2, \$3, \$4, \$5, \$6, \$7, \$8}" $f | sed "s/ \$//" > /tmp/sw_$n.tum
  se3=$(evo_ape tum /tmp/r04_gt.tum /tmp/sw_$n.tum -a --t_max_diff 0.05 2>/dev/null | grep -a rmse | awk "{print \$2}")
  sim3=$(evo_ape tum /tmp/r04_gt.tum /tmp/sw_$n.tum -as --t_max_diff 0.05 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "$n: SE3=$se3 Sim3=$sim3"
done
echo SWEEP_DONE
