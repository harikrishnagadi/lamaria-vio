#!/bin/bash
while ! grep -aq "SWEEP_DONE" ~/lamaria/sweep_r04.log; do sleep 60; done
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_04_medium
for v in "mems01:0.0002, 0.000017, 0.0003, 0.0000019" "mems02:0.0004, 0.000034, 0.0006, 0.0000038"; do
  name=${v%%:*}; noise=${v#*:}
  sed "s/  imu_noise: \[ 0.002, 0.00017, 0.003, 0.000019\]/  imu_noise: [ $noise]/" config/base_lamaria_mems.yaml > config/sweep_$name.yaml
  timeout 45m python main.py --dataset "$d/R_04_medium/aria/cam0/data" --config config/sweep_$name.yaml \
    --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 \
    --stamp_path "$d/camstamp_cam0.txt" --result_path ~/lamaria/sweep/$name.txt --no-viz > ~/lamaria/sweep/$name.log 2>&1
  echo "VARIANT_DONE $name rc=$?"
done
conda activate lamaria
for n in mems01 mems02 mems_s2_cam1 mems3x_s1_cam0; do
  f=~/lamaria/sweep/$n.txt; [ -s $f ] || continue
  LC_ALL=C awk "\$NF==0 {print \$1, \$2, \$3, \$4, \$5, \$6, \$7, \$8}" $f | sed "s/ \$//" > /tmp/sw_$n.tum
  se3=$(evo_ape tum /tmp/r04_gt.tum /tmp/sw_$n.tum -a --t_max_diff 0.05 2>/dev/null | grep -a rmse | awk "{print \$2}")
  sim3=$(evo_ape tum /tmp/r04_gt.tum /tmp/sw_$n.tum -as --t_max_diff 0.05 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "$n: SE3=$se3 Sim3=$sim3"
done
echo SWEEP2_DONE
