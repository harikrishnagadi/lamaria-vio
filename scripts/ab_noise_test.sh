#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_04_medium
for cfg in base_lamaria base_lamaria_mems; do
  timeout 30m python main.py --dataset "$d/R_04_medium/aria/cam0/data" --config config/$cfg.yaml \
    --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 \
    --stamp_path "$d/camstamp_cam0.txt" --result_path /tmp/r04_$cfg.txt --no-viz > /tmp/r04_$cfg.log 2>&1
  echo "$cfg rc=$? kf_lines=$(grep -ac \" 1\$\" /tmp/r04_$cfg.txt)"
done
conda activate lamaria
for cfg in base_lamaria base_lamaria_mems; do
  LC_ALL=C awk "\$NF==0 {print \$1, \$2, \$3, \$4, \$5, \$6, \$7, \$8}" /tmp/r04_$cfg.txt | sed "s/ \$//" > /tmp/r04_$cfg.tum
  echo "=== $cfg ==="
  evo_ape tum /tmp/r04_gt.tum /tmp/r04_$cfg.tum -a --t_max_diff 0.05 2>&1 | grep -aE "rmse|mean|max"
done
echo AB_TEST_DONE
