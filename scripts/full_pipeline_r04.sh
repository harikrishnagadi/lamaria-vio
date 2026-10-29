#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd ~/lamaria/mast3r-fusion
d=~/lamaria/data/training/R_04_medium
timeout 40m python main.py --dataset "$d/R_04_medium/aria/cam0/data" --config config/base_lamaria_mems.yaml \
  --calib "$d/calib_cam0.yaml" --imu_path "$d/imu.txt" --imu_dt 0.0 \
  --stamp_path "$d/camstamp_cam0.txt" --result_path /tmp/r04_causal.txt --save_h5 --no-viz
mv data.h5 data_r04.h5; mv graph.pkl graph_r04.pkl
timeout 30m python main_loop.py --h5_file data_r04.h5 --config config/base_lamaria_mems.yaml --loop_output loop_r04.pkl
timeout 30m python main_global_optimization.py --graph_path graph_r04.pkl --loop_path loop_r04.pkl \
  --config config/base_lamaria_mems.yaml --calib_path "$d/calib_cam0.yaml" \
  --imu_path "$d/imu.txt" --imu_dt 0.0 --result_path /tmp/r04_post.txt
conda activate lamaria
for v in causal post; do
  LC_ALL=C awk "\$NF==0 || NF==8 {print \$1, \$2, \$3, \$4, \$5, \$6, \$7, \$8}" /tmp/r04_$v.txt | sed "s/ \$//" > /tmp/r04_$v.tum
  echo "=== $v SE3 ==="; evo_ape tum /tmp/r04_gt.tum /tmp/r04_$v.tum -a --t_max_diff 0.05 2>&1 | grep -aE "rmse|mean"
done
echo PIPELINE_DONE
