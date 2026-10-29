#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
cd ~/lamaria/maslam
python run_slam.py --seq R_11_5cp --kf_stride 5 --window 8 --max_kf 0 \
  --out ~/lamaria/phase1/R_11_maslam.txt > ~/lamaria/maslam/full_r11.out 2>&1
echo "SLAM_RC=$?" >> ~/lamaria/maslam/full_r11.out
# pGT ATE (works with keyframe trajectory)
conda activate lamaria
LC_ALL=C awk '{print $1,$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/R_11_maslam.txt > /tmp/ms_full.tum
LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/data/training/R_11_5cp/pgt.txt > /tmp/gt.tum
echo "=== FULL R_11 MapAnything-VI-SLAM vs pGT ===" >> ~/lamaria/maslam/full_r11.out
echo "SE3:" >> ~/lamaria/maslam/full_r11.out
evo_ape tum /tmp/gt.tum /tmp/ms_full.tum -a --t_max_diff 0.1 2>/dev/null | grep -aE "rmse|mean|max" >> ~/lamaria/maslam/full_r11.out
echo "Sim3:" >> ~/lamaria/maslam/full_r11.out
evo_ape tum /tmp/gt.tum /tmp/ms_full.tum -as --t_max_diff 0.1 2>/dev/null | grep -aE "rmse" >> ~/lamaria/maslam/full_r11.out
echo "FULL_DONE" >> ~/lamaria/maslam/full_r11.out
