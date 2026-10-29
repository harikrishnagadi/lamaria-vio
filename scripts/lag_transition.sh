#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
# wait for the v3.1 full-smoother R_01 (ablation point)
while ! grep -q VIOISAM_DONE ~/lamaria/phase1/table2/R_01_easy_isam3.log 2>/dev/null; do sleep 120; done
conda activate lamaria
d=~/lamaria/data/training/R_01_easy
LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/R_01_easy_isam3.txt > /tmp/ab_est.tum
LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/ab_gt.tum
v=$(evo_ape tum /tmp/ab_gt.tum /tmp/ab_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
echo "ABLATION_ROW R_01_easy_v31full ${v:-FAIL}" >> ~/lamaria/maslam/isam4.results
tmux kill-session -t isam3 2>/dev/null
conda activate bakeoff
cd ~/lamaria/maslam
for seq in R_01_easy R_02_easy R_03_easy; do
  python vio_isam.py --seq $seq --lag 4 --subsample 1 --out ~/lamaria/phase1/table2/${seq}_isam4.txt > ~/lamaria/phase1/table2/${seq}_isam4.log 2>&1
  conda activate lamaria
  d=~/lamaria/data/training/$seq
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/${seq}_isam4.txt > /tmp/i4_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/i4_gt.tum
  v=$(evo_ape tum /tmp/i4_gt.tum /tmp/i4_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "ISAM4_ROW $seq ${v:-FAIL}" >> ~/lamaria/maslam/isam4.results
  conda activate bakeoff
done
echo ISAM4_DONE >> ~/lamaria/maslam/isam4.results
