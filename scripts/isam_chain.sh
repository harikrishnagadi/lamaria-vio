#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
cd ~/lamaria/maslam
while ! grep -q VIOISAM_DONE ~/lamaria/phase1/table2/R_01_easy_isam.log 2>/dev/null; do sleep 60; done
for seq in R_02_easy R_03_easy; do
  python vio_isam.py --seq $seq --out ~/lamaria/phase1/table2/${seq}_isam.txt > ~/lamaria/phase1/table2/${seq}_isam.log 2>&1
done
conda activate lamaria
R=~/lamaria/maslam/isam.results
for seq in R_01_easy R_02_easy R_03_easy; do
  d=~/lamaria/data/training/$seq
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/${seq}_isam.txt > /tmp/ic_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/ic_gt.tum
  v=$(evo_ape tum /tmp/ic_gt.tum /tmp/ic_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "ISAM_ROW $seq ${v:-FAIL}" >> $R
done
echo ISAM_DONE >> $R
