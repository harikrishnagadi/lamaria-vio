#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
cd ~/lamaria/maslam
R=~/lamaria/maslam/lag8.results
rm -f $R
for seq in R_01_easy R_02_easy R_03_easy; do
  python vio_isam.py --seq $seq --lag 8 --subsample 1 --out ~/lamaria/phase1/table2/${seq}_lag8.txt > ~/lamaria/phase1/table2/${seq}_lag8.log 2>&1 &
done
wait
conda activate lamaria
for seq in R_01_easy R_02_easy R_03_easy; do
  d=~/lamaria/data/training/$seq
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/${seq}_lag8.txt > /tmp/l8_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/l8_gt.tum
  v=$(evo_ape tum /tmp/l8_gt.tum /tmp/l8_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "LAG8_ROW $seq ${v:-FAIL}" >> $R
done
echo LAG8_DONE >> $R
