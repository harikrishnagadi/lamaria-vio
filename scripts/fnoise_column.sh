#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1/table2
R=~/lamaria/maslam/fnoise.results
for s in R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium R_06_medium R_07_medium R_08_hard R_09_hard R_10_hard R_12_10cp R_13_15cp; do
  conda activate bakeoff
  cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --factory_noise --out $P/${s}_fnoise.txt > $P/${s}_fnoise.log 2>&1
  conda activate lamaria
  d=~/lamaria/data/training/$s
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $P/${s}_fnoise.txt > /tmp/fn2_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/fn2_gt.tum
  v=$(evo_ape tum /tmp/fn2_gt.tum /tmp/fn2_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  echo "FNOISE_ROW $s ${v:-FAIL}" >> $R
done
echo FNOISE_DONE >> $R
