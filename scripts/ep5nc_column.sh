#!/bin/bash
# Full ft column with ep5 + --no_conjugation (frame-migration rescue).
# Waits for wiseft to finish first.
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1/table2
R=~/lamaria/maslam/ep5nc.results
while [ ! -s ~/lamaria/maslam/wiseft.results ] && nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 120; done
sleep 30
for s in R_02_easy R_04_medium R_05_medium R_06_medium R_07_medium R_08_hard R_09_hard R_10_hard R_12_10cp R_13_15cp; do
  conda activate bakeoff
  cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --ckpt ~/lamaria/ft/ckpts/ep5.pt --no_conjugation --out $P/${s}_ep5nc.txt > $P/${s}_ep5nc.log 2>&1
  conda activate lamaria
  d=~/lamaria/data/training/$s
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e12?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $P/${s}_ep5nc.txt > /tmp/e5c_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/e5c_gt.tum
  v=$(evo_ape tum /tmp/e5c_gt.tum /tmp/e5c_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  echo "EP5NC_ROW $s ${v:-FAIL}" >> $R
done
echo EP5NC_DONE >> $R
