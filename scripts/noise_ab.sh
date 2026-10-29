#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1/table2
R=~/lamaria/maslam/noise.results
score() {
  conda activate lamaria
  d=~/lamaria/data/training/R_11_5cp
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e12?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' "$1" > /tmp/fn_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/fn_gt.tum
  evo_ape tum /tmp/fn_gt.tum /tmp/fn_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'
}
# rescore frozen baseline (same protocol)
b=$(score $P/R_11_5cp_odo.txt)
echo "NOISE_ROW R_11_5cp frozen-default $b" >> $R
conda activate bakeoff
cd ~/lamaria/maslam
python run_slam.py --seq R_11_5cp --raw_metric --factory_noise --out $P/R_11_5cp_fnoise.txt > $P/R_11_5cp_fnoise.log 2>&1
f=$(score $P/R_11_5cp_fnoise.txt)
echo "NOISE_ROW R_11_5cp factory $f" >> $R
echo NOISE_DONE >> $R
