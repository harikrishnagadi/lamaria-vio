#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
cd ~/lamaria/maslam
R=~/lamaria/maslam/isam4b.results
rm -f $R
python vio_isam.py --seq R_02_easy --lag 4 --subsample 1 --out ~/lamaria/phase1/table2/R_02_easy_isam4.txt > ~/lamaria/phase1/table2/R_02_easy_isam4.log 2>&1 &
P1=$!
python vio_isam.py --seq R_02_easy --out ~/lamaria/phase1/table2/R_02_easy_isam3.txt > ~/lamaria/phase1/table2/R_02_easy_isam3.log 2>&1 &
P2=$!
python vio_isam.py --seq R_03_easy --out ~/lamaria/phase1/table2/R_03_easy_isam3.txt > ~/lamaria/phase1/table2/R_03_easy_isam3.log 2>&1 &
P3=$!
wait $P1 $P2 $P3
conda activate lamaria
score() {
  d=~/lamaria/data/training/$1
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $2 > /tmp/s4_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/s4_gt.tum
  evo_ape tum /tmp/s4_gt.tum /tmp/s4_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}"
}
echo "R_02_lag20 $(score R_02_easy ~/lamaria/phase1/table2/R_02_easy_isam4.txt)" >> $R
echo "R_02_full10 $(score R_02_easy ~/lamaria/phase1/table2/R_02_easy_isam3.txt)" >> $R
echo "R_03_full10 $(score R_03_easy ~/lamaria/phase1/table2/R_03_easy_isam3.txt)" >> $R
echo ROUND4B_DONE >> $R
