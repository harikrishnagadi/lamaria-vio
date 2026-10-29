#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
cd ~/lamaria/maslam
R=~/lamaria/maslam/isam3.results
rm -f $R
for seq in R_01_easy R_02_easy R_03_easy; do
  python vio_isam.py --seq $seq --out ~/lamaria/phase1/table2/${seq}_isam3.txt > ~/lamaria/phase1/table2/${seq}_isam3.log 2>&1
  conda activate lamaria
  d=~/lamaria/data/training/$seq
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/${seq}_isam3.txt > /tmp/i3_est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/i3_gt.tum
  v=$(evo_ape tum /tmp/i3_gt.tum /tmp/i3_est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "ISAM3_ROW $seq ${v:-FAIL}" >> $R
  conda activate bakeoff
done
echo ISAM3_DONE >> $R
