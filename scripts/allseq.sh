#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
R=~/lamaria/maslam/allseq.results
score_one() {
  seq=$1
  source ~/miniforge3/etc/profile.d/conda.sh
  conda activate bakeoff
  cd ~/lamaria/maslam
  python vio_isam.py --seq $seq --lag 4 --subsample 1 --out ~/lamaria/phase1/table2/${seq}_v4.txt > ~/lamaria/phase1/table2/${seq}_v4.log 2>&1
  conda activate lamaria
  d=~/lamaria/data/training/$seq
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' ~/lamaria/phase1/table2/${seq}_v4.txt > /tmp/av_${seq}.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/ag_${seq}.tum
  v=$(evo_ape tum /tmp/ag_${seq}.tum /tmp/av_${seq}.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk "{print \$2}")
  echo "V4_ROW $seq ${v:-FAIL}" >> ~/lamaria/maslam/allseq.results
}
export -f score_one
rm -f $R
printf "%s\n" R_04_medium R_05_medium R_06_medium R_07_medium R_08_hard R_09_hard R_10_hard R_11_5cp R_12_10cp R_13_15cp | xargs -P 4 -I{} bash -c "score_one {}"
echo ALLSEQ_DONE >> $R
