#!/bin/bash
# lctime.sh: 4 Hz + E7 + --lc_time (loop strides/min gap in time, results/debate.md) on R_13, R_11, R_12 (CP + ATE) and R_04-R_07 (ATE)
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
cp_(){ cp $2 ~/paper/lamaria_runs/${1}_$3.txt; echo "$1 $3 CP $(bash ~/paper/lamaria_code/eval/score.sh $1 $3 2>&1 | grep -a 'CP Score' | sed 's/.*CP Score[^0-9]*//' | head -1)"; }
for x in R_13_15cp:q13 R_11_5cp:q11 R_12_10cp:q12 R_04_medium:k04 R_05_medium:k05 R_06_medium:k06 R_07_medium:k07; do
  (OTAG=_4hzct ./prof.sh ${x%%:*} ${x##*:} --jobs 2 --consistent --lc_time
   [[ ${x%%:*} == R_1* ]] && cp_ ${x%%:*} off_${x##*:}_4hzct.txt cp4hzct
   python noise.py ${x%%:*} 4hzct off_${x##*:}_4hzct.txt) &
done; wait
