#!/bin/bash
# e7split.sh: 4 Hz WITHOUT E7 on R_10-R_13 and 5_11 (cached 4 Hz matches), to attribute R_10/R_13 regressions to 4 Hz vs E7 (results/debate.md)
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
cp_(){ cp $2 ~/paper/lamaria_runs/${1}_$3.txt; echo "$1 $3 CP $(bash ~/paper/lamaria_code/eval/score.sh $1 $3 2>&1 | grep -a 'CP Score' | sed 's/.*CP Score[^0-9]*//' | head -1)"; }
for x in R_10_hard:k10 R_11_5cp:q11 R_12_10cp:q12 R_13_15cp:q13 sequence_5_11:q511; do
  (OTAG=_4hz ./prof.sh ${x%%:*} ${x##*:} --jobs 2
   [[ ${x%%:*} == R_1[123]* || ${x%%:*} == sequence_* ]] && cp_ ${x%%:*} off_${x##*:}_4hz.txt cp4hz
   [[ ${x%%:*} == R_* ]] && python noise.py ${x%%:*} 4hz off_${x##*:}_4hz.txt) &
done; wait
