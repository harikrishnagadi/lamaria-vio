#!/bin/bash
# cpcheck.sh: direct official-CP check of the chosen re-solve config (4 Hz + E7) vs 2 Hz on the CP-scored training walks
# R_11-R_13 (+ 5_11/5_12 at 4 Hz + E7 against their 2 Hz finals 61.54 / 6.86); a check, not a gate (results/debate.md)
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
cp_(){ cp $2 ~/paper/lamaria_runs/${1}_$3.txt; echo "$1 $3 CP $(bash ~/paper/lamaria_code/eval/score.sh $1 $3 2>&1 | grep -a 'CP Score' | sed 's/.*CP Score[^0-9]*//' | head -1)"; }
for x in R_11_5cp:c11 R_12_10cp:c12 R_13_15cp:c13; do (OTAG=_2hz ./prof.sh ${x%%:*} ${x##*:} --jobs 3; cp_ ${x%%:*} off_${x##*:}_2hz.txt cp2hz) & done; wait
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
for x in R_11_5cp:q11 R_12_10cp:q12 R_13_15cp:q13 sequence_5_11:q511 sequence_5_12:q512; do (OTAG=_4hzc ./prof.sh ${x%%:*} ${x##*:} --jobs 3 --consistent; cp_ ${x%%:*} off_${x##*:}_4hzc.txt cp4hzc) & done; wait
