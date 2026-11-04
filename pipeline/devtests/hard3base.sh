#!/bin/bash
# hard3base.sh: today's-code 2 Hz baseline for R_08-R_10 (fair comparison for hard3.sh's 4 Hz + E7), after hard3.sh
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
while pgrep -f hard3.sh > /dev/null; do sleep 60; done
for x in R_08_hard:b08 R_09_hard:b09 R_10_hard:b10; do OTAG=_2hz ./prof.sh ${x%%:*} ${x##*:} --jobs 4 & done; wait
for x in R_08_hard:b08 R_09_hard:b09 R_10_hard:b10; do python noise.py ${x%%:*} 2hz off_${x##*:}_2hz.txt; done
