#!/bin/bash
# hard3.sh: 4 Hz + E7 on the remaining training walks R_08-R_10 (device B), vs their uploaded Nov 1 finals (.447/.793/.799 Sim3 ATE)
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
for x in R_08_hard:k08 R_09_hard:k09 R_10_hard:k10; do OTAG=_4hzc ./prof.sh ${x%%:*} ${x##*:} --jobs 3 --consistent & done; wait
for x in R_08_hard:k08 R_09_hard:k09 R_10_hard:k10; do python noise.py ${x%%:*} 4hzc off_${x##*:}_4hzc.txt; done
