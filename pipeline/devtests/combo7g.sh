#!/bin/bash
# combo7g.sh: third candidate of the 7-walk re-solve test (results/debate.md): 4 Hz + --guided on R_01-R_07, after combo7.sh
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
while pgrep -f combo7.sh > /dev/null; do sleep 60; done
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
for x in R_01_easy:k01 R_02_easy:k02 R_03_easy:k03 R_04_medium:k04 R_05_medium:k05 R_06_medium:k06 R_07_medium:k07; do
  OTAG=_4hzg ./prof.sh ${x%%:*} ${x##*:} --jobs 3 --guided & done; wait
for w in 01_easy 02_easy 03_easy 04_medium 05_medium 06_medium 07_medium; do n=${w%%_*}; python noise.py R_$w 4hzg off_k${n}_4hzg.txt; done
