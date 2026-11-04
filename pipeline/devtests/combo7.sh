#!/bin/bash
# combo7.sh: re-solve config decision on the widened dev gate (results/debate.md round 14): 4 Hz + E7 vs 4 Hz alone on R_01-R_07,
# gate = mean of per-walk relative ATE change >= 10% better, or 30 s scale noise >= 15% lower. Also 2 Hz base on R_01-R_03 for reference.
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
while pgrep -f 'neutral.sh|a_test.sh gxcons' > /dev/null; do sleep 60; done   # after the neutral and gx+E7 runs
for x in R_01_easy:r01 R_02_easy:r02 R_03_easy:r03; do OTAG=_base ./prof.sh ${x%%:*} ${x##*:} --jobs 4 & done; wait
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
for x in R_01_easy:k01 R_02_easy:k02 R_03_easy:k03; do OTAG=_4hz ./prof.sh ${x%%:*} ${x##*:} --jobs 4 & done; wait
for x in R_01_easy:k01 R_02_easy:k02 R_03_easy:k03 R_04_medium:k04 R_05_medium:k05 R_06_medium:k06 R_07_medium:k07; do
  OTAG=_4hzc ./prof.sh ${x%%:*} ${x##*:} --jobs 3 --consistent & done; wait
echo "walk 2Hz-base | 4Hz | 4Hz+E7"
for w in 01_easy 02_easy 03_easy 04_medium 05_medium 06_medium 07_medium; do n=${w%%_*}; s=R_$w
  b=off_r${n}_base.txt; [ -f $b ] || b=off_r${n}_gbafull.txt; [ $n = 04 ] && b=off_r04.txt
  echo "$(python noise.py $s base2 $b) | $(python noise.py $s 4hz off_k${n}_4hz.txt | cut -d' ' -f3-) | $(python noise.py $s 4hzc off_k${n}_4hzc.txt | cut -d' ' -f3-)"
done
