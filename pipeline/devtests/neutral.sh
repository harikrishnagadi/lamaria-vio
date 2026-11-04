#!/bin/bash
# neutral.sh: R_07 "lucky base" test (results/debate.md round 14): neutral perturbations of the base solve (window placement only,
# no added data) on R_06 (control) and R_07; R_07 neutral spread (max-min ATE incl. base .428) >= .06 m -> lucky base, <= .03 -> structural
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
for cfg in "ev7:--every 7" "ev9:--every 9" "sp232:--span 232"; do
  for x in R_06_medium:r06 R_07_medium:r07; do OTAG=_${cfg%%:*} ./prof.sh ${x%%:*} ${x##*:} --jobs 4 ${cfg#*:} & done
done; wait
for x in R_06_medium:r06 R_07_medium:r07; do for t in ev7 ev9 sp232; do python noise.py ${x%%:*} $t off_${x##*:}_$t.txt; done; done
