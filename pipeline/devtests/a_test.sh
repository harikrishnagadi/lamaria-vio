#!/bin/bash
# a_test.sh <tag> [window_ba args]: option A on dev R_04-R_07 (offline, as the test run): ATE, 30 s scale/heading noise, median s per window
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; tag=$1; shift
W="R_04_medium:r04 R_05_medium:r05 R_06_medium:r06 R_07_medium:r07"
for x in $W; do OTAG=_$tag ./prof.sh ${x%%:*} ${x##*:} --jobs 4 "$@" & done; wait
for x in $W; do o=off_${x##*:}_$tag.txt
  echo "$(python noise.py ${x%%:*} $tag $o)  window $(grep -a '  times' $o.log | sed 's/.*total \([0-9.]*\) s.*/\1/' | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}') s median"
done
