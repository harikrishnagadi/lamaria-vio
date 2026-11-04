#!/bin/bash
# a4hz.sh: option A part 2 (results/debate.md): 4 Hz keyframes (--kf_every 5), offsets doubled to keep the time reach; dev walks,
# R_06/R_07 first (stop if both are worse than base), then R_04/R_05. Reports ATE, 30 s noise, landmarks and views per landmark
# in the last window (factors minus IMU/odo/prior ~ observations), median s per window vs the 8 s real-time budget
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
export KF=5 OFFS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512"
rep(){ for x in "$@"; do o=off_${x##*:}_4hz.txt; L=$(grep -a '  times' $o.log | tail -1)
  k=$(echo "$L" | grep -o '[0-9]* kfs' | cut -d' ' -f1); m=$(echo "$L" | grep -o '[0-9]* lms' | cut -d' ' -f1); f=$(echo "$L" | grep -o '[0-9]* factors' | cut -d' ' -f1)
  echo "$(python noise.py ${x%%:*} 4hz $o)  last window $k kfs $m lm, ~$(python -c "print(round(($f - 2 * $k) / $m, 2))") views/lm  window $(grep -a '  times' $o.log | sed 's/.*total \([0-9.]*\) s.*/\1/' | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}') s median"; done; }
run(){ for x in "$@"; do OTAG=_4hz ./prof.sh ${x%%:*} ${x##*:} --jobs 4 & done; wait; rep "$@"; }
run R_06_medium:k06 R_07_medium:k07
a6=$(python noise.py R_06_medium 4hz off_k06_4hz.txt | awk '{print $4}'); a7=$(python noise.py R_07_medium 4hz off_k07_4hz.txt | awk '{print $4}')
if python -c "import sys; sys.exit(0 if ($a6 > 0.620 and $a7 > 0.428) else 1)"; then echo "R_06 and R_07 both worse than base (.620/.428): stopped before R_04/R_05"; exit; fi
run R_04_medium:k04 R_05_medium:k05
