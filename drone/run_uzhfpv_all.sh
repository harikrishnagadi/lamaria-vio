#!/bin/zsh
# run_uzhfpv_all.sh: all 16 UZH-FPV Snapdragon flights with ground truth: prepare (calibration by setup) + drone_run.sh
Z=~/paper/drone/uzhfpv; P=~/paper/drone/prep; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
for z in $Z/*_snapdragon_with_gt.zip; do
  s=${${z:t}%_snapdragon_with_gt.zip}; setup=${s%_[0-9]*}   # indoor_forward_3 -> indoor_forward
  [ -s $P/$s/out/onl.txt.causal ] && continue
  python ~/paper/lamaria_code/drone/prep_drone.py uzhfpv $z $Z/calib/${setup}_calib_snapdragon.zip $P > /dev/null 2>&1 || { echo "$s prepare failed"; continue; }
  zsh ~/paper/lamaria_code/drone/drone_run.sh $s
done
echo "UZHFPV ALL DONE $(date)"
