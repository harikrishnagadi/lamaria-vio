#!/bin/bash
# e6.sh: partial oracles (fraction of the 30 s scale / heading correction) -> CP score (R_11-R_13) and Sim3 ATE (R_01-R_10); GT diagnosis only
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_runs/e6
F="0.25 0.5 0.75"; V="base both25 both50 both75 scaleyaw scale25 scale50 scale75 scale yaw25 yaw50 yaw75 yaw"
for s in R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium R_06_medium R_07_medium R_08_hard R_09_hard R_10_hard R_11_5cp R_12_10cp R_13_15cp; do
  python ~/paper/lamaria_code/analysis/oracle.py ~/paper/lamaria_runs/submissions/2026-11-01/submit_train_final/slam/$s.txt ~/paper/lamaria_runs/${s}_gt.tum $s $F > $s.log 2>&1
  cp ~/paper/lamaria_runs/submissions/2026-11-01/submit_train_final/slam/$s.txt ${s}_base.txt
  for v in $V; do
    if [ -d ~/paper/lamaria_data/training/$s/control_points ]; then
      cp ${s}_$v.txt ~/paper/lamaria_runs/${s}_e6$v.txt
      echo "$s $v CP $(bash ~/paper/lamaria_code/eval/score.sh $s e6$v 2>&1 | grep -a 'CP Score' | sed 's/.*CP Score[^0-9]*//' | head -1)"
    else
      awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' ${s}_$v.txt > ${s}_$v.tum
      echo "$s $v ATE $(evo_ape tum ~/paper/lamaria_runs/${s}_gt.tum ${s}_$v.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')"
    fi
  done
done
