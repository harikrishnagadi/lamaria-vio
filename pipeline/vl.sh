#!/bin/bash
# vl.sh: after our Basalt+BA runs finish, visloc-rs's full pipeline (run_seq_b.sh: Basalt VIO + its BA chain, defaults)
# on R_09 and R_10 in parallel; Sim3 ATE of its VIO, online and final trajectories against the same pGT as ours
R=~/paper/lamaria_code/visloc_run
while pgrep -f "runall.sh|job.sh R_" > /dev/null; do sleep 60; done
for s in R_09_hard R_10_hard; do ( t0=$(date +%s); $R/run_seq_b.sh $s > $R/run_seq_b_$s.log 2>&1; echo "$s visloc-rs done in $(( $(date +%s) - t0 )) s" ) & done; wait
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
for s in R_09_hard R_10_hard; do
  for f in $R/est/${s}_ba_final.txt $R/est/${s}_ba_online.txt; do
    [ -s $f ] && awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $f > $f.tum && echo "$s $(basename $f .txt) ATE $(evo_ape tum ~/paper/lamaria_runs/${s}_gt.tum $f.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')"
  done
  v=$R/est/${s}_vio_trajectory.tum; [ -s $v ] && echo "$s vio ATE $(evo_ape tum ~/paper/lamaria_runs/${s}_gt.tum $v -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')"
done
