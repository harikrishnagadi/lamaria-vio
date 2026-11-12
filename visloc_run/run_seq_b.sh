#!/bin/bash
# run_seq_b.sh <seq>...: visloc-rs variant (b) (Basalt euroc_config VIO + BA chain) per walk, score online + final, then delete the work dir
R=~/paper/lamaria_code/visloc_run; V=~/paper/lamaria_runs/visloc; mkdir -p $V; EX=~/paper/ext/visloc-rs/target/release/examples
PY=~/miniconda3/envs/visloc_ba/bin/python; CONV=~/paper/ext/visloc-rs/scripts/basalt_tum_to_lamaria_estimate.py
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES  # fork start method (sitecustomize in visloc_ba) on macOS
cd ~/paper/ext/visloc-rs   # the driver's default configs are repo-relative
for S in "$@"; do
  W=$V/work_$S; echo "=== $S start $(date +%s)"
  /usr/bin/time -l $PY $R/visloc_local.py --split training --sequences $S --vio-exe $EX/basalt_euroc_vio_demo --ba-chain \
    --threads 4 --ba-jobs 4 --ba-threads 2 --work-dir $W --slam-dir $V/slam_$S --log-dir $V/logs_$S --keep-data
  echo "=== $S end $(date +%s)"
  B=$W/$S/ba; mkdir -p $V/est
  if [ -f $B/online.tum ] && [ -f $B/ba3.tum ]; then
    $PY $CONV --in-tum $B/online.tum --out-estimate $V/est/${S}_ba_online.txt
    cp $V/slam_$S/$S.txt $V/est/${S}_ba_final.txt
    cmp -s $W/$S/ba_chain.tum $B/ba3.tum && echo "final is ba3"
    SEQ=$S $R/score_one.sh $V/est/${S}_ba_online.txt ba_online
    SEQ=$S $R/score_one.sh $V/est/${S}_ba_final.txt ba_final
    cp $W/$S/vio/trajectory.tum $V/est/${S}_vio_trajectory.tum
    rm -rf $W   # symlinks to our cam data are removed, not followed; imu0 there is a copy
  else
    echo "=== $S: chain outputs missing, work dir kept for inspection"
  fi
done
