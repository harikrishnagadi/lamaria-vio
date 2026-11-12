#!/bin/bash
# run_vio_toe.sh <seq> <deg>: as run_vio_ref.sh (Basalt VIO only, device refinement ON) with cam1 toe-in corrected by <deg> (GT-free, analysis/stereo_depth.py)
# keeps the trajectory as vio_toe/<seq>.tum (seconds, world_from_imu) and the driver's estimate as vio_toe/<seq>.txt (ns)
R=~/paper/lamaria_code/visloc_run; V=~/paper/lamaria_runs/visloc; mkdir -p $V; EX=~/paper/ext/visloc-rs/target/release/examples; S=$1
PY=~/miniconda3/envs/visloc_ba/bin/python; export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export TOE_FIX=$2; cd ~/paper/ext/visloc-rs; W=$V/vtwork_$S; t0=$(date +%s)
rm -rf $V/vtslam_$S $V/vio_toe/$S.tum   # the driver skips a walk whose estimate already exists
$PY $R/visloc_local.py --split training --sequences $S --vio-exe $EX/basalt_euroc_vio_demo \
  --threads 4 --work-dir $W --slam-dir $V/vtslam_$S --log-dir $V/vtlogs_$S --keep-data > $V/vio_toe/$S.log 2>&1
cp $W/$S/vio/trajectory.tum $V/vio_toe/$S.tum 2>/dev/null && cp $V/vtslam_$S/$S.txt $V/vio_toe/$S.txt 2>/dev/null
echo "$S vio done in $(( $(date +%s) - t0 )) s: $(wc -l < $V/vio_toe/$S.tum 2>/dev/null) poses"
rm -rf $W   # symlinks to our camera data are removed, not followed; imu0 there is a copy
