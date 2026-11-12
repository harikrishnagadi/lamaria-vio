#!/bin/bash
# run_vio.sh <seq>: visloc-rs's Basalt VIO only (no mapper, no BA), device refinement OFF (it is fitted on training GT);
# keeps the trajectory as vio/<seq>.tum (seconds, world_from_imu) and the driver's estimate as vio/<seq>.txt (ns)
R=~/paper/lamaria_code/visloc_run; V=~/paper/lamaria_runs/visloc; mkdir -p $V; EX=~/paper/ext/visloc-rs/target/release/examples; S=$1
PY=~/miniconda3/envs/visloc_ba/bin/python; export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
cd ~/paper/ext/visloc-rs; W=$V/vwork_$S; t0=$(date +%s)
$PY $R/visloc_local.py --split training --sequences $S --vio-exe $EX/basalt_euroc_vio_demo --no-device-refinement \
  --threads 4 --work-dir $W --slam-dir $V/vslam_$S --log-dir $V/vlogs_$S --keep-data > $V/vio/$S.log 2>&1
cp $W/$S/vio/trajectory.tum $V/vio/$S.tum 2>/dev/null && cp $V/vslam_$S/$S.txt $V/vio/$S.txt 2>/dev/null
echo "$S vio done in $(( $(date +%s) - t0 )) s: $(wc -l < $V/vio/$S.tum 2>/dev/null) poses"
rm -rf $W   # symlinks to our camera data are removed, not followed; imu0 there is a copy
