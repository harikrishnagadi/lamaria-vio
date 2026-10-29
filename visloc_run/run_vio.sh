#!/bin/bash
# run_vio.sh <seq>: visloc-rs's Basalt VIO only (no mapper, no BA), device refinement OFF (it is fitted on training GT);
# keeps the trajectory as vio/<seq>.tum (seconds, world_from_imu) and the driver's estimate as vio/<seq>.txt (ns)
R=~/paper/lamaria_code/visloc_run; EX=~/paper/ext/visloc-rs/target/release/examples; S=$1
PY=~/miniconda3/envs/visloc_ba/bin/python; export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
cd ~/paper/ext/visloc-rs; W=$R/vwork_$S; t0=$(date +%s)
$PY $R/visloc_local.py --split training --sequences $S --vio-exe $EX/basalt_euroc_vio_demo --no-device-refinement \
  --threads 4 --work-dir $W --slam-dir $R/vslam_$S --log-dir $R/vlogs_$S --keep-data > $R/vio/$S.log 2>&1
cp $W/$S/vio/trajectory.tum $R/vio/$S.tum 2>/dev/null && cp $R/vslam_$S/$S.txt $R/vio/$S.txt 2>/dev/null
echo "$S vio done in $(( $(date +%s) - t0 )) s: $(wc -l < $R/vio/$S.tum 2>/dev/null) poses"
rm -rf $W   # symlinks to our camera data are removed, not followed; imu0 there is a copy
