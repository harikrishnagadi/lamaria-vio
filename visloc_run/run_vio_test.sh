#!/bin/bash
# run_vio_test.sh <seq>: test split (LaMAria test walk staged in lamaria_data/training/<seq> by pipeline/test_stream.sh); visloc-rs's Basalt VIO only (no mapper, no BA), device refinement ON (visloc-rs default; fitted on sequence_1_19, 2_11, 3_17, 4_10 pseudo-GT, none of R_01-R_13);
# keeps the trajectory as vio_test/<seq>.tum (seconds, world_from_imu) and the driver's estimate as vio_test/<seq>.txt (ns)
R=~/paper/lamaria_code/visloc_run; V=~/paper/lamaria_runs/visloc; mkdir -p $V; EX=~/paper/ext/visloc-rs/target/release/examples; S=$1
PY=~/miniconda3/envs/visloc_ba/bin/python; export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
cd ~/paper/ext/visloc-rs; W=$V/vrwork_$S; t0=$(date +%s)
rm -rf $V/vrslam_$S $V/vio_test/$S.tum   # the driver skips a walk whose estimate already exists
$PY $R/visloc_local.py --split test --sequences $S --vio-exe $EX/basalt_euroc_vio_demo \
  --threads 4 --work-dir $W --slam-dir $V/vrslam_$S --log-dir $V/vrlogs_$S --keep-data > $V/vio_test/$S.log 2>&1
cp $W/$S/vio/trajectory.tum $V/vio_test/$S.tum 2>/dev/null && cp $V/vrslam_$S/$S.txt $V/vio_test/$S.txt 2>/dev/null
echo "$S vio done in $(( $(date +%s) - t0 )) s: $(wc -l < $V/vio_test/$S.tum 2>/dev/null) poses"
rm -rf $W   # symlinks to our camera data are removed, not followed; imu0 there is a copy
