#!/bin/bash
# run_vio_g30.sh <seq>: run_vio_ref.sh with a different Basalt config (VR_CONFIG, default the grid-30 copy of the driver default:
# optical_flow_detection_grid_size 50 -> 30, about 2.8x the features per frame); outputs vio_g30/ (VR_OUT), vio_ref/ untouched
R=~/paper/lamaria_code/visloc_run; V=~/paper/lamaria_runs/visloc; mkdir -p $V; O=$V/${VR_OUT:-vio_g30}; mkdir -p $O; EX=~/paper/ext/visloc-rs/target/release/examples; S=$1
PY=~/miniconda3/envs/visloc_ba/bin/python; export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
cd ~/paper/ext/visloc-rs; W=$V/vrwork_g30_$S; t0=$(date +%s)
rm -rf $V/vrslam_g30_$S $O/$S.tum   # the driver skips a walk whose estimate already exists
$PY $R/visloc_local.py --split training --sequences $S --vio-exe $EX/basalt_euroc_vio_demo \
  --config ${VR_CONFIG:-configs/basalt/variants/lamaria/euroc_config_big_window_multicam_g30.json} \
  --threads 4 --work-dir $W --slam-dir $V/vrslam_g30_$S --log-dir $V/vrlogs_g30_$S --keep-data > $O/$S.log 2>&1
cp $W/$S/vio/trajectory.tum $O/$S.tum 2>/dev/null && cp $V/vrslam_g30_$S/$S.txt $O/$S.txt 2>/dev/null
echo "$S vio done in $(( $(date +%s) - t0 )) s: $(wc -l < $O/$S.tum 2>/dev/null) poses"
rm -rf $W   # symlinks to our camera data are removed, not followed; imu0 there is a copy
