#!/bin/zsh
# drone_run.sh <seq> [root]: one prepared drone flight (prep_drone.py) through the frozen LaMAria online config;
# env TAG (output dir out_<TAG>, default out), KF (keyframe stride, default 10) and BA (window_ba args appended, so they
# override) carry the drone config, tuned on dev flights only:
# Basalt VIO (visloc-rs port) -> vio_to_db -> window_ba --causal LS (minus the Aria-only IMU rectification and device
# calibration) -> SE3 and Sim3 ATE of Basalt and of our live (.causal) and ~10 s delayed (.first) output vs ground truth
s=$1; P=${2:-$HOME/paper/drone/prep}; C=~/paper/lamaria_code; EX=~/paper/ext/visloc-rs/target/release/examples
O=$P/$s/${TAG:-out}; mkdir -p $O; T0=$(date +%s)
[ -s $O/basalt.tum ] || [ ! -s $P/$s/out/basalt.tum ] || cp $P/$s/out/basalt.tum $O/   # Basalt does not depend on the config
cd ~/paper/ext/visloc-rs
[ -s $O/basalt.tum ] || { $EX/basalt_euroc_vio_demo --euroc-dir $P/$s/basalt --calibration $P/$s/basalt_calib.json \
  --config configs/basalt/euroc_config.json --out-dir $O/basalt --threads 4 --no-trace --no-marg-data > $O/basalt.log 2>&1
  cp $O/basalt/trajectory.tum $O/basalt.tum; } || { echo "$s basalt failed: $(tail -2 $O/basalt.log)"; exit 1; }
TB=$(( $(date +%s) - T0 ))
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd $C/maslam
python vio_to_db.py $O/basalt.tum $s --data_root $P --kf_every ${KF:-10} --out $O/bzr.txt > $O/db.log 2>&1 || { echo "$s vio_to_db failed: $(tail -2 $O/db.log)"; exit 1; }
while pgrep -f "[w]indow_ba.py" > /dev/null; do sleep 30; done   # alone, as the LaMAria live runs
python window_ba.py $O/bzr.txt $s --data_root $P --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
  --sift 1500 --contrast 0.01 --span 240 --every 8 --causal \
  --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale ${=BA} --out $O/onl.txt > $O/onl.log 2>&1 \
  || { echo "$s window_ba failed: $(tail -2 $O/onl.log)"; exit 1; }
python $C/drone/ate.py $P/$s/gt.tum basalt=$O/basalt.tum live=$O/onl.txt.causal delayed=$O/onl.txt.first | sed "s/^/$s /"
echo "$s timing: basalt ${TB} s, total $(( $(date +%s) - T0 )) s, $(grep -a 'wrote.*causal' $O/onl.log | cut -d: -f2-)"
