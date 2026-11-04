#!/bin/bash
# prof.sh <seq> <tag> [extra window_ba args]: offline solve (as the test run) with per-window times + a 5 s CPU-use sample of all its processes
W=~/paper/lamaria_runs/speed; q=$1; t=$2; shift 2
case $q in R_08*|R_09*|R_10*) cal=calib_devB_rect.npy;; *) cal=calib_devA_rect.npy;; esac
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
[ -s $W/bzr_$t.txt ] || python vio_to_db.py ../visloc_run/${VDIR:-vio_ref}/$q.tum $q ${KF:+--kf_every $KF} --out $W/bzr_$t.txt > $W/bzr_$t.db.log 2>&1 || exit 1
o=$W/off_$t${OTAG-}.txt; T0=$(date +%s)
WBA_NOSKIP=1 WBA_TIMES=1 PYTHONUNBUFFERED=1 python window_ba.py $W/bzr_$t.txt $q --imu_rect --calib $cal --odo_sigma 0.01 0.02 \
  --offsets ${OFFS:-1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256} --sift 1500 --contrast 0.01 --span 240 --every 8 --causal --online_loops \
  --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale "$@" --out $o > $o.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  echo "$(( $(date +%s) - T0 )) $(ps -A -o %cpu=,command= | grep '[w]indow_ba.py' | awk '{s+=$1} END{printf "%.0f", s}') $(grep -a -o -E '^(SIFT|matching|window)[^,]*' $o.log | tail -1)" >> $o.cpu
  sleep 5
done
echo "done $(( $(date +%s) - T0 )) s" >> $o.cpu
