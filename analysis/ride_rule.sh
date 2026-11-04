#!/bin/bash
# ride_rule.sh <seq> [min_imu_m]: the full moving-platform rule over a whole walk, GT-free: steps-only segments (ride_detect.py,
# quiet 0.4), then per segment Basalt's chord vs the IMU cal+zupt chord (ride_imu.py); SWITCH to the IMU ride when
# Basalt < 0.6 x IMU and the IMU chord >= min_imu_m (default 20 m: a standing segment's chords are both ~noise)
q=$1; MIN=${2:-20}; A=~/paper/lamaria_code/analysis; T=~/paper/lamaria_code/visloc_run/vio_ref/$q.tum
cd ~/paper/lamaria_code/maslam
segs=$(python3 $A/ride_detect.py $q --vib 0 --quiet 0.4 | sed 's/.*rides (s): //; s/  \[.*//; s/,//g')
for s in $segs; do
  out=$(python3 $A/ride_imu.py $q $T calib_devA_rect.npy ${s%-*} ${s#*-})
  b=$(echo "$out" | awk '/Basalt/{print $3}'); i=$(echo "$out" | awk '/cal\+zupt/{print $4}')
  echo "$q $s s: Basalt $b m, IMU cal+zupt $i m -> $(awk -v b=$b -v i=$i -v m=$MIN 'BEGIN{print (b < 0.6*i && i >= m) ? "SWITCH" : "keep Basalt"}')"
done
