#!/bin/zsh
# test_stream2.sh prep|solve: test_stream.sh split in loops that overlap on this Mac (one prep, two solve):
#   prep:  pull from the Air (zip deleted there) -> prepare_seq -> factory IMU rectification -> Basalt -> vio_to_db -> work/<seq>.ready
#          (stays at most one walk ahead of solve, and keeps >= 30 GB free here)
#   solve: frozen LS online config, at most two window_ba runs at once (walks over 90% solver busy are rerun alone) -> slam/<seq>.txt, then cleanup
# every step skips when its output exists, so either loop can be restarted
AIRD=/Volumes/SSD/lamaria_data/test; B=https://cvg-data.inf.ethz.ch/lamaria
D=~/paper/lamaria_data/training; C=~/paper/lamaria_code; O=$C/results/test; H=~/paper/lamaria_data/vrs_head; mkdir -p $O/slam $O/work $O/logs
source ~/miniconda3/etc/profile.d/conda.sh
seqs=($(cat ~/paper/lamaria_data/test_seqs.txt))
slept_since(){ pmset -g log | grep 'Entering Sleep' | tail -1 | cut -c1-19 | xargs -I{} date -j -f '%Y-%m-%d %H:%M:%S' {} +%s | awk -v t=$1 '{exit !($1 >= t)}'; }   # a system sleep since epoch $1 (a closed lid)
freegb(){ df -k ~ | awk 'NR==2{print int($4/1048576)}'; }
prep(){
  s=$1; T0=$(date +%s)
  if [ ! -s $D/$s/imu.txt ]; then
    sz=$(ssh -o BatchMode=yes -o ConnectTimeout=8 air "test -f $AIRD/$s/.done && stat -f%z $AIRD/$s/$s.zip" 2>/dev/null)   # the Air has it ready
    if [ -n "$sz" ]; then
      until [ $(( $(freegb) - sz / 500000000 )) -ge 30 ]; do sleep 60; done   # zip + its unzipped copy
      mkdir -p $D/$s
      for i in 1 2 3; do   # scp, not macOS rsync (truncates multi-GB files); the link to the Air can reset mid-copy
        [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] && break
        h=air-lan; ssh -o BatchMode=yes -o ConnectTimeout=5 air-lan true 2>/dev/null || h=air   # plain LAN when home (Tailscale can fall back to a relay), else Tailscale
        scp -q $h:$AIRD/$s/aria_calibration.json $h:$AIRD/$s/pinhole_calibration.json $h:$AIRD/$s/$s.zip $D/$s/ || sleep 30
      done
      [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] || { echo "$s pull failed"; return 1; }
      ssh -o BatchMode=yes air "rm -f $AIRD/$s/$s.zip; touch $AIRD/$s/.consumed"
    else   # the Air does not have it ready, is unreachable, or already handed it over: straight from ETH
      until [ $(( $(freegb) - $(curl -sIL $B/asl_folder/test/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print int(v/5e8)}' | tr -d '\r') )) -ge 30 ]; do sleep 60; done
      mkdir -p $D/$s; for f in aria pinhole; do [ -s $D/$s/${f}_calibration.json ] || curl -fsS --retry 5 -o $D/$s/${f}_calibration.json $B/${f}_calibrations/test/$s.json; done
      sz=$(curl -sIL $B/asl_folder/test/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
      curl -fsS --retry 5 --retry-delay 10 --speed-limit 20000 --speed-time 120 -C - -o $D/$s/$s.zip $B/asl_folder/test/$s.zip
      [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] || { echo "$s ETH download failed"; return 1; }
    fi
    conda activate lamaria_eval
    python $C/prepare_seq.py $D/$s > $O/logs/$s.prep.log 2>&1 && rm -f $D/$s/$s.zip || { echo "$s prepare failed"; return 1; }
  fi
  [ -s $H/${s}_head.vrs ] || curl -sS --retry 5 -r 0-52428799 -o $H/${s}_head.vrs $B/raw_data/test/$s.vrs
  conda activate lamaria_eval
  [ -s $D/$s/imu_rect.txt ] || (cd $C/analysis && python imu_rectify.py $H/${s}_head.vrs $s >> $O/logs/$s.prep.log 2>&1) || { echo "$s imu_rectify failed"; return 1; }
  python -c "from projectaria_tools.core import data_provider as d; print(d.create_vrs_data_provider('$H/${s}_head.vrs').get_metadata().device_serial)" 2>/dev/null | tail -1 > $O/work/$s.serial
  while pgrep -f "run_vio_test.sh $s\$" > /dev/null; do sleep 30; done   # an earlier loop's Basalt on this walk
  [ -s $C/visloc_run/vio_test/$s.tum ] || bash $C/visloc_run/run_vio_test.sh $s
  [ -s $C/visloc_run/vio_test/$s.tum ] || { echo "$s basalt failed"; return 1; }
  conda activate gtsam_tbb
  [ -s $O/work/bzr_$s.txt ] || (cd $C/maslam && python vio_to_db.py $C/visloc_run/vio_test/$s.tum $s --out $O/work/bzr_$s.txt > $O/logs/$s.db.log 2>&1) || { echo "$s vio_to_db failed"; return 1; }
  touch $O/work/$s.ready; echo "$(date +%H:%M) $s prepared in $(( $(date +%s) - T0 )) s, device $(cat $O/work/$s.serial)"
}
solve(){
  s=$1; T0=$(date +%s); r=$O/work/bzr_$s.txt
  case $(cat $O/work/$s.serial) in 1WM093701G1276) cal=(--calib calib_devA_rect.npy);; 1WM09370081264) cal=(--calib calib_devB_rect.npy);; *) cal=();; esac   # unknown device: factory
  while slept_since $(( $(date +%s) - 300 )); do sleep 60; done   # awake for 5 min: a sleep inside a live run stretches its measured time
  while pgrep -x Blender > /dev/null || [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 60; done   # a quiet machine: other heavy jobs stretch it too
  while pgrep -f "[w]indow_ba.py" > /dev/null; do sleep 30; done   # alone: test walks run 90-94% busy alone, a pair would push them past real time
  conda activate gtsam_tbb; cd $C/maslam
  python window_ba.py $r $s --imu_rect $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
    --sift 1500 --contrast 0.01 --span 240 --every 8 --causal \
    --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale --out $O/work/onl_$s.txt > $O/logs/$s.onl.log 2>&1
  if [ -s $O/work/onl_$s.txt.causal ] && slept_since $T0; then mv $O/work/onl_$s.txt.causal $O/work/onl_$s.slept.causal
    echo "$(date +%H:%M) $s solve invalid: the Mac slept during it; solved again next pass"; cd $C; return
  elif [ -s $O/work/onl_$s.txt.causal ]; then cp $O/work/onl_$s.txt.causal $O/slam/$s.txt; cp $C/visloc_run/vio_test/$s.txt $O/work/basalt_$s.txt 2>/dev/null
    echo "$(date +%H:%M) $s solved in $(( $(date +%s) - T0 )) s ${cal[2]:-factory}: $(grep -a 'wrote.*causal' $O/logs/$s.onl.log | cut -d: -f2-)"
    rm -rf $D/$s $r.sift*.pkl $r.*.r.pkl $H/${s}_head.vrs   # images, caches; trajectories and logs stay
  else echo "$(date +%H:%M) $s window_ba failed: $(tail -2 $O/logs/$s.onl.log)"; fi   # its data stays for a rerun
  cd $C
}
while :; do   # passes over the list until every walk is solved; a walk skipped once (pull reset, not yet downloaded) comes back next pass
  left=0
  for s in $seqs; do
    [ -s $O/slam/$s.txt -o -f $O/work/$s.solvefail ] && continue; left=$((left + 1))
    if [ $1 = prep ]; then
      [ -f $O/work/$s.ready ] && continue
      while w=0; for f in $O/work/*.ready(N); do [ -s $O/slam/${f:t:r}.txt ] || w=$((w + 1)); done; [ $w -ge 2 ]; do sleep 60; done   # solving + one waiting
      prep $s; [ $? -eq 1 ] && echo "$(date +%H:%M) $s prep failed, retried next pass"
    else
      [ -f $O/work/$s.ready ] && { solve $s; [ -s $O/slam/$s.txt ] || touch $O/work/$s.solvefail; }
    fi
  done
  [ $left -eq 0 ] && break; sleep 60
done
echo "test_stream2 $1 finished $(date)"
