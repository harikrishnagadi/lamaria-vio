#!/bin/zsh
# test_stream2.sh prep|solve: test_stream.sh split in loops that overlap on this Mac (one prep, two solve):
#   prep:  pull from the Air (zip deleted there) -> prepare_seq -> factory IMU rectification -> Basalt -> vio_to_db -> work/<seq>.ready
#          (stays at most one walk ahead of solve, and keeps >= 30 GB free here)
#   solve: frozen LS online config, at most two window_ba runs at once (walks over 90% solver busy are rerun alone) -> slam/<seq>.txt, then cleanup
# every step skips when its output exists, so either loop can be restarted
# OFFLINE=N: offline submission: up to N solves at once (run N solve loops; each claims a walk), every window solved
#   (WBA_NOSKIP, so CPU load and sleep do not change the result), final trajectory -> final/<seq>.txt; walks prepared here
#   leave their image-free package (caches) on the Air in ~/paper/airprep_mac/<seq> so they can be solved again
# env for a re-solve with another config (defaults = the Nov 3 submission): O output dir, KF (vio_to_db --kf_every), OFFS (window_ba
#   --offsets), WBA_EXTRA (more window_ba args), CALA / CALB (calib_dev{A,B}_<tag>.npy, default rect), PKG (package dir on the Air)
AIRD=/Volumes/SSD/lamaria_data/test; B=https://cvg-data.inf.ethz.ch/lamaria
D=~/paper/lamaria_data/training; C=~/paper/lamaria_code; O=${O:-$HOME/paper/lamaria_runs/test_submission}; H=~/paper/lamaria_data/vrs_head; mkdir -p $O/slam $O/work $O/logs
source ~/miniconda3/etc/profile.d/conda.sh
seqs=($(cat ~/paper/lamaria_data/test_seqs.txt))
slept_since(){ pmset -g log | grep 'Entering Sleep' | tail -1 | cut -c1-19 | xargs -I{} date -j -f '%Y-%m-%d %H:%M:%S' {} +%s | awk -v t=$1 '{exit !($1 >= t)}'; }   # a system sleep since epoch $1 (a closed lid)
freegb(){ df -k ~/paper/ | awk 'NR==2{print int($4/1048576)}'; }   # the data's disk (the Air: its SSD, not the home disk)
pget(){   # pget <url> <out> <bytes>: ETH gives one connection ~27 MB/s and four ~43 MB/s (Air, 11-25): four ranges in parallel, each
  # resumed from what it has (curl -r from its current size, appended), then joined in place (peak disk = file + one quarter)
  local u=$1 o=$2 n=$3 i a b h
  for i in 0 1 2 3; do a=$(( n * i / 4 )); b=$(( n * (i + 1) / 4 - 1 ))
    ( for t in 1 2 3 4 5; do h=$(stat -f%z $o.p$i 2>/dev/null || echo 0); [ $h -gt $(( b - a )) ] && break
        curl --connect-timeout 10 -fsS --retry 5 --retry-delay 10 --speed-limit 20000 --speed-time 120 -r $(( a + h ))-$b $u >> $o.p$i; done ) &
  done; wait
  for i in 0 1 2 3; do [ "$(stat -f%z $o.p$i 2>/dev/null)" = "$(( n * (i + 1) / 4 - n * i / 4 ))" ] || return 1; done
  [ -s $o ] && rm -f $o   # an older single-connection partial
  mv $o.p0 $o && for i in 1 2 3; do cat $o.p$i >> $o && rm -f $o.p$i; done
}
getzip(){   # zip from the Air (or ETH) -> prepare_seq; called under zip.lock
  sz=$([ -n "$ETH_FIRST" ] || ssh -o BatchMode=yes -o ConnectTimeout=8 air "test -f $AIRD/$s/.done && stat -f%z $AIRD/$s/$s.zip" 2>/dev/null)   # the Air has it ready (ETH_FIRST=1: ETH, a second link while away)
  if [ -n "$sz" ]; then
    until [ $(( $(freegb) - sz / 500000000 )) -ge ${FREEMIN:-30} ]; do sleep 60; done   # zip + its unzipped copy
    mkdir -p $D/$s
    for i in 1 2 3; do   # scp, not macOS rsync (truncates multi-GB files); the link to the Air can reset mid-copy
      [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] && break
      h=air-lan; ssh -o BatchMode=yes -o ConnectTimeout=5 air-lan true 2>/dev/null || h=air   # plain LAN when home (Tailscale can fall back to a relay), else Tailscale
      scp -q -o ServerAliveInterval=15 -o ServerAliveCountMax=4 $h:$AIRD/$s/aria_calibration.json $h:$AIRD/$s/pinhole_calibration.json $h:$AIRD/$s/$s.zip $D/$s/ || sleep 30
    done
    [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] || { echo "$s pull failed"; return 1; }
    ssh -o BatchMode=yes air "rm -f $AIRD/$s/$s.zip; touch $AIRD/$s/.consumed"
  else   # the Air does not have it ready, is unreachable, or already handed it over: straight from ETH
    [ $(( $(freegb) - $(curl --connect-timeout 10 -sIL $B/asl_folder/test/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print int(v/5e8)}' | tr -d '\r') )) -ge ${FREEMIN:-30} ] || { echo "$(date +%H:%M) $s does not fit the free disk yet"; return 1; }   # skip, not wait: a waiting loop holds zip.lock and blocks smaller walks
    mkdir -p $D/$s; for f in aria pinhole; do [ -s $D/$s/${f}_calibration.json ] || curl --connect-timeout 10 -fsS --retry 5 -o $D/$s/${f}_calibration.json $B/${f}_calibrations/test/$s.json; done
    sz=$(curl --connect-timeout 10 -sIL $B/asl_folder/test/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
    pget $B/asl_folder/test/$s.zip $D/$s/$s.zip $sz
    [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$sz" ] || { echo "$s ETH download failed"; return 1; }
  fi
  conda activate lamaria_eval
  python $C/prepare_seq.py $D/$s > $O/logs/$s.prep.log 2>&1 && rm -f $D/$s/$s.zip || { echo "$s prepare failed"; return 1; }
}
prep(){
  s=$1; T0=$(date +%s)
  if ssh -o BatchMode=yes -o ConnectTimeout=8 air "test -f ~/paper/airprep/$s/.done" 2>/dev/null; then   # prepared on the Air (pipeline/air_prep.sh): no images needed
    mkdir -p $D/$s; { ssh -o BatchMode=yes -o ConnectTimeout=8 air-lan true 2>/dev/null && h=air-lan || h=air; ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 $h "tar -C ~/paper/airprep/$s -cf - --exclude='*.log' --exclude='cache.*' --exclude='basalt.out' ." | tar -C $D/$s -xf -; } || { echo "$s air pull failed"; return 1; }
    mv $D/$s/bzr_$s.txt* $O/work/ && mv $D/$s/serial $O/work/$s.serial && mkdir -p ~/paper/lamaria_runs/visloc/vio_test && mv $D/$s/$s.tum $D/$s/$s.txt ~/paper/lamaria_runs/visloc/vio_test/ 2>/dev/null
    [ -s $O/work/bzr_$s.txt ] && ls $O/work/bzr_$s.txt.sift*.pkl > /dev/null 2>&1 || { echo "$s air package incomplete"; return 1; }
    touch $O/work/$s.ready; echo "$(date +%H:%M) $s prepared on the Air, pulled in $(( $(date +%s) - T0 )) s, device $(cat $O/work/$s.serial)"; return 0
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=8 air "test -d ~/paper/airprep/$s" 2>/dev/null && return 2   # the Air is preparing it: pulled next pass
  if [ ! -s $D/$s/imu.txt ]; then
    until mkdir $O/work/zip.lock 2>/dev/null; do sleep 60; done   # one zip at a time: the free-space gate cannot see another loop's download (a killed loop leaves the lock: rmdir it)
    getzip; rc=$?; rmdir $O/work/zip.lock; [ $rc -eq 0 ] || return 1
  fi
  [ -s $H/${s}_head.vrs ] || curl --connect-timeout 10 -sS --retry 5 -r 0-52428799 -o $H/${s}_head.vrs $B/raw_data/test/$s.vrs
  conda activate lamaria_eval
  [ -s $D/$s/imu_rect.txt ] || (cd $C/analysis && python imu_rectify.py $H/${s}_head.vrs $s >> $O/logs/$s.prep.log 2>&1) || { echo "$s imu_rectify failed"; return 1; }
  python -c "from projectaria_tools.core import data_provider as d; print(d.create_vrs_data_provider('$H/${s}_head.vrs').get_metadata().device_serial)" 2>/dev/null | tail -1 > $O/work/$s.serial
  while pgrep -f "run_vio_test.sh $s\$" > /dev/null; do sleep 30; done   # an earlier loop's Basalt on this walk
  [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ] || bash $C/visloc_run/run_vio_test.sh $s
  [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ] || { echo "$s basalt failed"; return 1; }
  conda activate gtsam_tbb
  [ -s $O/work/bzr_$s.txt ] || (cd $C/maslam && python vio_to_db.py ~/paper/lamaria_runs/visloc/vio_test/$s.tum $s ${KF:+--kf_every=$KF} --out $O/work/bzr_$s.txt > $O/logs/$s.db.log 2>&1) || { echo "$s vio_to_db failed"; return 1; }
  touch $O/work/$s.ready; echo "$(date +%H:%M) $s prepared in $(( $(date +%s) - T0 )) s, device $(cat $O/work/$s.serial)"
}
solve(){
  s=$1; T0=$(date +%s); r=$O/work/bzr_$s.txt
  case $(cat $O/work/$s.serial) in 1WM093701G1276) cal=(--calib calib_devA_${CALA:-rect}.npy);; 1WM09370081264) cal=(--calib calib_devB_${CALB:-rect}.npy);; *) cal=();; esac   # unknown device: factory
  if [ -z "$OFFLINE" ]; then
  while slept_since $(( $(date +%s) - 300 )); do sleep 60; done   # awake for 5 min: a sleep inside a live run stretches its measured time
  while pgrep -x Blender > /dev/null || [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 60; done   # a quiet machine: other heavy jobs stretch it too
  while pgrep -f "[w]indow_ba.py" > /dev/null; do sleep 30; done   # alone: test walks run 90-94% busy alone, a pair would push them past real time
  fi
  conda activate gtsam_tbb; cd $C/maslam
  WBA_NOSKIP=${OFFLINE:+1} python window_ba.py $r $s --imu_rect $cal --odo_sigma 0.01 0.02 --offsets ${=OFFS:-1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256} ${=WBA_EXTRA} \
    --sift 1500 --contrast 0.01 --span 240 --every 8 --causal \
    --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale --out $O/work/onl_$s.txt > $O/logs/$s.onl.log 2>&1
  cd ~   # 12-03: an SSD drop during the solve revokes the cwd, and cp then refuses to run ("current working directory"): sequence_3_4's result was not filed
  if [ -s $O/work/onl_$s.txt.causal ] && [ -z "$OFFLINE" ] && slept_since $T0; then mv $O/work/onl_$s.txt.causal $O/work/onl_$s.slept.causal
    echo "$(date +%H:%M) $s solve invalid: the Mac slept during it; solved again next pass"; cd $C; return 2
  elif [ -s $O/work/onl_$s.txt.causal ]; then cp $O/work/onl_$s.txt.causal $O/slam/$s.txt; cp ~/paper/lamaria_runs/visloc/vio_test/$s.txt $O/work/basalt_$s.txt 2>/dev/null
    echo "$(date +%H:%M) $s solved in $(( $(date +%s) - T0 )) s ${cal[2]:-factory}: $(grep -a 'wrote.*causal' $O/logs/$s.onl.log | cut -d: -f2-)"
    [ -n "$OFFLINE" ] && mkdir -p $O/final && cp $O/work/onl_$s.txt $O/final/$s.txt
    if [ -n "$OFFLINE" ]; then   # keep it solvable: its package on Google Drive (MD5-checked); only trajectories and logs stay here (Hari, 11-24)
      w=$(zsh $C/pipeline/pkg_drive.sh $s) && echo "$(date +%H:%M) $s package on $w" || { echo "$(date +%H:%M) $s package to Drive and the Air failed; its data kept here"; cd $C; return 0; }
    fi
    rm -rf $D/$s $r.sift*.pkl $r.*.r.pkl $H/${s}_head.vrs   # images, caches; trajectories and logs stay
  else echo "$(date +%H:%M) $s window_ba failed: $(tail -2 $O/logs/$s.onl.log)"; fi   # its data stays for a rerun
  cd $C
}
while :; do   # passes over the list until every walk is solved; a walk skipped once (pull reset, not yet downloaded) comes back next pass
  left=0
  order=($seqs); [ $1 = prep ] && order=($(ssh -o BatchMode=yes -o ConnectTimeout=8 air 'ls -d ~/paper/airprep/*/.done' 2>/dev/null | awk -F/ '{print $(NF-1)}') ${(Oa)seqs})   # prep: walks the Air finished first (a quick pull), then the list from the end (air_prep.sh works from the start)
  for s in $order; do
    [ -s $O/slam/$s.txt -o -f $O/work/$s.solvefail ] && continue; left=$((left + 1))
    if [ $1 = prep ]; then
      [ -f $O/work/$s.ready ] && continue
      while w=0; for f in $O/work/*.ready(N); do [ -s $O/slam/${f:t:r}.txt -o -f ${f:r}.solvefail ] || w=$((w + 1)); done; [ $w -ge $(( ${OFFLINE:-1} + 1 )) ]; do sleep 60; done   # solving + one waiting
      [ -n "$OFFLINE" ] && { mkdir $O/work/$s.prepclaim 2>/dev/null || continue; }   # several prep loops: one per walk
      prep $s; rc=$?; [ $rc -eq 1 ] && echo "$(date +%H:%M) $s prep failed, retried next pass"
      [ -n "$OFFLINE" ] && [ $rc -ne 0 ] && rmdir $O/work/$s.prepclaim   # retried next pass, by any loop
    else
      [ -f $O/work/$s.ready ] && { [ -n "$OFFLINE" ] && { mkdir $O/work/$s.claim 2>/dev/null || continue; }; solve $s; [ $? -eq 2 -o -s $O/slam/$s.txt ] || touch $O/work/$s.solvefail; }   # a slept solve is redone, not failed
    fi
  done
  [ $left -eq 0 ] && break; sleep 60
done
echo "test_stream2 $1 finished $(date)"
