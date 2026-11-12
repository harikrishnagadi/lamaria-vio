#!/bin/zsh
# test_stream.sh [seq ...]: LaMAria test walks, one at a time, through the frozen LS online config (dev-picked 2026-10-31).
# Air downloads (Volumes/SSD/lamaria_data/download_test.sh) -> here: pull zip, delete it on the Air, prepare_seq, factory IMU
# rectification, Basalt (visloc-rs, device refinement), vio_to_db, window_ba --causal LS -> lamaria_runs/test_submission/slam/<seq>.txt
# (ns, world_from_imu = the submission format); then the walk's images, zip and caches are deleted. Resumable: done walks skip.
AIRD=/Volumes/SSD/lamaria_data/test; B=https://cvg-data.inf.ethz.ch/lamaria
D=~/paper/lamaria_data/training; C=~/paper/lamaria_code; O=~/paper/lamaria_runs/test_submission; mkdir -p $O/slam $O/work $O/logs
source ~/miniconda3/etc/profile.d/conda.sh
seqs=(${@:-$(cat ~/paper/lamaria_data/test_seqs.txt)})
for s in $seqs; do
  [ -s $O/slam/$s.txt ] && continue
  T0=$(date +%s); el(){ echo "$(date +%H:%M) $s [$(( $(date +%s) - T0 )) s]"; }
  until ssh -o BatchMode=yes air "test -f $AIRD/$s/.done"; do sleep 60; done
  mkdir -p $D/$s && scp -q air:$AIRD/$s/aria_calibration.json air:$AIRD/$s/pinhole_calibration.json air:$AIRD/$s/$s.zip $D/$s/   # macOS rsync truncates multi-GB files
  [ "$(stat -f%z $D/$s/$s.zip 2>/dev/null)" = "$(ssh -o BatchMode=yes air "stat -f%z $AIRD/$s/$s.zip")" ] || { echo "$s pull failed"; continue; }
  ssh -o BatchMode=yes air "rm -f $AIRD/$s/$s.zip; touch $AIRD/$s/.consumed"
  [ -s ~/paper/lamaria_data/vrs_head/${s}_head.vrs ] || curl -sS --retry 5 -r 0-52428799 -o ~/paper/lamaria_data/vrs_head/${s}_head.vrs $B/raw_data/test/$s.vrs
  conda activate lamaria_eval
  python $C/prepare_seq.py $D/$s > $O/logs/$s.prep.log 2>&1 && rm -f $D/$s/$s.zip || { echo "$s prepare failed"; continue; }
  serial=$(python -c "from projectaria_tools.core import data_provider as d; print(d.create_vrs_data_provider('$HOME/paper/lamaria_data/vrs_head/${s}_head.vrs').get_metadata().device_serial)" 2>/dev/null | tail -1)
  case $serial in 1WM093701G1276) cal=(--calib calib_devA_rect.npy);; 1WM09370081264) cal=(--calib calib_devB_rect.npy);; *) cal=();; esac   # unknown device: factory
  (cd $C/analysis && python imu_rectify.py ~/paper/lamaria_data/vrs_head/${s}_head.vrs $s >> $O/logs/$s.prep.log 2>&1) || { echo "$s imu_rectify failed"; continue; }
  echo "$(el) prepared, device $serial ${cal[2]:-factory}"
  bash $C/visloc_run/run_vio_test.sh $s
  [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ] || { echo "$s basalt failed"; continue; }
  conda activate gtsam_tbb; cd $C/maslam
  r=$O/work/bzr_$s.txt
  python vio_to_db.py ~/paper/lamaria_runs/visloc/vio_test/$s.tum $s --out $r > $O/logs/$s.db.log 2>&1 || { echo "$s vio_to_db failed"; continue; }
  while pgrep -f "[w]indow_ba.py" > /dev/null; do sleep 30; done   # alone on the machine: its real-time accounting is measured
  python window_ba.py $r $s --imu_rect $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
    --sift 1500 --contrast 0.01 --span 240 --every 8 --causal \
    --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale --out $O/work/onl_$s.txt > $O/logs/$s.onl.log 2>&1
  if [ -s $O/work/onl_$s.txt.causal ]; then cp $O/work/onl_$s.txt.causal $O/slam/$s.txt; cp ~/paper/lamaria_runs/visloc/vio_test/$s.txt $O/work/basalt_$s.txt 2>/dev/null
    echo "$(el) done: $(grep -a 'wrote.*causal' $O/logs/$s.onl.log | cut -d: -f2-)"
  else echo "$(el) window_ba failed: $(tail -2 $O/logs/$s.onl.log)"; fi
  rm -rf $D/$s $r.sift*.pkl $r.*.r.pkl ~/paper/lamaria_data/vrs_head/${s}_head.vrs   # images, caches; trajectories and logs stay
  cd $C
done
echo "test_stream finished $(date)"
