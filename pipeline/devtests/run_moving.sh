#!/bin/bash
# run_moving.sh: LaMAria training walks with moving platforms (5_11 funicular, 5_12 tram) through the submission pipeline:
# VRS head -> factory IMU rectification -> serial -> Basalt (visloc-rs port, device refinement ON) -> vio_to_db -> offline solve
# (exact test-submission config, WBA_NOSKIP=1) -> official CP score of the final (.txt), first-window (.first) and Basalt base
B=https://cvg-data.inf.ethz.ch/lamaria; D=~/paper/lamaria_data/training; H=~/paper/lamaria_data/vrs_head; C=~/paper/lamaria_code; M=~/paper/lamaria_runs/moving
source ~/miniconda3/etc/profile.d/conda.sh
for s in sequence_5_11 sequence_5_12; do
  until [ -s $D/$s/imu.txt ] && [ ! -f $D/$s/$s.zip ]; do sleep 30; done   # dl_moving.sh unpacked it
  T0=$(date +%s); el(){ echo "[$(( $(date +%s) - T0 )) s]"; }
  [ -s $H/${s}_head.vrs ] || curl -sS --retry 5 -r 0-52428799 -o $H/${s}_head.vrs $B/raw_data/training/$s.vrs
  conda activate lamaria_eval
  [ -s $D/$s/imu_rect.txt ] || (cd $C/analysis && python imu_rectify.py $H/${s}_head.vrs $s > $M/$s.rect.log 2>&1) || { echo "$s imu_rectify failed"; continue; }
  ser=$(python -c "from projectaria_tools.core import data_provider as d; print(d.create_vrs_data_provider('$H/${s}_head.vrs').get_metadata().device_serial)" 2>/dev/null | tail -1)
  case $ser in 1WM093701G1276) cal=(--calib calib_devA_rect.npy);; 1WM09370081264) cal=(--calib calib_devB_rect.npy);; *) cal=();; esac
  echo "$(date +%H:%M) $s device $ser ${cal[*]}"
  [ -s ~/paper/lamaria_runs/visloc/vio_ref/$s.tum ] || bash $C/visloc_run/run_vio_ref.sh $s
  [ -s ~/paper/lamaria_runs/visloc/vio_ref/$s.tum ] || { echo "$s basalt failed: $(tail -3 ~/paper/lamaria_runs/visloc/vio_ref/$s.log)"; continue; }
  echo "$(date +%H:%M) $s basalt done $(el)"
  conda activate gtsam_tbb; cd $C/maslam; r=$M/bzr_$s.txt
  [ -s $r ] || python vio_to_db.py ~/paper/lamaria_runs/visloc/vio_ref/$s.tum $s --out $r > $M/$s.db.log 2>&1 || { echo "$s vio_to_db failed"; continue; }
  o=$M/off_$s.txt
  WBA_NOSKIP=1 python window_ba.py $r $s --imu_rect ${cal[@]} --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
    --sift 1500 --contrast 0.01 --span 240 --every 8 --causal --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale --out $o > $o.log 2>&1 \
    || { echo "$s solve failed: $(tail -2 $o.log)"; continue; }
  echo "$(date +%H:%M) $s solved $(el)"
  for x in "$o:off" "$o.first:offfirst" "$r:base"; do
    cp ${x%%:*} ~/paper/lamaria_runs/${s}_${x##*:}.txt
    echo "$s ${x##*:}: $(bash $C/eval/score.sh $s ${x##*:} 2>&1 | grep -a 'CP Score' | sed 's/.*INFO] //' | tr '\n' ' ')"
  done
done
