#!/bin/zsh
# air_prep.sh [skip-list-file]: on the MacBook Air, prepare test walks from the zips on its SSD for the M5 Pro's live solver:
# unzip -> prepare_seq -> factory IMU rectification -> Basalt (the M5 Pro's own binary) -> vio_to_db -> SIFT + matching
# caches with the live run's exact settings (window_ba builds them, then stops at a window with no keyframes) -> a package
# without images in ~/paper/airprep/<seq>/ (+ .done). The live solve needs no images once the caches exist.
Z=/Volumes/SSD/lamaria_data/test; D=~/paper/lamaria_data/training; C=~/paper/lamaria_code; H=~/paper/lamaria_data/vrs_head
A=~/paper/airprep; B=https://cvg-data.inf.ethz.ch/lamaria; mkdir -p $A $H
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
for s in $(cat $Z/../test_seqs.txt); do
  [ -f $A/$s/.done ] && continue; grep -qx $s ${1:-/dev/null} && continue
  [ -f $Z/$s/.done ] && [ -s $Z/$s/$s.zip ] || continue   # not downloaded (or already handed to the M5 Pro)
  T0=$(date +%s); mkdir -p $D/$s $A/$s; cp $Z/$s/*_calibration.json $D/$s/
  [ -s $D/$s/imu.txt ] || { ln -sf $Z/$s/$s.zip $D/$s/$s.zip; python $C/prepare_seq.py $D/$s > $A/$s/prep.log 2>&1 || { echo "$s prepare failed"; continue; }; rm -f $D/$s/$s.zip; }
  [ -s $H/${s}_head.vrs ] || curl -sS --retry 5 -r 0-52428799 -o $H/${s}_head.vrs $B/raw_data/test/$s.vrs
  (cd $C/analysis && python imu_rectify.py $H/${s}_head.vrs $s >> $A/$s/prep.log 2>&1) || { echo "$s imu_rectify failed"; continue; }
  python -c "from projectaria_tools.core import data_provider as d; print(d.create_vrs_data_provider('$H/${s}_head.vrs').get_metadata().device_serial)" 2>/dev/null | tail -1 > $A/$s/serial
  mkdir -p ~/paper/lamaria_runs/visloc/vio_test; [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ] || bash $C/visloc_run/run_vio_test.sh $s > $A/$s/basalt.out 2>&1
  [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ] || { echo "$s basalt failed"; continue; }
  r=$A/$s/bzr_$s.txt
  (cd $C/maslam && python vio_to_db.py ~/paper/lamaria_runs/visloc/vio_test/$s.tum $s --out $r > $A/$s/db.log 2>&1) || { echo "$s vio_to_db failed"; continue; }
  case $(cat $A/$s/serial) in 1WM093701G1276) cal=(--calib calib_devA_rect.npy);; 1WM09370081264) cal=(--calib calib_devB_rect.npy);; *) cal=();; esac
  (cd $C/maslam && PYTHONPATH=$A/../paper_air_fix python window_ba.py $r $s --data_root $D --imu_rect $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
    --sift 1500 --contrast 0.01 --span 60 --every 100000 --causal --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 \
    --odo_sigma 0.01 0.1 --live_scale --out $A/$s/cache.txt > $A/$s/cache.log 2>&1)
  ls $r.sift*.pkl $r.*edges.r.pkl > /dev/null 2>&1 || { echo "$s caches missing: $(tail -1 $A/$s/cache.log)"; continue; }
  cp $D/$s/{imu.txt,imu_rect.txt,camstamp_cam0.txt,camstamp_cam1.txt,calib_cam0.yaml,calib_cam1.yaml,aria_calibration.json,pinhole_calibration.json} $A/$s/
  cp ~/paper/lamaria_runs/visloc/vio_test/$s.{tum,txt} $A/$s/ 2>/dev/null
  rm -rf $D/$s/$s; touch $A/$s/.done; echo "$(date +%H:%M) $s ready in $(( $(date +%s) - T0 )) s, $(du -sh $A/$s | cut -f1)"
done
echo "AIR PREP PASS DONE $(date)"
