#!/bin/bash
# fetch_train_extra.sh <seq>...: one extra LaMAria training sequence in our layout (lamaria_data/training/<seq>/):
# ASL unzipped + calibrations + control points + pGT, the first 50 MB of the .vrs (factory IMU model), and the
# ns->s pGT as lamaria_runs/<seq>_gt.tum. Resumable; then runs prepare_seq.py (imu.txt, camstamps, calib yamls).
set -u
B=https://cvg-data.inf.ethz.ch/lamaria; T=~/paper/lamaria_data/training
for s in "$@"; do
    d=$T/$s; mkdir -p $d/control_points && cd $d || exit 1
    curl -sS --retry 5 -o pinhole_calibration.json $B/pinhole_calibrations/training/$s.json
    curl -sS --retry 5 -o aria_calibration.json $B/aria_calibrations/training/$s.json
    curl -sS --retry 5 -o control_points/$s.json $B/ground_truth/sparse/$s.json
    curl -sS --retry 5 -o pgt.txt $B/ground_truth/pseudo_dense/$s.txt
    [ -s ~/paper/lamaria_data/vrs_head/${s}_head.vrs ] || curl -sS --retry 5 -r 0-52428799 -o ~/paper/lamaria_data/vrs_head/${s}_head.vrs $B/raw_data/training/$s.vrs
    awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' pgt.txt > ~/paper/lamaria_runs/${s}_gt.tum
    if [ ! -d $s/aria ]; then
        curl -sS -C - --retry 5 --retry-delay 10 -o $s.zip $B/asl_folder/training/$s.zip
        want=$(curl -sI $B/asl_folder/training/$s.zip | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
        [ "$(stat -f%z $s.zip)" = "$want" ] || { echo "$s: zip incomplete, rerun"; continue; }
    fi
    python ~/paper/lamaria_code/prepare_seq.py $d && rm -f $s.zip
    echo "$(date '+%T') $s ready: $(du -sh $d | cut -f1), $(wc -l < imu.txt) IMU rows, md5 $(md5 -q aria_calibration.json | cut -c1-8)"
done
