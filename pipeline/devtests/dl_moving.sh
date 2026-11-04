#!/bin/bash
# dl_moving.sh: LaMAria training walks with moving platforms (5_11, 5_12): zip + calibrations + sparse GT (control points) -> prepare_seq
B=https://cvg-data.inf.ethz.ch/lamaria; D=~/paper/lamaria_data/training; C=~/paper/lamaria_code
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lamaria_eval
for s in sequence_5_11 sequence_5_12; do
  mkdir -p $D/$s/control_points; T0=$(date +%s)
  for f in aria pinhole; do curl -fsS --retry 5 -o $D/$s/${f}_calibration.json $B/${f}_calibrations/training/$s.json; done
  curl -fsS --retry 5 -o $D/$s/control_points/$s.json $B/ground_truth/sparse/$s.json
  sz=$(curl -sIL $B/asl_folder/training/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
  curl -fsS --retry 5 --retry-delay 10 --speed-limit 20000 --speed-time 120 -C - -o $D/$s/$s.zip $B/asl_folder/training/$s.zip
  [ "$(stat -f%z $D/$s/$s.zip)" = "$sz" ] || { echo "$s download incomplete"; continue; }
  echo "$(date +%H:%M) $s downloaded in $(( $(date +%s) - T0 )) s"
  python $C/prepare_seq.py $D/$s > $D/$s/prep.log 2>&1 && rm -f $D/$s/$s.zip && echo "$(date +%H:%M) $s prepared" || echo "$s prepare failed: $(tail -2 $D/$s/prep.log)"
done
