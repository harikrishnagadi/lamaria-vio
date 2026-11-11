#!/bin/bash
# dl_vl6.sh: the six visloc-rs training walks (1_19 1_20 2_11 3_18 4_10 4_11) to the SSD, 3 at once, linked into ~/paper/lamaria_data/training; zip + calibrations + sparse GT -> prepare_seq
B=https://cvg-data.inf.ethz.ch/lamaria; D=/Volumes/SSD/lamaria_data/training; L=~/paper/lamaria_data/training; C=~/paper/lamaria_code
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lamaria_eval
one() {
  s=$1
  mkdir -p $D/$s/control_points; T0=$(date +%s)
  for f in aria pinhole; do curl -fsS --retry 5 -o $D/$s/${f}_calibration.json $B/${f}_calibrations/training/$s.json; done
  curl -fsS --retry 5 -o $D/$s/control_points/$s.json $B/ground_truth/sparse/$s.json
  sz=$(curl -sIL $B/asl_folder/training/$s.zip | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
  curl -fsS --retry 5 --retry-delay 10 --speed-limit 20000 --speed-time 120 -C - -o $D/$s/$s.zip $B/asl_folder/training/$s.zip
  [ "$(stat -f%z $D/$s/$s.zip)" = "$sz" ] || { echo "$s download incomplete"; return; }
  echo "$(date +%H:%M) $s downloaded in $(( $(date +%s) - T0 )) s"
  python $C/prepare_seq.py $D/$s > $D/$s/prep.log 2>&1 && rm -f $D/$s/$s.zip && echo "$(date +%H:%M) $s prepared" || echo "$s prepare failed: $(tail -2 $D/$s/prep.log)"
  [ -e $L/$s ] || ln -s $D/$s $L/$s
}
export -f one; export B D L C
echo sequence_1_19 sequence_1_20 sequence_2_11 sequence_3_18 sequence_4_10 sequence_4_11 | tr " " "\n" | xargs -P 3 -I{} bash -c "one {}"
echo "ALL DONE $(date +%H:%M)"; df -h /Volumes/SSD | tail -1
