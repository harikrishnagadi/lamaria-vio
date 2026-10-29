#!/bin/bash
# LaMAria strategic subset: bring-up (R_01/04/08), level-IV w/ CPs (R_11),
# short track (1_19), low-light (4_10), moving platform (5_11)
BASE=https://cvg-data.inf.ethz.ch/lamaria
DEST=~/lamaria/data/training
SEQS="R_01_easy R_04_medium R_08_hard R_11_5cp sequence_1_19 sequence_4_10 sequence_5_11"
mkdir -p $DEST
for s in $SEQS; do
  d=$DEST/$s; mkdir -p $d
  echo "=== $s ==="
  wget -c -q --show-progress -P $d $BASE/aria_calibrations/training/$s.json -O $d/aria_calibration.json
  wget -c -q -P $d $BASE/pinhole_calibrations/training/$s.json -O $d/pinhole_calibration.json
  wget -c -q -P $d $BASE/ground_truth/pseudo_dense/$s.txt -O $d/pgt.txt
  wget -c -q $BASE/ground_truth/control_points/$s.json -O $d/control_points.json || rm -f $d/control_points.json
  wget -c -nv $BASE/asl_folder/training/$s.zip -O $d/$s.zip
done
echo "ALL DONE"
df -h / | tail -1
