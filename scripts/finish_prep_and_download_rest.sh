#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lamaria
# 1) Extract + convert the newly downloaded sequences, drop zips
for s in sequence_1_19 sequence_4_10 sequence_5_11; do
  d=~/lamaria/data/training/$s
  python ~/lamaria/prepare_seq.py $d && rm -v $d/$s.zip
done
# 2) Download the remaining 16 training sequences (space allows now)
BASE=https://cvg-data.inf.ethz.ch/lamaria
DEST=~/lamaria/data/training
for s in sequence_4_11 sequence_5_12 sequence_1_20 sequence_2_11 sequence_2_12 sequence_3_17 sequence_3_18 R_02_easy R_03_easy R_05_medium R_06_medium R_07_medium R_09_hard R_10_hard R_12_10cp R_13_15cp; do
  d=$DEST/$s; mkdir -p $d
  echo "=== $s ==="
  wget -c -q $BASE/aria_calibrations/training/$s.json -O $d/aria_calibration.json
  wget -c -q $BASE/pinhole_calibrations/training/$s.json -O $d/pinhole_calibration.json
  wget -c -q $BASE/ground_truth/pseudo_dense/$s.txt -O $d/pgt.txt
  wget -c -q $BASE/ground_truth/control_points/$s.json -O $d/control_points.json || rm -f $d/control_points.json
  wget -c -nv $BASE/asl_folder/training/$s.zip -O $d/$s.zip
  python ~/lamaria/prepare_seq.py $d && rm -v $d/$s.zip
done
echo "FULL_TRAINING_SET_READY"
df -h / | tail -1
