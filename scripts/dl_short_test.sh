#!/bin/bash
# Download + prepare the 18 short-track TEST sequences (no GT exists for these)
BASE=https://cvg-data.inf.ethz.ch/lamaria
DEST=~/lamaria/data/test
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lamaria
for i in $(seq 1 18); do
  s=sequence_1_$i; d=$DEST/$s; mkdir -p $d
  [ -d "$d/$s/aria/cam0/data" ] && { echo "SKIP $s (ready)"; continue; }
  echo "=== $s ==="
  wget -c -q $BASE/aria_calibrations/test/$s.json -O $d/aria_calibration.json
  wget -c -q $BASE/pinhole_calibrations/test/$s.json -O $d/pinhole_calibration.json
  wget -c -nv $BASE/asl_folder/test/$s.zip -O $d/$s.zip || { echo "DL_FAIL $s"; continue; }
  python ~/lamaria/prepare_seq.py $d && rm -f $d/$s.zip && echo "READY $s"
done
echo "SHORT_TEST_SET_DONE"; df -h / | tail -1
