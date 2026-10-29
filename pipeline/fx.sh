#!/bin/bash
# fx.sh <seq> <tag> <run>: fixed tracks: SIFT windows -> rv.sh (pass, revisit.py, second pass); ATE each stage
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
W="${DEV-"--imu_rect --calib calib_devA_rect.npy"} --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01"
python window_ba.py $run $q $W --loops --out $S/fxw_$r.txt > $S/fxw_$r.log 2>&1
w=$S/fxw_$r.txt.first.loop; [ -s $w ] || w=$S/fxw_$r.txt.first
echo "$q windows $(ate $w) | $(grep -a 'matching:' $S/fxw_$r.log)"
$S/rv.sh $q $r $run $w
