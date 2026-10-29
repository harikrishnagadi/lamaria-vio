#!/bin/bash
# op.sh <seq> <tag> <run> <windows output> <label> [odo args...]: pass with other v4-odometry weights; Sim3 ATE
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3; w=$4; l=$5; shift 5
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
P=$S/op${l}_$r.txt
python window_ba.py $run $q --imu_rect --calib calib_devA_rect.npy "$@" --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01 --span 0 --iters ${IT-30} --init $w --drop 10 3 --out $P > $P.log 2>&1
echo "$q $l $(ate $P.first)"
