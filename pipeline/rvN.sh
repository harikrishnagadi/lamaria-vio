#!/bin/bash
# rvN.sh (no v4 odo links in the passes) <seq> <tag> <run> <windows output>: pass (saving landmarks) -> revisit.py -> second pass with the revisits; ATE (dev walks only)
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3; w=$4
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
W="${DEV-"--imu_rect --calib calib_devA_rect.npy"} --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01"
P=$S/rvv_$r.txt
python window_ba.py $run $q $W --span 0 --iters 30 --init $w --drop 10 3 --out $P > $P.log 2>&1
echo "$q pass $(ate $P.first)"
python revisit.py $run $q $P ${CAL---calib calib_devA_rect.npy} --out $P.rv.loop > $P.rv.log 2>&1
echo "$q loop-correct $(ate $P.rv.loop) | $(grep -a 'verified\|loop edges\|moved' $P.rv.log | tr '\n' ' ')"
if grep -q "^verified 0 image pairs" $P.rv.log; then cp $P.first $S/rvv2_$r.txt.first; echo "revisits: none, second pass skipped" > $S/rvv2_$r.log  # no revisits: nothing new to solve
else python window_ba.py $run $q $W --span 0 --iters 30 --init $P.rv.loop --drop 10 3 --revisits $P.rv.loop.revisits.npz --out $S/rvv2_$r.txt > $S/rvv2_$r.log 2>&1; fi
echo "$q second pass $(ate $S/rvv2_$r.txt.first) | $(grep -a 'revisits:' $S/rvv2_$r.log)"
