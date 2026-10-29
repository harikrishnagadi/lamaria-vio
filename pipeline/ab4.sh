#!/bin/bash
# ab4.sh <seq> <k> <run>: odo-link policy ablation, everything else fixed (same base, SIFT tracks, iterations, chain):
#  P1 keep (windows 0.01/0.02 + pass 0.01/0.02) | P3 frozen b (windows 0.01/0.02, pass none; already scored)
#  P4a learned windows (translation sigma from trust_predict, held out) + pass none | P4b learned in windows and pass
#  (P2 remove everywhere = candidate c, already scored)
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; k=$2; run=$3
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
fw=$S/fxw_f$k.txt.first.loop; [ -s $fw ] || fw=$S/fxw_f$k.txt.first
EXTRA="--odo_sigma 0.01 0.02" $S/final3.sh $q P1f$k $run $fw | sed 's/^/P1 /'
python window_ba.py $run $q --imu_rect --calib calib_devA_rect.npy --odo_sigma 0.01 0.02 --odo_trust $run.trust.npz --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01 --loops --out $S/tw_f$k.txt > $S/tw_f$k.log 2>&1
w=$S/tw_f$k.txt.first.loop; [ -s $w ] || w=$S/tw_f$k.txt.first
echo "P4 $q learned windows ATE $(ate $w)"
$S/final3.sh $q P4af$k $run $w | sed 's/^/P4a /'
EXTRA="--odo_sigma 0.01 0.02 --odo_trust $run.trust.npz" $S/final3.sh $q P4bf$k $run $w | sed 's/^/P4b /'
