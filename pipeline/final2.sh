#!/bin/bash
# final2.sh <seq> <r> <base run>: frozen 2026-10-29: fixed tracks; SIFT windows -> pass -> revisit.py -> second pass; CP score each
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
sc(){ cp $1 ~/paper/lamaria_runs/${q}_$2.txt; echo "$q $2: $(bash ~/paper/lamaria_code/eval/score.sh $q $2 2>&1 | grep -a 'CP Score\|Recall @ 1m' | sed 's/.*INFO] //' | tr '\n' ' ')"; }
W="--imu_rect --calib calib_devA_rect.npy --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01"
python window_ba.py $run $q $W --loops --out $S/f2w_$r.txt > $S/f2w_$r.log 2>&1
w=$S/f2w_$r.txt.first.loop; [ -s $w ] || w=$S/f2w_$r.txt.first
sc $w v4sw2
P=$S/f2p_$r.txt
python window_ba.py $run $q $W --span 0 --iters 30 --init $w --drop 10 3 --out $P > $P.log 2>&1
sc $P.first v4sp2
python revisit.py $run $q $P --calib calib_devA_rect.npy --out $P.rv.loop > $P.rv.log 2>&1
echo "$q $(grep -a 'verified\|loop edges\|moved' $P.rv.log | tr '\n' ' ')"
python window_ba.py $run $q $W --span 0 --iters 30 --init $P.rv.loop --drop 10 3 --revisits $P.rv.loop.revisits.npz --out $S/f2r_$r.txt > $S/f2r_$r.log 2>&1
sc $S/f2r_$r.txt.first v4sr
