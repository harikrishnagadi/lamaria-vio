#!/bin/bash
# final.sh <seq> <r> [base run]: frozen pipeline: v4 (restart on divergence) -> SIFT windows -> BA pass with drops; score both
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
if [ -z "$run" ]; then run=$S/fin_base_$r.txt
  python restart.py $q --out $run -- --data_root ~/paper/lamaria_data/training --lag 4 --subsample 1 --t1 0 --one_update --no_stereo --loop --imu_rect --calib calib_devA_rect.npy > $S/fin_base_$r.log 2>&1
  [ -s $run.odo ] || cp $run.seg0.odo $run.odo; [ -s $run.loopdb.pkl ] || cp $run.seg0.loopdb.pkl $run.loopdb.pkl
fi
W="--imu_rect --calib calib_devA_rect.npy --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01"
python window_ba.py $run $q $W --loops --out $S/fin_win_$r.txt > $S/fin_win_$r.log 2>&1
w=$S/fin_win_$r.txt.first.loop; [ -s $w ] || w=$S/fin_win_$r.txt.first
cp $w ~/paper/lamaria_runs/${q}_v4sw.txt; bash ~/paper/lamaria_code/eval/score.sh $q v4sw
python window_ba.py $run $q $W --span 0 --iters 30 --init $w --drop 10 3 --out $S/fin_pass_$r.txt > $S/fin_pass_$r.log 2>&1
cp $S/fin_pass_$r.txt.first ~/paper/lamaria_runs/${q}_v4sp.txt; bash ~/paper/lamaria_code/eval/score.sh $q v4sp
