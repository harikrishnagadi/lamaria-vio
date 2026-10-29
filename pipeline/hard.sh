#!/bin/bash
# hard.sh <seq> <tag>: v4 with restart on divergence, then fx.sh (windows -> pass -> revisit.py -> second pass); Sim3 ATE each stage
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$S/hb_$r.txt
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
python restart.py $q --out $run -- --data_root ~/paper/lamaria_data/training --lag 4 --subsample 1 --t1 0 --one_update --no_stereo --loop ${DEV-"--imu_rect --calib calib_devA_rect.npy"} > $S/hb_$r.log 2>&1
[ -s $run.odo ] || cp $run.seg0.odo $run.odo; [ -s $run.loopdb.pkl ] || cp $run.seg0.loopdb.pkl $run.loopdb.pkl
echo "$q base $(ate $run) $(grep -a -c restarting $S/hb_$r.log) restarts"
$S/fx.sh $q $r $run
