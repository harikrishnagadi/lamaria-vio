#!/bin/bash
# ex.sh <seq> <tag> <device calib npy>: frozen 2026-10-29 b on one extra training walk: v4 + restart -> SIFT windows (--loops)
# -> final3.sh (pass without odo links, revisits, second pass only with revisits); CP score + Sim3 ATE at each output
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; cal=$3; run=$S/hb_$r.txt
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
python restart.py $q --out $run -- --data_root ~/paper/lamaria_data/training --lag 4 --subsample 1 --t1 0 --one_update --no_stereo --loop --imu_rect --calib $cal > $S/hb_$r.log 2>&1
[ -s $run.odo ] || cp $run.seg0.odo $run.odo; [ -s $run.loopdb.pkl ] || cp $run.seg0.loopdb.pkl $run.loopdb.pkl
echo "$q base ATE $(ate $run) $(grep -a -c restarting $S/hb_$r.log) restarts"
python window_ba.py $run $q --imu_rect --calib $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01 --loops --out $S/fxw_$r.txt > $S/fxw_$r.log 2>&1
w=$S/fxw_$r.txt.first.loop; [ -s $w ] || w=$S/fxw_$r.txt.first
echo "$q windows ATE $(ate $w) | $(grep -a 'matching:' $S/fxw_$r.log)"
DEV="--imu_rect --calib $cal" CAL="--calib $cal" $S/final3.sh $q $r $run $w
for f in $S/f3p_$r.txt.first $S/f3r_$r.txt.first; do [ -s $f ] && echo "$q $(basename $f) ATE $(ate $f)"; done
