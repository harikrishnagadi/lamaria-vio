#!/bin/bash
# bz.sh <seq> <tag>: Basalt VIO (visloc-rs port, VIO only, device refinement ON) as the base, then our BA unchanged:
# vio_to_db.py -> SIFT windows (frozen b settings) -> final3.sh (pass without odo links, revisits); ATE + CP score
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; V=${V:-~/paper/lamaria_code/visloc_run/vio_ref}   # V, TP (score-tag prefix): env overrides
case $q in R_08*|R_09*|R_10*|sequence_1_19|sequence_1_20) cal=calib_devB_rect.npy;; *) cal=calib_devA_rect.npy;; esac
until grep -q "^$q vio done" $V/all.out 2>/dev/null; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ate(){ awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}'; }
cp(){ [ -d ~/paper/lamaria_data/training/$q/control_points ] || return; command cp $1 ~/paper/lamaria_runs/${q}_$2.txt; bash ~/paper/lamaria_code/eval/score.sh $q $2 2>&1 | grep -a 'CP Score' | sed 's/.*INFO] //' | tr '\n' ' '; }
run=$S/bzr_$r.txt
T0=$(date +%s); el(){ echo "[$(( $(date +%s) - T0 )) s]"; }
python vio_to_db.py $V/$q.tum $q --out $run > $S/bzr_$r.db.log 2>&1 || { echo "$q adapter failed: $(tail -2 $S/bzr_$r.db.log)"; exit 1; }
echo "$(el) $q basalt base ATE $(ate $run) $(cp $run ${TP-}bzrbase) | $(cat $S/bzr_$r.db.log)"
python window_ba.py $run $q --imu_rect --calib $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01 --loops --out $S/bzrw_$r.txt > $S/bzrw_$r.log 2>&1
w=$S/bzrw_$r.txt.first.loop; [ -s $w ] || w=$S/bzrw_$r.txt.first
echo "$(el) $q basalt windows ATE $(ate $w) $(cp $w ${TP-}bzrwin)"
DEV="--imu_rect --calib $cal" CAL="--calib $cal" $S/final3.sh $q bzr$r $run $w | while read -r l; do echo "$(el) $l"; done
for f in $S/f3p_bzr$r.txt.first $S/f3r_bzr$r.txt.first; do [ -s $f ] && echo "$q $(basename $f) ATE $(ate $f)"; done
