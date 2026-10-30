#!/bin/bash
# onl.sh <seq> <tag> <span> <every> [extra window_ba args]: causal windows on the Basalt base; ATE (or CP) of .causal and .first
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; t=$2; sp=$3; ev=$4; shift 4
case $q in R_08*|R_09*|R_10*) cal=calib_devB_rect.npy;; *) cal=calib_devA_rect.npy;; esac
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
o=$S/onl_${t}_s${sp}e${ev}${OTAG-}.txt; T0=$(date +%s)
python window_ba.py $S/bzr_$t.txt $q --imu_rect --calib $cal --odo_sigma 0.01 0.02 --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 \
  --sift 1500 --contrast 0.01 --span $sp --every $ev --causal "$@" --out $o > $o.log 2>&1
sc(){ if [ -d ~/paper/lamaria_data/training/$q/control_points ]; then cp $1 ~/paper/lamaria_runs/${q}_onl$2.txt; bash ~/paper/lamaria_code/eval/score.sh $q onl$2 2>&1 | grep -a 'CP Score' | sed 's/.*INFO] //'
  else awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; echo "ATE $(evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')"; fi; }
echo "$q $t span $sp every $ev ${OTAG-}: causal $(sc $o.causal c) | first $(sc $o.first f) | vio $(sc $S/bzr_$t.txt v) | $(grep -a 'wrote.*causal' $o.log | cut -d: -f2-) [$(( $(date +%s) - T0 )) s]"
