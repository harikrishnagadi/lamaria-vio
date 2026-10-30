#!/bin/bash
# final3.sh <seq> <r> <base run> <windows output>: frozen 2026-10-29 b: windows (unchanged) -> pass WITHOUT v4 odo links
# -> revisit.py -> second pass only if revisits; CP score (walks with control points) or Sim3 ATE. DEV/CAL: device B overrides
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; r=$2; run=$3; w=$4
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; cd ~/paper/lamaria_code/maslam
ev(){ if [ -d ~/paper/lamaria_data/training/$q/control_points ]; then cp $1 ~/paper/lamaria_runs/${q}_$2.txt; echo "$q $2: $(bash ~/paper/lamaria_code/eval/score.sh $q $2 2>&1 | grep -a 'CP Score\|Recall @ 1m' | sed 's/.*INFO] //' | tr '\n' ' ')"
      else awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $1 > $1.tum; echo "$q $2: ATE $(evo_ape tum ~/paper/lamaria_runs/${q}_gt.tum $1.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')"; fi; }
W="${DEV---imu_rect --calib calib_devA_rect.npy} --offsets 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 --sift 1500 --contrast 0.01 ${EXTRA-}"
P=$S/f3p_$r.txt
python window_ba.py $run $q $W --span 0 --iters 30 --init $w --drop 10 3 --out $P > $P.log 2>&1
ev $P.first ${TP-}v4np
python revisit.py $run $q $P ${CAL---calib calib_devA_rect.npy} --out $P.rv.loop > $P.rv.log 2>&1
echo "$q $(grep -a 'verified\|loop edges\|moved' $P.rv.log | tr '\n' ' ')"
if grep -q "^verified 0 image pairs" $P.rv.log; then echo "$q no revisits: final = pass"; exit; fi
python window_ba.py $run $q $W --span 0 --iters 30 --init $P.rv.loop --drop 10 3 --revisits $P.rv.loop.revisits.npz --out $S/f3r_$r.txt > $S/f3r_$r.log 2>&1
ev $S/f3r_$r.txt.first ${TP-}v4nr
