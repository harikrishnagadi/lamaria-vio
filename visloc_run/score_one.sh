#!/bin/bash
# [SEQ=<seq>] score_one.sh <estimate.txt (TUM, ns)> <variant>: copy to lamaria_runs as <seq>_visloc_<variant>.txt, CP score + Sim3 ATE
set -e; S=${SEQ:-R_13_15cp}; RUNS=~/paper/lamaria_runs; out=$RUNS/${S}_visloc_$2
cp "$1" $out.txt
awk '!/^#/ && NF>=8 {printf "%.9f %s %s %s %s %s %s %s\n", $1*1e-9, $2,$3,$4,$5,$6,$7,$8}' $out.txt > ${out}_s.tum
echo "$2: $(wc -l < $out.txt) poses"
~/paper/lamaria_code/eval/score.sh $S visloc_$2
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
evo_ape tum $RUNS/${S}_gt.tum ${out}_s.tum -as --t_max_diff 0.001 2>&1 | grep -E "rmse|max|mean|Found"
