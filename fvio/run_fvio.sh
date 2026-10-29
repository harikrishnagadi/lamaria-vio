#!/bin/bash
# FoundationVIO (MPS port in ~/paper/ext/FoundationVIO) on one LaMAria sequence, scored like mac_run.sh.
# usage: run_fvio.sh <seq> <tag> [extra foundation_vio.run args, e.g. --set model.model_id=depth-anything/DA3-LARGE-1.1]
seq=$1; tag=$2; shift 2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate fvio
O=~/paper/lamaria_runs; mkdir -p $O/fvio
[ -d ~/paper/lamaria_data/fvio/$seq ] || python ~/paper/lamaria_code/fvio/to_fvio.py $seq
cd $O/fvio
/usr/bin/time -p python -m foundation_vio.run --config ~/paper/lamaria_code/fvio/lamaria.yaml --sequence $seq "$@" > $O/fvio/${seq}_$tag.log 2>&1
run=$(sed -n 's/^Trajectories and clouds saved to //p' $O/fvio/${seq}_$tag.log | tail -1)
grep -v '^#' $O/fvio/$run/tum_poses.csv > $O/${seq}_$tag.tum
[ -f $O/${seq}_gt.tum ] || LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' ~/paper/lamaria_data/training/$seq/pgt.txt > $O/${seq}_gt.tum
v=$(evo_ape tum $O/${seq}_gt.tum $O/${seq}_$tag.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
echo "ROW $seq $tag ${v:-FAIL} $(grep -a '^real' $O/fvio/${seq}_$tag.log)" | tee -a $O/results.txt
