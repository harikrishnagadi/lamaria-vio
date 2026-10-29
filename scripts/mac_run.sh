#!/bin/bash
# Mac (M5 Pro) port of allseq.sh's score_one: fetch seq from the Air if missing, run vio_isam, score Sim3 ATE.
# usage: mac_run.sh <seq> <tag> [extra vio_isam args...]
seq=$1; tag=$2; shift 2
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lamaria
D=~/paper/lamaria_data/training; O=~/paper/lamaria_runs; mkdir -p $D $O
[ -d $D/$seq/$seq/aria ] || rsync -a --exclude "*.zip" air:/Volumes/SSD/lamaria_data/training/$seq $D/ || { echo "ROW $seq $tag FETCH_FAIL"; exit 1; }
cd ~/paper/lamaria_code/maslam
/usr/bin/time -p python vio_isam.py --seq $seq --data_root $D --lag 4 --subsample 1 "$@" --out $O/${seq}_$tag.txt > $O/${seq}_$tag.log 2>&1
LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $O/${seq}_$tag.txt > $O/${seq}_$tag.tum
LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $D/$seq/pgt.txt > $O/${seq}_gt.tum
v=$(evo_ape tum $O/${seq}_gt.tum $O/${seq}_$tag.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
echo "ROW $seq $tag ${v:-FAIL} $(grep -a '^real' $O/${seq}_$tag.log)" | tee -a $O/results.txt
