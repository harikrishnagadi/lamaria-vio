#!/bin/bash
# score6.sh <label>: official CP score of the six visloc-rs training walks from the graph output xrec/off_<tag>_<label>.txt
cd ~/paper; docker info > /dev/null 2>&1 || { orb start > /dev/null 2>&1; sleep 20; }
for p in sequence_1_19:v119 sequence_1_20:v120 sequence_2_11:v211 sequence_3_18:v318 sequence_4_10:v410 sequence_4_11:v411; do
  s=${p%%:*}; t=${p##*:}; cp lamaria_runs/xrec/off_${t}_$1.txt lamaria_runs/${s}_$1.txt
  bash lamaria_code/eval/score.sh $s $1 | grep -a "CP Score" | sed -E 's/\[.*INFO\] //'
done
