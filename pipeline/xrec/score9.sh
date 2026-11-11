#!/bin/bash
# score9.sh <label>: official control-point score of off_<tag>_<label>.txt for all nine training walks with control points
# (the six sequence walks + R_11, R_12, R_13), one line per walk and the three totals
X=~/paper/lamaria_runs/xrec; tot6=0; totr=0
for p in sequence_1_19:v119 sequence_1_20:v120 sequence_2_11:v211 sequence_3_18:v318 sequence_4_10:v410 sequence_4_11:v411 R_11_5cp:q11 R_12_10cp:q12 R_13_15cp:q13; do
  s=${p%:*}; t=${p#*:}; cp $X/off_${t}_$1.txt ~/paper/lamaria_runs/${s}_$1.txt
  v=$(bash ~/paper/lamaria_code/eval/score.sh $s $1 2>&1 | grep -a "CP Score" | sed 's/.*CP Score: //'); echo "$s $1: $v"
  case $t in q1*) totr=$(echo "$totr + $v" | bc -l);; *) tot6=$(echo "$tot6 + $v" | bc -l);; esac
done
printf "%s TOTAL six %.2f  R_11-13 %.2f  nine %.2f\n" $1 $tot6 $totr $(echo "$tot6 + $totr" | bc -l)
