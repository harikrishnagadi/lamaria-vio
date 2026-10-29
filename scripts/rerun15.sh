#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1/table2
# R_02 R_03 R_05: retry georef (guards+ts fix) + anchored if georef succeeds
# R_01 R_04: anchored rerun with hill-climbing relocalization
for s in R_05_medium R_04_medium R_01_easy R_02_easy R_03_easy; do
  echo "##### rerun $s #####"
  conda activate lamaria
  d=~/lamaria/data/training/$s
  if python ~/lamaria/maslam/gps_georef.py $s ~/lamaria/vrs/$s.vrs $P/${s}_odo.txt $P/georef_${s}.json > $P/${s}_georef.log 2>&1; then
    conda activate bakeoff; cd ~/lamaria/maslam
    python run_slam.py --seq $s --raw_metric --anchor $P/georef_${s}.json --out $P/${s}_anchored.txt > $P/${s}_anch.log 2>&1
    echo "$s anchored: $(grep -ac '\[ANCHOR\]' $P/${s}_anch.log) anchors; reloc: $(grep -a 'georef locked' $P/${s}_anch.log | tail -1)"
  else
    echo "$s georef: $(tail -1 $P/${s}_georef.log)"
  fi
done
# recompute all ATEs with fixed ts heuristic
conda activate lamaria
printf "seq\tvariant\tate_sim3\tate_se3\n" > $P/results_v2.tsv
for s in R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium; do
  d=~/lamaria/data/training/$s
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/g.tum
  for v in odo anchored; do
    f=$P/${s}_${v}.txt; [ -s $f ] || continue
    LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $f > /tmp/e.tum
    s3=$(evo_ape tum /tmp/g.tum /tmp/e.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
    e3=$(evo_ape tum /tmp/g.tum /tmp/e.tum -a --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
    printf "%s\t%s\t%s\t%s\n" "$s" "$v" "${s3:--}" "${e3:--}" >> $P/results_v2.tsv
  done
done
echo RERUN15_DONE; column -t $P/results_v2.tsv
