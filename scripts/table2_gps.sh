#!/bin/bash
# Definitive Table-2 experiment, CP-FREE: for each of the 13 controlled sequences:
# odometry -> GPS georef (from VRS GNSS) -> LiDAR-anchored -> ATE for both variants.
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1/table2
mkdir -p $P
printf "seq\tvariant\tate_sim3\tate_se3\tnote\n" > $P/results.tsv
ate() {
  conda activate lamaria
  d=~/lamaria/data/training/$1
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e7?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $2 > /tmp/t2e.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/t2g.tum
  s3=$(evo_ape tum /tmp/t2g.tum /tmp/t2e.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  e3=$(evo_ape tum /tmp/t2g.tum /tmp/t2e.tum -a --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$3" "${s3:--}" "${e3:--}" "$4" >> $P/results.tsv
  echo "[$1/$3] Sim3=$s3 SE3=$e3 $4"
}
SEQS="${@:-R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium}"
for s in $SEQS; do
  echo "########## $s ##########"
  conda activate bakeoff; cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --out $P/${s}_odo.txt > $P/${s}_odo.log 2>&1
  ate $s $P/${s}_odo.txt odo ""
  # GPS georef (CP-free)
  conda activate lamaria
  note=""
  if python ~/lamaria/maslam/gps_georef.py $s ~/lamaria/vrs/$s.vrs $P/${s}_odo.txt $P/georef_${s}.json > $P/${s}_georef.log 2>&1; then
    conda activate bakeoff; cd ~/lamaria/maslam
    python run_slam.py --seq $s --raw_metric --anchor $P/georef_${s}.json --out $P/${s}_anchored.txt > $P/${s}_anch.log 2>&1
    na=$(grep -ac "\[ANCHOR\]" $P/${s}_anch.log)
    ate $s $P/${s}_anchored.txt anchored "anchors=$na"
  else
    printf "%s\tanchored\t-\t-\tgeoref_failed\n" "$s" >> $P/results.tsv
    echo "[$s] georef FAILED (see ${s}_georef.log)"
  fi
done
echo "TABLE2_GPS_DONE"
column -t $P/results.tsv
