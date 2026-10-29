#!/bin/bash
# Definitive Table-2 experiment: maslam ATE on all 13 controlled sequences,
# with LiDAR anchoring on the CP-bearing ones (R_11/12/13).
source ~/miniforge3/etc/profile.d/conda.sh
P=~/lamaria/phase1
mkdir -p $P/table2
ate() {  # ate <seq> <traj(ns-or-s)> <label>
  conda activate lamaria
  d=~/lamaria/data/training/$1
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", ($1>1e12?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $2 > /tmp/t2est.tum
  LC_ALL=C awk '{printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $d/pgt.txt > /tmp/t2gt.tum
  sim3=$(evo_ape tum /tmp/t2gt.tum /tmp/t2est.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  se3=$(evo_ape tum /tmp/t2gt.tum /tmp/t2est.tum -a --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  echo -e "$1\t$3\t${sim3:--}\t${se3:--}" >> $P/table2/results.tsv
  echo "[$1/$3] Sim3=$sim3 SE3=$se3"
}
printf "seq\tvariant\tate_sim3\tate_se3\n" > $P/table2/results.tsv

for s in R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium R_06_medium R_07_medium R_08_hard R_09_hard R_10_hard; do
  echo "===== $s odometry ====="
  conda activate bakeoff; cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --out $P/table2/${s}_odo.txt > $P/table2/${s}_odo.log 2>&1
  ate $s $P/table2/${s}_odo.txt odo
done

for s in R_11_5cp R_12_10cp R_13_15cp; do
  echo "===== $s odometry ====="
  conda activate bakeoff; cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --out $P/table2/${s}_odo.txt > $P/table2/${s}_odo.log 2>&1
  ate $s $P/table2/${s}_odo.txt odo
  echo "===== $s georef ====="
  conda activate lamaria
  d=~/lamaria/data/training/$s
  cd $d
  LC_ALL=C awk '{print ($1>1e12?$1/1e9:$1),$2,$3,$4,$5,$6,$7,$8}' $P/table2/${s}_odo.txt > /tmp/${s}_kf.txt
  python ~/lamaria/maslam/densify.py /tmp/${s}_kf.txt camstamp_cam0.txt /tmp/${s}_dense.txt
  mkdir -p $P/table2/eval_${s}
  python ~/lamaria/repo/evaluate_wrt_control_points.py --estimate /tmp/${s}_dense.txt \
    --cp_json_file sparse_gt.json --device_calibration_json aria_calibration.json \
    --output_path $P/table2/eval_${s} --corresponding_sensor cam0 > /dev/null 2>&1
  python ~/lamaria/maslam/make_georef.py $s $P/table2/eval_${s} $P/table2/georef_${s}.json /tmp/${s}_kf.txt
  echo "===== $s anchored ====="
  conda activate bakeoff; cd ~/lamaria/maslam
  python run_slam.py --seq $s --raw_metric --anchor $P/table2/georef_${s}.json --out $P/table2/${s}_anchored.txt > $P/table2/${s}_anch.log 2>&1
  ate $s $P/table2/${s}_anchored.txt anchored
done
echo "TABLE2_DONE"
column -t $P/table2/results.tsv
