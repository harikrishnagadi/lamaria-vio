#!/bin/bash
# Full chain for one training twin: odometry -> CP eval -> georef -> anchored -> CP eval
seq=$1
source ~/miniforge3/etc/profile.d/conda.sh
D=~/lamaria/data/training/$seq
P=~/lamaria/phase1
cd ~/lamaria/maslam
echo "=== [$seq] ODOMETRY ==="
conda activate bakeoff
python run_slam.py --seq $seq --raw_metric --out $P/${seq}_odo.txt
conda activate lamaria
cd $D
LC_ALL=C awk '{print $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $P/${seq}_odo.txt > /tmp/${seq}_kf.txt
python ~/lamaria/maslam/densify.py /tmp/${seq}_kf.txt camstamp_cam0.txt /tmp/${seq}_dense.txt
mkdir -p $P/eval_${seq}_odo
python ~/lamaria/repo/evaluate_wrt_control_points.py --estimate /tmp/${seq}_dense.txt \
  --cp_json_file sparse_gt.json --device_calibration_json aria_calibration.json \
  --output_path $P/eval_${seq}_odo --corresponding_sensor cam0 2>&1 | grep -aiE "CP Score|CP Recall"
python ~/lamaria/maslam/make_georef.py $seq $P/eval_${seq}_odo $P/georef_${seq}.json /tmp/${seq}_kf.txt
echo "=== [$seq] ANCHORED ==="
conda activate bakeoff
cd ~/lamaria/maslam
python run_slam.py --seq $seq --raw_metric --anchor $P/georef_${seq}.json --out $P/${seq}_anchored.txt
conda activate lamaria
cd $D
LC_ALL=C awk '{print $1/1e9,$2,$3,$4,$5,$6,$7,$8}' $P/${seq}_anchored.txt > /tmp/${seq}_akf.txt
python ~/lamaria/maslam/densify.py /tmp/${seq}_akf.txt camstamp_cam0.txt /tmp/${seq}_adense.txt
mkdir -p $P/eval_${seq}_anchored
python ~/lamaria/repo/evaluate_wrt_control_points.py --estimate /tmp/${seq}_adense.txt \
  --cp_json_file sparse_gt.json --device_calibration_json aria_calibration.json \
  --output_path $P/eval_${seq}_anchored --corresponding_sensor cam0 2>&1 | grep -aiE "CP Score|CP Recall"
echo "=== [$seq] CHAIN_DONE ==="
