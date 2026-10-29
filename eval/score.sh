#!/bin/bash
# score.sh <seq> <run>: LaMAria control-point score of lamaria_runs/<seq>_<run>.txt (ns, world_from_imu) in the official evaluator
seq=$1; run=$2; D=~/paper/lamaria_data/training/$seq
docker run --rm --platform linux/amd64 -v $D:/data:ro -v ~/paper/lamaria_runs:/runs lamaria-eval \
  python -m evaluate_wrt_control_points --estimate /runs/${seq}_$run.txt --cp_json_file /data/control_points/$seq.json \
  --device_calibration_json /data/aria_calibration.json --corresponding_sensor imu --output_path /runs/score/${seq}_$run 2>&1 \
  | grep -a "CP Score\|CP Recall\|rror" | sed "s/^/$seq $run: /"
