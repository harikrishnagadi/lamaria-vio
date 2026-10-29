#!/bin/bash
while ! grep -q VO_EXIT ~/lamaria/mapanything_vo.out 2>/dev/null; do sleep 20; done
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lamaria
est=~/lamaria/phase1/R_11_mapanything.txt
LC_ALL=C awk '$NF==0 {printf "%.0f %s %s %s %s %s %s %s\n", $1*1e9,$2,$3,$4,$5,$6,$7,$8}' $est > /tmp/ma_r11.est
d=~/lamaria/data/training/R_11_5cp
mkdir -p ~/lamaria/phase1/eval_r11_mapanything
echo "=== MapAnything R_11 official CP eval ==="
python ~/lamaria/repo/evaluate_wrt_control_points.py --estimate /tmp/ma_r11.est \
  --cp_json_file $d/sparse_gt.json --device_calibration_json $d/aria_calibration.json \
  --output_path ~/lamaria/phase1/eval_r11_mapanything --corresponding_sensor cam0 2>&1 | grep -aE "CP Score|CP Recall|completed|failed"
echo "MA_SCORE_DONE"
