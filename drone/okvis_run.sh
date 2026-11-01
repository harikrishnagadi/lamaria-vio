#!/bin/zsh
# okvis_run.sh <seq> [root]: OKVIS2 (ext/okvis2, VI-SLAM, its own EuRoC defaults: IMU noise, frontend, estimator) on a prepared
# drone flight: the same undistorted images, timestamps and camera calibration our pipeline and Basalt read (pinhole, no
# distortion; T_SC = our Tic), saturation limits raised for racing; its live per-frame trajectory -> ATE vs ground truth
s=$1; P=${2:-$HOME/paper/drone/prep}; O=$P/$s/okvis; mkdir -p $O; K=~/paper/ext/okvis2
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
python - $P/$s $O/okvis.yaml <<'PY'
import sys, yaml, re
d, out = sys.argv[1], sys.argv[2]
base = open(__import__("os").path.expanduser("~/paper/ext/okvis2/config/euroc.yaml")).read()
cams = []
for c in (0, 1):
    y = yaml.safe_load(open(f"{d}/calib_cam{c}.yaml")); fx, fy, cx, cy = y["calibration"][:4]
    T = ", ".join(f"{v:.10f}" for r in y["Tic"] for v in r)
    cams.append(f"     - {{T_SC: [{T}],\n        image_dimension: [{y['width']}, {y['height']}],\n        distortion_coefficients: [0.0, 0.0, 0.0, 0.0],\n"
                f"        distortion_type: radialtangential,\n        focal_length: [{fx}, {fy}],\n        principal_point: [{cx}, {cy}],\n"
                f"        camera_type: gray,\n        slam_use: okvis}}\n")
head, rest = base.split("# additional camera parameters", 1)
txt = "%YAML:1.0\ncameras:\n" + "\n".join(cams) + "\n# additional camera parameters" + rest
txt = re.sub(r"a_max: [0-9.]+", "a_max: 160.0", txt); txt = re.sub(r"g_max: [0-9.]+", "g_max: 34.9", txt)   # racing: up to ~2000 deg/s
txt = re.sub(r"a0: \[[^\]]*\]", "a0: [ 0.0, 0.0, 0.0 ]", txt)   # EuRoC's ADIS bias does not apply
open(out, "w").write(txt)
PY
export GLOG_minloglevel=2; T0=$(date +%s)
$K/build/okvis_app_synchronous $O/okvis.yaml $P/$s/basalt/mav0/ > $O/okvis.log 2>&1
csv=$P/$s/basalt/mav0/okvis2-slam_trajectory.csv
[ -s $csv ] || { echo "$s okvis failed: $(tail -2 $O/okvis.log)"; exit 1; }
mv $csv $O/; rm -f $P/$s/basalt/mav0/okvis2-slam-final_*.csv
awk -F, 'NR>1 && $1+0>0 {printf "%.9f %s %s %s %s %s %s %s\n", $1/1e9, $2, $3, $4, $5, $6, $7, $8}' $O/okvis2-slam_trajectory.csv > $O/okvis.tum
python ~/paper/lamaria_code/drone/ate.py $P/$s/gt.tum okvis2=$O/okvis.tum | sed "s/^/$s /"
echo "$s okvis2 time $(( $(date +%s) - T0 )) s"
