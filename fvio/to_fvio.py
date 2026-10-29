"""LaMAria sequence -> FoundationVIO 'default' dataset layout (configs: fvio/lamaria.yaml).

<out>/<seq>/images/cam0/<s>_<ns>.png   symlinks to the rectified pinhole SLAM frames (FoundationVIO parses s_ns)
<out>/<seq>/imu.csv                    imu0 with a header row (FoundationVIO's read_csv eats the first line)
<out>/<seq>/kalibr_imucam_chain.yaml   cam0: T_cam_imu = inv(Tic), pinhole intrinsics, timeshift 0
<out>/<seq>/kalibr_imu_chain.yaml      v4's IMU noise (maslam/imu.py DEFAULT_NOISE)

usage: python to_fvio.py R_11_5cp [--cam 0]
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--data_root", default=str(Path.home() / "paper/lamaria_data/training"))
ap.add_argument("--out", default=str(Path.home() / "paper/lamaria_data/fvio"))
a = ap.parse_args()

src = Path(a.data_root) / a.seq
aria = src / a.seq / "aria"
dst = Path(a.out) / a.seq
img_dir = dst / "images" / f"cam{a.cam}"
img_dir.mkdir(parents=True, exist_ok=True)

rows = np.loadtxt(aria / f"cam{a.cam}" / "data.csv", delimiter=",", dtype=str, comments="#")
for ts, name in rows:
    link = img_dir / f"{int(ts) // 1_000_000_000}_{int(ts) % 1_000_000_000:09d}.png"
    if not link.exists():
        link.symlink_to(aria / f"cam{a.cam}" / "data" / name)

imu = np.loadtxt(aria / "imu0" / "data.csv", delimiter=",", comments="#")
with open(dst / "imu.csv", "w") as f:
    f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
    for r in imu:
        f.write(f"{int(r[0])}," + ",".join(f"{v:.9f}" for v in r[1:]) + "\n")

c = yaml.safe_load(open(src / f"calib_cam{a.cam}.yaml"))
T_cam_imu = np.linalg.inv(np.array(c["Tic"], dtype=np.float64))  # Tic = T_imu_cam (factory)
chain = {"cam0": {"T_cam_imu": T_cam_imu.tolist(), "intrinsics": [float(v) for v in c["calibration"][:4]],
                  "resolution": [c["width"], c["height"]], "camera_model": "pinhole", "timeshift_cam_imu": 0.0}}
yaml.safe_dump(chain, open(dst / "kalibr_imucam_chain.yaml", "w"), default_flow_style=None)
acc_n, gyr_n, acc_rw, gyr_rw = 2.0e-3, 2.0e-4, 1.0e-3, 1.9e-5  # maslam/imu.py DEFAULT_NOISE order: an, gn, abrw, gbrw
yaml.safe_dump({"imu0": {"accelerometer_noise_density": acc_n, "accelerometer_random_walk": acc_rw,
                         "gyroscope_noise_density": gyr_n, "gyroscope_random_walk": gyr_rw, "update_rate": 1000.0}},
               open(dst / "kalibr_imu_chain.yaml", "w"))

assert len(list(img_dir.iterdir())) == len(rows) and np.allclose(np.linalg.inv(T_cam_imu), c["Tic"])
print(f"{a.seq}: {len(rows)} frames, {len(imu)} imu rows -> {dst}")
