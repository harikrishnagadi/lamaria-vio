#!/usr/bin/env python3
"""Put one drone flight (EuRoC MAV or UZH-FPV Snapdragon) in the layout our online pipeline reads, as prepare_seq.py does
for LaMAria: <root>/<seq>/{imu.txt, camstamp_cam{0,1}.txt, calib_cam{0,1}.yaml (pinhole + Tic = T_imu_cam)}, the
images undistorted to that pinhole in <root>/<seq>/<seq>/aria/cam{c}/data/, and the ground truth as <root>/<seq>/gt.tum
(seconds, world_from_imu). For Basalt: <root>/<seq>/basalt/mav0 (EuRoC layout) and basalt_calib.json.

EuRoC: Basalt runs on the raw images with its release double-sphere calibration (visloc-rs
benchmarks/basalt/release_inputs/euroc_ds_calib.json); ours undistorts EuRoC's radtan model (mav0/cam*/sensor.yaml).
UZH-FPV: the Kalibr equidistant (fisheye) model is undistorted to a pinhole for both; visloc-rs's Basalt port reads only
double sphere, and a pinhole is double sphere with xi = alpha = 0. Camera times are moved to the IMU clock by Kalibr's
timeshift_cam_imu. Nothing here is fitted to ground truth.

usage: prep_drone.py euroc <mav0 parent dir> <root>      e.g. prep_drone.py euroc ~/paper/drone/euroc/MH_01_easy ~/paper/drone/prep
       prep_drone.py uzhfpv <flight .zip> <calib .zip> <root>
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

EUROC_DS = Path.home() / "paper/ext/visloc-rs/benchmarks/basalt/release_inputs/euroc_ds_calib.json"


def undistorter(K, D, size, fisheye):
    """maps to a pinhole that keeps only valid pixels (alpha / balance 0), and that pinhole"""
    if fisheye:
        Kn = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, np.eye(3), balance=0.0)
        m = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, size, cv2.CV_32FC1)
    else:
        Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, size, 0.0, size)
        m = cv2.initUndistortRectifyMap(K, D, None, Kn, size, cv2.CV_32FC1)
    return m, Kn


def write_ours(out, seq, cams, imu, gt):
    """cams: per camera (times s, names, source image paths, K, D, fisheye, size, T_imu_cam); imu: (n, 7) s, rad/s, m/s^2"""
    d = out / seq
    np.savetxt(d / "imu.txt", imu, fmt="%.9f")
    np.savetxt(d / "gt.tum", gt, fmt="%.9f")
    Kns = []
    for c, (ts, names, srcs, K, D, fisheye, size, Tic) in enumerate(cams):
        (mx, my), Kn = undistorter(K, D, size, fisheye)
        Kns.append(Kn)
        img = d / seq / "aria" / f"cam{c}" / "data"
        img.mkdir(parents=True, exist_ok=True)
        for name, src in zip(names, srcs):
            if not (img / name).exists():
                cv2.imwrite(str(img / name), cv2.remap(cv2.imread(str(src), cv2.IMREAD_GRAYSCALE), mx, my, cv2.INTER_LINEAR))
        with open(d / f"camstamp_cam{c}.txt", "w") as f:
            f.writelines(f"{t:.9f} {n}\n" for t, n in zip(ts, names))
        with open(d / f"calib_cam{c}.yaml", "w") as f:
            f.write(f"width: {size[0]}\nheight: {size[1]}\n")
            f.write(f"calibration: [{Kn[0, 0]}, {Kn[1, 1]}, {Kn[0, 2]}, {Kn[1, 2]}, 0.0, 0.0, 0.0, 0.0]\nTic:\n")
            f.writelines("  - [" + ",".join(f"{v:.10f}" for v in r) + "]\n" for r in Tic)
    return Kns


def pose_json(T):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return dict(px=T[0, 3], py=T[1, 3], pz=T[2, 3], qx=q[0], qy=q[1], qz=q[2], qw=q[3])


def euroc(src, root):
    src, seq = Path(src), Path(src).name
    m = src / "mav0"
    out = root / seq
    out.mkdir(parents=True, exist_ok=True)
    imu = np.loadtxt(m / "imu0" / "data.csv", delimiter=",", comments="#")
    imu[:, 0] /= 1e9
    g = np.loadtxt(m / "state_groundtruth_estimate0" / "data.csv", delimiter=",", comments="#")
    gt = np.c_[g[:, 0] / 1e9, g[:, 1:4], g[:, 5:8], g[:, 4]]   # wxyz -> xyzw
    cams = []
    for c in (0, 1):
        s = yaml.safe_load(open(m / f"cam{c}" / "sensor.yaml"))
        rows = np.loadtxt(m / f"cam{c}" / "data.csv", delimiter=",", dtype=str, comments="#")
        fu, fv, cu, cv = s["intrinsics"]
        K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]])
        cams.append((rows[:, 0].astype(float) / 1e9, rows[:, 1], [m / f"cam{c}" / "data" / n for n in rows[:, 1]], K,
                     np.array(s["distortion_coefficients"], float), False, tuple(s["resolution"]),
                     np.array(s["T_BS"]["data"], float).reshape(4, 4)))
    write_ours(root, seq, cams, imu, gt)
    b = out / "basalt"
    b.mkdir(exist_ok=True)
    if not (b / "mav0").is_symlink():
        (b / "mav0").symlink_to(m)
    shutil.copy(EUROC_DS, out / "basalt_calib.json")
    return seq


def uzhfpv(zpath, cpath, root):
    zpath = Path(zpath)
    seq = zpath.name.replace("_snapdragon_with_gt.zip", "")
    out = root / seq
    raw = out / "raw"
    if not (raw / "imu.txt").exists():
        zipfile.ZipFile(zpath).extractall(raw)
    with zipfile.ZipFile(cpath) as z:
        name = next(n for n in z.namelist() if "camchain-imucam" in n)
        cc = yaml.safe_load(z.read(name))
        iy = yaml.safe_load(z.read(next(n for n in z.namelist() if n.endswith("/imu.yaml"))))
    imu = np.loadtxt(raw / "imu.txt", comments="#")[:, 1:8]
    gt = np.loadtxt(raw / "groundtruth.txt", comments="#")
    cams = []
    for c, lst in ((0, "left_images.txt"), (1, "right_images.txt")):
        k = cc[f"cam{c}"]
        rows = np.loadtxt(raw / lst, dtype=str, comments="#")
        fu, fv, cu, cv = k["intrinsics"]
        K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]])
        names = [Path(n).name for n in rows[:, 2]]
        cams.append((rows[:, 1].astype(float) + k["timeshift_cam_imu"], names, [raw / n for n in rows[:, 2]], K,
                     np.array(k["distortion_coeffs"], float), True, tuple(k["resolution"]),
                     np.linalg.inv(np.array(k["T_cam_imu"], float))))
    # stereo pairs share an index: pair by timestamp (the right list can start a frame later), drop the unpaired
    tl, tr = cams[0][0], cams[1][0]
    j = np.clip(np.searchsorted(tr, tl), 1, len(tr) - 1)
    j = np.where(np.abs(tr[j - 1] - tl) < np.abs(tr[j] - tl), j - 1, j)
    keep = np.abs(tr[j] - tl) < 0.005
    pick = [np.nonzero(keep)[0], j[keep]]
    cams = [(ts[ix], [nm[i] for i in ix], [sr[i] for i in ix], *rest) for (ts, nm, sr, *rest), ix in zip(cams, pick)]
    Kns = write_ours(root, seq, cams, imu, gt)
    # Basalt: EuRoC layout over the undistorted images (ns), IMU in ns, a pinhole as double sphere (xi = alpha = 0)
    b = out / "basalt" / "mav0"
    for c in (0, 1):
        (b / f"cam{c}").mkdir(parents=True, exist_ok=True)
        if not (b / f"cam{c}" / "data").is_symlink():
            (b / f"cam{c}" / "data").symlink_to(out / seq / "aria" / f"cam{c}" / "data")
        with open(b / f"cam{c}" / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            f.writelines(f"{int(round(t * 1e9))},{nm}\n" for t, nm in zip(cams[0][0], cams[c][1]))   # Basalt pairs stereo by timestamp: the left's
    (b / "imu0").mkdir(exist_ok=True)
    with open(b / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        f.writelines(f"{int(round(r[0] * 1e9))}," + ",".join(f"{v:.9f}" for v in r[1:]) + "\n" for r in imu)
    size = cams[0][6]
    calib = dict(value0=dict(
        T_imu_cam=[pose_json(cams[c][7]) for c in (0, 1)],
        intrinsics=[dict(camera_type="ds", intrinsics=dict(fx=Kn[0, 0], fy=Kn[1, 1], cx=Kn[0, 2], cy=Kn[1, 2], xi=0.0, alpha=0.0)) for Kn in Kns],
        resolution=[list(size), list(size)], vignette=[],
        calib_accel_bias=[0.0] * 9, calib_gyro_bias=[0.0] * 12, imu_update_rate=float(iy["update_rate"]),
        accel_noise_std=[iy["accelerometer_noise_density"]] * 3, gyro_noise_std=[iy["gyroscope_noise_density"]] * 3,
        accel_bias_std=[iy["accelerometer_random_walk"]] * 3, gyro_bias_std=[iy["gyroscope_random_walk"]] * 3,
        T_mocap_world=pose_json(np.eye(4)), T_imu_marker=pose_json(np.eye(4)),
        mocap_time_offset_ns=0, mocap_to_imu_offset_ns=0, cam_time_offset_ns=0))
    json.dump(calib, open(out / "basalt_calib.json", "w"), indent=2)
    shutil.rmtree(raw / "img", ignore_errors=True)   # the undistorted copies are what both read
    return seq


if __name__ == "__main__":
    kind = sys.argv[1]
    seq = euroc(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()) if kind == "euroc" else \
        uzhfpv(Path(sys.argv[2]).resolve(), sys.argv[3], Path(sys.argv[4]).resolve())   # absolute: the symlinks must resolve from anywhere
    print(seq)
