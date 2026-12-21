"""Extract Oxford Newer College 2021 Alphasense stereo+IMU rosbag to EuRoC mav0 + FlexVIO sd layout.

Zero ROS install required (uses pure-Python `rosbags`). Zero ground-truth leakage into sd/ or mav0/.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rot


def extract_bag(bag_path: Path, camchain_yaml: Path, gt_csv: Path, out_euroc: Path, out_sd: Path, out_gt: Path):
    typestore = get_typestore(Stores.ROS1_NOETIC)
    mav = out_euroc / "mav0"
    for sub in ("cam0/data", "cam1/data", "imu0"):
        (mav / sub).mkdir(parents=True, exist_ok=True)

    cam0_rows, cam1_rows, imu_rows = [], [], []
    with Reader(bag_path) as reader:
        conns = [
            c for c in reader.connections
            if c.topic in (
                "/alphasense_driver_ros/cam0/compressed",
                "/alphasense_driver_ros/cam1/compressed",
                "/alphasense_driver_ros/imu",
            )
        ]
        for conn, timestamp, rawdata in reader.messages(connections=conns):
            msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
            ts_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
            if conn.topic.endswith("cam0/compressed"):
                fn = f"{ts_ns}.jpg"
                (mav / "cam0/data" / fn).write_bytes(bytes(msg.data))
                cam0_rows.append((ts_ns, fn))
            elif conn.topic.endswith("cam1/compressed"):
                fn = f"{ts_ns}.jpg"
                (mav / "cam1/data" / fn).write_bytes(bytes(msg.data))
                cam1_rows.append((ts_ns, fn))
            else:
                av = msg.angular_velocity
                la = msg.linear_acceleration
                imu_rows.append((ts_ns, av.x, av.y, av.z, la.x, la.y, la.z))

    cam0_rows.sort()
    cam1_rows.sort()
    imu_rows.sort()

    with open(mav / "cam0/data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        for ts, fn in cam0_rows:
            f.write(f"{ts},{fn}\n")
    with open(mav / "cam1/data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        for ts, fn in cam1_rows:
            f.write(f"{ts},{fn}\n")
    with open(mav / "imu0/data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for r in imu_rows:
            f.write(f"{r[0]},{r[1]:.12f},{r[2]:.12f},{r[3]:.12f},{r[4]:.12f},{r[5]:.12f},{r[6]:.12f}\n")

    # Convert camchain -> FlexVIO calibration.json (exact equidistant == RTTP with k4=k5=p=s=0)
    cc = yaml.safe_load(camchain_yaml.read_text())
    calib = {}
    for c in (0, 1):
        entry = cc[f"cam{c}"]
        assert entry["distortion_model"] == "equidistant"
        fx, fy, cx, cy = [float(x) for x in entry["intrinsics"]]
        k1, k2, k3, k4 = [float(x) for x in entry["distortion_coeffs"]]
        T_ci = np.array(entry["T_cam_imu"], dtype=np.float64)
        T_ic = np.linalg.inv(T_ci)
        calib[f"cam{c}"] = {
            "model": "RAD_TAN_THIN_PRISM_FISHEYE",
            "params": [fx, fy, cx, cy, k1, k2, k3, k4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "T_b_s": {
                "qvec": Rot.from_matrix(T_ic[:3, :3]).as_quat().tolist(),
                "tvec": T_ic[:3, 3].tolist(),
            },
        }
    fc = {
        "ImuCalibrations": [{
            "Label": "imu-right",
            "Gyroscope": {"Model": {"RectificationMatrix": np.eye(3).tolist()}, "Bias": {"Offset": [0.0, 0.0, 0.0]}},
            "Accelerometer": {"Model": {"RectificationMatrix": np.eye(3).tolist()}, "Bias": {"Offset": [0.0, 0.0, 0.0]}},
        }]
    }
    out_sd.mkdir(parents=True, exist_ok=True)
    (out_sd / "calibration.json").write_text(json.dumps(calib, indent=2))
    (out_sd / "factory_calibration.json").write_text(json.dumps(fc, indent=2))
    for lp, tgt in [
        (out_sd / "cam0/data", mav / "cam0/data"),
        (out_sd / "cam0/data.csv", mav / "cam0/data.csv"),
        (out_sd / "cam1/data", mav / "cam1/data"),
        (out_sd / "cam1/data.csv", mav / "cam1/data.csv"),
        (out_sd / "imu0/data.csv", mav / "imu0/data.csv"),
    ]:
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.is_symlink() or lp.exists():
            lp.unlink()
        os.symlink(tgt.resolve(), lp)

    # Convert gt-nc-*.csv (#sec,nsec,x,y,z,qx,qy,qz,qw) -> EuRoC CSV (ts_ns,x,y,z,qw,qx,qy,qz)
    gt_raw = np.loadtxt(gt_csv, delimiter=",", dtype=np.float64)
    out_gt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_gt, "w") as f:
        f.write("#timestamp [ns],tx,ty,tz,qw,qx,qy,qz\n")
        for row in gt_raw:
            ts_ns = int(round(row[0])) * 1_000_000_000 + int(round(row[1]))
            f.write(f"{ts_ns},{row[2]:.9f},{row[3]:.9f},{row[4]:.9f},{row[8]:.9f},{row[5]:.9f},{row[6]:.9f},{row[7]:.9f}\n")

    # Also write Basalt Double-Sphere/KB4 calibration JSON (uses exact kb4 model!)
    ds_cal = {
        "value0": {
            "T_imu_cam": [
                {
                    "px": float(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[0, 3]),
                    "py": float(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[1, 3]),
                    "pz": float(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[2, 3]),
                    "qx": float(Rot.from_matrix(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[:3, :3]).as_quat()[0]),
                    "qy": float(Rot.from_matrix(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[:3, :3]).as_quat()[1]),
                    "qz": float(Rot.from_matrix(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[:3, :3]).as_quat()[2]),
                    "qw": float(Rot.from_matrix(np.linalg.inv(np.array(cc[f"cam{c}"]["T_cam_imu"], dtype=np.float64))[:3, :3]).as_quat()[3]),
                }
                for c in (0, 1)
            ],
            "intrinsics": [
                {
                    "camera_type": "kb4",
                    "intrinsics": {
                        "fx": float(cc[f"cam{c}"]["intrinsics"][0]),
                        "fy": float(cc[f"cam{c}"]["intrinsics"][1]),
                        "cx": float(cc[f"cam{c}"]["intrinsics"][2]),
                        "cy": float(cc[f"cam{c}"]["intrinsics"][3]),
                        "k1": float(cc[f"cam{c}"]["distortion_coeffs"][0]),
                        "k2": float(cc[f"cam{c}"]["distortion_coeffs"][1]),
                        "k3": float(cc[f"cam{c}"]["distortion_coeffs"][2]),
                        "k4": float(cc[f"cam{c}"]["distortion_coeffs"][3]),
                    },
                }
                for c in (0, 1)
            ],
            "resolution": [[720, 540], [720, 540]],
            "calib_accel_bias": [0.0] * 9,
            "calib_gyro_bias": [0.0] * 12,
            "imu_update_rate": 200.0,
            "accel_noise_std": [0.015, 0.015, 0.015],
            "gyro_noise_std": [0.001, 0.001, 0.001],
            "accel_bias_std": [0.001, 0.001, 0.001],
            "gyro_bias_std": [0.0001, 0.0001, 0.0001],
            "cam_time_offset_ns": int(round(float(cc["cam0"].get("timeshift_cam_imu", 0.0)) * 1e9)),
            "vignette": [],
        }
    }
    (out_sd / "basalt_kb4_calib.json").write_text(json.dumps(ds_cal, indent=2))
    print(f"[NC-2021] Extracted cam0={len(cam0_rows)} cam1={len(cam1_rows)} imu={len(imu_rows)} gt={len(gt_raw)} -> {out_euroc} / {out_sd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("camchain")
    ap.add_argument("gt_csv")
    ap.add_argument("name")
    ap.add_argument("--out_root", default="/Volumes/SSD/paper/cross_ds/nc2021")
    args = ap.parse_args()
    r = Path(args.out_root)
    extract_bag(
        Path(args.bag), Path(args.camchain), Path(args.gt_csv),
        r / "euroc" / args.name, r / "sd" / args.name, r / "gt" / f"{args.name}.csv",
    )


if __name__ == "__main__":
    main()
