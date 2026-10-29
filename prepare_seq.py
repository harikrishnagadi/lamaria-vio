#!/usr/bin/env python3
"""Convert a LaMAria ASL sequence into MASt3R-Fusion inputs.

Produces per sequence: unzipped ASL, imu.txt (t_s gx gy gz ax ay az; rad/s, m/s2),
camstamp_cam{0,1}.txt (t_s filename), calib_cam{0,1}.yaml (pinhole + Tic = T_imu_cam).
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def T_from(qvec, tvec):  # qvec = [x, y, z, w]: imu0 is [0,0,0,1] = identity; matches ws2's corrected Tic
    x, y, z, w = qvec
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec
    return T


def main(seq_dir):
    seq_dir = Path(seq_dir)
    seq = seq_dir.name
    z = seq_dir / f"{seq}.zip"
    asl = seq_dir / seq / "aria"
    if not asl.exists():
        print(f"unzipping {z} ...")
        zipfile.ZipFile(z).extractall(seq_dir)
    calib = json.load(open(seq_dir / "pinhole_calibration.json"))
    imu_cal = calib["imu0"]["T_b_s"]
    T_b_imu = T_from(imu_cal["qvec"], imu_cal["tvec"])
    # imu.txt in seconds, rad/s + m/s^2 (config imu_format: custom_rad)
    imu = np.loadtxt(asl / "imu0" / "data.csv", delimiter=",")
    imu[:, 0] /= 1e9
    np.savetxt(seq_dir / "imu.txt", imu, fmt="%.9f")
    for cam in ("cam0", "cam1"):
        c = calib[cam]
        T_b_cam = T_from(c["T_b_s"]["qvec"], c["T_b_s"]["tvec"])
        Tic = np.linalg.inv(T_b_imu) @ T_b_cam
        fx, fy, cx, cy = c["params"]
        w, h = c["resolution"]["width"], c["resolution"]["height"]
        rows = np.loadtxt(asl / cam / "data.csv", delimiter=",", dtype=str)
        with open(seq_dir / f"camstamp_{cam}.txt", "w") as f:
            for ts, name in rows:
                f.write(f"{float(ts) / 1e9:.9f} {name}\n")
        with open(seq_dir / f"calib_{cam}.yaml", "w") as f:
            f.write(f"width: {w}\n")
            f.write(f"height: {h}\n")
            f.write(f"calibration: [{fx}, {fy}, {cx}, {cy}, 0.0, 0.0, 0.0, 0.0]\n")
            f.write("Tic:\n")
            for r in Tic:
                f.write("  - [" + ",".join(f"{v:.8f}" for v in r) + "]\n")
    n0 = len(list((asl / "cam0" / "data").glob("*.png")))
    hz = 1 / np.median(np.diff(imu[:, 0]))
    print(f"{seq}: imu {imu.shape[0]} samples @ ~{hz:.0f} Hz, cam0 {n0} imgs")


if __name__ == "__main__":
    main(sys.argv[1])

