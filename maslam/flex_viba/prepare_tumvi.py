"""Clean-room TUM-VI (512_16 EuRoC-format) -> FlexVIO native fisheye directory adapter.

Creates lightweight symlinked directories under --out_root/<seq>/ matching FlexVIO's
native stereo-fisheye input layout (calibration.json, factory_calibration.json,
cam0/, cam1/, imu0/), with zero image copying and zero ground-truth access.

Mathematically, Kalibr/OpenCV equidistant (Kannala-Brandt 4-param k1..k4):
    theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
is an exact special case of RAD_TAN_THIN_PRISM_FISHEYE with k4=k5=p0=p1=s0..s3=0.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot


def adapt_sequence(src_dir: Path, dst_dir: Path) -> None:
    mav = src_dir / "mav0"
    camchain_path = src_dir / "dso" / "camchain.yaml"
    if not mav.is_dir() or not camchain_path.is_file():
        raise FileNotFoundError(f"Missing mav0/ or dso/camchain.yaml in {src_dir}")

    cc = yaml.safe_load(camchain_path.read_text())
    calib = {}
    for c in (0, 1):
        entry = cc[f"cam{c}"]
        assert entry["distortion_model"] == "equidistant", (
            f"Unsupported distortion_model={entry['distortion_model']}"
        )
        fx, fy, cx, cy = [float(x) for x in entry["intrinsics"]]
        k1, k2, k3, k4 = [float(x) for x in entry["distortion_coeffs"]]
        T_ci = np.array(entry["T_cam_imu"], dtype=np.float64)
        T_ic = np.linalg.inv(T_ci)
        q_xyzw = Rot.from_matrix(T_ic[:3, :3]).as_quat().tolist()
        t_xyz = T_ic[:3, 3].tolist()
        calib[f"cam{c}"] = {
            "model": "RAD_TAN_THIN_PRISM_FISHEYE",
            "params": [fx, fy, cx, cy, k1, k2, k3, k4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "T_b_s": {"qvec": q_xyzw, "tvec": t_xyz},
        }

    # TUM-VI imu0/data.csv is already calibrated in SI units (rad/s, m/s^2).
    fc = {
        "ImuCalibrations": [
            {
                "Label": "imu-right",
                "Gyroscope": {
                    "Model": {"RectificationMatrix": np.eye(3).tolist()},
                    "Bias": {"Offset": [0.0, 0.0, 0.0]},
                },
                "Accelerometer": {
                    "Model": {"RectificationMatrix": np.eye(3).tolist()},
                    "Bias": {"Offset": [0.0, 0.0, 0.0]},
                },
            }
        ]
    }

    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "calibration.json").write_text(json.dumps(calib, indent=2))
    (dst_dir / "factory_calibration.json").write_text(json.dumps(fc, indent=2))

    # Symlink cam0/{data,data.csv}, cam1/{data,data.csv}, imu0/data.csv
    links = [
        (dst_dir / "cam0" / "data", mav / "cam0" / "data"),
        (dst_dir / "cam0" / "data.csv", mav / "cam0" / "data.csv"),
        (dst_dir / "cam1" / "data", mav / "cam1" / "data"),
        (dst_dir / "cam1" / "data.csv", mav / "cam1" / "data.csv"),
        (dst_dir / "imu0" / "data.csv", mav / "imu0" / "data.csv"),
    ]
    for link_path, target in links:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        os.symlink(target.resolve(), link_path)

    # Note: verify no GT files are copied/linked inside dst_dir
    print(f"[adapt] {src_dir.name} -> {dst_dir} (T_ic0 |t|={np.linalg.norm(calib['cam0']['T_b_s']['tvec']):.4f}m, "
          f"T_ic1 |t|={np.linalg.norm(calib['cam1']['T_b_s']['tvec']):.4f}m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tumvi_root", default="/Volumes/SSD/paper/drone/tumvi")
    ap.add_argument("--out_root", default="/Volumes/SSD/paper/cross_ds/tumvi_sd")
    ap.add_argument("seqs", nargs="*", help="Sequence folder names (default: all dataset-*_512_16)")
    args = ap.parse_args()

    tumvi_root = Path(args.tumvi_root)
    out_root = Path(args.out_root)
    if args.seqs:
        dirs = [tumvi_root / s for s in args.seqs]
    else:
        dirs = sorted(p for p in tumvi_root.glob("dataset-*_512_16") if (p / "mav0").is_dir())

    for d in dirs:
        short = d.name.replace("dataset-", "").replace("_512_16", "")
        adapt_sequence(d, out_root / short)


if __name__ == "__main__":
    main()
