"""Clean-room EuRoC MAV (ASL format) -> FlexVIO directory adapter.

Creates lightweight symlinked directories under --out_root/<seq>/ matching FlexVIO's
multi-camera input layout (calibration.json with PINHOLE_RADTAN, factory_calibration.json,
cam0/, cam1/, imu0/), with zero image copying and zero ground-truth access.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot


def adapt_euroc_sequence(src_dir: Path, dst_dir: Path) -> None:
    mav = src_dir / "mav0"
    if not mav.is_dir():
        raise FileNotFoundError(f"Missing mav0/ in {src_dir}")

    calib = {}
    for c in (0, 1):
        sy = yaml.safe_load((mav / f"cam{c}" / "sensor.yaml").read_text())
        assert sy["camera_model"] == "pinhole" and sy["distortion_model"] == "radial-tangential", (
            f"Unexpected model in {src_dir}/mav0/cam{c}: {sy['camera_model']}/{sy['distortion_model']}"
        )
        fx, fy, cx, cy = [float(x) for x in sy["intrinsics"]]
        k1, k2, p1, p2 = [float(x) for x in sy["distortion_coefficients"][:4]]
        T_bs = np.array(sy["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
        calib[f"cam{c}"] = {
            "model": "PINHOLE_RADTAN",
            "params": [fx, fy, cx, cy, k1, k2, p1, p2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "T_b_s": {
                "qvec": Rot.from_matrix(T_bs[:3, :3]).as_quat().tolist(),
                "tvec": T_bs[:3, 3].tolist(),
            },
        }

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

    print(f"[adapt-euroc] {src_dir.name} -> {dst_dir} "
          f"(T_bs0 |t|={np.linalg.norm(calib['cam0']['T_b_s']['tvec']):.4f}m, "
          f"T_bs1 |t|={np.linalg.norm(calib['cam1']['T_b_s']['tvec']):.4f}m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--euroc_root", default="/Volumes/SSD/paper/drone/euroc")
    ap.add_argument("--out_root", default="/Volumes/SSD/paper/cross_ds/euroc_sd")
    args = ap.parse_args()

    root = Path(args.euroc_root)
    out = Path(args.out_root)
    # Find any directory containing mav0/
    found = sorted(p.parent for p in root.rglob("mav0") if p.is_dir() and "__MACOSX" not in p.parts and (p / "cam0" / "sensor.yaml").is_file())
    for d in found:
        # Handle nested zip layout (e.g. MH_01_easy/mav0)
        name = d.name
        if name in ("vicon_room1", "vicon_room2", "machine_hall"):
            continue
        adapt_euroc_sequence(d, out / name)
    print(f"Adapted {len(found)} EuRoC sequences.")


if __name__ == "__main__":
    main()
