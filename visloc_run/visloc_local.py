"""Run visloc-rs's LaMAria driver (ext/visloc-rs/scripts/run_lamaria_test_submission.py) on a training walk we already have.

The driver downloads each walk's ASL zip and rewrites mav0/imu0/data.csv in place. Here the download is replaced by
our local copy: the camera folders are symlinked, the IMU folder copied (so its rewrite never touches our data), and
the pinhole calibration copied. Everything else (factory IMU rectification from the .vrs head, device refinement,
Basalt calibration, VIO + online mapper, estimate conversion) is the driver's own code, unchanged.
usage: python visloc_local.py --sequences R_13_15cp --split training --slam-exe ... --work-dir ... --slam-dir ...
"""
import json
import os
import shutil
import sys
from pathlib import Path

DRIVER = Path.home() / "paper/ext/visloc-rs/scripts"
DATA = Path.home() / "paper/lamaria_data/training"
sys.path.insert(0, str(DRIVER))
import run_lamaria_test_submission as m  # noqa: E402

_download = m.download


def download(url: str, dest: Path) -> None:
    seq = Path(url).stem
    if "/pinhole_calibrations/" in url:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / seq / "pinhole_calibration.json", dest)
    elif "/asl_folder/" in url:
        dest.touch()                                   # stands in for the zip; verify_and_extract below ignores it
    else:
        _download(url, dest)


def verify_and_extract(zip_path: Path, extract_dir: Path) -> Path:
    seq = zip_path.stem
    src, mav0 = DATA / seq / seq / "aria", extract_dir / seq / "mav0"
    mav0.mkdir(parents=True, exist_ok=True)
    for cam in ("cam0", "cam1"):
        if not (mav0 / cam).exists():
            (mav0 / cam).symlink_to(src / cam)
    if not (mav0 / "imu0").exists():
        shutil.copytree(src / "imu0", mav0 / "imu0")   # the driver rectifies this file in place
    return extract_dir / seq


_write_variant_a = m.write_variant_a_calib


def write_variant_a_calib(base_calib: Path, out: Path, *args):
    """the driver's variant A calibration, then (TOE_FIX=deg) cam1 rotated about its toe-in axis: the axis normal to
    the baseline and cam1's optical axis, as analysis/stereo_depth.py measures it. The positions are unchanged."""
    _write_variant_a(base_calib, out, *args)
    deg = float(os.environ.get("TOE_FIX", "0"))
    if not deg or "variantA" not in out.name:
        return
    import numpy as np
    from aria_device_refinement import matrix_to_quat, quat_to_matrix
    cal = json.loads(out.read_text())
    c0, c1 = cal["value0"]["T_imu_cam"][:2]
    R1 = quat_to_matrix(c1["qx"], c1["qy"], c1["qz"], c1["qw"])
    b1 = R1.T @ (np.array([c0["px"], c0["py"], c0["pz"]]) - np.array([c1["px"], c1["py"], c1["pz"]]))   # cam0 in cam1
    ax = np.cross([0, 0, 1.0], b1); ax *= np.radians(deg) / np.linalg.norm(ax)
    th = np.linalg.norm(ax); k = ax / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    q = matrix_to_quat(R1 @ (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K))
    c1.update(qx=float(q[0]), qy=float(q[1]), qz=float(q[2]), qw=float(q[3]))
    out.write_text(json.dumps(cal, indent=4))
    print(f"cam1 toe-in corrected by {deg:+.3f} deg", flush=True)


m.download, m.verify_and_extract, m.write_variant_a_calib = download, verify_and_extract, write_variant_a_calib
sys.argv[0] = str(DRIVER / "run_lamaria_test_submission.py")
sys.exit(m.main())
