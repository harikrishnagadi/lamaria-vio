"""Run visloc-rs's LaMAria driver (ext/visloc-rs/scripts/run_lamaria_test_submission.py) on a training walk we already have.

The driver downloads each walk's ASL zip and rewrites mav0/imu0/data.csv in place. Here the download is replaced by
our local copy: the camera folders are symlinked, the IMU folder copied (so its rewrite never touches our data), and
the pinhole calibration copied. Everything else (factory IMU rectification from the .vrs head, device refinement,
Basalt calibration, VIO + online mapper, estimate conversion) is the driver's own code, unchanged.
usage: python visloc_local.py --sequences R_13_15cp --split training --slam-exe ... --work-dir ... --slam-dir ...
"""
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


m.download, m.verify_and_extract = download, verify_and_extract
sys.argv[0] = str(DRIVER / "run_lamaria_test_submission.py")
sys.exit(m.main())
