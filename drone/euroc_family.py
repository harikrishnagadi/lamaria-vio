#!/usr/bin/env python3
"""EuRoC MAV flights from a locally downloaded family zip (ETH Research Collection rate-limits the many range requests
visloc-rs's euroc_fetch.py makes): keep cam0, cam1, imu0, ground truth and the yamls as <dest>/<seq>/mav0.
usage: euroc_family.py family.zip dest SEQ [SEQ ...]"""
import io
import shutil
import sys
import zipfile
from pathlib import Path

KEEP = ("cam0/", "cam1/", "imu0/", "state_groundtruth_estimate0/")
fam, dest = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
for seq in sys.argv[3:]:
    out = dest / seq
    nested = [n for n in fam.namelist() if n.rsplit("/", 1)[-1] == f"{seq}.zip"]
    tmp = dest / f"_{seq}.zip"
    if nested:
        with fam.open(nested[0]) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        z = zipfile.ZipFile(tmp)
    else:
        z = fam
    n = 0
    for info in z.infolist():
        i = info.filename.find("mav0/")
        if i < 0 or (nested == [] and f"{seq}/mav0/" not in info.filename) or info.is_dir():
            continue
        rel = info.filename[i + 5:]
        if not (rel.startswith(KEEP) or (rel.endswith(".yaml") and "/" not in rel)):
            continue
        t = out / "mav0" / rel
        if t.exists() and t.stat().st_size == info.file_size:
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, open(t, "wb") as dst:
            shutil.copyfileobj(src, dst)
        n += 1
    tmp.unlink(missing_ok=True)
    print(f"{seq}: {n} files", flush=True)
