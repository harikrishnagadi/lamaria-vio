# fetch_test_imu.py [seq ...] [--selftest]: test-walk IMU only, by HTTP range, no full download. Per walk: the ASL zip's
# central directory (tail), then just <seq>/aria/imu0/data.csv and cam0/data.csv; the first 50 MB of the .vrs for the factory
# IMU model and device serial (skipped when vrs_head/<seq>_head.vrs exists). Writes ~/paper/lamaria_data/test_imu/<seq>/
# imu.txt, imu_rect.txt, camstamp_cam0.txt, device.txt (same formats as prepare_seq.py / imu_rectify.py), so ride_detect.py
# and ride_patch.py run with --data_root ~/paper/lamaria_data/test_imu. Resumable. lamaria_eval env (projectaria_tools).
import io, sys, zipfile, urllib.request
from pathlib import Path
import numpy as np

B = "https://cvg-data.inf.ethz.ch/lamaria"
OUT = Path.home() / "paper/lamaria_data/test_imu"; HEAD = Path.home() / "paper/lamaria_data/vrs_head"


class RangeFile(io.RawIOBase):   # seekable read-only view of a remote file; zipfile only reads the tail and the members it opens
    def __init__(self, get, size):
        self.get, self.size, self.pos, self.fetched = get, size, 0, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]; return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        d = self.get(self.pos, self.pos + n - 1); b[:len(d)] = d; self.pos += len(d); self.fetched += len(d); return len(d)


def http(url):
    def get(a, e):
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{e}"})
        for k in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    assert r.status == 206, f"no range support: HTTP {r.status}"   # a 200 would be the whole multi-GB file
                    return r.read()
            except (OSError, TimeoutError):
                if k == 4: raise
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return get, int(r.headers["Content-Length"])


def member(z, seq, tail):
    names = [n for n in z.namelist() if n.endswith(tail)]
    assert len(names) == 1, f"{seq}: {tail} -> {names[:5]}"
    return z.read(names[0])


def fetch(seq):
    o = OUT / seq; o.mkdir(parents=True, exist_ok=True)
    if (o / "imu_rect.txt").exists():
        print(f"{seq}: done, skip"); return
    f = RangeFile(*http(f"{B}/asl_folder/test/{seq}.zip"))
    z = zipfile.ZipFile(io.BufferedReader(f, 1 << 20))
    imu = np.loadtxt(io.BytesIO(member(z, seq, "aria/imu0/data.csv")), delimiter=",")
    imu[:, 0] /= 1e9; np.savetxt(o / "imu.txt", imu, fmt="%.9f")
    rows = np.loadtxt(io.BytesIO(member(z, seq, "aria/cam0/data.csv")), delimiter=",", dtype=str)
    (o / "camstamp_cam0.txt").write_text("".join(f"{float(t) / 1e9:.9f} {n}\n" for t, n in rows))
    head = HEAD / f"{seq}_head.vrs"
    if not head.exists():
        g, _ = http(f"{B}/raw_data/test/{seq}.vrs"); head.write_bytes(g(0, 52428799)); f.fetched += 52428800
    from projectaria_tools.core import data_provider
    p = data_provider.create_vrs_data_provider(str(head))
    cal = p.get_device_calibration().get_imu_calib("imu-right")   # as imu_rectify.py
    g_ = np.array([cal.raw_to_rectified_gyro(w) for w in imu[:, 1:4]]); a_ = np.array([cal.raw_to_rectified_accel(x) for x in imu[:, 4:7]])
    np.savetxt(o / "imu_rect.txt", np.c_[imu[:, 0], g_, a_], fmt="%.9f")
    (o / "device.txt").write_text(p.get_metadata().device_serial + "\n")
    print(f"{seq}: {len(imu)} IMU samples, {len(rows)} cam0 stamps, {f.fetched / 1e6:.0f} MB fetched -> {o}", flush=True)


def selftest():   # RangeFile + zipfile on an in-memory zip: only the member that is read is fetched
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("s/aria/imu0/data.csv", "1000000000,1,2,3,4,5,6\n2000000000,1,2,3,4,5,7\n")
        z.writestr("s/aria/cam0/data/big.png", np.random.bytes(5_000_000))
    raw = buf.getvalue(); f = RangeFile(lambda a, e: raw[a:e + 1], len(raw))
    d = member(zipfile.ZipFile(io.BufferedReader(f, 1 << 16)), "s", "aria/imu0/data.csv")
    assert d.startswith(b"1000000000,1"), d
    assert f.fetched < 500_000, f.fetched
    print(f"selftest ok: {f.fetched} of {len(raw)} bytes read")


if "--selftest" in sys.argv:
    selftest()
else:
    for s in sys.argv[1:] or [f"sequence_5_{k}" for k in range(1, 11)]:
        fetch(s)
