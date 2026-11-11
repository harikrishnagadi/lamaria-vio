# xrec_prep.py: a walk's cross-walk graph inputs without unpacking its zip: the three data.csv files and the 1 Hz cam0 frames
# (xrec_common's grid for walks with no loop database), read from a local zip or over HTTP range requests, then prepare_seq.py's
# small files (imu.txt, camstamps, calib yamls) in lamaria_data/training/<seq>. Frames already there are not fetched again.
# usage: xrec_prep.py <seq> <zip path or URL> <dir with the walk's pinhole_calibration.json and aria_calibration.json> [output root]
import io, os, sys, shutil, time, zipfile, requests, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import prepare_seq


class Http(io.RawIOBase):   # seekable read-only file over HTTP range requests, one kept-alive connection
    def __init__(self, url):
        self.url, self.pos, self.got, self.s = url, 0, 0, requests.Session()
        self.size = int(self.s.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        for k in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=60); r.raise_for_status(); d = r.content; break
            except requests.RequestException:
                if k == 4: raise
                time.sleep(5 * (k + 1))
        assert len(d) == n, f"range read returned {len(d)} of {n} bytes"
        b[:n] = d; self.pos += n; self.got += n
        return n


if __name__ == "__main__":
    seq, src, cdir = sys.argv[1:4]
    out = f"{sys.argv[4]}/{seq}" if len(sys.argv) > 4 else os.path.expanduser(f"~/paper/lamaria_data/training/{seq}"); os.makedirs(out, exist_ok=True)
    raw = Http(src) if src.startswith("http") else open(src, "rb")
    zf = zipfile.ZipFile(io.BufferedReader(raw, 384 << 10))   # one request covers most frames (~250 kB)
    for c in ("cam0/data.csv", "cam1/data.csv", "imu0/data.csv"):
        if not os.path.exists(f"{out}/{seq}/aria/{c}"): zf.extract(f"{seq}/aria/{c}", out)
    names = np.loadtxt(f"{out}/{seq}/aria/cam0/data.csv", delimiter=",", dtype=str)[10:][::20, 1]   # as xrec_common.keyframes' grid
    need = [n for n in names if not os.path.exists(f"{out}/{seq}/aria/cam0/data/{n}")]
    for n in need: zf.extract(f"{seq}/aria/cam0/data/{n}", out)
    os.makedirs(f"{out}/{seq}/aria/cam1/data", exist_ok=True)
    for f in ("pinhole_calibration.json", "aria_calibration.json"): shutil.copy(f"{cdir}/{f}", out)
    if not os.path.exists(f"{out}/camstamp_cam0.txt"): prepare_seq.main(out)
    assert all(os.path.getsize(f"{out}/{seq}/aria/cam0/data/{n}") > 0 for n in names), "a frame is empty"
    print(f"{seq}: {len(names)} 1 Hz frames ({len(need)} fetched{f', {raw.got / 1e6:.0f} MB over HTTP' if isinstance(raw, Http) else ''})", flush=True)
