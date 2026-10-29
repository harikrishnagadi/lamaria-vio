"""Restart v4 where it diverges, as visloc-rs's LaMAria driver does, then stitch the pieces into one trajectory.

1. Run vio_isam.py on the whole walk (or reuse a finished run with --first).
2. If it diverged (divergence.py: map tracking lost, or impossible speed, or the smoother stopped), start fresh runs
   `--backs` seconds before that time, in parallel. Keep the one that gets furthest without diverging.
   Each restart starts from the trajectory so far (vio_isam.py --init_from: its pose and velocity, not a static
   start), so the pieces share one frame. Switch over --switch s before the divergence: v4 writes a pose only as it
   leaves its 4 s window, so poses written up to the window length before the signal already carry the jump.
   Repeat, up to --max_restarts.
No ground truth anywhere: a restart is chosen by how far it gets, not by its error.
usage: python restart.py R_13_15cp --out <run>.txt [--first <existing run>.txt] -- <vio_isam.py args>
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from divergence import diverged_at

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--first", help="finished vio_isam.py run of the whole walk (same args) to start from")
ap.add_argument("--backs", type=float, nargs="+", default=[20.0, 12.0, 40.0], help="restart this many s before a divergence")
ap.add_argument("--switch", type=float, default=6.0, help="switch to the restart this many s before the divergence (> --lag)")
ap.add_argument("--max_restarts", type=int, default=5)
a, vio = ap.parse_known_args()
vio = [x for x in vio if x != "--"]
vp = argparse.ArgumentParser()
vp.add_argument("--data_root", default="/home/hari/lamaria/data/training")
vp.add_argument("--subsample", type=int, default=2)
vp.add_argument("--skip", type=int, default=10)
va, _ = vp.parse_known_args(vio)
t_first = float(open(f"{va.data_root}/{a.seq}/camstamp_cam0.txt").read().split("\n")[::va.subsample][va.skip].split()[0])
HERE = Path(__file__).resolve().parent


def load(out):
    """(trajectory [t s, xyz, quat xyzw], end time of usable output or None if healthy)"""
    tr = np.loadtxt(out)
    tr[:, 0] /= 1e9
    fd = np.loadtxt(out + ".framediag")
    end = diverged_at(fd)
    log = Path(out + ".log").read_text() if Path(out + ".log").exists() else ""
    m = re.search(r"VIOISAM_STOPPED frame \d+ t=([\d.]+)", log)
    if m:
        end = min(end or np.inf, float(m.group(1)))
    return tr, end


def save(path, tr):
    with open(path, "w") as f:
        for r in tr:
            f.write(f"{int(round(r[0] * 1e9))} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.9f} {r[5]:.9f} {r[6]:.9f} {r[7]:.9f}\n")


def bias_at(t0):
    """IMU bias (accel xyz, gyro xyz) at t0 from the .biasdiag of the run whose piece covers t0. A mid-walk start reads
    tilt from the trajectory, so an unknown accel bias (~0.5 m/s^2 here) would go straight into position."""
    src = [s_ for t_, s_ in srcs if t_ <= t0][-1]
    d = np.atleast_2d(np.loadtxt(src + ".biasdiag"))
    r = d[max(int(np.searchsorted(d[:, 0], t0, side="right")) - 1, 0)]
    return np.r_[r[2:5], r[5:8] if len(r) >= 8 else np.zeros(3)]   # older runs logged no gyro bias


def start(t0, out, init=None):
    """launch vio_isam.py from absolute time t0 (starting from trajectory file `init`); returns the process."""
    cmd = [sys.executable, str(HERE / "vio_isam.py"), "--seq", a.seq, *vio, "--t0", f"{t0 - t_first:.3f}", "--out", out]
    cmd += ["--init_from", init, "--init_bias", *map(str, bias_at(t0))] if init else []
    return subprocess.Popen(cmd, stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, cwd=HERE)


first = a.first or a.out + ".seg0"
if not a.first:
    start(t_first, first).wait()
cur, t_div = load(first)
srcs = [(-np.inf, first)]   # (from time, run file) of each stitched piece
kept = []          # stitched pieces
for k in range(1, a.max_restarts + 1):
    if t_div is None:
        break
    print(f"diverged {t_div - t_first:.1f} s into the walk; restarting {a.backs} s before", flush=True)
    outs = [f"{a.out}.seg{k}b{int(b)}" for b in a.backs]
    save(f"{a.out}.so_far{k}", np.concatenate(kept + [cur]))
    for p in [start(t_div - b, o, f"{a.out}.so_far{k}") for b, o in zip(a.backs, outs)]:
        p.wait()
    tries = []
    for b, o in zip(a.backs, outs):
        try:
            tr, end = load(o)
        except Exception as e:   # a restart that wrote nothing
            print(f"  back {b:.0f} s: no output ({e})", flush=True)
            continue
        reach = tr[-1, 0] if end is None else end
        print(f"  back {b:.0f} s: {'healthy to the end' if end is None else f'diverged {end - t_first:.1f} s'}", flush=True)
        tries.append((reach, -a.backs.index(b), b, tr, end))
    if not tries or max(tries, key=lambda x: x[:2])[0] <= t_div + 5:
        print("  no restart gets past the divergence; stopping there", flush=True)
        break
    _, _, b, tr, end = max(tries, key=lambda x: x[:2])
    t_sw = t_div - a.switch
    ov = (tr[:, 0] > t_div - b + 2) & (tr[:, 0] < t_sw)
    i = np.clip(np.searchsorted(cur[:, 0], tr[ov, 0]), 1, len(cur) - 1)
    i = np.where(np.abs(cur[i - 1, 0] - tr[ov, 0]) < np.abs(cur[i, 0] - tr[ov, 0]), i - 1, i)
    m = np.abs(cur[i, 0] - tr[ov, 0]) < 0.03
    gap = np.linalg.norm(tr[ov][m, 1:4] - cur[i[m], 1:4], axis=1)
    print(f"  using back {b:.0f} s: over the {m.sum()}-pose overlap the two runs differ by {np.sqrt((gap ** 2).mean()):.3f} m RMS, "
          f"{gap[-1]:.3f} m at the switch", flush=True)
    kept.append(cur[cur[:, 0] < t_sw])
    cur, t_div = tr[tr[:, 0] >= t_sw], end
    srcs.append((t_sw, outs[a.backs.index(b)]))
kept.append(cur)   # a last piece that still diverged stays in: the scorer needs every control point covered
out = np.concatenate(kept)
assert np.all(np.diff(out[:, 0]) > 0), "stitched trajectory must be time-ordered"
save(a.out, out)
if len(srcs) > 1:   # window_ba.py reads one .odo and one .loopdb.pkl
    from stitch_db import stitch
    stitch(a.out, srcs)
print(f"RESTART_DONE {len(kept)} pieces, {len(out)} poses, {out[-1, 0] - out[0, 0]:.0f} s", flush=True)
