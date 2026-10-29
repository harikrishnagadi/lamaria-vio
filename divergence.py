"""When a v4 run diverged, from its .framediag alone (no ground truth): the first time
- vision starves: >= `starve_s` with < 10 vision factors while >= 50 landmarks are seen (map tracking lost), or
- the estimated speed averages > `speed` m/s over 1 s (a walker never does).
usage: python divergence.py <run>.txt.framediag ..."""
import sys

import numpy as np


def diverged_at(fd, starve_s=0.5, speed=3.0):
    """absolute time (s) of the first divergence in framediag array `fd`, or None."""
    t, v, nfac, seen = fd[:, 0], fd[:, 1], fd[:, 2], fd[:, 3]
    hz = 1 / np.median(np.diff(t))
    bad = (nfac < 10) & (seen >= 50)
    k = int(round(starve_s * hz))
    run = np.convolve(bad, np.ones(k), "valid") >= k          # window ending at index j + k - 1 all starved
    w = int(round(hz))
    fast = np.convolve(v, np.ones(w) / w, "valid") > speed
    hits = [t[j] for j in (np.flatnonzero(run)[:1]) ] + [t[j] for j in np.flatnonzero(fast)[:1]]
    return min(hits) if hits else None


if __name__ == "__main__":
    for f in sys.argv[1:]:
        fd = np.loadtxt(f)
        d = diverged_at(fd)
        print(f"{f.split('/')[-1]}: {'none' if d is None else f'{d - fd[0, 0]:.1f} s into the run'} ({fd[-1, 0] - fd[0, 0]:.0f} s long)")
