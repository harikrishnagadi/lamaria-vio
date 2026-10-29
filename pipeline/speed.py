"""10 s windows: GT speed, estimate/GT length ratio (scaled by global Sim3 s), along/cross-track error. Diagnosis only."""
import sys
import numpy as np
exec(open(sys.argv[0].replace("speed.py", "shape.py")).read().split("tg, pg, Rg = load")[0])
tg, pg, Rg = load(sys.argv[1]); te, pe, Re = load(sys.argv[2])
k = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1); k -= (te - tg[k - 1]) < (tg[k] - te)
s, R, t = umeyama(pe, pg[k]); pa = s * pe @ R.T + t; err = pa - pg[k]
w = float(sys.argv[3]) if len(sys.argv) > 3 else 10
t0 = te - te[0]
print("  t     gtspeed  ratio   along   cross   gyro|w| dps")
for a in np.arange(0, t0[-1] - w, w):
    i, j = np.searchsorted(t0, [a, a + w])
    dg = np.linalg.norm(np.diff(pg[k[i:j]], axis=0), axis=1).sum()
    de = np.linalg.norm(np.diff(pa[i:j], axis=0), axis=1).sum()
    d = pg[k[j - 1]] - pg[k[i]]; d /= np.linalg.norm(d) + 1e-9
    e = err[i:j].mean(0)
    yawrate = np.degrees((Rg[k[i]].inv() * Rg[k[j - 1]]).magnitude()) / w
    print(f"{a:5.0f}  {dg / w:6.2f}  {de / max(dg, 1e-6):6.3f}  {e @ d:+6.2f}  {np.linalg.norm(e - (e @ d) * d):5.2f}   {yawrate:5.1f}")
