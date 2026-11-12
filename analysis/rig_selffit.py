# rig_selffit.py <seq> <calib.npy> <estimate.txt> <out.npy>: GT-free IMU<-camera rotation check from one walk's own solve.
# The walk's camera rotations (its solved body rotations x the rotation it was solved with) are compared with the rectified gyro
# (delay and a gyro bias per minute free, as visloc-rs's drift analysis does against pseudo-GT). The rotation the gyro still asks for
# is put in front of both cameras' rotations in <out.npy>; delay and everything else are kept. A solve with a wrong rotation bends
# partly toward it, so one round sees only part of the error (30-85 % on the six sequence walks); repeat solve -> fit until it reads ~0.
import sys, numpy as np, yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot, Slerp
seq, cal_f, est_f, out_f = sys.argv[1:5]; cal = np.load(cal_f); base = f"/Users/hari/paper/lamaria_data/training/{seq}"
E = np.loadtxt(est_f); E = E[np.r_[0, np.nonzero(np.diff((E[:, 0] / 2.5e8).astype(np.int64)))[0] + 1]]   # one pose per 0.25 s
Tic0 = np.array(yaml.safe_load(open(f"{base}/calib_cam0.yaml"))["Tic"], float)[:3, :3]
X = Rot.from_rotvec(np.radians(cal[1:4])).as_matrix() @ Tic0   # the IMU<-cam0 rotation the estimate was solved with
tg = E[:, 0] / 1e9; Rc = Rot.from_quat(E[:, 4:8]) * Rot.from_matrix(X)   # camera rotations
d = np.loadtxt(f"{base}/imu_rect.txt"); ti, w = d[:, 0], d[:, 1:4]; ti = ti / 1e9 if ti[0] > 1e12 else ti
Ri = [Rot.identity()]
for i in range(1, len(ti)): Ri.append(Ri[-1] * Rot.from_rotvec(0.5 * (w[i - 1] + w[i]) * (ti[i] - ti[i - 1])))
att = Slerp(ti, Rot.concatenate(Ri))
k = np.nonzero((np.diff(tg) < 0.5) & (tg[:-1] > ti[0] + 1) & (tg[1:] < ti[-1] - 1))[0]
rc = Rc[k].inv() * Rc[k + 1]; dt_k = tg[k + 1] - tg[k]; mn = ((tg[k] - tg[0]) // 60).astype(int); nb = mn.max() + 1
def res(p):
    Xr = Rot.from_rotvec(p[1:4]) * Rot.from_matrix(X); bias = p[4:].reshape(nb, 3)[mn]
    pred = Xr.inv() * (att(tg[k] + p[0]).inv() * att(tg[k + 1] + p[0])) * Rot.from_rotvec(-bias * dt_k[:, None]) * Xr
    return (pred.inv() * rc).as_rotvec().ravel()
s = least_squares(res, np.r_[cal[0] * 1e-3, np.zeros(3 + 3 * nb)], loss="soft_l1", f_scale=2e-3, x_scale=np.r_[1e-3, np.full(3, 1e-2), np.full(3 * nb, 1e-3)])
p = Rot.from_rotvec(s.x[1:4]); new = cal.copy()
for c in (0, 1): new[1 + 3 * c:4 + 3 * c] = np.degrees((p * Rot.from_rotvec(np.radians(cal[1 + 3 * c:4 + 3 * c]))).as_rotvec())
np.save(out_f, new); r = np.degrees(np.linalg.norm(res(s.x).reshape(-1, 3), axis=1))
print(f"{seq}: rotation still asked for {np.round(np.degrees(s.x[1:4]), 3).tolist()} deg (angle {np.degrees(p.magnitude()):.3f}); gyro delay {s.x[0] * 1e3:.2f} ms "
      f"(kept {cal[0]:.2f}); residual {np.median(r):.3f} deg per pair; {len(k)} pairs -> {out_f}")
