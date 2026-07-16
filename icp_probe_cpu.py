"""ICP probe stage B (CPU): pointmap -> maslam frame -> Sim3+offset -> LV95 -> ICP vs LiDAR."""
import json
import zipfile

import laspy
import numpy as np
import open3d as o3d

SEQ = "sequence_1_19"
BASE = f"/home/hari/lamaria/data/training/{SEQ}"
d = np.load("/home/hari/lamaria/phase1/icp_window.npz")
ev = np.load("/home/hari/lamaria/phase1/eval_s119_dense/sparse_eval_result.npy", allow_pickle=True).item()
al = ev["alignment"]
s = al.scale
M = np.asarray(al.matrix())
R_al, t_al = M[:, :3] / s, M[:, 3]
cp = json.load(open(f"{BASE}/sparse_gt.json"))["control_points"]
offs = []
for _, info in ev["cp_summary"].items():
    if info["name"] in cp:
        offs.append(np.array(cp[info["name"]]["measurement"][:2]) - np.array(info["topo"][:2]))
off_xy = np.mean(offs, axis=0)

import yaml
Tic = np.array(yaml.safe_load(open(f"{BASE}/calib_cam0.yaml"))["Tic"], dtype=np.float64)
traj = np.loadtxt("/home/hari/lamaria/phase1/s119_maslam.txt")
from scipy.spatial.transform import Rotation
def pose_of_row(r):
    T = np.eye(4); T[:3, 3] = r[1:4]
    T[:3, :3] = Rotation.from_quat(r[4:8]).as_matrix()
    return T

kfs = d["kfs"]; ref = len(kfs) - 1
T_wb = pose_of_row(traj[kfs[ref]])          # body pose in maslam world
T_wc = T_wb @ Tic                            # camera pose in maslam world
T_win_c = d["poses"][ref].astype(np.float64) # camera pose in window frame
A = T_wc @ np.linalg.inv(T_win_c)            # window -> maslam world

pts = d["pts"].reshape(-1, 3)[d["mask"].reshape(-1) > 0.5]
pts = pts[::7]                                # thin
ph = (A[:3, :3] @ pts.T).T + A[:3, 3]         # maslam world (gravity-verified z-up)
# gravity-consistent georeferencing: project CP-Sim3 rotation to pure yaw
# (2D CPs leave the Sim3 z-axis unconstrained; our own frame has trusted up)
yaw = np.arctan2(R_al[1, 0], R_al[0, 0])
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
pt_topo = (s * (Rz @ ph.T)).T + t_al
E = pt_topo[:, 0] + off_xy[0]; N = pt_topo[:, 1] + off_xy[1]; Z = pt_topo[:, 2]
cE, cN = np.median(E), np.median(N)
print(f"pointmap: {len(pts):,} pts, LV95 center E={cE:.0f} N={cN:.0f}")

te, tn = int(cE // 1000), int(cN // 1000)
zf = zipfile.ZipFile(f"/home/hari/lamaria/swisstopo/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip")
nm = [n for n in zf.namelist() if n.endswith(".las")][0]
las = laspy.read(zf.open(nm))
L = np.vstack([las.x, las.y, las.z]).T
m = (np.abs(L[:, 0] - cE) < 50) & (np.abs(L[:, 1] - cN) < 50)
L = L[m]
print(f"LiDAR crop: {len(L):,} pts")

# ground-align z (CP frame z is arbitrary: 2D CPs)
z_shift = np.percentile(L[:, 2], 5) - np.percentile(Z, 5)
Z = Z + z_shift
print(f"z ground-shift applied: {z_shift:.2f}m")

# recenter both clouds for numerical conditioning
ctr = np.array([cE, cN, np.median(L[:, 2])])
S_pts = np.c_[E, N, Z] - ctr
T_pts = L - ctr
src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S_pts))
tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(T_pts))
src = src.voxel_down_sample(0.15); tgt = tgt.voxel_down_sample(0.15)
tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))
res = np.eye(4)
for thr in (5.0, 2.0, 0.8):
    r = o3d.pipelines.registration.registration_icp(
        src, tgt, thr, res,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
    res = r.transformation
    print(f"  icp@{thr}m: fitness={r.fitness:.3f} rmse={r.inlier_rmse:.3f}")
res = r
corr_t = np.linalg.norm(res.transformation[:3, 3])
corr_r = np.degrees(np.arccos(np.clip((np.trace(res.transformation[:3, :3]) - 1) / 2, -1, 1)))
print(f"ICP: fitness={res.fitness:.3f} inlier_rmse={res.inlier_rmse:.3f}m "
      f"correction: |t|={corr_t:.2f}m rot={corr_r:.2f}deg")
print("ICP_PROBE_OK" if (res.fitness > 0.3 and res.inlier_rmse < 0.5) else "ICP_PROBE_WEAK")
