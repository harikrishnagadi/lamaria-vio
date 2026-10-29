"""Per-sequence basemap (swissimage WMTS) + LiDAR crop (swissSURFACE3D), in viz (pGT) frame."""
import io
import json
import os
import urllib.request
import zipfile

import laspy
import numpy as np
from PIL import Image

P = os.path.expanduser("~/lamaria/phase1/table2")
D = os.path.expanduser("~/lamaria/data/training")
V = os.path.expanduser("~/lamaria/viz")
TILES = os.path.expanduser("~/lamaria/swisstopo")
RES, ZOOM = 0.5, 26          # swissimage 0.5 m/px
ORIG_E, ORIG_N, TSZ = 2420000.0, 1350000.0, 256

def load_traj(path):
    a = np.loadtxt(path)
    t = a[:, 0].copy()
    return np.where(t > 1e7, t / 1e9, t), a[:, 1:4]

def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(dc.T @ sc / len(src))
    sgn = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sgn[2, 2] = -1
    R = U @ sgn @ Vt
    s = np.trace(np.diag(S) @ sgn) / ((sc ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s

def associate(t_est, t_gt, max_dt=0.05):
    idx = np.clip(np.searchsorted(t_gt, t_est), 1, len(t_gt) - 1)
    pick = np.where(np.abs(t_est - t_gt[idx - 1]) < np.abs(t_est - t_gt[idx]), idx - 1, idx)
    return np.abs(t_gt[pick] - t_est) < max_dt, pick

for seq in ["R_01_easy","R_04_medium","R_05_medium","R_06_medium","R_07_medium","R_08_hard",
            "R_09_hard","R_10_hard","R_11_5cp","R_12_10cp","R_13_15cp"]:
    try:
        g = json.load(open(f"{P}/georef_{seq}.json"))
        et, ep = load_traj(f"{P}/{seq}_odo.txt")
        gt_t, gt_p = load_traj(f"{D}/{seq}/pgt.txt")
        ok, pick = associate(et, gt_t)
        s1, R1, t1 = umeyama(ep[ok], gt_p[pick[ok]])       # odo -> pGT
        s2 = g["scale"]; yaw = g["yaw"]
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        t2 = np.array(g["t"]) + np.array(g["off_xy"] + [0.0])
        S = s2 / s1                                         # pGT -> LV95: p = S*M@x + T
        M = Rz @ R1.T
        T = t2 - S * (M @ t1)
        Minv, Sinv = M.T, 1.0 / S                           # LV95 -> pGT

        traj_lv = (S * (M @ gt_p[:: 20].T)).T + T
        lo, hi = traj_lv.min(0) - 40, traj_lv.max(0) + 40

        # ---- LiDAR corridor ----
        pts = []
        for te, tn in g["tiles"]:
            zp = f"{TILES}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip"
            if not os.path.exists(zp):
                continue
            with zipfile.ZipFile(zp) as zf:
                nm = [n for n in zf.namelist() if n.endswith(".las")][0]
                las = laspy.read(io.BytesIO(zf.read(nm)))
            L = np.vstack([las.x, las.y, las.z]).T
            m = (L[:, 0] > lo[0]) & (L[:, 0] < hi[0]) & (L[:, 1] > lo[1]) & (L[:, 1] < hi[1])
            L = L[m]
            # corridor: within 30 m of any traj point (2D grid hash)
            cell = 30.0
            occ = set(map(tuple, np.floor(traj_lv[:, :2] / cell).astype(int)))
            keys = np.floor(L[:, :2] / cell).astype(int)
            keep = np.array([ (kx+dx, ky+dy) in occ
                              for kx, ky in keys
                              for dx, dy in [(0,0)] ]).reshape(-1)
            near = np.zeros(len(L), bool)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    near |= np.array([(k[0]+dx, k[1]+dy) in occ for k in keys])
            L = L[near]
            pts.append(L)
        if pts:
            L = np.concatenate(pts)
            vox = np.unique(np.floor(L / 0.6).astype(np.int64), axis=0, return_index=True)[1]
            L = L[vox]
            if len(L) > 300000:
                L = L[np.random.default_rng(0).choice(len(L), 300000, replace=False)]
            Lv = (Sinv * (Minv @ (L - T).T)).T               # -> viz frame
            Lv.astype(np.float32).tofile(f"{V}/lidar_{seq}.bin")
        # ---- basemap ----
        c0, c1 = int((lo[0]-ORIG_E)//(TSZ*RES)), int((hi[0]-ORIG_E)//(TSZ*RES))
        r0, r1 = int((ORIG_N-hi[1])//(TSZ*RES)), int((ORIG_N-lo[1])//(TSZ*RES))
        img = Image.new("RGB", ((c1-c0+1)*TSZ, (r1-r0+1)*TSZ))
        for c in range(c0, c1+1):
            for r in range(r0, r1+1):
                u = f"https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/{ZOOM}/{c}/{r}.jpeg"
                try:
                    img.paste(Image.open(io.BytesIO(urllib.request.urlopen(u, timeout=20).read())), ((c-c0)*TSZ, (r-r0)*TSZ))
                except Exception:
                    pass
        img.save(f"{V}/map_{seq}.jpg", quality=82)
        E0, N0 = ORIG_E + c0*TSZ*RES, ORIG_N - r0*TSZ*RES    # top-left of stitched image
        zg = float(np.median(L[:, 2])) if pts else float(T[2])
        # pixel(u,v) -> LV95 (E0+u*RES, N0-v*RES, zg) -> viz 2D affine
        A = Sinv * Minv
        def vz(E, N):
            p = A @ (np.array([E, N, zg]) - T)
            return [float(p[0]), float(p[1])]
        meta = {"w": img.width, "h": img.height, "res": RES,
                "p00": vz(E0, N0), "p10": vz(E0 + img.width*RES, N0), "p01": vz(E0, N0 - img.height*RES)}
        json.dump(meta, open(f"{V}/map_{seq}.json", "w"))
        n = os.path.getsize(f"{V}/lidar_{seq}.bin")//12 if pts else 0
        print(f"{seq}: lidar {n:,} pts, map {img.width}x{img.height}", flush=True)
    except Exception as ex:
        print(f"{seq}: SKIP ({ex})", flush=True)
print("MAP_EXPORT_DONE")
