"""CP-free georeferencing: fit world->LV95 (yaw + translation + scale) from the
device GNSS stream vs the odometry trajectory (weighted 2D Umeyama).

Usage: gps_georef.py <seq> <vrs_path> <odo_traj> <out_json>
Writes the same georef format mapanchor.py consumes; auto-downloads tiles.
"""
import json
import os
import subprocess
import sys

import numpy as np
from projectaria_tools.core import data_provider

seq, vrs_path, odo_path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
TILES = "/home/hari/lamaria/swisstopo"


def wgs84_to_lv95(lat, lon):
    """swisstopo approximate formulas (~1m accuracy, fine vs multi-m GPS)."""
    phi = (lat * 3600 - 169028.66) / 10000.0
    lam = (lon * 3600 - 26782.5) / 10000.0
    E = (2600072.37 + 211455.93 * lam - 10938.51 * lam * phi
         - 0.36 * lam * phi**2 - 44.54 * lam**3)
    N = (1200147.07 + 308807.95 * phi + 3745.25 * lam**2
         + 76.63 * phi**2 - 194.56 * lam**2 * phi + 119.79 * phi**3)
    return E, N


p = data_provider.create_vrs_data_provider(vrs_path)
gps_sid = next(s for s in p.get_all_streams()
               if "gps" in (p.get_label_from_stream_id(s) or "").lower())
fixes = []
for i in range(p.get_num_data(gps_sid)):
    g = p.get_gps_data_by_index(gps_sid, i)
    if (g.latitude != 0.0 or g.longitude != 0.0) and g.accuracy < 30.0:
        E, N = wgs84_to_lv95(g.latitude, g.longitude)
        fixes.append((g.capture_timestamp_ns / 1e9, E, N, g.accuracy))
F = np.array(fixes)
if F.ndim != 2 or len(F) < 20:
    print(f"[gps_georef] INSUFFICIENT_GPS: {len(fixes)} usable fixes (indoor sequence?)")
    sys.exit(2)
print(f"[gps_georef] {len(F)} usable fixes, median acc {np.median(F[:,3]):.1f}m")

d = np.loadtxt(odo_path)
ts = d[:, 0] / 1e9 if d[0, 0] > 1e7 else d[:, 0]
pos = d[:, 1:4]
# associate: interpolate odometry xy at GPS times (within trajectory span)
m = (F[:, 0] >= ts[0]) & (F[:, 0] <= ts[-1])
F = F[m]
if len(F) < 20:
    print(f"[gps_georef] INSUFFICIENT_GPS_OVERLAP: {len(F)} fixes within trajectory span")
    sys.exit(2)
ox = np.interp(F[:, 0], ts, pos[:, 0])
oy = np.interp(F[:, 0], ts, pos[:, 1])
X = np.c_[ox, oy]                # odometry 2D
Y = F[:, 1:3]                    # GPS LV95 2D
w = 1.0 / np.maximum(F[:, 3], 1.0) ** 2
w /= w.sum()
# weighted 2D Umeyama with scale
mx, my = (w[:, None] * X).sum(0), (w[:, None] * Y).sum(0)
Xc, Yc = X - mx, Y - my
S = (w[:, None, None] * (Yc[:, :, None] @ Xc[:, None, :])).sum(0)
U, D, Vt = np.linalg.svd(S)
sgn = np.sign(np.linalg.det(U @ Vt))
R2 = U @ np.diag([1, sgn]) @ Vt
var = (w * (Xc ** 2).sum(1)).sum()
scale = (D * np.array([1, sgn])).sum() / var
yaw = float(np.arctan2(R2[1, 0], R2[0, 0]))
t2 = my - scale * (R2 @ mx)
# residuals
pred = scale * (R2 @ X.T).T + t2
res = np.linalg.norm(pred - Y, axis=1)
print(f"[gps_georef] fit: scale={scale:.4f} yaw={np.degrees(yaw):.2f}deg "
      f"residual median {np.median(res):.2f}m p90 {np.percentile(res,90):.2f}m")

Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
pm = (scale * (Rz @ pos.T)).T + np.r_[t2, 0.0]
lo, hi = pm.min(0), pm.max(0)
tiles = sorted({(int(e // 1000), int(n // 1000)) for e, n in zip(pm[:, 0], pm[:, 1])})
for te, tn in tiles:
    f = f"{TILES}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip"
    if not os.path.exists(f):
        url = (f"https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/"
               f"swisssurface3d_2018_{te}-{tn}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip")
        print(f"[gps_georef] downloading tile {te}-{tn}", flush=True)
        subprocess.run(["wget", "-q", "-O", f, url], check=True)
json.dump({"scale": float(scale), "yaw": yaw, "t": [float(t2[0]), float(t2[1]), 0.0],
           "off_xy": [0.0, 0.0],
           "bbox_lo": [float(x) for x in lo], "bbox_hi": [float(x) for x in hi],
           "tiles": [[int(a), int(b)] for a, b in tiles]}, open(out, "w"), indent=1)
print(f"[gps_georef] written: {out}; tiles {tiles}")
