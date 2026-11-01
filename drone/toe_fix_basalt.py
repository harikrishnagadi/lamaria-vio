#!/usr/bin/env python3
"""Basalt calibration with cam1 turned by a toe-in (deg) about the toe axis window_ba.py uses (normal to the baseline and
cam1's optical axis), as visloc_run's TOE_FIX does for Aria: the causal test that a GT-free toe-in explains VIO scale error.
usage: toe_fix_basalt.py <prep>/<seq> <deg> <out.json>"""
import json, sys
import numpy as np, yaml
from scipy.spatial.transform import Rotation
d, deg, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
T = [np.array(yaml.safe_load(open(f"{d}/calib_cam{c}.yaml"))["Tic"], float) for c in (0, 1)]
b = (np.linalg.inv(np.linalg.inv(T[0]) @ T[1]))[:3, 3]   # as window_ba.py's TOE_AX
ax = np.cross([0, 0, 1.0], b); ax /= np.linalg.norm(ax)
R = Rotation.from_rotvec(ax * np.radians(deg)).as_matrix()
T1 = T[1].copy(); T1[:3, :3] = T[1][:3, :3] @ R
cal = json.load(open(f"{d}/basalt_calib.json"))
q = Rotation.from_matrix(T1[:3, :3]).as_quat()
cal["value0"]["T_imu_cam"][1].update(px=T1[0, 3], py=T1[1, 3], pz=T1[2, 3], qx=q[0], qy=q[1], qz=q[2], qw=q[3])
json.dump(cal, open(out, "w"), indent=2)
