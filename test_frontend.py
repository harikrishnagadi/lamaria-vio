import os, sys, numpy as np
sys.path.insert(0, "/home/hari/lamaria/maslam")
from frontend import MapAnythingFrontend, rel_pose

SEQ = "R_11_5cp"
base = f"/home/hari/lamaria/data/training/{SEQ}"
datadir = f"{base}/{SEQ}/aria/cam0/data"
paths = []
for line in open(f"{base}/camstamp_cam0.txt"):
    ts, name = line.split(); paths.append(os.path.join(datadir, name))
paths = paths[::2]

fe = MapAnythingFrontend()
print("model loaded", flush=True)

# Two OVERLAPPING windows to test relative-pose CONSISTENCY (gauge invariance)
w1 = paths[400:412]   # frames 400..411
w2 = paths[404:416]   # frames 404..415  (overlap 404..411)
p1, c1, s1 = fe.infer_window(w1)
p2, c2, s2 = fe.infer_window(w2)
print(f"scales: w1={s1:.3f} w2={s2:.3f}  confs w1[{c1.min():.2f},{c1.max():.2f}]", flush=True)

# Relative pose between overlap frame pair (404->411) computed in each window's frame
# w1 indices: 404 is idx4, 411 is idx11 ; w2 indices: 404 is idx0, 411 is idx7
Rij_w1 = rel_pose(p1[4], p1[11])
Rij_w2 = rel_pose(p2[0], p2[7])
dt = np.linalg.norm(Rij_w1[:3,3] - Rij_w2[:3,3])
dR = np.linalg.norm(Rij_w1[:3,:3] - Rij_w2[:3,:3])
print(f"CONSISTENCY of rel-pose(404->411) across windows: trans diff={dt*100:.1f} cm, rot diff(fro)={dR:.4f}", flush=True)
print(f"  |trans(404->411)| = {np.linalg.norm(Rij_w1[:3,3]):.3f} m (metric, ~7 frames of walking)", flush=True)

# consecutive inter-frame steps within w1
steps = [np.linalg.norm(rel_pose(p1[i], p1[i+1])[:3,3]) for i in range(len(w1)-1)]
print(f"consecutive steps (m): {[f'{s:.3f}' for s in steps]}", flush=True)
print("FRONTEND_TEST_DONE", flush=True)
