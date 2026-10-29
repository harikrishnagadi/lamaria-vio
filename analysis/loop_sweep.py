"""Replay v4's loop search on a saved keyframe database under different matching settings.

Each accepted loop is judged against the ground truth's relative motion between the two keyframes, using only
quantities that do not depend on the ground truth's body frame: the distance between them and the rotation angle.
So settings are chosen by how many loops are found and how many are wrong, not by a trajectory's ATE.
usage: python loop_sweep.py <run>.txt.loopdb.pkl <seq>
"""
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maslam"))
from loop_closure import LoopCloser, inv  # noqa: E402

db = pickle.load(open(sys.argv[1], "rb"))
gt = np.loadtxt(Path.home() / f"paper/lamaria_runs/{sys.argv[2]}_gt.tum")


def gt_pose(t):
    k = int(np.abs(gt[:, 0] - t).argmin())
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(gt[k, 4:8]).as_matrix(), gt[k, 1:4]
    return T


def angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def correct(k, q, T_rel):
    G = inv(gt_pose(k["t"])) @ gt_pose(q["t"])
    return (abs(np.linalg.norm(T_rel[:3, 3]) - np.linalg.norm(G[:3, 3])) < 0.3
            and abs(angle(T_rel[:3, :3]) - angle(G[:3, :3])) < 3.0)


kfs = db["kfs"]
rows = []
for ratio, reproj, pairs in itertools.product((0.7, 0.8, 0.9), (3.0, 5.0, 8.0), ("cam0", "all")):
    lc = LoopCloser(db["Ks"], db["T_bcs"], ratio=ratio, reproj=reproj)
    found = []                                     # (inliers, correct) of the best candidate per query
    for qi, q in enumerate(kfs):
        best = None
        near = sorted((np.linalg.norm(k["T"][:3, 3] - q["T"][:3, 3]), ki) for ki, k in enumerate(kfs[:qi])
                      if q["t"] - k["t"] > lc.min_dt)
        for d, ki in near[:3]:
            if d > lc.radius:
                break
            k = kfs[ki]
            for qc, qv in q["v"].items():
                for mc, mv in k["v"].items():
                    if pairs == "cam0" and (qc, mc) != (0, 0):
                        continue
                    good = lc.match(qv, mv)
                    if len(good) < 6:
                        continue
                    T_wb, n = lc.pnp(qv, mv, good, qc)
                    if n and np.linalg.norm(T_wb[:3, 3] - q["T"][:3, 3]) <= lc.max_jump and (best is None or n > best[0]):
                        best = (n, correct(k, q, inv(k["T"]) @ T_wb))
        if best:
            found.append(best)
    for min_inl in (10, 15, 20, 30):
        acc = [c for n, c in found if n >= min_inl]
        rows.append((ratio, reproj, pairs, min_inl, len(acc), sum(acc), len(acc) - sum(acc)))
        print(f"ratio {ratio} reproj {reproj:>3} cams {pairs:4} min_inliers {min_inl:>2}: "
              f"{len(acc):3d} loops, {sum(acc):3d} correct, {len(acc) - sum(acc):3d} wrong", flush=True)
