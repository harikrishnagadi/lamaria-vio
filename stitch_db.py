"""Merge the pieces of a restarted run (restart.py) into the files window_ba.py reads: <out>.odo and <out>.loopdb.pkl.

Each piece contributes its own time range: from its switch time to the next piece's. Its odometry (pre-loop, per frame)
and keyframes are moved rigidly so they continue the previous piece at the switch frame; both runs share the frame
timestamps, so the switch frame is the same image in both. Loops are kept when both ends lie in the same piece (their
relative poses do not depend on the world frame), re-indexed into the merged keyframe list.
usage: python stitch_db.py <out>.txt <run0>.txt <t_switch1 s> <run1>.txt [<t_switch2 s> <run2>.txt ...]
"""
import pickle
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def mats(rows):
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    T[:, :3, 3] = rows[:, 1:4]
    return T


def stitch(out, pieces):
    """pieces: [(from time s, run .txt)], the first from -inf."""
    rows, kfs, loops, db0 = [], [], [], None
    for p, (t_from, run) in enumerate(pieces):
        t_to = pieces[p + 1][0] if p + 1 < len(pieces) else np.inf
        odo = np.loadtxt(run + ".odo")
        T = mats(odo)
        G = np.eye(4)
        if p:   # continue the previous piece at the switch frame
            prev_t, prev_T = np.concatenate([r[:, 0] for r in rows]), mats(np.concatenate(rows))
            j = int(np.argmin(np.abs(odo[:, 0] - prev_t[-1])))
            assert abs(odo[j, 0] - prev_t[-1]) < 1e6, "pieces share no frame at the switch"   # ns
            G = prev_T[-1] @ np.linalg.inv(T[j])
        m = (odo[:, 0] / 1e9 >= t_from) & (odo[:, 0] / 1e9 < t_to)
        Tm = G @ T[m]
        r = odo[m].copy()
        r[:, 1:4] = Tm[:, :3, 3]
        r[:, 4:8] = Rotation.from_matrix(Tm[:, :3, :3]).as_quat()
        rows.append(r)
        db = pickle.load(open(run + ".loopdb.pkl", "rb"))
        db0 = db0 or db
        sel = [q for q, k in enumerate(db["kfs"]) if t_from <= k["t"] < t_to]
        new = {q: len(kfs) + n for n, q in enumerate(sel)}
        kfs += [dict(db["kfs"][q], T=G @ db["kfs"][q]["T"]) for q in sel]
        loops += [(new[a], new[b], rel, n) for a, b, rel, n in db["loops"] if a in new and b in new]
    rows = np.concatenate(rows)
    assert np.all(np.diff(rows[:, 0]) > 0), "merged odometry must be time-ordered"
    for k in kfs:   # frame index = row in the merged odometry
        k["i"] = int(np.argmin(np.abs(rows[:, 0] / 1e9 - k["t"])))
    np.savetxt(out + ".odo", rows, fmt="%.0f" + " %.6f" * 3 + " %.9f" * 4)
    pickle.dump(dict(kfs=kfs, Ks=db0["Ks"], T_bcs=db0["T_bcs"], loops=loops, stats={}), open(out + ".loopdb.pkl", "wb"))
    print(f"stitched db: {len(rows)} frames, {len(kfs)} keyframes, {len(loops)} loops from {len(pieces)} pieces", flush=True)


if __name__ == "__main__":
    args = sys.argv[2:]
    stitch(sys.argv[1], [(-np.inf, args[0])] + [(float(args[q]), args[q + 1]) for q in range(1, len(args), 2)])
