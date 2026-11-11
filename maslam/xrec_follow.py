# xrec_follow.py: place walks that were left out of the cross-walk graph (xrec_graph.py --without: the moving-platform walks, whose
# estimate is partly cabin-relative) against the finished graph. They follow and do not lead: every other walk stays as solved. Each
# cross edge of a follower becomes a pose prior on its keyframe (the other walk's solved pose composed with the edge), kept if it
# agrees with the walk's rigid consensus; its own odometry is --loose times looser than in the graph. No GT is read.
# usage: xrec_follow.py <edges.pkl> <graph label> <follower tags a,b,..> [--loose 5] [--min_edges 10]
#        reads off_<tag>_<label>.txt and <label>.log beside <edges.pkl>, overwrites off_<follower>_<label>.txt
import os, re, argparse, pickle, numpy as np, gtsam
from scipy.spatial.transform import Rotation as Rot, Slerp
ap = argparse.ArgumentParser(); ap.add_argument("edges"); ap.add_argument("label"); ap.add_argument("followers")
ap.add_argument("--loose", type=float, default=5.0); ap.add_argument("--min_edges", type=int, default=10)
ap.add_argument("--odo_t", type=float, default=0.04); ap.add_argument("--odo_r", type=float, default=0.01)   # as the graph's loose solve
ap.add_argument("--x_t", type=float, default=0.15); ap.add_argument("--x_r", type=float, default=0.25); ap.add_argument("--min_inl", type=int, default=30)
ap.add_argument("--cons_t", type=float, default=8.0); ap.add_argument("--cons_r", type=float, default=3.0)
a = ap.parse_args()
from xrec_common import H, est_path, interp
out = os.path.dirname(os.path.abspath(a.edges)); P = pickle.load(open(a.edges, "rb")); W, rows, suf = P["W"], P["rows"], P["suf"]; tags = [t for _, t in W]
conn = set(re.findall(r"'([^']+)'", [l for l in open(f"{out}/{a.label}.log", errors="replace") if "connected " in l][-1]))   # walks the graph solved
solved = {}
def spose(w):   # a solved walk's pose(t) in the graph's frame
    if w not in solved: solved[w] = interp(np.loadtxt(f"{out}/off_{tags[w]}_{a.label}.txt"))[0]
    return solved[w]
xn = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(1.0), gtsam.noiseModel.Diagonal.Sigmas(np.r_[[np.radians(a.x_r)] * 3, [a.x_t] * 3]))
for tag in a.followers.split(","):
    f = tags.index(tag); seq = W[f][0]; assert tag not in conn, f"{tag} is part of the graph"
    Ew = np.loadtxt(est_path(seq, tag, suf)); own = interp(Ew)[0]; names = np.loadtxt(f"{H}lamaria_data/training/{seq}/camstamp_cam0.txt", dtype=str)[10:]
    kn = [k for k, (w, i) in enumerate(rows) if w == f]; tk = {k: float(names[rows[k][1], 0]) for k in kn}; T0 = {k: own(tk[k]) for k in kn}
    meas = []   # (keyframe, its pose in the graph frame according to one edge)
    for e in P["edges"]:
        if e["inl"] < a.min_inl: continue
        if e["wq"] == f and tags[e["wc"]] in conn: meas.append((e["q"], spose(e["wc"])(e["tc"]) @ e["Z"]))
        elif e["wc"] == f and tags[e["wq"]] in conn: meas.append((e["c"], spose(e["wq"])(e["tq"]) @ np.linalg.inv(e["Z"])))
    if len(meas) < a.min_edges: print(f"{tag}: {len(meas)} edges to solved walks, left as it is"); continue
    A = np.array([T @ np.linalg.inv(T0[k]) for k, T in meas]); best = np.zeros(len(A), bool)   # each edge's idea of (graph frame <- own frame)
    for Ah in A[::max(1, len(A) // 500)]:   # rigid consensus, as xrec_graph.py's per pair
        ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", A[:, :3, :3], Ah[:3, :3]) - 1) / 2, -1, 1)))
        ag = (np.linalg.norm(A[:, :3, 3] - Ah[:3, 3], axis=1) < a.cons_t) & (ang < a.cons_r)
        if ag.sum() > best.sum(): best = ag
    if best.sum() < a.min_edges: print(f"{tag}: {best.sum()} of {len(meas)} edges agree, left as it is"); continue
    A0 = np.eye(4); A0[:3, :3] = Rot.from_matrix(A[best, :3, :3]).mean().as_matrix(); A0[:3, 3] = A[best, :3, 3].mean(0)
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k in kn: v.insert(k, gtsam.Pose3(A0 @ T0[k]))
    for k0, k1 in zip(kn[:-1], kn[1:]):
        Z = np.linalg.inv(T0[k0]) @ T0[k1]; st = 0.005 + a.odo_t * np.linalg.norm(Z[:3, 3]); sr = np.radians(a.odo_r) * np.sqrt(max(tk[k1] - tk[k0], 0.1))
        g.add(gtsam.BetweenFactorPose3(k0, k1, gtsam.Pose3(Z), gtsam.noiseModel.Diagonal.Sigmas(a.loose * np.r_[[sr] * 3, [st] * 3])))
    for (k, T), ok in zip(meas, best):
        if ok: g.add(gtsam.PriorFactorPose3(k, gtsam.Pose3(T), xn))
    r = gtsam.LevenbergMarquardtOptimizer(g, v, gtsam.LevenbergMarquardtParams()).optimize(); tn = np.array([tk[k] for k in kn])
    C = [r.atPose3(k).matrix() @ np.linalg.inv(T0[k]) for k in kn]   # node corrections, applied between nodes as xrec_graph.py does
    t = np.clip(Ew[:, 0] / 1e9, tn[0], tn[-1]); Rc = Slerp(tn, Rot.from_matrix(np.array([c[:3, :3] for c in C])))(t).as_matrix()
    tc = np.c_[[np.interp(t, tn, [c[i, 3] for c in C]) for i in range(3)]].T
    pn = np.einsum("nij,nj->ni", Rc, Ew[:, 1:4]) + tc; qn = Rot.from_matrix(Rc @ Rot.from_quat(Ew[:, 4:8]).as_matrix()).as_quat()
    np.savetxt(f"{out}/off_{tag}_{a.label}.txt", np.c_[Ew[:, 0], pn, qn], fmt="%d" + " %.9f" * 7)
    d = np.array([np.linalg.norm((np.linalg.inv(A0) @ r.atPose3(k).matrix())[:3, 3] - T0[k][:3, 3]) for k in kn])   # how far the placement bends the walk
    print(f"{tag}: {best.sum()} of {len(meas)} edges kept, on {len({k for (k, _), ok in zip(meas, best) if ok})} of {len(kn)} keyframes; "
          f"moved against its own shape: median {np.median(d):.2f} m, max {d.max():.1f} m; error {g.error(v):.0f} -> {g.error(r):.0f}", flush=True)
