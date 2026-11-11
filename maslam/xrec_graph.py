# xrec_graph.py: one pose graph over the training walks from xrec_edges.py's cross edges. Nodes are the 1 Hz keyframes
# (Pose3), odometry edges come from each walk's own estimate, cross edges are PnP edges with >= --min_inl inliers that agree
# with their walk pair's rigid consensus (outlier rejection), Cauchy-weighted. Walks are first placed rigidly by chaining
# pair consensus from the best-connected walk; walks not connected keep their estimate. Each trajectory is then corrected
# between its nodes by the interpolated node correction and written as off_<tag>_<label>.txt (estimate format).
# usage: xrec_graph.py <edges.pkl> <label> [--min_inl 30] [--odo_t 0.04] [--odo_r 0.02] [--x_t 0.15] [--x_r 0.25]
import os, argparse, pickle, collections, numpy as np, gtsam
from scipy.spatial.transform import Rotation as Rot, Slerp
ap = argparse.ArgumentParser(); ap.add_argument("edges"); ap.add_argument("label")
ap.add_argument("--min_inl", type=int, default=30)
ap.add_argument("--odo_t", type=float, default=0.04, help="odometry translation sigma, fraction of the step (+ 5 mm)")
ap.add_argument("--odo_r", type=float, default=0.02, help="odometry rotation sigma, deg per sqrt(s); 0.12 deg / 30 s = our measured heading noise")
ap.add_argument("--x_t", type=float, default=0.15); ap.add_argument("--x_r", type=float, default=0.25)
ap.add_argument("--drop", default="", help="walk pairs to leave out, e.g. k09-k10,k04-k06 (diagnosis)")
ap.add_argument("--cauchy", type=float, default=1.0, help="Cauchy scale on cross edges (whitened); 0 = plain Gaussian")
ap.add_argument("--vce", type=int, default=0, help="rounds of per-walk odometry weights")
ap.add_argument("--x_place", type=float, default=0, help="cross edges share their place's map error: per (pair, place) cluster "
                "(query gaps > 20 s) translation sigma this many m, rotation --x_r, each edge's scaled by sqrt(edges at the place); 0 = per edge")
ap.add_argument("--wscale", default="", help="DIAGNOSIS ONLY: per-walk odometry sigma multipliers tag=rot/trans,... (oracle: GT 30 s heading/scale std over the median walk's)")
ap.add_argument("--rigid", type=int, default=0, help="rounds of: each walk's local scale against the consensus (solved / own step length over +-30 s) goes "
                "into its odometry, then the steps are stiff (--rigid_t) and the solve repeats. The error left by the loose graph is a smooth 0.3-0.5 m bow over "
                "200-400 m: walks are averaged point by point, their shape (0.1 % locally) is not used")
ap.add_argument("--rigid_t", type=float, default=0.01, help="odometry translation sigma (fraction of the step) in the --rigid rounds")
ap.add_argument("--without", default="", help="walk tags whose edges are all left out (they keep their estimate), e.g. the moving-platform walks")
ap.add_argument("--prune", type=float, default=0, help="after the solve, drop walk pairs whose median cross-edge misfit exceeds this many m and solve again (up to 5 rounds); 0 = off")
ap.add_argument("--cons_t", type=float, default=8.0); ap.add_argument("--cons_r", type=float, default=3.0)
a = ap.parse_args()
from xrec_common import H, SP, est_path, interp
P = pickle.load(open(a.edges, "rb")); W, rows, suf = P["W"], P["rows"], P["suf"]
est, names = [], []
for seq, tag in W:
    est.append(np.loadtxt(est_path(seq, tag, suf))); names.append(np.loadtxt(f"{H}lamaria_data/training/{seq}/camstamp_cam0.txt", dtype=str)[10:])
wk = np.array([r[0] for r in rows]); tk = np.array([float(names[w][i, 0]) for w, i in rows])
pose = [interp(e)[0] for e in est]; T0 = [pose[w](t) for w, t in zip(wk, tk)]   # one interpolator per walk: built per keyframe it took 17 min on 54 walks

# cross edges: the floor, then pair consensus on the implied rigid transform (walk q's frame -> walk c's frame)
drop = {frozenset(x.split("-")) for x in a.drop.split(",") if x}; wo = set(a.without.split(","))
E = [e for e in P["edges"] if e["inl"] >= a.min_inl and frozenset((W[e["wq"]][1], W[e["wc"]][1])) not in drop and not {W[e["wq"]][1], W[e["wc"]][1]} & wo]
def rdeg(R): return np.degrees(np.linalg.norm(Rot.from_matrix(R).as_rotvec()))
X = [T0[e["c"]] @ e["Z"] @ np.linalg.inv(T0[e["q"]]) for e in E]   # maps walk wq coordinates into walk wc coordinates
pair = collections.defaultdict(list)
for j, e in enumerate(E):
    k = (min(e["wq"], e["wc"]), max(e["wq"], e["wc"])); pair[k].append((j, X[j] if e["wc"] == k[1] else np.linalg.inv(X[j])))
keep, rigid = [], {}
for k, L in pair.items():   # consensus: the hypothesis most edges agree with (translation and rotation)
    js = np.array([j for j, _ in L]); Xa = np.array([x for _, x in L]); best = js[:0]
    for Xh in Xa:   # rotation angle from the trace of Xj Xh^T, all edges of the pair at once
        ang = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Xa[:, :3, :3], Xh[:3, :3]) - 1) / 2, -1, 1)))
        ag = js[(np.linalg.norm(Xa[:, :3, 3] - Xh[:3, 3], axis=1) < a.cons_t) & (ang < a.cons_r)]
        if len(ag) > len(best): best = ag
    if len(best) >= 3:
        keep += best.tolist(); Xs = Xa[np.isin(js, best)]; R = Rot.from_matrix(Xs[:, :3, :3]).mean().as_matrix()
        rigid[k] = (len(best), np.block([[R, np.mean([x[:3, 3] for x in Xs], 0)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
print(f"{len(E)} edges >= {a.min_inl} inliers; {len(keep)} agree with their pair ({len(E) - len(keep)} rejected); pairs: "
      + ", ".join(f"{W[i][1]}-{W[j][1]}:{n}" for (i, j), (n, _) in sorted(rigid.items())))
# rigid placement: BFS from the best-connected walk over the strongest pairs (G[w] maps walk w into the root's frame)
deg = collections.Counter(); [deg.update({i: n, j: n}) for (i, j), (n, _) in rigid.items()]
root = deg.most_common(1)[0][0]; G = {root: np.eye(4)}; fr = [root]
while fr:
    nxt = []
    for b in fr:
        for (i, j), (n, Xr) in sorted(rigid.items(), key=lambda x: -x[1][0]):   # Xr maps i -> j
            if j == b and i not in G: G[i] = G[b] @ Xr; nxt.append(i)
            if i == b and j not in G: G[j] = G[b] @ np.linalg.inv(Xr); nxt.append(j)
    fr = nxt
print(f"root {W[root][1]}; connected {len(G)}/{len(W)}: {[W[w][1] for w in sorted(G)]}")

nodes = [k for k in range(len(rows)) if wk[k] in G]
v = gtsam.Values()
for k in nodes: v.insert(k, gtsam.Pose3(G[wk[k]] @ T0[k]))
place = {}   # edge -> edges at its (pair, place) cluster
for k in {(min(E[j]["wq"], E[j]["wc"]), max(E[j]["wq"], E[j]["wc"])) for j in keep}:
    js = sorted((j for j in keep if (min(E[j]["wq"], E[j]["wc"]), max(E[j]["wq"], E[j]["wc"])) == k), key=lambda j: E[j]["tq" if E[j]["wq"] == k[0] else "tc"])
    ts = [E[j]["tq" if E[j]["wq"] == k[0] else "tc"] for j in js]; cl = [[js[0]]]
    for j, t0_, t1_ in zip(js[1:], ts[:-1], ts[1:]): cl.append([j]) if t1_ - t0_ > 20 else cl[-1].append(j)
    place.update({j: len(c) for c in cl for j in c})
def xnoise(j):
    xt, f = (a.x_place, np.sqrt(place[j])) if a.x_place > 0 else (a.x_t, 1.0)
    n = gtsam.noiseModel.Diagonal.Sigmas(f * np.r_[[np.radians(a.x_r)] * 3, [xt] * 3])
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(a.cauchy), n) if a.cauchy > 0 else n
sc, odo_t = np.ones(len(rows)), a.odo_t   # per odometry step: scale applied to its translation (--rigid), and the translation sigma in use
def build(w_scale):   # w_scale: per-walk odometry sigma multiplier (variance components)
    g, odo = gtsam.NonlinearFactorGraph(), collections.defaultdict(list)
    g.add(gtsam.PriorFactorPose3(nodes[0], gtsam.Pose3(G[wk[nodes[0]]] @ T0[nodes[0]]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    for k0, k1 in zip(nodes[:-1], nodes[1:]):
        if wk[k0] != wk[k1]: continue
        Z = np.linalg.inv(T0[k0]) @ T0[k1]; Z[:3, 3] *= sc[k0]; st = 0.005 + odo_t * np.linalg.norm(Z[:3, 3]); sr = np.radians(a.odo_r) * np.sqrt(max(tk[k1] - tk[k0], 0.1))
        f = gtsam.BetweenFactorPose3(k0, k1, gtsam.Pose3(Z), gtsam.noiseModel.Diagonal.Sigmas(w_scale[wk[k0]] * np.r_[[sr] * 3, [st] * 3]))
        g.add(f); odo[wk[k0]].append(f)
    nx = 0
    for j in keep:
        e = E[j]
        if e["wq"] in G and e["wc"] in G: g.add(gtsam.BetweenFactorPose3(e["c"], e["q"], gtsam.Pose3(e["Z"]), xnoise(j))); nx += 1
    return g, odo, nx
ws = {x.split("=")[0]: [float(y) for y in x.split("=")[1].split("/")] for x in a.wscale.split(",") if x}
scale = {w: np.repeat(ws.get(W[w][1], [1.0, 1.0]), 3) for w in G}   # (rot x3, trans x3) sigma multipliers
g, odo, nx = build(scale); r = gtsam.LevenbergMarquardtOptimizer(g, v, gtsam.LevenbergMarquardtParams()).optimize()
def misfit(r):   # cross-edge misfit after a solve, per walk pair: [(translation m, rotation deg)]
    res = collections.defaultdict(list)
    for j in keep:
        e = E[j]
        if e["wq"] in G and e["wc"] in G:
            D = np.linalg.inv(e["Z"]) @ np.linalg.inv(r.atPose3(e["c"]).matrix()) @ r.atPose3(e["q"]).matrix()
            res[tuple(sorted((W[e["wq"]][1], W[e["wc"]][1])))].append((np.linalg.norm(D[:3, 3]), rdeg(D[:3, :3])))
    return res
for it in range(5 if a.prune > 0 else 0):   # pairs the solve cannot satisfy are wrong places or a walk that left the street frame (moving platform)
    bad = {k for k, L in misfit(r).items() if np.median([x[0] for x in L]) > a.prune}
    if not bad: break
    print(f"prune {it + 1}: " + ", ".join(f"{i}-{j}" for i, j in sorted(bad)))
    keep = [j for j in keep if tuple(sorted((W[E[j]["wq"]][1], W[E[j]["wc"]][1]))) not in bad]
    g, odo, nx = build(scale); r = gtsam.LevenbergMarquardtOptimizer(g, r, gtsam.LevenbergMarquardtParams()).optimize()
wn = collections.defaultdict(list); [wn[wk[k]].append(k) for k in nodes]
for it in range(a.rigid):
    sc_old = sc.copy()
    for w, kn in wn.items():
        if len(kn) < 3: continue
        l1 = np.linalg.norm(np.diff([r.atPose3(k).translation() for k in kn], axis=0), axis=1); l0 = np.linalg.norm(np.diff([T0[k][:3, 3] for k in kn], axis=0), axis=1)
        c1, c0 = np.r_[0, np.cumsum(l1)], np.r_[0, np.cumsum(l0)]; i = np.arange(len(l0)); lo, hi = np.clip(i - 30, 0, len(l0)), np.clip(i + 31, 0, len(l0))
        sc[kn[:-1]] = np.clip((c1[hi] - c1[lo]) / np.maximum(c0[hi] - c0[lo], 1.0), 0.9, 1.1)   # under 1 m walked in the window: no estimate, ~1
    ds = np.percentile(np.abs(sc - sc_old), 99)
    if ds < 1e-4: print(f"rigid: settled after {it} rounds"); break   # the scales no longer move: solving again would change nothing
    odo_t = a.rigid_t; print(f"rigid {it + 1}: 99% of the steps' scales moved < {ds:.5f}; local scale per walk, median (5%..95%): " + ", ".join(f"{W[w][1]} {np.median(sc[kn[:-1]]):.4f} ({np.percentile(sc[kn[:-1]], 5):.3f}..{np.percentile(sc[kn[:-1]], 95):.3f})" for w, kn in sorted(wn.items()) if W[w][1][0] == "v"))
    g, odo, nx = build(scale); r = gtsam.LevenbergMarquardtOptimizer(g, r, gtsam.LevenbergMarquardtParams()).optimize()
for it in range(a.vce):   # per-walk odometry weights: sigma scales by sqrt(mean whitened chi2 / median walk's), as visloc-rs --vce
    chi = {w: np.mean([2 * f.error(r) / 6 for f in fs]) for w, fs in odo.items()}; med = np.median(list(chi.values()))
    scale = {w: np.clip(scale[w] * np.sqrt(chi[w] / med), 0.2, 10) for w in scale}   # clipped as visloc-rs: unclipped, weakly linked walks ran away (4_10 -> 0.00 after 3 rounds)
    print(f"vce {it + 1}: " + ", ".join(f"{W[w][1]} {scale[w][0]:.2f}/{scale[w][3]:.2f}" for w in sorted(scale)))
    g, odo, nx = build(scale); r = gtsam.LevenbergMarquardtOptimizer(g, r, gtsam.LevenbergMarquardtParams()).optimize()
print(f"{len(nodes)} nodes, {nx} cross edges; error {g.error(v):.1f} -> {g.error(r):.1f}")
res = misfit(r)
print("misfit after solve (median m / deg, share > 1 m): " + ", ".join(f"{i}-{j} {np.median([x[0] for x in L]):.2f}/{np.median([x[1] for x in L]):.2f}/{np.mean([x[0] > 1 for x in L]):.0%}" for (i, j), L in sorted(res.items())))

out = os.path.dirname(os.path.abspath(a.edges))
for w, (seq, tag) in enumerate(W):
    Ew = est[w]; fn = f"{out}/off_{tag}_{a.label}.txt"
    if w not in G: np.savetxt(fn, Ew, fmt="%d" + " %.9f" * 7); continue
    kn = [k for k in nodes if wk[k] == w]; tn = tk[kn]
    C = [r.atPose3(k).matrix() @ np.linalg.inv(T0[k]) for k in kn]   # node corrections (world from estimate world)
    Cr = Slerp(tn, Rot.from_matrix(np.array([c[:3, :3] for c in C]))); t = np.clip(Ew[:, 0] / 1e9, tn[0], tn[-1])
    Rc = Cr(t).as_matrix(); tc = np.c_[[np.interp(t, tn, [c[i, 3] for c in C]) for i in range(3)]].T
    # shortcut: lerped translation of a large rigid correction is exact only at nodes; nodes are 1 s apart, so the error is ~mm
    Rn = Rc @ Rot.from_quat(Ew[:, 4:8]).as_matrix(); pn = np.einsum("nij,nj->ni", Rc, Ew[:, 1:4]) + tc
    np.savetxt(fn, np.c_[Ew[:, 0], pn, Rot.from_matrix(Rn).as_quat()], fmt="%d" + " %.9f" * 7)
print("wrote", f"{out}/off_<tag>_{a.label}.txt")
