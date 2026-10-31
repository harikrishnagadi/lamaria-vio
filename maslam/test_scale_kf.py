# self-check of window_ba.py's odo_scaled_factor (Jacobians vs finite differences) and toe_kf_update (Kalman arithmetic)
import ast, numpy as np, gtsam, types
src = open("/Users/hari/paper/lamaria_code/maslam/window_ba.py").read()
ns = {"np": np, "gtsam": gtsam}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("odo_scaled_factor", "scale_rw_factor", "toe_kf_update"):
        exec(ast.get_source_segment(src, n), ns)
rng = np.random.default_rng(0)
M = gtsam.Pose3(gtsam.Rot3.Rodrigues(*rng.normal(0, .1, 3)), rng.normal(0, .5, 3)).matrix()
k1, k2, ks = gtsam.symbol("x", 1), gtsam.symbol("x", 2), gtsam.symbol("s", 0)
f = ns["odo_scaled_factor"](M, k1, k2, ks, gtsam.noiseModel.Isotropic.Sigma(6, 1.0))
v = gtsam.Values()
v.insert(k1, gtsam.Pose3(gtsam.Rot3.Rodrigues(.2, -.1, .3), [1, 2, 3])); v.insert(k2, gtsam.Pose3(gtsam.Rot3.Rodrigues(.25, -.05, .2), [1.4, 2.3, 2.9]))
v.insert(ks, np.array([1.05]))
J = f.linearize(v).jacobian()[0]   # whitened, sigma 1
e0 = f.unwhitenedError(v); num = []
for key, dim in ((k1, 6), (k2, 6), (ks, 1)):
    for i in range(dim):
        d = gtsam.VectorValues()
        for kk, dd in ((k1, 6), (k2, 6), (ks, 1)):
            x = np.zeros(dd); x[i if kk == key else 0] += 1e-6 if kk == key else 0; d.insert(kk, x)
        num.append((f.unwhitenedError(v.retract(d)) - e0) / 1e-6)
num = np.array(num).T; print("max |J - numeric|", np.abs(J - num).max()); assert np.abs(J - num).max() < 1e-4
# zero error at the true scale
v2 = gtsam.Values(); X1 = v.atPose3(k1); v2.insert(k1, X1); Ms = M.copy(); Ms[:3, 3] *= 0.95
v2.insert(k2, X1.compose(gtsam.Pose3(Ms))); v2.insert(ks, np.array([0.95])); assert np.abs(f.unwhitenedError(v2)).max() < 1e-9
# Kalman: stub toe_fit = median of column 1, measurements 0.3 with noise -> converges, std shrinks
ns["a"] = types.SimpleNamespace(toe_kf=[2.6e-4, 0.02]); ns["toe_kf"] = [0.0, 0.25, None, 0]
ns["toe_fit"] = lambda d: float(np.median(d[:, 1]))
for t in range(60, 400, 8):
    ns["toe_kf_update"](np.c_[np.zeros(200), rng.normal(0.3, 0.2, 200), np.zeros((200, 4))], t)
m, P = ns["toe_kf"][:2]; print("kf", round(m, 3), round(np.sqrt(P), 4)); assert abs(m - 0.3) < 0.03 and np.sqrt(P) < 0.03   # steady state with q*8 s vs a 200-row window
print("ok")
