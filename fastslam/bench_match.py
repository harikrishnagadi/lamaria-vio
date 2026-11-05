# bench_match.py <tag> <seq> [n]: window_ba's CPU matching (BLAS ratio test + OpenCV 5-point RANSAC, as match_kf) vs
# gpu_match.match_keyframes on the last n keyframes x 18 offsets x 2 cams of a 4 Hz walk; OpenCV's own run-to-run floor
# (shuffled match order) for scale. Reports time per pair, accepted pairs, flips, inlier Jaccard.
import pickle, sys, time, numpy as np, cv2, yaml, torch
sys.path.insert(0, "../maslam"); import gpu_match
tag, seq = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 60
S = f"/Users/hari/paper/lamaria_runs/speed/bzr_{tag}.txt"; D = f"/Users/hari/paper/lamaria_data/training/{seq}"
kfs = pickle.load(open(S + ".loopdb.pkl", "rb"))["kfs"]; feats = pickle.load(open(S + ".sift1500c0.01.pkl", "rb"))
for k, v in zip(kfs, feats): k["v"] = v
Ks, Tbc = {}, {}
for c in (0, 1):
    y = yaml.safe_load(open(f"{D}/calib_cam{c}.yaml")); fx, fy, cx, cy = y["calibration"][:4]
    Ks[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); Tbc[c] = np.array(y["Tic"])
offs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]; js = list(range(len(kfs) - n, len(kfs)))
cv2.setNumThreads(1)
def ratio(q, t):
    d2 = (q * q).sum(1)[:, None] + (t * t).sum(1)[None] - 2 * q @ t.T
    i2 = np.argpartition(d2, 1, axis=1)[:, :2]; dd = np.sqrt(np.maximum(np.take_along_axis(d2, i2, 1), 0))
    k = np.nonzero(dd[:, 0] < 0.8 * dd[:, 1])[0]; return k, i2[k, 0]
def cpu(shuffle):
    out = {}; rng = np.random.default_rng(1)
    for j in js:
        for d in offs:
            i = j - d
            if i < 0: break
            for c in (0, 1):
                q, t = ratio(kfs[j]["v"][c]["qdesc"], kfs[i]["v"][c]["qdesc"])
                if len(q) < 15: continue
                o = rng.permutation(len(q)) if shuffle else np.arange(len(q))
                E, inl = cv2.findEssentialMat(np.float64(kfs[i]["v"][c]["qpts"][t[o]]), np.float64(kfs[j]["v"][c]["qpts"][q[o]]), Ks[c], cv2.RANSAC, 0.999, 1.0)
                if E is None or inl is None or inl.sum() < 15: continue
                out[(j, i, c)] = {(int(t[o][x]), int(q[o][x])) for x in np.nonzero(inl.ravel())[0]}
    return out
t0 = time.perf_counter(); ref = cpu(False); tc = time.perf_counter() - t0
floor = cpu(True)
gen = torch.Generator().manual_seed(0); gpu_match.match_keyframes(kfs, js[:2], offs, Ks, Tbc, gen)   # warm-up
torch.mps.synchronize(); t0 = time.perf_counter(); G = gpu_match.match_keyframes(kfs, js, offs, Ks, Tbc, gen); torch.mps.synchronize(); tg = time.perf_counter() - t0
gpu = {(j, i, c): set(p) for j, r in G.items() for i, c, p in r}
npair = sum(1 for j in js for d in offs if j - d >= 0) * 2
def cmp(a, b):
    keys = set(a) | set(b); flips = sum((k in a) != (k in b) for k in keys)
    jac = np.mean([len(a[k] & b[k]) / len(a[k] | b[k]) for k in set(a) & set(b)])
    return f"accepted {len(b)} vs {len(a)}, flips {flips}, inlier Jaccard {jac:.3f}, inliers {sum(map(len, b.values()))} vs {sum(map(len, a.values()))}"
print(f"{seq} {npair} pairs: CPU {tc / npair * 1e3:.1f} ms/pair, GPU {tg / npair * 1e3:.2f} ms/pair ({tc / tg:.1f}x)")
print(f"  GPU vs OpenCV:            {cmp(ref, gpu)}")
print(f"  OpenCV shuffled vs OpenCV: {cmp(ref, floor)}")
if "--flips" in sys.argv:
    from collections import Counter
    lost = [k for k in ref if k not in gpu]; extra = [k for k in gpu if k not in ref]
    print("  lost by offset:", sorted(Counter(k[0] - k[1] for k in lost).items()))
    print("  lost: OpenCV inliers median", np.median([len(ref[k]) for k in lost]), " gained:", len(extra))
