# bench_ransac.py <sift cache> <fx>: findEssentialMat methods vs the current RANSAC (0.999, 1 px) on 20 keyframes' pairs:
# time, accepted pairs (>= 15 inliers), inlier agreement (Jaccard) with RANSAC seed A; RANSAC seed B shows RANSAC's own noise
import pickle, sys, time, cv2, numpy as np
cv2.setNumThreads(1)
feats = pickle.load(open(sys.argv[1], "rb")); n = len(feats); f = float(sys.argv[2])
K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]])
offs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
bf = cv2.BFMatcher(cv2.NORM_L2)
P = []
for j in range(n - 40, n, 2):
    for d in offs:
        i = j - d
        if i < 0: break
        for c in (0, 1):
            vi, vj = feats[i][c], feats[j][c]
            good = [(m, m2) for m, m2 in (p for p in bf.knnMatch(vj["qdesc"], vi["qdesc"], k=2) if len(p) == 2) if m.distance < 0.8 * m2.distance]
            if len(good) >= 15:
                good.sort(key=lambda p: p[0].distance / p[1].distance)   # best ratio first (PROSAC order; the set is the same)
                P.append((j, np.float64([vi["qpts"][m.trainIdx] for m, _ in good]), np.float64([vj["qpts"][m.queryIdx] for m, _ in good])))
def run(meth, seed_off=0, **kw):
    t0 = time.perf_counter(); out = []
    for j, pi, pj in P:
        cv2.setRNGSeed(j + seed_off)
        E, inl = cv2.findEssentialMat(pi, pj, K, meth, 0.999, 1.0, **kw)
        out.append(set(np.nonzero(inl.ravel())[0]) if E is not None and inl is not None and inl.sum() >= 15 else set())
    return time.perf_counter() - t0, out
tA, A = run(cv2.RANSAC)
print(f"{len(P)} pairs with >= 15 ratio matches; RANSAC {tA / len(P) * 1e3:.1f} ms/pair, accepted {sum(map(bool, A))}")
for name, meth, so in [("RANSAC seed B", cv2.RANSAC, 99991), ("USAC_DEFAULT", cv2.USAC_DEFAULT, 0), ("USAC_FAST", cv2.USAC_FAST, 0),
                       ("USAC_PROSAC", cv2.USAC_PROSAC, 0), ("USAC_MAGSAC", cv2.USAC_MAGSAC, 0), ("USAC_ACCURATE", cv2.USAC_ACCURATE, 0)]:
    t, B = run(meth, so)
    both = [(a, b) for a, b in zip(A, B) if a or b]
    jac = np.mean([len(a & b) / len(a | b) for a, b in both])
    flips = sum(bool(a) != bool(b) for a, b in zip(A, B))
    print(f"{name:14s} {t / len(P) * 1e3:6.1f} ms/pair ({tA / t:4.1f}x), accepted {sum(map(bool, B))}, accept flips {flips}, inlier Jaccard {jac:.3f}")
