# bench_match.py <sift cache> <K yaml-free fx>: time split of window_ba's match_kf (knn vs essential matrix) + a BLAS knn, on 20 keyframes
import pickle, sys, time, cv2, numpy as np
cv2.setNumThreads(1)
feats = pickle.load(open(sys.argv[1], "rb")); n = len(feats)
K = np.array([[float(sys.argv[2]), 0, 320], [0, float(sys.argv[2]), 240], [0, 0, 1]])
offs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
bf = cv2.BFMatcher(cv2.NORM_L2)
def blas_knn(q, t):   # 2 nearest of each q row in t, squared L2 via one sgemm
    d2 = (q * q).sum(1)[:, None] + (t * t).sum(1)[None] - 2 * q @ t.T
    i2 = np.argpartition(d2, 1, axis=1)[:, :2]; dd = np.take_along_axis(d2, i2, 1)
    o = np.argsort(dd, 1); i2 = np.take_along_axis(i2, o, 1); dd = np.sqrt(np.maximum(np.take_along_axis(dd, o, 1), 0))
    return i2, dd
tk = te = tb = 0; npair = same = tot = 0
for j in range(n - 20, n):
    for d in offs:
        i = j - d
        if i < 0: break
        for c in (0, 1):
            vi, vj = feats[i][c], feats[j][c]
            t0 = time.perf_counter(); good = [m for m, m2 in (p for p in bf.knnMatch(vj["qdesc"], vi["qdesc"], k=2) if len(p) == 2) if m.distance < 0.8 * m2.distance]; tk += time.perf_counter() - t0
            t0 = time.perf_counter(); i2, dd = blas_knn(vj["qdesc"], vi["qdesc"]); g2 = np.nonzero(dd[:, 0] < 0.8 * dd[:, 1])[0]; tb += time.perf_counter() - t0
            a_ = {(m.queryIdx, m.trainIdx) for m in good}; b_ = {(q, int(i2[q, 0])) for q in g2}; same += len(a_ & b_); tot += max(len(a_), len(b_))
            npair += 1
            if len(good) < 15: continue
            pj = np.float64([vj["qpts"][m.queryIdx] for m in good]); pi = np.float64([vi["qpts"][m.trainIdx] for m in good])
            t0 = time.perf_counter(); cv2.findEssentialMat(pi, pj, K, cv2.RANSAC, 0.999, 1.0); te += time.perf_counter() - t0
print(f"{npair} image pairs: knn {tk / npair * 1e3:.1f} ms, essential {te / npair * 1e3:.1f} ms, blas knn {tb / npair * 1e3:.1f} ms; blas matches identical {same / max(tot, 1) * 100:.2f}%")
