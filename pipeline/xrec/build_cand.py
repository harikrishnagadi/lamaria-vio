# build_cand.py <graph label> <out dir>: the 63 test walks' graph outputs (off_<tag>_<label>.txt) as a LaMAria submission folder <out dir>/slam/<seq>.txt,
# each checked against the current submission file lamaria_runs/test_submission/final/<seq>.txt: same rows and timestamps, finite, unit quaternions, increasing time;
# and how far the graph moved the walk (residual after a similarity fit of new to old). Nothing is uploaded.
import os, re, sys, numpy as np
H = os.path.expanduser("~/paper/"); X = H + "lamaria_runs/xrec/"; lab, out = sys.argv[1:3]; REF = os.environ.get("XREC_EST", H + "lamaria_runs/test_submission/final"); os.makedirs(out + "/slam", exist_ok=True)
spec = ",".join(re.search(v + r'="?([^"\n ]+)', open(X + f).read()).group(1) for f, v in (("t54.sh", "XT"), ("t84.sh", "XU")))
def ume(A, B):
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb; U, D, Vt = np.linalg.svd(b.T @ a / len(A)); S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ S @ Vt
    c = (D * np.diag(S)).sum() / (a ** 2).sum() * len(A); return c, R, mb - c * R @ ma
rep = []
for st in spec.split(","):
    seq, tag = st.split(":"); new = np.loadtxt(f"{X}off_{tag}_{lab}.txt"); old = np.loadtxt(f"{REF}/{seq}.txt")
    assert new.shape == old.shape and np.array_equal(new[:, 0], old[:, 0]), f"{seq}: rows or timestamps differ"
    assert np.isfinite(new).all() and (np.diff(new[:, 0]) > 0).all() and np.abs(np.linalg.norm(new[:, 4:8], axis=1) - 1).max() < 1e-6, f"{seq}: bad values"
    c, R, t = ume(new[::20, 1:4], old[::20, 1:4]); d = np.linalg.norm(c * new[::20, 1:4] @ R.T + t - old[::20, 1:4], axis=1)
    L = np.linalg.norm(np.diff(old[::20, 1:4], axis=0), axis=1).sum(); rep.append((seq, len(new), d.mean(), d.max(), 100 * (1 / c - 1), L, np.abs(new[:, 1:8] - old[:, 1:8]).max() < 1e-9))
    np.savetxt(f"{out}/slam/{seq}.txt", new, fmt="%d %.6f %.6f %.6f %.9f %.9f %.9f %.9f")
print(len(rep), "walks written to", out + "/slam;", sum(r[6] for r in rep), "unchanged from the current submission")
m = np.array([r[2] for r in rep]); print(f"change against the current submission after a similarity fit: mean per walk median {np.median(m):.2f} m, 90% {np.percentile(m, 90):.2f} m; scale change median {np.median([r[4] for r in rep]):+.2f} %")
print("largest changes (walk: mean / max m, scale %, path m):", ", ".join(f"{r[0][9:]}: {r[2]:.1f}/{r[3]:.1f}, {r[4]:+.1f}, {r[5]:.0f}" for r in sorted(rep, key=lambda r: -r[2])[:10]))
