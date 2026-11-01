# three-cornered hat: from pairwise Sim3 ATEs of three trajectories with independent errors, e_i^2 = (d_ij^2 + d_ik^2 - d_jk^2)/2;
# checked against GT on training walks (diagnosis); usage: hat.py
import numpy as np, os
R = os.path.expanduser('~/paper/lamaria_runs/'); V = os.path.expanduser('~/paper/lamaria_code/visloc_run/vio_ref/')
def load(f, ns):
    d = np.loadtxt(f); return (d[:, 0] / 1e9 if ns else d[:, 0]), d[:, 1:4]
def sim3(A, B):
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb; U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rr = U @ D @ Vt; s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean(); return s, Rr, mb - s * Rr @ ma
def ate(x, y):
    (ta, pa), (tb, pb) = x, y
    i = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1); i = np.where(np.abs(tb[i - 1] - ta) < np.abs(tb[i] - ta), i - 1, i); ok = np.abs(tb[i] - ta) < 0.1
    A, B = pa[ok], pb[i[ok]]; s, Rr, c = sim3(A, B); return np.sqrt((np.linalg.norm((s * (Rr @ A.T)).T + c - B, axis=1) ** 2).mean())
def hat(a, b, c):
    dab, dac, dbc = ate(a, b), ate(a, c), ate(b, c)
    return [np.sqrt(max(v, 0) / 2) for v in (dab**2 + dac**2 - dbc**2, dab**2 + dbc**2 - dac**2, dac**2 + dbc**2 - dab**2)]
print("walk       ours: GT / hat   visloc: GT / hat   basalt: GT / hat")
for q, t in [('R_09_hard', 'b09'), ('R_10_hard', 'b10'), ('R_11_5cp', 'r11'), ('R_12_10cp', 'r12'), ('R_13_15cp', 'r13')]:
    g = load(R + q + '_gt.tum', False); o = load(f'onl_{t}_s240e8_stLS.txt.causal', True); v = load(R + q + '_visloc_ba_final.txt', True); b = load(V + q + '.tum', False)
    h = hat(o, v, b)
    print(f"{q:10s} {ate(o, g):6.2f} / {h[0]:4.2f}   {ate(v, g):6.2f} / {h[1]:4.2f}     {ate(b, g):6.2f} / {h[2]:4.2f}")
