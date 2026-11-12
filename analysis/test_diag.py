# test_diag.py <perseq.json>: DIAGNOSIS ONLY (leaderboard per-walk scores; never for tuning). Our per-walk offline score vs
# the top entries, where the points are lost, and which GT-free walk properties predict our score.
import json, os, re, sys
import numpy as np
from scipy.stats import spearmanr

P = json.load(open(sys.argv[1]))
T = os.path.expanduser("~/paper/lamaria_runs/test_submission")
sc = lambda name: {s: v["0"] for s, v in P[name].items() if v.get("0") is not None}
us, dunk, gr, aria, vis = (sc(n) for n in ("FlexVIO", "SLAM Dunk", "GroundedSLAM", "(r) Aria's SLAM", "visloc-rs"))
seqs = sorted(us, key=lambda s: tuple(map(int, s.split("_")[1:])))
ch = {s: int(s.split("_")[1]) for s in seqs}
names = {1: "Short", 2: "Medium", 3: "Long", 4: "Low light", 5: "Moving"}
print("challenge   n  ours  GrSLAM  Dunk  gap(Gr)  worst-3 walks (ours/GrSLAM)")
for c in range(1, 6):
    ss = [s for s in seqs if ch[s] == c]
    g = sorted(ss, key=lambda s: us[s] - gr.get(s, np.nan))[:3]
    print(f"{names[c]:10s} {len(ss):2d} {np.mean([us[s] for s in ss]):5.1f} {np.mean([gr[s] for s in ss]):6.1f} {np.mean([dunk[s] for s in ss]):5.1f} "
          f"{np.mean([gr[s] - us[s] for s in ss]):6.1f}   " + ", ".join(f"{s[9:]} {us[s]:.0f}/{gr[s]:.0f}" for s in g))
gap = np.array([gr[s] - us[s] for s in seqs])
o = np.argsort(-gap)
print(f"\ngap to GroundedSLAM per walk: median {np.median(gap):.1f}, worst 10 walks carry {gap[o[:10]].sum() / gap.sum() * 100:.0f}% of the total gap "
      f"(mean {gap[o[:10]].mean():.1f} vs rest {gap[o[10:]].mean():.1f}); walks where we beat it: {(gap < 0).sum()}")
print("worst 10:", ", ".join(f"{seqs[i][9:]} {us[seqs[i]]:.0f}/{gr[seqs[i]]:.0f}" for i in o[:10]))
print(f"ours vs Aria SLAM, Spearman over walks: {spearmanr([us[s] for s in seqs], [aria[s] for s in seqs])[0]:+.2f} "
      f"(GrSLAM vs Aria {spearmanr([gr[s] for s in seqs], [aria[s] for s in seqs])[0]:+.2f}, Dunk vs Aria {spearmanr([dunk[s] for s in seqs], [aria[s] for s in seqs])[0]:+.2f})")

# GT-free properties of our own output
feat = {}
for s in seqs:
    f = np.loadtxt(f"{T}/final/{s}.txt"); t = (f[:, 0] - f[0, 0]) * 1e-9
    d = dict(dur=t[-1], path=np.linalg.norm(np.diff(f[:, 1:4], axis=0), axis=1).sum())
    lg = f"{T}/logs/{s}.onl.log"
    if os.path.exists(lg):
        w = [l for l in open(lg, errors="ignore") if l.startswith("window ")]
        toes = [float(m.group(1)) for l in w for m in [re.search(r"toe (-?[\d.]+)", l)] if m]
        if toes:
            d["toe"] = abs(toes[-1])
        lc = [int(m.group(1)) for l in w for m in [re.search(r"\((\d+)\) toe", l)] if m]
        d["loops_per_min"] = lc[-1] / (t[-1] / 60) if lc else np.nan
    if os.path.exists(f"{T}/slam/{s}.txt"):
        L = np.loadtxt(f"{T}/slam/{s}.txt")
        if len(L) == len(f):
            d["live_final_m"] = np.median(np.linalg.norm(L[:, 1:4] - f[:, 1:4], axis=1))
    if os.path.exists(f"{T}/work/{s}.serial"):
        d["devB"] = float(open(f"{T}/work/{s}.serial").read().strip() == "1WM09370081264")
    feat[s] = d
print("\nGT-free property vs our score (Spearman, n): within-challenge ranks pooled (score minus challenge mean)")
res = {s: us[s] - np.mean([us[x] for x in seqs if ch[x] == ch[s]]) for s in seqs}
for k in ("dur", "path", "toe", "loops_per_min", "live_final_m", "devB"):
    ss = [s for s in seqs if np.isfinite(feat[s].get(k, np.nan))]
    if len(ss) > 8:
        r = spearmanr([feat[s][k] for s in ss], [res[s] for s in ss])[0]
        r2 = spearmanr([feat[s][k] for s in ss], [res[s] - (gr[s] - np.mean([gr[x] for x in seqs if ch[x] == ch[s]])) for s in ss])[0]
        print(f"  {k:14s} n {len(ss):2d}  vs our score {r:+.2f}   vs our score relative to GrSLAM {r2:+.2f}")
