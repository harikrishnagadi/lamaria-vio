# noise.py <seq> <label> <traj.txt>: Sim3 ATE and the 30 s scale / heading noise (oracle.py per-block corrections, non-overlapping
# 30 s blocks; std of scale-1 in %, std of heading change per block in deg), as used for the debate's gates (results/debate.md)
import os, subprocess, sys, numpy as np
s, label, f = sys.argv[1:]
gt = os.path.expanduser(f"~/paper/lamaria_runs/{s}_gt.tum"); pre = f"noise_{s}_{label}"
subprocess.run([sys.executable, os.path.expanduser("~/paper/lamaria_code/analysis/oracle.py"), f, gt, pre], capture_output=True)
K = np.load(pre + "_knots.npz"); sc = K["scale"][3::6] - 1; yw = np.degrees(np.diff(K["yaw"][::6]))
E = np.loadtxt(f); np.savetxt(pre + ".tum", np.c_[E[:, 0] / 1e9, E[:, 1:]], fmt="%.9f")
out = subprocess.run(["evo_ape", "tum", gt, pre + ".tum", "-as", "--t_max_diff", "0.1"], capture_output=True, text=True).stdout
ate = float([l.split()[1] for l in out.splitlines() if "rmse" in l][0])
print(f"{s} {label:10s} ATE {ate:.3f}  30s scale std {np.nanstd(sc) * 100:.2f}%  30s heading std {np.nanstd(yw):.3f} deg  blocks {np.isfinite(sc).sum()}")
