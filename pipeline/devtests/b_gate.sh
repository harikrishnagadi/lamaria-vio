#!/bin/bash
# b_gate.sh: option B gate (results/debate.md round 5): dev walks with --gba_full; both arms from the same run:
# Sim3 ATE and the 30 s scale / heading noise (oracle.py per-block corrections, non-overlapping blocks) of .txt vs .txt.gbafull
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb
W="R_05_medium:r05 R_06_medium:r06 R_07_medium:r07"
for x in $W; do OTAG=_gbafull ./prof.sh ${x%%:*} ${x##*:} --jobs 4 --gba_full & done; wait
for x in R_04_medium:r04 $W; do s=${x%%:*}; o=off_${x##*:}_gbafull.txt
  grep -a 'global BA' $o.log | tail -1
  for arm in "$o:final" "$o.gbafull:gbafull"; do f=${arm%%:*}
    python ~/paper/lamaria_code/analysis/oracle.py $f ~/paper/lamaria_runs/${s}_gt.tum bgate_${s}_${arm##*:} > /dev/null 2>&1
    python - "$s" "${arm##*:}" "$f" bgate_${s}_${arm##*:}_knots.npz <<'PY'
import sys, subprocess, numpy as np
s, arm, f, kn = sys.argv[1:]
K = np.load(kn); sc = K["scale"][3::6] - 1; yw = np.degrees(np.diff(K["yaw"][::6]))
E = np.loadtxt(f); np.savetxt("tmp.tum", np.c_[E[:, 0] / 1e9, E[:, 1:]], fmt="%.9f")
ate = subprocess.run(["evo_ape", "tum", f"/Users/hari/paper/lamaria_runs/{s}_gt.tum", "tmp.tum", "-as", "--t_max_diff", "0.1"], capture_output=True, text=True).stdout
ate = [l.split()[1] for l in ate.splitlines() if "rmse" in l][0]
print(f"{s} {arm:8s} ATE {float(ate):.3f}  30s scale std {np.nanstd(sc) * 100:.2f}%  30s heading std {np.nanstd(yw):.3f} deg  blocks {np.isfinite(sc).sum()}")
PY
  done
done
