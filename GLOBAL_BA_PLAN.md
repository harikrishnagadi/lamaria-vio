# Global BA pass: plan

Goal: one batch visual-inertial bundle adjustment over the whole walk after recording, as visloc-rs does
(`ext/visloc-rs/docs/lamaria_batch_ba.md`). Their pass is where their big scores come from:

| Walk | visloc-rs VIO only | + online 240 s windows | + batch pass | Ours, frozen v3 (online windows) |
|---|---:|---:|---:|---:|
| R_11 | 63.7 | 91.36 | 85.79 | 66.97 |
| R_12 | 40.1 | 64.00 | 66.65 | 46.64 |
| R_13 | 44.56 | 66.35 | 79.17 | 29.38 |

Protocol as before: every choice is made on dev walks R_04–R_07 (mean Sim3 ATE), then frozen and applied to
R_11–R_13 once. No ground truth in the method.

## What we already have

- `maslam/restart.py`: v4 restarted where it diverges, pieces stitched in one frame (input trajectory).
- `maslam/window_ba.py`: keyframes at 2 Hz, matches at 16 offsets (0.5–128 s), union-find tracks, DLT
  triangulation, GTSAM `CombinedImuFactor` + Huber projection factors, LM. Online 240 s windows only.
- `maslam/window_sift.py`: the same with SIFT (R_13 53.0 as a single setup).
- `maslam/loop_closure.py` + v4's `.loopdb.pkl`: revisit candidates (ORB + PnP).

## Steps

| # | Step | What to build | Done when | Time |
|---|---|---|---|---|
| 1 | Pass over the whole walk | `window_ba.py --span 0`: one solve over every keyframe, starting from the online-windows output; landmarks keep observations within 64 keyframes of their first (banded) | Runs on R_04 in < 30 min, ATE ≤ online windows | 2–3 h |
| 2 | Outlier schedule | Each iteration drop observations > 10 px, then > 3 px from iteration 8; drop single-observation landmarks; landmark damping floored at 1 % of its Hessian diagonal max | No landmark step > 10 m; dev mean ATE not worse | 1 h |
| 3 | Revisits in the solve | Turn `.loopdb` matches (and SIFT matches far apart in time, VIO < 200 m apart) into landmark observations for a second solve, not only a pose graph | R_01/R_04 loops close; dev mean ATE better | 2–3 h |
| 4 | IMU–camera rotation per camera | One rotation per camera per eighth of the walk as extra variables (visloc-rs's dense border) | Fitted rotations match `calib_fit.py` (0.1–0.3°) | 2 h |
| 5 | Re-match after the pass | Match again guided by the pass's trajectory (tighter epipolar band), solve once more | visloc-rs: R_12 61.1 → 64.3 | 1–2 h |
| 6 | Freeze and score | Frozen settings on R_11–R_13 through `restart.py` → windows → pass | Three scores logged in `lamaria_runs/results.txt` | 1 h + runs |

Order: 1 → 2 first (a pass without the outlier schedule bends the trajectory, per visloc-rs); 3 and 4 are
independent of each other; 5 last.

## Risks

- GTSAM LM on ~2,800 keyframes and ~100k landmarks may be slow or memory-bound. visloc-rs eliminates
  landmarks with a Schur complement and a banded Cholesky. If GTSAM is too slow, solve the reduced system with
  scipy's banded Cholesky the same way.
- The pass inherits the starting point's heading drift (visloc-rs: "the solution keeps its starting
  point's drift"), so it must start from the windows output, not raw v4.
- Not real time: it runs after the recording, like visloc-rs's final pass. Report it separately from the
  online result.
