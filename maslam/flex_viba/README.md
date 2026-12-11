# FlexVIO v2.3 (`flex_viba`)

Clean-room, cold-start whole-walk visual-inertial bundle adjustment with joint online sensor, thermal, and stereo-flex calibration for wearable glasses (Meta Project Aria / LaMAria).

## Architecture

1. **Aerospace / Low-Light Frontend ([build_tracks.py](build_tracks.py))**
   - **Rotation-adaptive + gyro-gated "lucky-frame" keyframing:** Strict `dt_max` cap (`<= duration / (max_kfs - 40)`) paired with local `±2`-frame selection in the 20 Hz stream maximizing $\sqrt{\operatorname{Var}(\nabla^2 I)} / (1 + (|\omega|/0.4)^2)$, cutting median keyframe angular rate (and motion blur) by 30–40%.
   - **Noise-safe low-light RootSIFT:** CLAHE (`clipLimit=2.8`) on dark frames (`mean < 90`) without dark-CMOS noise-amplifying gamma stretching, plus high-rate motion-blur downweighting for rapid head whips (`|ω| > 1.3 rad/s`).
   - **Full stereo + cross-camera + loop graph:** Multi-step temporal matching, full stereo matching (no `<5 m` depth gate), cross-camera temporal matching (`cam0(i) <-> cam1(i+1, i+2)`), and spatial loop-closure matching.
   - **Appended 20 Hz chained forward-backward KLT blackout bridging:** Bridges genuine visual blackouts (`<10` RootSIFT matches, e.g., funicular boarding/exit or dark corridors) with `FB < 1.0 px` + USAC/RANSAC Essential-Matrix verification, appended *after* RootSIFT in consistent E7 union-find (`snap < 1.2 px`) so crisp RootSIFT tracks are never hijacked.
   - **Cold-start factory calibration only** (zero training-pGT device priors) + recovery-candidate export (`FVBA0001` binary packet).

2. **Global VI-BA Solver ([flex_viba.cpp](flex_viba.cpp))**
   - Native C++17 analytical Lie-group ($SO(3) \times \mathbb{R}^3$) preintegration + visual + calibration LM solver with per-landmark Schur complement, fixed-pattern CSC contiguous accumulation, and Apple Accelerate supernodal `SparseFactorizationLDLT` (Eigen fallback on Linux).
   - **Zero training-set calibration priors** (`calib_dev*.npy`) and **zero VIO odometry links**: cold-start per recording.
   - Jointly optimizes per-keyframe poses $(R_i, p_i)$ and velocities $v_i$, chunked IMU biases $b_g(k), b_a(k)$, chunked relative stereo extrinsics $T_{01}(k)$ (with 0.5 mm baseline-norm prior), chunked isotropic focal lengths $f_0(k), f_1(k)$, global gravity $g$, 3×3 gyroscope response/misalignment matrix $M_g$, accelerometer 3-DoF alignment + 6-DoF symmetric scale/cross, and dual camera–IMU time offsets $\Delta t_g, \Delta t_a$.
   - **$C^1$-smooth positive-depth cheirality map** + **backtracking line search (`α ∈ {1, 1/2, ..., 1/32}`)** along the exact Gauss-Newton/LM joint step `(dx, dl)` with damping floor `1e-14`, preventing `SO(3)` curvature overshoots on long open-loop walks from bouncing `λ` up and rotating `dx` out of the global yaw/scale unwinding valley.
   - 3-pass robust schedule: Huber(1.5 px) → outlier prune + adaptive MAD Cauchy + IMU re-integration → candidate track recovery + frozen-calibration refinement.

3. **Runner & Local Evaluator ([run_flex_viba.py](run_flex_viba.py), [eval_local.py](eval_local.py))**
   - End-to-end execution, dense 20 Hz VIO-anchored relative-motion trajectory interpolation, and Docker-free LaMAria CP Score + Sim3/SE3 ATE evaluation.

## Benchmark Summary (Single Frozen Config, Cold-Start, Classical RootSIFT)

| Suite | FlexVIO v1 | FlexVIO v2.0 | FlexVIO v2.3 (1-IMU) | **FlexVIO v2.4b (2-IMU)** | SLAM Dunk (2-IMU + LightGlue + Aux) |
|---|---:|---:|---:|---:|---:|
| Dev Mean Sim3 ATE (`R_04`–`R_07`) | 0.327 m | 0.354 m | **0.246 m** (−30.6%) | — | — |
| 5 Matched Walks Mean CP (`R_11`–`R_13`, `1_19`, `2_11`) | 76.30 | 90.21 | 91.77 | **92.42** *(+16.12 vs v1)* | 92.05 |
| 5 Matched Walks Mean Sim3 ATE | — | — | 0.288 m | **0.276 m** *(wins 4/5)* | 0.288 m |
| 4 Hardest Challenge Walks Mean CP (`3_18`, `5_11`, `R_13`, `4_10`) | — | 75.57 | **84.64** (+9.07 vs v2.0) | — | — |
| 9-Walk Overall Mean CP | — | 84.19 | **87.64** (+3.45 vs v2.0) | — | — |

## Build & Run

```bash
bash build.sh

# Optional analytical Jacobian check against central finite differences:
./flex_viba /path/to/R_05_medium.bin /tmp/gradchk --check_grad --threads 4

# End-to-end run on a LaMAria sequence:
python run_flex_viba.py R_13_15cp --pkt_tag v23 --tag v23 --threads 8
```
