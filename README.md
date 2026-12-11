# FlexVIO — Visual-Inertial SLAM & Global VI-BA for Wearable Smart Glasses (LaMAria)

Visual-inertial odometry, online stereo-flex/thermal/IMU calibration, and whole-walk bundle adjustment for **Meta Project Aria** smart glasses on the ETH Zurich [LaMAria](https://lamaria.ethz.ch) benchmark ([Public Leaderboard](https://lamaria.ethz.ch/leaderboard), dataset CC-BY 4.0).

---

## Latest: FlexVIO v2.3 / v2.4b (`maslam/flex_viba/`)

Clean-room, cold-start whole-walk visual-inertial bundle adjustment with joint online sensor, thermal, and glasses stereo-flex calibration. See [`maslam/flex_viba/README.md`](maslam/flex_viba/README.md) for full architecture and build instructions.

- **Native C++17 Lie-Group Solver ([`flex_viba.cpp`](maslam/flex_viba/flex_viba.cpp)):** Analytical $SO(3) \times \mathbb{R}^3$ IMU preintegration + visual + calibration Levenberg-Marquardt solver with per-landmark Schur complement, fixed-pattern CSC accumulation, and Apple Accelerate supernodal `SparseFactorizationLDLT` (Eigen fallback on Linux).
- **Joint Online Calibration (Zero Training-Set Priors):** Optimizes per-keyframe poses/velocities, chunked IMU biases, chunked relative stereo extrinsics $T_{01}(k)$ (handling wearable frame flex), chunked focal lengths $f_0(k), f_1(k)$ (thermal drift), global gravity, gyro misalignment $M_g$, accelerometer alignment/scale, and dual camera–IMU time offsets $\Delta t_g, \Delta t_a$.
- **Robust Low-Light & Blackout Frontend ([`build_tracks.py`](maslam/flex_viba/build_tracks.py)):** Gyro-gated lucky-frame keyframing, CLAHE RootSIFT, full stereo + cross-camera + loop graph, and 20 Hz forward-backward KLT blackout bridging with USAC/RANSAC Essential-Matrix verification.
- **Place Recognition & Local Evaluator ([`place_rec_pgo.py`](maslam/flex_viba/place_rec_pgo.py), [`eval_local.py`](maslam/flex_viba/eval_local.py)):** Docker-free LaMAria CP Score and Sim3/SE3 ATE evaluation.

### Benchmark Summary (Single Frozen Config, Cold-Start, Classical RootSIFT)

| Suite | FlexVIO v1 | FlexVIO v2.0 | FlexVIO v2.3 (1-IMU) | **FlexVIO v2.4b (2-IMU)** | SLAM Dunk (2-IMU + LightGlue + Aux) |
|---|---:|---:|---:|---:|---:|
| Dev Mean Sim3 ATE (`R_04`–`R_07`) | 0.327 m | 0.354 m | **0.246 m** (−30.6%) | — | — |
| 5 Matched Walks Mean CP (`R_11`–`R_13`, `1_19`, `2_11`) | 76.30 | 90.21 | 91.77 | **92.42** *(+16.12 vs v1)* | 92.05 |
| 5 Matched Walks Mean Sim3 ATE | — | — | 0.288 m | **0.276 m** *(wins 4/5)* | 0.288 m |
| 4 Hardest Challenge Walks Mean CP (`3_18`, `5_11`, `R_13`, `4_10`) | — | 75.57 | **84.64** (+9.07 vs v2.0) | — | — |
| 9-Walk Overall Mean CP | — | 84.19 | **87.64** (+3.45 vs v2.0) | — | — |

```bash
cd maslam/flex_viba && bash build.sh
python run_flex_viba.py R_13_15cp --pkt_tag v23 --tag v23 --threads 8
```

---

## Earlier Pipeline: Sliding-Window VIO + Offline BA (`pipeline/final3.sh`)

| # | Stage | Code |
|---|---|---|
| 0 | Factory IMU rectification; camera–IMU time offset and rotations fitted per device without GT | `analysis/imu_rectify.py`, `analysis/calib_fit.py` |
| 1 | v4 VIO: per-camera KLT, GTSAM 4 s fixed-lag smoother, IMU preintegration, ORB loop closure; restart on divergence | `maslam/vio_isam.py`, `maslam/restart.py` |
| 2 | 240 s visual-inertial windows over 2 Hz keyframes, SIFT tracks verified by essential matrix | `maslam/window_ba.py` |
| 3 | Global BA pass over the whole walk, no odometry links, 10 px then 3 px outlier drops | `maslam/window_ba.py --span 0` |
| 4 | Revisits: long-gap matches, PnP loop edges, pose graph | `maslam/revisit.py` |
| 5 | Second pass with the revisit matches (only if any) | `maslam/window_ba.py --revisits` |

Ideas and steps adapted from [visloc-rs](https://github.com/rsasaki0109/visloc-rs) (MIT/Apache-2.0) are credited in the code comments. Experiment history: `results/experiment_log.txt`.
