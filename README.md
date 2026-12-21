# FlexVIO — Visual-Inertial SLAM & Global VI-BA for Wearable Smart Glasses (LaMAria)

Visual-inertial odometry, online stereo-flex/thermal/IMU calibration, and whole-walk bundle adjustment for **Meta Project Aria** smart glasses on the ETH Zurich [LaMAria](https://lamaria.ethz.ch) benchmark ([Public Leaderboard](https://lamaria.ethz.ch/leaderboard), dataset CC-BY 4.0).

---

## Latest: FlexVIO v5.0 – v5.4 (`maslam/flex_viba/`)

Clean-room, cold-start whole-walk tri-camera visual-inertial bundle adjustment with hybrid neural place recognition, joint online sensor/thermal/stereo-flex calibration, and Newtonian moving-cabin visual decoupling. All pretrained weights used are Apache-2.0 / MIT / BSD; zero training-set priors or external localization sensors.

- **Native C++17 Lie-Group Solver ([`flex_viba.cpp`](maslam/flex_viba/flex_viba.cpp)):** Analytical $SO(3) \times \mathbb{R}^3$ dual-IMU preintegration with exact $9 \times 9$ correlated Forster covariance + tri-camera (`FVBA0003`) visual + calibration Levenberg-Marquardt solver, per-landmark Schur complement, zero-heap-allocation fixed-size stack `Hlx` + O(1) `BlockSlotCache` CSC scatter + block-first `build_pattern` (`v5.4`, **2.64×–5.31× faster BA**, verified `--check_grad` `1e-7`–`1e-10`), and SuiteSparse CHOLMOD / Apple Accelerate supernodal LDLT.
- **Tri-Camera RGB Augmentation ([`augment_rgb.py`](maslam/flex_viba/augment_rgb.py)):** Adds Aria's forward `960×960` Fisheye624 RGB camera (`cam2`) with rolling-shutter gyro compensation (`+2.0 ms / +5.0 ms`), in-memory `cam0/cam1` RootSIFT reuse (`v5.3`), fully vectorized batch triangulation + Fisheye624 reprojection (`v5.4`, **7.2× faster fusion/triangulation**), and a strict daytime luminance gate (`mean >= 55.0`, `>= 75%` bright KFs) that falls back cleanly to 2-camera `FVBA0002` in dim/night scenes.
- **Hybrid Neural Place Recognition & Sparse Rescue ([`hybrid_neural.py`](maslam/flex_viba/hybrid_neural.py), [`place_rec_pgo.py`](maslam/flex_viba/place_rec_pgo.py)):** Preserves sub-pixel RootSIFT odometry while adding MegaLoc global retrieval + sparse batched SuperPoint / CUDA FP16 LightGlue verification (`v5.4`), multi-step FB-KLT 3D loop anchoring, IMU gravity-tilt gating, exact Pairwise Consistency Maximization (PCM) maximum-clique selection, and GNC-Cauchy SE(3) PGO pre-alignment.
- **Newtonian Moving-Cabin Visual Decoupling (`v5.2`):** Bias-corrected visual-inertial impulse detection (`NI-CABIN`) + teleport-PGO detection isolate enclosed moving-vehicle segments (trams/trains), decoupling moving-cabin visual observations while keeping full $1.0\times$ calibrated dual-IMU inertial integration across the transit.

### Live LaMAria Public Leaderboard (`FlexVIO`, 63/63 Test Walks, 21 Dec 2026)

| Category | `FlexVIO v5.0` | `FlexVIO v5.2` | **`FlexVIO` (`21 Dec`)** | Rank | Highlights |
|---|---:|---:|---:|---:|---|
| **Short** (18 walks) | 90.5 | 91.6 (#2) | **91.0** *(−0.6)* | **#4** *(of 69)* | `R@5m = 100.0%`; #1 on `1_7`, `1_10`, `1_12`; #2 on `1_6` |
| **Medium** (10 walks) | 78.8 | 78.8 (#16) | **77.0** *(−1.8)* | #19 *(tied #17–19)* | `R@5m = 92.3%`; #2 on `2_6`, `2_7`; `2_4` +2.1 |
| **Long** (16 walks) | 79.4 | 79.4 (#5) | **79.1** *(−0.3)* | **#5** | `R@5m = 95.3%`; #1 on `3_1`, `3_4`, `3_7`, `3_10`; #3 on `3_5`, `3_8` |
| **Low light** (9 walks) | 83.1 | 82.8 (#18) | **85.6** *(+2.8)* | **#13** | `R@5m = 91.1%`; `4_4` `77.6 → 89.4 (+11.8)`; `4_7` `93.0 → 97.8 (+4.8, #2)` |
| **Moving platform** (10 walks) | 52.5 | 57.6 (#6) | **61.9** *(+4.3)* | **#5** | `R@1m = 60.6% (#4)`; **`5_5` `2.3 → 57.9 (+55.6, #7!)`**; #3 `5_2` |
| **5-Category Average** | 76.86 | 78.04 (#8) | **78.92** *(+0.88)* | **#4** *(of 64)* | **14 podium walks** (7× `#1`, 4× `#2`, 3× `#3`); beats `CalibNeuralSLAM` (78.74) & `Sinanju` (78.30) |

### Local Validation (`R_12_10cp`, `sequence_3_18`, `sequence_4_10`)

| Walk | Category | `v4.7` (2-cam) | **`v5.0` (3-cam RGB)** | Delta |
|---|---|---:|---:|---:|
| `R_12_10cp` | Medium Open-Loop (Day) | 87.70 | **94.16** | **+6.46 CP** (`Sim3 ATE 0.217 m`) |
| `sequence_3_18` | Long 28-min (Day) | 82.69 | **88.43** | **+5.74 CP** (`scale 1.0005`) |
| `sequence_4_10` | Low-Light (94% Dark) | 82.95 *(v3.4)* | **89.63** *(v4.1+)* | **+6.68 CP** (`R@1m 100.0%`) |

### Verified `v5.4` Performance Benchmark (`R_12_10cp`, `16.9 min` walk, 4 CPU threads + MPS)

| Config | KFs | `build_tracks` | `RGB-Aug` | `flex_viba` BA | Total Wall | `CP Score` | `med2D` | `Sim3 ATE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5.3` Baseline (`3.3 Hz`) | 3,405 | 525.6 s | 261.7 s | 745.4 s | 1,534.5 s *(25.6m)* | 83.87 | 0.327 m | 0.4069 m |
| **`v5.4` Fast BA** *(same `3.3 Hz` pkt)* | 3,405 | — | — | **281.9 s** *(2.64×)* | — | **83.86** | 0.327 m | 0.4072 m |
| **`v5.4` Fast E2E** *(`kf_step=0.50, rot=25°`)* | 2,460 | **377.1 s** | **142.4 s** | **140.3 s** *(5.31×)* | **660.5 s** *(11.0m, 0.65× RT)* | **83.81** | **0.298 m** | **0.3993 m** |

```bash
cd maslam/flex_viba && bash build.sh
python run_flex_viba.py R_12_10cp --pkt_tag v54 --tag v54 --kf_step 0.50 --rot_kf_deg 25 --max_kfs 2800 --fisheye --hybrid_neural --threads 8
```

---

## Cross-Dataset Generalization & Causal Online Schur VIO (`maslam/flex_viba/`)

Same cold-start C++17 analytical Lie-group VI-BA core (CPU-only, zero per-dataset retuning) extended with native Brown-Conrady `PINHOLE_RADTAN` (`cam_model = 2`), dataset adapters ([`prepare_tumvi.py`](maslam/flex_viba/prepare_tumvi.py), [`prepare_euroc.py`](maslam/flex_viba/prepare_euroc.py), [`extract_nc2021.py`](maslam/flex_viba/extract_nc2021.py)), Umeyama evaluator ([`eval_ate.py`](maslam/flex_viba/eval_ate.py)), and a zero-future-leakage sliding-window driver with exact Schur complement marginalization (`FMRG0001`, [`causal_flexvio.py`](maslam/flex_viba/causal_flexvio.py); verified `CUT_TEST K=180: max_diff = 5.001e-10 m`, `--check_grad` `1e-8`–`1e-9` with `--marg_load`).

### TUM-VI 11/11 (`c1–c5` + `r1–r6`, SE(3) ATE RMSE in meters, CPU `--threads 3`)

| Method / Mode | `c1` | `c2` | `c3` | `c4` | `c5` | `c1–c5` Avg | `r1–r6` Avg | **All-11 Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Basalt VIO` *(local seed)* | 0.1920 | 0.4076 | 0.4940 | 0.2024 | 0.3942 | 0.3380 | 0.0906 | 0.2031 |
| **FlexVIO Causal-VIO Schur `rigid`** *(zero future, zero loops)* | 0.2486 | 0.1561 | 0.2220 | 0.0791 | 0.1486 | 0.1709 | — | — |
| **FlexVIO Causal-VIO Schur `full`** *(2.8–3.5× RT, zero loops)* | **0.1799** | **0.1078** | 0.2444 | **0.0716** | **0.0808** | **0.1369** *(beats GPU BAMF VIO 0.1760)* | *`r1`: 0.0194* | — |
| **FlexVIO Causal-SLAM** *(past-only loops, 3.0–3.7× RT)* | 0.0835 | 0.0393 | 0.0293 | 0.0716\* | 0.0615 | **0.0570** *(beats ORB-SLAM3 0.0580)* | *`r1`: 0.0073* | — |
| **FlexVIO Offline `nocal`** | 0.0119 | 0.0477 | 0.0158 | 0.1346 | 0.0888 | 0.0598 | 0.0056 | 0.0302 |
| **FlexVIO Offline `rigid`** | **0.0098** | **0.0095** | **0.0053** | 0.0475 | 0.0333 | 0.0211 | 0.0038 | 0.0117 |
| **FlexVIO Offline `full`** | 0.0106 | 0.0104 | **0.0053** | **0.0386** | **0.0235** | **0.0177** | **0.0038** *(2.4× below ORB3)* | **0.0101** |

*\*`c4` has no loop; Causal-SLAM row uses `Causal-VIO Schur full` (`0.0716 m`).*

### EuRoC MAV 11/11 (SE(3) ATE RMSE in mm, CPU `--threads 3`)

| Mode | `MH01` | `MH02` | `MH03` | `MH04` | `MH05` | `V101` | `V102` | `V103` | `V201` | `V202` | `V203` | **11-Seq Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Basalt VIO` *(local seed)* | 65.7 | 57.7 | 61.7 | 114.3 | 144.6 | 43.2 | 45.4 | 53.4 | 39.0 | 49.2 | 230.1 | 82.2 |
| **FlexVIO Offline `full`** | 19.1 | 21.2 | 34.9 | 69.7 | 82.9 | 38.1 | 16.8 | 22.3 | 27.1 | 11.7 | 19.8 | 33.0 *(beats ORB3 34.8)* |
| **FlexVIO Offline `rigid`** | **14.7** | **16.1** | **22.6** | **51.7** | **51.9** | **36.6** | **10.9** | **15.7** | **25.2** | **9.9** | **18.3** | **24.9** *(beats OKVIS2 30.6, GPU AirSLAM 30.5)* |

### Oxford Newer College 2021 `stairs` (57 m, 119 s, LiDAR GT, zero loops)

- `Basalt VIO`: `126.3 mm` | `Causal-VIO` *(no Schur)*: `75.2 mm` | `Offline full`: **`65.1 mm`** (`17×` RT) | `Offline rigid`: **`64.6 mm`** (`27×` RT).
- Blindly recovered Kalibr's `timeshift_cam_imu = +1.8008 ms` as `tm = [-1.80, -1.83] ms` (`0.8 µs` error).

---

## Previous: FlexVIO v2.3 / v2.4b (`maslam/flex_viba/`)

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
