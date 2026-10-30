# Pipeline: what it is, where each part comes from, what it costs

Branch `analysis/pipeline-novelty`, 2026-10-30. Numbers are from our runs on an M5 Pro (CPU only).

## Stages

| # | Stage | Code | Origin | R_01 alone (2888 frames) |
|---|---|---|---|---|
| 1 | Stereo VIO (Basalt), device refinement ON | `visloc_run/run_vio_ref.sh` -> visloc-rs `basalt_euroc_vio_demo` | visloc-rs (Rust port of Basalt), MIT OR Apache-2.0 | 128 s (22.6 FPS) |
| 2 | Adapter to our run format | `maslam/vio_to_db.py` | ours | <1 s |
| 3 | 240 s VI windows, SIFT tracks, odometry links | `maslam/window_ba.py` | ours; same idea as visloc-rs's offline BA | 79 s |
| 4 | Global VI pass without odometry links | `window_ba.py --span 0` | ours | 16 s |
| 5 | Revisit search, PnP loop edges, pose graph | `maslam/revisit.py` | ours; same idea as visloc-rs's loop correction | 67 s |
| 6 | Second global pass (only if revisits) | `window_ba.py --revisits` | ours | 10 s |
| | End to end | `pipeline/job.sh` | | 302 s (9.6 FPS, 0.48x real time at 20 Hz) |

visloc-rs's own leaderboard description: "Stereo VIO (Rust port of Basalt) followed by an offline batch visual-inertial
bundle adjustment with loop closure (SIFT features, union-find tracks, pose-graph loop correction)". Stages 1 and 3-6
match that description. Our code is our own, but a reviewer will see the same design.

## What is ours and measured (dev walks R_04-R_07 only for decisions)

1. Local-to-global constraint policy: odometry links help inside windows and hurt in the global pass (ablation: keep
   0.796, remove 0.405, frozen b 0.393 dev mean). Cause: correlated drift counted twice.
2. Basalt's map on device A is 3-8% too large (Sim3 scale 0.92-0.97); device B is ~1.0. Its local scale is worst where
   the scene is far (R_11: 0.91 at 19-28 m median depth). Fits a flexing stereo rig; not yet proven.
3. IMU-only scale (our global pass) wanders 1-4% on slow, straight walks with stops (R_11), the one walk where our BA
   lowers the CP score (86.5 after windows -> 66.4 final).

## Throughput on the leaderboard

Self-reported, no common protocol: GroundedSLAM 60 FPS (RTX 5090), FPV-SLAM 15 FPS, visloc-rs 1 FPS. We measured
visloc-rs at 26-28 FPS on R_09/R_10 here (2 walks in parallel), so the reported numbers are not comparable.

## Licences for an open-source release

visloc-rs: MIT OR Apache-2.0 (keep its notice). Basalt: BSD-3-Clause. GTSAM: BSD. LaMAria data: CC-BY 4.0 (not in repo).
Our repo has no licence file yet.
