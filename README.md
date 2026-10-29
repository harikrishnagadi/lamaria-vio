# LaMAria VIO + offline BA

Visual-inertial odometry and offline bundle adjustment for Project Aria glasses on the
[LaMAria](https://lamaria.ethz.ch) benchmark (dataset CC-BY 4.0).

Pipeline (frozen 2026-10-29, `pipeline/final3.sh`):

| # | Stage | Code |
|---|---|---|
| 0 | Factory IMU rectification; camera-IMU time offset and rotations fitted per device without GT | `analysis/imu_rectify.py`, `analysis/calib_fit.py` |
| 1 | v4 VIO: per-camera KLT, GTSAM 4 s fixed-lag smoother, IMU preintegration, ORB loop closure; restart on divergence | `maslam/vio_isam.py`, `maslam/restart.py` |
| 2 | 240 s visual-inertial windows over 2 Hz keyframes, SIFT tracks verified by essential matrix | `maslam/window_ba.py` |
| 3 | Global BA pass over the whole walk, no odometry links, 10 px then 3 px outlier drops | `maslam/window_ba.py --span 0` |
| 4 | Revisits: long-gap matches, PnP loop edges, pose graph | `maslam/revisit.py` |
| 5 | Second pass with the revisit matches (only if any) | `maslam/window_ba.py --revisits` |

Ideas and steps adapted from [visloc-rs](https://github.com/rsasaki0109/visloc-rs) (MIT/Apache-2.0) are credited in the
code comments. Experiment history: `results/experiment_log.txt`. Scripts in `pipeline/` were run from a scratch
directory (`S=` at their top); point `S` elsewhere to reuse them.
