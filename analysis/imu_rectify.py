"""Apply Aria's factory IMU model (scale, misalignment, bias) to a walk's raw ASL imu.txt -> imu_rect.txt.

The ASL release ships raw samples; the factory model lives in the .vrs header, the same for every walk of one device, so
the first 50 MB of one recording is enough (R_01_easy for R_01-R_07 and R_11-R_13). Our imu.txt is imu-right (its
T_device_imu is v4's Tic). visloc-rs: +4.35 mean score from this alone.
usage: python imu_rectify.py <head.vrs> R_11_5cp R_12_10cp ...   (lamaria_eval env: needs projectaria_tools)
"""
import sys
from pathlib import Path

import numpy as np
from projectaria_tools.core import data_provider

vrs, seqs = sys.argv[1], sys.argv[2:]
imu = data_provider.create_vrs_data_provider(vrs).get_device_calibration().get_imu_calib("imu-right")
ROOT = Path.home() / "paper/lamaria_data/training"
for seq in seqs:
    d = np.loadtxt(ROOT / seq / "imu.txt")                       # t, gyro (rad/s), accel (m/s^2)
    g = np.array([imu.raw_to_rectified_gyro(w) for w in d[:, 1:4]])
    acc = np.array([imu.raw_to_rectified_accel(x) for x in d[:, 4:7]])
    np.savetxt(ROOT / seq / "imu_rect.txt", np.c_[d[:, 0], g, acc], fmt="%.9f")
    print(f"{seq}: {len(d)} samples; mean gyro change {np.abs(g - d[:, 1:4]).mean(0)} rad/s", flush=True)
