import sys, numpy as np, gtsam
sys.path.insert(0, "/home/hari/lamaria/maslam")
from imu import IMUHandler

imu = IMUHandler("/home/hari/lamaria/data/training/R_11_5cp/imu.txt")
print(f"IMU: {len(imu.t)} samples, {imu.t[0]:.2f}..{imu.t[-1]:.2f}s, rate~{1/np.median(np.diff(imu.t)):.0f}Hz", flush=True)
accmag = np.linalg.norm(imu.accel, axis=1)
gyrmag = np.linalg.norm(imu.gyro, axis=1)
print(f"|accel|: median={np.median(accmag):.2f} (expect ~9.81 near-static)  |gyro|: median={np.median(gyrmag):.3f} rad/s", flush=True)

# preintegrate over first 0.5s from zero bias
b0 = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))
t0 = imu.t[0] + 0.1
pim = imu.preintegrate(t0, t0 + 0.5, b0)
dR = pim.deltaRij().rpy()  # roll pitch yaw of rotation delta
dP = pim.deltaPij()
dV = pim.deltaVij()
print(f"preint 0.5s: dRij(rpy deg)={np.degrees(dR).round(1)}  dPij(m)={dP.round(3)}  dVij(m/s)={dV.round(3)}", flush=True)
print(f"  (dP includes gravity term; magnitude ~0.5*9.81*0.5^2={0.5*9.81*0.25:.2f}m if static)", flush=True)
print("IMU_TEST_DONE", flush=True)
