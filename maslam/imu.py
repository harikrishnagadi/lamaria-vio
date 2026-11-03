"""IMU preintegration for MapAnything-VI-SLAM using GTSAM combined measurements.
IMU file format (LaMAria custom_rad): t_sec  gx gy gz (rad/s)  ax ay az (m/s^2)."""
import numpy as np, gtsam

# Aria MEMS IMU continuous-time noise densities (start point; tune in integration).
# accel_noise (m/s^2/sqrt(Hz)), gyro_noise (rad/s/sqrt(Hz)), accel_bias_rw, gyro_bias_rw
DEFAULT_NOISE = (2.0e-3, 2.0e-4, 1.0e-3, 1.9e-5)
GRAVITY = 9.8065


class IMUHandler:
    def __init__(self, imu_txt, noise=DEFAULT_NOISE, gravity=GRAVITY):
        d = np.loadtxt(imu_txt)
        self.t = d[:, 0]
        self.gyro = d[:, 1:4]
        self.accel = d[:, 4:7]
        an, gn, abrw, gbrw = noise
        p = gtsam.PreintegrationCombinedParams.MakeSharedU(gravity)
        p.setAccelerometerCovariance(np.eye(3) * an**2)
        p.setGyroscopeCovariance(np.eye(3) * gn**2)
        p.setIntegrationCovariance(np.eye(3) * 1e-8)
        p.setBiasAccCovariance(np.eye(3) * abrw**2)
        p.setBiasOmegaCovariance(np.eye(3) * gbrw**2)
        if hasattr(p, "setBiasAccOmegaInit"):   # absent in the Air's GTSAM 4.3 build, which only builds caches
            p.setBiasAccOmegaInit(np.eye(6) * 1e-5)
        self.params = p

    def preintegrate(self, t0, t1, bias):
        pim = gtsam.PreintegratedCombinedMeasurements(self.params, bias)
        i0 = int(np.searchsorted(self.t, t0))
        i1 = int(np.searchsorted(self.t, t1))
        prev = t0
        for i in range(i0, min(i1, len(self.t))):
            dt = self.t[i] - prev
            if dt > 0:
                pim.integrateMeasurement(self.accel[i], self.gyro[i], dt)
                prev = self.t[i]
        if i1 < len(self.t) and t1 - prev > 1e-6:
            pim.integrateMeasurement(self.accel[i1], self.gyro[i1], t1 - prev)
        return pim
