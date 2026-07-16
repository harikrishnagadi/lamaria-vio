"""Tightly-coupled VI factor-graph backend (GTSAM iSAM2).
Variables per keyframe i: X(i) Pose3, V(i) velocity, B(i) IMU bias.
Factors: CombinedImuFactor (consecutive) + MapAnything relative-pose BetweenFactors + priors."""
import numpy as np, gtsam
from gtsam.symbol_shorthand import X, V, B


def gravity_align_R(acc_mean):
    """Rotation R_wb so measured static specific-force (~world +Z up) aligns to +Z."""
    g = acc_mean / np.linalg.norm(acc_mean)
    z = np.array([0, 0, 1.0])
    v = np.cross(g, z); s = np.linalg.norm(v); c = float(np.dot(g, z))
    if s < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


class VIBackend:
    def __init__(self, imu, accel_static, rot_sigma_deg=2.0, trans_sigma=0.15, vz_prior=True):
        self.imu = imu
        ip = gtsam.ISAM2Params(); ip.setRelinearizeThreshold(0.01); ip.relinearizeSkip = 1
        self.isam = gtsam.ISAM2(ip)
        self.n = 0; self.ts = {}
        base = gtsam.noiseModel.Diagonal.Sigmas(
            np.r_[np.deg2rad(rot_sigma_deg) * np.ones(3), trans_sigma * np.ones(3)])
        self.rel_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
        loose = gtsam.noiseModel.Diagonal.Sigmas(
            np.r_[np.deg2rad(10.0) * np.ones(3), 1.0 * np.ones(3)])
        self.loose_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345), loose)
        self.accel_static = accel_static
        self.vz_prior = vz_prior

    def _p3(self, T):
        return gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3].tolist()))

    def init(self, ts0):
        R0 = gravity_align_R(self.accel_static)
        g = gtsam.NonlinearFactorGraph(); vv = gtsam.Values()
        pose0 = gtsam.Pose3(gtsam.Rot3(R0), gtsam.Point3(0, 0, 0))
        # roll/pitch loose (0.15 rad ~ 8.6 deg) so the graph can refine gravity direction;
        # yaw + position tight (gauge fixing)
        g.push_back(gtsam.PriorFactorPose3(X(0), pose0, gtsam.noiseModel.Diagonal.Sigmas(np.array([0.15, 0.15, 1e-2, 1e-3, 1e-3, 1e-3]))))
        g.push_back(gtsam.PriorFactorVector(V(0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.2)))
        b0 = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))
        g.push_back(gtsam.PriorFactorConstantBias(B(0), b0, gtsam.noiseModel.Isotropic.Sigma(6, 1e-2)))
        vv.insert(X(0), pose0); vv.insert(V(0), np.zeros(3)); vv.insert(B(0), b0)
        self.isam.update(g, vv); self.est = self.isam.calculateEstimate()
        self.ts[0] = ts0; self.n = 1

    def vel_of(self, i):
        return np.asarray(self.est.atVector(V(i)))

    def add_kf(self, ts, rel_constraints, world_guess=None, baro_z=None):
        i = self.n; prev = i - 1
        g = gtsam.NonlinearFactorGraph(); vv = gtsam.Values()
        pbias = self.est.atConstantBias(B(prev))
        ppose = self.est.atPose3(X(prev)); pvel = self.est.atVector(V(prev))
        pim = self.imu.preintegrate(self.ts[prev], ts, pbias)
        g.push_back(gtsam.CombinedImuFactor(X(prev), V(prev), X(i), V(i), B(prev), B(i), pim))
        for c in rel_constraints:
            j, Tji = c[0], c[1]
            if len(c) > 2 and isinstance(c[2], tuple) and c[2][0] == 'rt':
                base = gtsam.noiseModel.Diagonal.Sigmas(
                    np.r_[np.deg2rad(c[2][1]) * np.ones(3), c[2][2] * np.ones(3)])
                nm = gtsam.noiseModel.Robust.Create(
                    gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
            elif len(c) > 2 and isinstance(c[2], float):
                # dense-refined constraint: per-factor sigma from ICP residual
                base = gtsam.noiseModel.Diagonal.Sigmas(
                    np.r_[np.deg2rad(0.5) * np.ones(3), c[2] * np.ones(3)])
                nm = gtsam.noiseModel.Robust.Create(
                    gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
            elif len(c) > 2 and c[2]:
                nm = self.loose_noise
            else:
                nm = self.rel_noise
            g.push_back(gtsam.BetweenFactorPose3(X(j), X(i), self._p3(Tji), nm))
        # initial guess from IMU prediction (sane linearization point regardless of window quality)
        nav = pim.predict(gtsam.NavState(ppose, pvel), pbias)
        vv.insert(X(i), nav.pose()); vv.insert(V(i), nav.velocity()); vv.insert(B(i), pbias)
        # barometric altitude: absolute z reference (relative to sequence start),
        # constrains ONLY world-z (huge sigmas elsewhere) — kills vertical drift
        if baro_z is not None:
            zt = nav.pose().translation()
            tgt = gtsam.Pose3(nav.pose().rotation(), gtsam.Point3(zt[0], zt[1], float(baro_z)))
            if not hasattr(self, "baro_noise"):
                self.baro_noise = gtsam.noiseModel.Diagonal.Sigmas(
                    np.array([1e3, 1e3, 1e3, 1e3, 1e3, 1.0]))
            g.push_back(gtsam.PriorFactorPose3(X(i), tgt, self.baro_noise))
        # pedestrian prior: near-zero average vertical velocity — VALID FOR WALKING ONLY;
        # platform sequences (levels II-III) contain deliberate vertical motion
        if self.vz_prior:
            if not hasattr(self, "vz_noise"):
                self.vz_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([100.0, 100.0, 0.25]))
            g.push_back(gtsam.PriorFactorVector(V(i), np.zeros(3), self.vz_noise))
        try:
            self.isam.update(g, vv); self.est = self.isam.calculateEstimate()
        except RuntimeError:
            # iSAM2 broke (rare degenerate window): rebuild with priors at last good state
            self.resets = getattr(self, "resets", 0) + 1
            ip = gtsam.ISAM2Params(); ip.setRelinearizeThreshold(0.01); ip.relinearizeSkip = 1
            self.isam = gtsam.ISAM2(ip)
            g2 = gtsam.NonlinearFactorGraph(); v2 = gtsam.Values()
            g2.push_back(gtsam.PriorFactorPose3(X(prev), ppose, gtsam.noiseModel.Diagonal.Sigmas(np.r_[5e-2*np.ones(3), 5e-2*np.ones(3)])))
            g2.push_back(gtsam.PriorFactorVector(V(prev), pvel, gtsam.noiseModel.Isotropic.Sigma(3, 0.2)))
            g2.push_back(gtsam.PriorFactorConstantBias(B(prev), pbias, gtsam.noiseModel.Isotropic.Sigma(6, 1e-2)))
            v2.insert(X(prev), ppose); v2.insert(V(prev), pvel); v2.insert(B(prev), pbias)
            g2.push_back(gtsam.CombinedImuFactor(X(prev), V(prev), X(i), V(i), B(prev), B(i), pim))
            g2.push_back(gtsam.BetweenFactorPose3(X(prev), X(i), self._p3(np.linalg.inv(ppose.matrix()) @ nav.pose().matrix()), self.loose_noise))
            v2.insert(X(i), nav.pose()); v2.insert(V(i), nav.velocity()); v2.insert(B(i), pbias)
            old_est = self.est
            # archive full pose history from before the reset
            if not hasattr(self, "hist"): self.hist = {}
            for k in range(i):
                if k not in self.hist:
                    try: self.hist[k] = old_est.atPose3(X(k)).matrix()
                    except Exception: pass
            self.isam.update(g2, v2)
            self.est = self.isam.calculateEstimate()
        self.ts[i] = ts; self.n += 1

    def add_anchor(self, i, T_target):
        """Map-registration unary factor: anisotropic, Huber-robust."""
        if not hasattr(self, "anchor_noise"):
            # position-only anchoring: ICP rotation vs aerial LiDAR is unreliable
            # (weakest DoF); huge rot sigmas make this an effective position prior
            base = gtsam.noiseModel.Diagonal.Sigmas(
                np.r_[1e3 * np.ones(3), np.array([0.5, 0.5, 1.0])])
            self.anchor_noise = gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
        g = gtsam.NonlinearFactorGraph()
        g.push_back(gtsam.PriorFactorPose3(X(i), self._p3(T_target), self.anchor_noise))
        try:
            self.isam.update(g, gtsam.Values()); self.est = self.isam.calculateEstimate()
            return True
        except RuntimeError:
            return False

    def add_loop(self, j, i, Tji):
        """Verified loop-closure factor between past kf j and current kf i."""
        if not hasattr(self, "loop_noise"):
            base = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.deg2rad(3.0)*np.ones(3), 0.30*np.ones(3)])
            self.loop_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)
        g = gtsam.NonlinearFactorGraph()
        g.push_back(gtsam.BetweenFactorPose3(X(j), X(i), self._p3(Tji), self.loop_noise))
        try:
            self.isam.update(g, gtsam.Values()); self.est = self.isam.calculateEstimate()
            return True
        except RuntimeError:
            return False

    def pose_of(self, k):
        if hasattr(self, "hist") and k in self.hist and not self.est.exists(X(k)):
            return self.hist[k]
        return self.est.atPose3(X(k)).matrix()

    def poses(self):
        out = {}
        for i in range(self.n):
            try: out[i] = self.pose_of(i)
            except Exception: pass
        return out
