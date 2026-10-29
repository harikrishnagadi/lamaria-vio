"""Loop closure for v4: keyframe place matching, a PnP check against old landmarks, and a pose graph.

The fixed-lag smoother never revisits a pose once it is older than the window, so drift on a walk that comes back
to a place is never removed. Each keyframe leaving the window stores ORB descriptors of its cam0 landmarks with their
3D positions. A new keyframe looks for older keyframes near its odometry position, matches its own ORB features to
their landmarks, and solves PnP; an accepted match becomes a relative-pose factor in a GTSAM pose graph whose solution
corrects the whole trajectory.
"""
import cv2
import gtsam
import numpy as np

ODO = gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.002 * np.ones(3), 0.02 * np.ones(3)])   # per 0.5 s keyframe step
# no robust kernel: a loop arrives with the whole accumulated drift as its residual, which Cauchy/Huber would discount;
# wrong loops are stopped before this by the PnP inlier count and the max_jump gate instead
LOOP = gtsam.noiseModel.Diagonal.Sigmas(np.r_[0.005 * np.ones(3), 0.02 * np.ones(3)])
PRIOR = gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


class LoopCloser:
    def __init__(self, Ks, T_bcs, min_dt=20.0, radius=8.0, min_inliers=20, max_jump=5.0, ratio=0.8, reproj=5.0):
        self.Ks, self.T_bcs = Ks, T_bcs        # per camera: intrinsics (3x3) and body<-camera (4x4)
        self.min_dt, self.radius, self.min_inliers, self.max_jump = min_dt, radius, min_inliers, max_jump
        self.ratio, self.reproj = ratio, reproj
        self.orb = cv2.ORB_create(1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kfs, self.loops = [], []          # loops: (old kf index, new kf index, T_old_new, inliers)
        self.stats = dict(queries=0, candidates=0, matched=0, pnp_ok=0, jump_rejected=0, consistent=0)
        self.prev = None                       # (kf index, candidate, correction, accepted) of the last query

    def add(self, i, t, T_wb, views):
        """Keyframe at frame i with odometry pose T_wb; views {cam: (image, landmark pixels uv (N,2), world points (N,3))}."""
        v = {}
        for cam, (img, uv, pts3) in views.items():
            qk, qd = self.orb.detectAndCompute(img, None)
            if qd is None:
                continue
            qpts = np.float32([k.pt for k in qk])
            view = dict(qpts=qpts, qdesc=qd, pts3=np.zeros((0, 3)), desc=qd[:0])
            if len(uv):
                # map side: the detected (oriented, multi-scale) ORB features that sit on a landmark, so both sides
                # of a match carry comparable descriptors; describing landmark pixels directly leaves them unoriented
                d2 = ((qpts[:, None, :] - np.float32(uv)[None, :, :]) ** 2).sum(-1)
                near = d2.argmin(1)
                on_lm = d2[np.arange(len(qpts)), near] < 9.0      # within 3 px
                view.update(pts3=pts3[near[on_lm]], desc=qd[on_lm])
            v[cam] = view
        if not v:
            return None
        kf = dict(i=i, t=t, T=T_wb, v=v)
        loop = self._query(kf, len(self.kfs))
        self.kfs.append(kf)
        return loop

    def match(self, qv, mv):
        """ORB ratio-test matches from a query view to a map view's landmark features."""
        if len(mv["desc"]) < 2:
            return []
        return [m for m, n in (p for p in self.bf.knnMatch(qv["qdesc"], mv["desc"], k=2) if len(p) == 2)
                if m.distance < self.ratio * n.distance]

    def pnp(self, qv, mv, good, cam):
        """Body pose (in the map keyframe's world) from PnP of query pixels against map landmarks, and inlier count."""
        obj = np.float64([mv["pts3"][m.trainIdx] for m in good])
        img = np.float64([qv["qpts"][m.queryIdx] for m in good])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.Ks[cam], None, reprojectionError=self.reproj,
                                                 iterationsCount=300, confidence=0.999)
        if not ok or inl is None:
            return None, 0
        T_cw = np.eye(4)
        T_cw[:3, :3], T_cw[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        return inv(T_cw) @ inv(self.T_bcs[cam]), len(inl)

    def _query(self, q, qi):
        near = [(np.linalg.norm(k["T"][:3, 3] - q["T"][:3, 3]), ki) for ki, k in enumerate(self.kfs)
                if q["t"] - k["t"] > self.min_dt]
        self.stats["queries"] += 1
        cands = []                                            # every (inliers, map kf index, body pose in its map)
        for d, ki in sorted(near)[:3]:
            if d > self.radius:
                break
            self.stats["candidates"] += 1
            # every camera pair: walking a street the other way puts the old left view in the new right camera
            for qc, qv in q["v"].items():
                for mv in self.kfs[ki]["v"].values():
                    good = self.match(qv, mv)
                    if len(good) < self.min_inliers:
                        continue
                    self.stats["matched"] += 1
                    T_wb, n = self.pnp(qv, mv, good, qc)
                    if n < self.min_inliers:
                        continue
                    self.stats["pnp_ok"] += 1
                    if np.linalg.norm(T_wb[:3, 3] - q["T"][:3, 3]) > self.max_jump:
                        self.stats["jump_rejected"] += 1      # more than the drift could explain: wrong place
                    else:
                        cands.append([n, ki, T_wb, T_wb @ inv(q["T"]), False])   # + correction it implies, accepted
        # accept a candidate only when one of the previous keyframe's candidates implies the same correction: a
        # wrong PnP rarely repeats consistently 0.5 s later (R_01: 21 of 23 kept loops correct, 36 of 55 without)
        prev, self.prev = self.prev, (qi, cands)
        if prev is None or prev[0] != qi - 1:
            return None
        loop = None
        for c in cands:
            for p in prev[1]:
                D = inv(p[3]) @ c[3]
                if np.linalg.norm(D[:3, 3]) > 0.3 or np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))) > 1.0:
                    continue
                for qj, x in ((prev[0], p), (qi, c)):
                    if not x[4]:
                        x[4] = True
                        self.loops.append((x[1], qj, inv(self.kfs[x[1]]["T"]) @ x[2], x[0]))
                        self.stats["consistent"] += 1
                loop = self.loops[-1]
        return loop

    def dump(self, path):
        """Keyframe database for offline study of the matching settings."""
        import pickle  # noqa: PLC0415
        with open(path, "wb") as f:
            pickle.dump(dict(kfs=self.kfs, Ks=self.Ks, T_bcs=self.T_bcs, loops=self.loops, stats=self.stats), f)

    def optimise(self):
        """Corrected keyframe poses {kf index: T_wb} from odometry chain + loop factors. Loops whose residual stays
        large after a first solve contradict the others and the odometry; they are dropped and the graph re-solved."""
        def solve(loops):
            g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
            for ki, k in enumerate(self.kfs):
                v.insert(ki, gtsam.Pose3(k["T"]))
                if ki:
                    g.add(gtsam.BetweenFactorPose3(ki - 1, ki, gtsam.Pose3(inv(self.kfs[ki - 1]["T"]) @ k["T"]), ODO))
            g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(self.kfs[0]["T"]), PRIOR))
            fs = [gtsam.BetweenFactorPose3(ki, qi, gtsam.Pose3(T_rel), LOOP) for ki, qi, T_rel, _ in loops]
            for f in fs:
                g.add(f)
            r = gtsam.LevenbergMarquardtOptimizer(g, v).optimize()
            return r, [2 * f.error(r) for f in fs]            # whitened squared residual, chi2 with 6 dof
        r, chi2 = solve(self.loops)
        keep = [lp for lp, c in zip(self.loops, chi2) if c < 16.8]    # 99% of chi2(6)
        self.stats["outliers_dropped"] = len(self.loops) - len(keep)
        if len(keep) < len(self.loops):
            self.loops = keep
            r, _ = solve(keep)
        return {ki: r.atPose3(ki).matrix() for ki in range(len(self.kfs))}

    def correct(self, poses):
        """poses {frame: T_wb odometry} -> corrected, each frame riding on its latest keyframe's correction."""
        if not self.kfs or not self.loops:
            return poses
        C = self.optimise()
        kf_frames = np.array([k["i"] for k in self.kfs])
        out = {}
        for i, T in poses.items():
            ki = int(np.searchsorted(kf_frames, i, side="right")) - 1
            ki = max(ki, 0)
            out[i] = C[ki] @ inv(self.kfs[ki]["T"]) @ T
        return out


def _self_check():
    """Straight walk out and back with injected drift; one loop factor must pull the end back to the start."""
    lc = LoopCloser({0: np.eye(3)}, {0: np.eye(4)})
    n = 41
    for k in range(n):                                  # true: out 10 m along x and back; odometry drifts +y
        x = 10 - abs(k - 20) * 0.5
        T = np.eye(4)
        T[:3, 3] = [x, 0.02 * k, 0]
        lc.kfs.append(dict(i=10 * k, t=0.5 * k, T=T))
    lc.loops.append((0, n - 1, np.eye(4), 50))          # the last keyframe is truly at the first
    C = lc.optimise()
    assert np.linalg.norm(C[n - 1][:3, 3] - C[0][:3, 3]) < 0.05, C[n - 1][:3, 3]
    corr = lc.correct({10 * (n - 1): lc.kfs[-1]["T"]})
    assert np.linalg.norm(corr[10 * (n - 1)][:3, 3]) < 0.05


if __name__ == "__main__":
    _self_check()
    print("loop_closure self-check ok")
