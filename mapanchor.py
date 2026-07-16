"""Map anchoring against swissSURFACE3D LiDAR (LV95).

Registers MapAnything window pointmaps (transformed into the maslam world frame)
against the national LiDAR via coarse-to-fine point-to-plane ICP, and converts
accepted corrections into world-frame unary pose targets for the VI graph.

Georeference model (gravity-consistent): world -> map is yaw-only similarity
    p_map = s * Rz(yaw) @ p_world + t   (+ per-call ground z-shift)
because the 2D control points leave the full Sim3's tilt unconstrained while
our world frame has verified gravity alignment.
"""
import json
import zipfile

import laspy
import numpy as np
import open3d as o3d


class MapAnchor:
    def __init__(self, georef_json, tile_dir="/home/hari/lamaria/swisstopo", voxel=0.2):
        g = json.load(open(georef_json))
        self.s = float(g["scale"])
        yaw = float(g["yaw"])
        self.Rz = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]
        )
        self.t = np.array(g["t"], dtype=np.float64)          # topo translation
        self.off = np.array(g["off_xy"] + [0.0], dtype=np.float64)  # topo->LV95
        self.voxel = voxel
        # preload tiles cropped to trajectory corridor, downsampled once
        pts = []
        for te, tn in g["tiles"]:
            z = f"{tile_dir}/swisssurface3d_2018_{te}-{tn}_2056_5728.las.zip"
            with zipfile.ZipFile(z) as zf:
                nm = [n for n in zf.namelist() if n.endswith(".las")][0]
                las = laspy.read(zf.open(nm))
            P = np.vstack([las.x, las.y, las.z]).T
            lo, hi = np.array(g["bbox_lo"]), np.array(g["bbox_hi"])
            m = (
                (P[:, 0] > lo[0] - 60) & (P[:, 0] < hi[0] + 60)
                & (P[:, 1] > lo[1] - 60) & (P[:, 1] < hi[1] + 60)
            )
            pts.append(P[m])
            print(f"[anchor] tile {te}-{tn}: {m.sum():,} corridor pts", flush=True)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(pts)))
        self.map_pcd = cloud.voxel_down_sample(voxel)
        self.map_np = np.asarray(self.map_pcd.points)
        print(f"[anchor] map cloud ready: {len(self.map_np):,} pts @ {voxel}m", flush=True)
        self.z_shift = None  # estimated on first registration, then fixed
        self.locked = False  # georef refined by first global relocalization
        self.disabled = False   # safe-abstain when the lock fails corroboration
        self._post_lock = []    # outcomes of first registrations after lock

    def world2map(self, p):
        return (self.s * (self.Rz @ p.T)).T + self.t + self.off

    def register(self, pts_world, center_world):
        """pts_world: (N,3) window pointmap in maslam world frame.
        Returns (T_corr_world 4x4 or None, info dict)."""
        if self.disabled:
            return None, {"reason": "anchoring_disabled_lock_uncorroborated"}
        S = self.world2map(pts_world)
        c = self.world2map(center_world[None])[0]
        m = (np.abs(self.map_np[:, 0] - c[0]) < 60) & (np.abs(self.map_np[:, 1] - c[1]) < 60)
        if m.sum() < 5000:
            return None, {"reason": "no_map_coverage", "n_map": int(m.sum())}
        L = self.map_np[m]
        if self.z_shift is None:
            self.z_shift = float(np.percentile(L[:, 2], 5) - np.percentile(S[:, 2], 5))
            print(f"[anchor] ground z-shift locked: {self.z_shift:.2f}m", flush=True)
        S = S + np.array([0, 0, self.z_shift])
        ctr = np.array([c[0], c[1], np.median(L[:, 2])])
        # ---- one-time global relocalization: GPS georef is only ~15-45m / ~10deg
        # accurate in urban canyons; search a grid, lock the best, fold into georef ----
        if not self.locked:
            tgt0 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(L - ctr))
            tgt0 = tgt0.voxel_down_sample(0.4)
            tgt0.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.2, max_nn=20))
            src_thin = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((S - ctr)[::5]))
            src_thin = src_thin.voxel_down_sample(0.4)
            def grid_search(cy, cx, cyy, span_yaw, span_xy):
                bb = (None, -1.0, None)
                for dyaw in cy + np.radians(np.linspace(-span_yaw, span_yaw, 5)):
                    Rd = np.array([[np.cos(dyaw), -np.sin(dyaw), 0], [np.sin(dyaw), np.cos(dyaw), 0], [0, 0, 1.0]])
                    for dx in cx + np.linspace(-span_xy, span_xy, 5):
                        for dyy in cyy + np.linspace(-span_xy, span_xy, 5):
                            T0 = np.eye(4); T0[:3, :3] = Rd; T0[:3, 3] = [dx, dyy, 0]
                            rr = o3d.pipelines.registration.registration_icp(
                                src_thin, tgt0, 3.0, T0,
                                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=12))
                            if rr.fitness > bb[1]:
                                bb = (np.array(rr.transformation), rr.fitness, (float(dyaw), float(dx), float(dyy)))
                return bb
            # hill-climbing grid: expand/re-center while the best seed sits on the boundary
            cy, cx, cyy = 0.0, 0.0, 0.0
            best = grid_search(cy, cx, cyy, np.degrees(0.21), 30)  # +-12deg, +-30m
            for _ in range(3):
                sy, sx, syy = best[2]
                on_edge = (abs(abs(np.degrees(sy - cy)) - 12) < 1e-3 or abs(abs(sx - cx) - 30) < 1e-3
                           or abs(abs(syy - cyy) - 30) < 1e-3)
                if not on_edge:
                    break
                cy, cx, cyy = sy, sx, syy
                print(f"[anchor] reloc seed on grid edge -> re-centering at ({np.degrees(cy):.0f}deg,{cx:.0f},{cyy:.0f})", flush=True)
                b2 = grid_search(cy, cx, cyy, 12, 30)
                if b2[1] > best[1]:
                    best = b2
                else:
                    break
            Tb, bf, seed = best
            print(f"[anchor] relocalization: best fitness {bf:.3f} seed {seed}", flush=True)
            if bf > 0.5:
                # fold correction (about ctr) into georef: yaw+2D translation only
                dy2 = float(np.arctan2(Tb[1, 0], Tb[0, 0]))
                Rd = np.array([[np.cos(dy2), -np.sin(dy2), 0], [np.sin(dy2), np.cos(dy2), 0], [0, 0, 1.0]])
                d = Tb[:3, 3].copy(); d[2] = 0.0
                base = self.t + self.off
                self.Rz = Rd @ self.Rz
                self.t = Rd @ (base - ctr) + ctr + d
                self.off = np.zeros(3)
                self.locked = True
                print(f"[anchor] georef locked: dyaw={np.degrees(dy2):+.1f}deg |dt|={np.linalg.norm(d):.1f}m", flush=True)
                # recompute with corrected georef
                S = self.world2map(pts_world) + np.array([0, 0, self.z_shift])
            else:
                return None, {"reason": "reloc_failed", "fitness": float(bf)}
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S - ctr))
        tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(L - ctr))
        src = src.voxel_down_sample(self.voxel)
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))
        T = np.eye(4)
        r = None
        for thr in (5.0, 2.0, 0.8):
            r = o3d.pipelines.registration.registration_icp(
                src, tgt, thr, T,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
            )
            T = r.transformation
        C = np.array(T)
        corr_t = np.linalg.norm(C[:3, 3])
        corr_r = np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1)))
        info = {
            "fitness": float(r.fitness), "rmse": float(r.inlier_rmse),
            "corr_t": float(corr_t), "corr_r": float(corr_r),
        }
        # gate on REGISTRATION QUALITY only — correction magnitude is drift severity,
        # which is precisely what the anchor exists to fix. Sanity caps generous.
        if r.fitness < 0.35 or r.inlier_rmse > 0.45 or corr_t > 30.0 or corr_r > 60.0:
            return None, {**info, "reason": "rejected"}
        # planar-degeneracy check: if correspondences are dominantly ground (vertical
        # normals), xy is unconstrained -> confident-but-aliased fits poison the graph
        ev = o3d.pipelines.registration.evaluate_registration(src, tgt, 0.8, T)
        cs = np.asarray(ev.correspondence_set)
        if len(cs) > 100:
            nrm = np.asarray(tgt.normals)[cs[:, 1]]
            frac_ground = float(np.mean(np.abs(nrm[:, 2]) > 0.85))
            info["frac_ground"] = round(frac_ground, 3)
            if frac_ground > 0.80:
                return None, {**info, "reason": "planar_degenerate"}
        # buffered corroboration by MUTUAL CONSISTENCY: hold the first 3 accepted
        # corrections without injecting. Aliased registrations scatter; real-drift
        # corrections agree with each other regardless of magnitude.
        if self.locked and len(self._post_lock) < 3:
            self._post_lock.append(C[:3, 3].copy())
            if len(self._post_lock) < 3:
                return None, {**info, "reason": "corroboration_buffering"}
            P3 = np.array(self._post_lock)
            spread = float(max(np.linalg.norm(P3[a] - P3[b]) for a in range(3) for b in range(a + 1, 3)))
            if spread > 3.5:
                self.disabled = True
                print(f"[anchor] lock FAILED consistency (correction spread {spread:.1f}m) -> safe-abstain", flush=True)
                return None, {**info, "reason": "lock_uncorroborated"}
            print(f"[anchor] lock corroborated (spread {spread:.1f}m) -> anchoring live", flush=True)
        # C acts on recentered map-frame points: p'_map = C_R (p_map - ctr) + C_t + ctr
        self._ctr = ctr
        return C, info

    def corrected_pose_world(self, C, T_world_pose):
        """Convert map-frame ICP correction C into a world-frame pose target."""
        R_w, p_w = T_world_pose[:3, :3], T_world_pose[:3, 3]
        # position: through the full chain and back
        p_map = self.world2map(p_w[None])[0] + np.array([0, 0, self.z_shift])
        p_map_corr = C[:3, :3] @ (p_map - self._ctr) + C[:3, 3] + self._ctr
        p_back = p_map_corr - np.array([0, 0, self.z_shift]) - self.t - self.off
        p_target = (self.Rz.T @ p_back) / self.s
        # rotation: conjugate (scale-free)
        R_target = self.Rz.T @ C[:3, :3] @ self.Rz @ R_w
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_target, p_target
        return T
