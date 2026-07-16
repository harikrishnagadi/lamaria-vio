"""Independent-pixel relative-pose refinement (SuperPoint+LightGlue+PnP).

The dense-refinement negative result proved MapAnything's pointmaps and poses
share correlated errors (one forward pass). This module adds measurements that
are INDEPENDENT of the network: raw-pixel feature matches between frames,
combined with the pointmap's metric depth via PnP-RANSAC, yielding relative
poses whose rotation/direction accuracy is set by sub-pixel matching, not by
the regression floor.
"""
import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd


class PixRefiner:
    def __init__(self, K, img_wh, device="cuda", max_kp=1024):
        self.K = np.asarray(K, dtype=np.float64)     # true pinhole 3x3 (orig res)
        self.wh = img_wh                              # (W, H) original images
        self.dev = device
        self.ext = SuperPoint(max_num_keypoints=max_kp).eval().to(device)
        self.mat = LightGlue(features="superpoint").eval().to(device)
        self.cache = {}                               # path -> feats

    @torch.no_grad()
    def _feats(self, path):
        if path not in self.cache:
            if len(self.cache) > 24:
                self.cache.pop(next(iter(self.cache)))
            self.cache[path] = self.ext.extract(load_image(path).to(self.dev))
        return self.cache[path]

    @torch.no_grad()
    def refine(self, path_a, path_b, grid_a, mask_a):
        """T_a<-b (pose of camera b in camera a's frame) from LightGlue matches
        + PnP of a's metric pointmap. grid_a: (Hm,Wm,3) pts3d in cam-a frame at
        model resolution; mask_a: (Hm,Wm) validity.
        Returns (T_ab 4x4, trans_sigma, n_inliers) or (None, None, 0)."""
        fa, fb = self._feats(path_a), self._feats(path_b)
        out = rbd(self.mat({"image0": fa, "image1": fb}))
        m = out["matches0"]
        idx = torch.nonzero(m > -1).squeeze(-1)
        if len(idx) < 30:
            return None, None, 0
        kpa = rbd(fa)["keypoints"][idx].cpu().numpy()
        kpb = rbd(fb)["keypoints"][m[idx]].cpu().numpy()
        Hm, Wm = mask_a.shape
        sx, sy = Wm / self.wh[0], Hm / self.wh[1]
        gx = np.clip((kpa[:, 0] * sx).astype(int), 0, Wm - 1)
        gy = np.clip((kpa[:, 1] * sy).astype(int), 0, Hm - 1)
        valid = mask_a[gy, gx]
        if valid.sum() < 30:
            return None, None, 0
        obj = grid_a[gy[valid], gx[valid]].astype(np.float64)
        img = kpb[valid].astype(np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, self.K, None, iterationsCount=200,
            reprojectionError=3.0, confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < 25:
            return None, None, 0
        # refine on inliers
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], self.K, None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        T_ba = np.eye(4)          # a-frame points -> b camera coords
        T_ba[:3, :3], T_ba[:3, 3] = R, tvec.ravel()
        T_ab = np.linalg.inv(T_ba)
        # reprojection residual on inliers -> sigma
        proj, _ = cv2.projectPoints(obj[inl[:, 0]], rvec, tvec, self.K, None)
        rms_px = float(np.sqrt(np.mean(np.sum((proj.squeeze(1) - img[inl[:, 0]]) ** 2, axis=1))))
        depth_med = float(np.median(obj[inl[:, 0]][:, 2]))
        sigma = max(0.01, rms_px / self.K[0, 0] * depth_med)   # px error at scene depth
        return T_ab, float(sigma), int(len(inl))
