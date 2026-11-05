"""GPU (MPS) front end: Shi-Tomasi corners + pyramidal inverse-compositional Lucas-Kanade with a forward-backward check,
both SLAM cameras, every frame. Same output as maslam/klt_tracks.track_sequence ({tid: (cam, [(frame, u, v), ...])}), so
maslam/vio_isam.py runs on it unchanged. Optional gyro-aided prediction: each point starts at the pixel the camera's
IMU rotation since the last frame maps it to (infinite-depth homography), so fast head turns stay inside the LK basin.

Fixed iteration counts and per-cell detection keep every step a dense batched tensor op (no per-point Python)."""
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LEVELS, WIN, ITERS = 4, 21, 10          # as klt_tracks.LK: 21 px window, 3 pyramid levels above the base, 30 -> 10 fixed iterations
FB_TOL, MIN_KEEP, MAX_PTS = 0.8, 130, 200
CELL, QUALITY, BLOCK = 30, 0.01, 7      # one corner per 30 px cell (klt_tracks: minDistance 15), quality 0.01 of the best, 7 px block
BORDER = 4


def pyramid(img):
    """img (H, W) uint8 -> [(I, Ix, Iy)] per level, float32 on DEV; level l is 2^-l scale"""
    I = torch.from_numpy(img).to(DEV, torch.float32)[None, None] / 255.0
    k = torch.tensor([1., 4., 6., 4., 1.], device=DEV) / 16
    gk = (k[:, None] * k[None]).view(1, 1, 5, 5)
    sx = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]], device=DEV).view(1, 1, 3, 3) / 32   # Scharr, as OpenCV LK
    out = []
    for l in range(LEVELS):
        if l:
            I = F.conv2d(F.pad(I, (2, 2, 2, 2), mode="replicate"), gk)[:, :, ::2, ::2]
        Ip = F.pad(I, (1, 1, 1, 1), mode="replicate")
        out.append((I, F.conv2d(Ip, sx), F.conv2d(Ip, sx.transpose(2, 3))))
    return out


def sample(img, xy):
    """bilinear img (1, 1, H, W) at xy (N, P, 2) pixel coords -> (N, P)"""
    H, W = img.shape[-2:]
    g = torch.stack([xy[..., 0] * (2 / (W - 1)) - 1, xy[..., 1] * (2 / (H - 1)) - 1], -1)
    return F.grid_sample(img, g[None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


OFF = None


def lk(pyr0, pyr1, p0, p1):
    """track p0 (N, 2) from pyr0 into pyr1 starting at the guess p1 (N, 2) -> (N, 2) final positions, (N,) ok"""
    global OFF
    if OFF is None:
        r = torch.arange(WIN, device=DEV, dtype=torch.float32) - (WIN - 1) / 2
        OFF = torch.stack(torch.meshgrid(r, r, indexing="xy"), -1).view(1, -1, 2)
    d = (p1 - p0) / 2 ** (LEVELS - 1)
    ok = torch.ones(len(p0), dtype=torch.bool, device=DEV)
    for l in range(LEVELS - 1, -1, -1):
        s = 2.0 ** -l
        I0, Ix, Iy = pyr0[l]; I1 = pyr1[l][0]
        x0 = p0[:, None] * s + OFF                              # template patch (inverse compositional: gradients of I0)
        T, gx, gy = sample(I0, x0), sample(Ix, x0), sample(Iy, x0)
        H = torch.stack([(gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)], 1)
        det = H[:, 0] * H[:, 2] - H[:, 1] ** 2
        lmin = (H[:, 0] + H[:, 2]) / 2 - torch.sqrt(((H[:, 0] - H[:, 2]) / 2) ** 2 + H[:, 1] ** 2)
        ok &= lmin / WIN ** 2 > 1e-6                          # textureless patch: singular normal equations
        det = det.clamp_min(1e-12)
        for _ in range(ITERS):
            e = sample(I1, x0 + d[:, None]) - T
            bx, by = (gx * e).sum(1), (gy * e).sum(1)
            d = d - torch.stack([H[:, 2] * bx - H[:, 1] * by, H[:, 0] * by - H[:, 1] * bx], 1) / det[:, None]
        if l:
            d = d * 2
    return p0 + d, ok


def detect(pyr, pts, n_new):
    """up to n_new Shi-Tomasi corners, at most one per CELL x CELL cell, none in a cell holding a tracked point -> (M, 2)"""
    I, Ix, Iy = pyr[0]
    a, b, c = (F.avg_pool2d(t, BLOCK, 1, BLOCK // 2) for t in (Ix * Ix, Ix * Iy, Iy * Iy))
    lam = ((a + c) / 2 - torch.sqrt(((a - c) / 2) ** 2 + b * b))[0, 0]
    H, W = lam.shape
    lam[:BORDER + WIN // 2] = 0; lam[-(BORDER + WIN // 2):] = 0; lam[:, :BORDER + WIN // 2] = 0; lam[:, -(BORDER + WIN // 2):] = 0
    gh, gw = H // CELL, W // CELL
    blk = lam[:gh * CELL, :gw * CELL].reshape(gh, CELL, gw, CELL).permute(0, 2, 1, 3).reshape(gh, gw, -1)
    v, i = blk.max(-1)
    if len(pts):
        cell = (pts // CELL).long()
        inside = (cell[:, 0] < gw) & (cell[:, 1] < gh)
        v[cell[inside, 1], cell[inside, 0]] = 0
    v = v.ravel(); keep = v > QUALITY * lam.max()
    idx = torch.nonzero(keep).ravel()
    idx = idx[torch.argsort(v[idx], descending=True)[:n_new]]
    cy, cx = idx // gw, idx % gw
    ii = i.ravel()[idx]
    return torch.stack([cx * CELL + ii % CELL, cy * CELL + ii // CELL], 1).float()


class GpuTracker:
    def __init__(self, tid0=0):
        self.prev, self.pts, self.ids, self.next_id, self.tracks = None, torch.zeros(0, 2, device=DEV), [], tid0, {}

    def step(self, img, fi, Hpred=None):
        pyr = pyramid(img)
        if self.prev is not None and len(self.pts):
            guess = self.pts
            if Hpred is not None:   # rotation-only homography from the gyro
                h = torch.cat([self.pts, torch.ones(len(self.pts), 1, device=DEV)], 1) @ Hpred.T
                guess = h[:, :2] / h[:, 2:]
            p1, ok1 = lk(self.prev, pyr, self.pts, guess)
            p0b, ok2 = lk(pyr, self.prev, p1, self.pts)
            H, W = img.shape
            ok = ok1 & ok2 & ((p0b - self.pts).norm(dim=1) < FB_TOL) & (p1[:, 0] > BORDER) & (p1[:, 0] < W - BORDER) & \
                (p1[:, 1] > BORDER) & (p1[:, 1] < H - BORDER)
            keep = torch.nonzero(ok).ravel()
            self.pts = p1[keep]
            self.ids = [self.ids[k] for k in keep.tolist()]
        if len(self.pts) < MIN_KEEP:
            new = detect(pyr, self.pts, MAX_PTS - len(self.pts))
            self.pts = torch.cat([self.pts, new])
            self.ids += list(range(self.next_id, self.next_id + len(new)))
            self.next_id += len(new)
        for tid, (u, v) in zip(self.ids, self.pts.cpu().numpy().tolist()):
            self.tracks.setdefault(tid, []).append((fi, u, v))
        self.prev = pyr


def gyro_homographies(ts, imu, R_bc, K):
    """per frame i >= 1: H mapping frame i-1 pixels to frame i for a pure rotation (gyro integrated between the stamps)"""
    from scipy.spatial.transform import Rotation
    t, w = imu[:, 0], imu[:, 1:4]
    Ki = np.linalg.inv(K); out = [None]
    for i in range(1, len(ts)):
        s = (t >= ts[i - 1]) & (t < ts[i])
        R = Rotation.from_rotvec((w[s] * np.diff(np.r_[t[s], ts[i]])[:, None]).sum(0)).as_matrix() if s.any() else np.eye(3)
        Rc = R_bc.T @ R.T @ R_bc                               # camera frame i-1 -> i: x_i ~ Rc x_{i-1} (body R: b_{i-1} <- b_i)
        out.append(torch.tensor(K @ Rc @ Ki, dtype=torch.float32, device=DEV))
    return out


def track_sequence(paths_by_cam, min_len=6, reacq=False, merged_out=None, gyro=None, timing=None):
    """as klt_tracks.track_sequence; gyro = {cam: per-frame homographies} for gyro-aided prediction; timing collects seconds"""
    assert not reacq, "GPU front end has no ORB re-acquisition"
    out, tid0, tt = {}, 0, {"read": 0.0, "track": 0.0, "frames": 0}
    for cam, paths in paths_by_cam.items():
        tr = GpuTracker(tid0)
        for fi, p in enumerate(paths):
            t0 = time.perf_counter(); img = cv2.imread(p, cv2.IMREAD_GRAYSCALE); t1 = time.perf_counter()
            tr.step(img, fi, gyro[cam][fi] if gyro else None)
            torch.mps.synchronize() if DEV.type == "mps" else None
            tt["read"] += t1 - t0; tt["track"] += time.perf_counter() - t1; tt["frames"] += 1
            if fi % 500 == 0:
                print(f"  [gpu klt cam{cam}] frame {fi}/{len(paths)} active={len(tr.pts)}", flush=True)
        out.update({tid: (cam, obs) for tid, obs in tr.tracks.items() if len(obs) >= min_len})
        tid0 = tr.next_id + 1
    if timing is not None:
        timing.update(tt)
    return out


if __name__ == "__main__":   # self-check: a shifted, rotated synthetic image; tracked points must land on the true motion
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((572, 758)) * 255).astype(np.uint8), (0, 0), 2.0)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    M = cv2.getRotationMatrix2D((379, 286), 1.5, 1.0); M[:, 2] += (6.3, -4.1)
    moved = cv2.warpAffine(base, M, (758, 572), borderMode=cv2.BORDER_REFLECT)
    tr = GpuTracker(); tr.step(base, 0); p0 = tr.pts.cpu().numpy(); ids0 = list(tr.ids); tr.step(moved, 1)
    p1 = np.array([tr.tracks[i][1][1:] for i in ids0 if len(tr.tracks[i]) == 2]); p0 = np.array([p0[k] for k, i in enumerate(ids0) if len(tr.tracks[i]) == 2])
    truth = p0 @ M[:, :2].T + M[:, 2]
    err = np.linalg.norm(p1 - truth, axis=1)
    print(f"selftest: {len(p0)} corners, {len(p1)} tracked, error median {np.median(err):.3f} px, 95% {np.percentile(err, 95):.3f} px")
    assert len(p1) > 0.8 * len(p0) and np.median(err) < 0.1, "GPU KLT self-check failed"
