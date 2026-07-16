"""Dual-camera KLT feature tracks with forward-backward verification.

Sub-pixel measurement layer for the precision VIO graph: Shi-Tomasi corners
tracked with pyramidal Lucas-Kanade at full frame rate, persistent track IDs.
Output: dict tid -> list[(frame_idx, u, v)]; cam1 tids share the id space.
"""
import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FEAT = dict(maxCorners=200, qualityLevel=0.01, minDistance=15, blockSize=7)
FB_TOL = 0.8          # forward-backward reprojection tolerance (px)
MIN_KEEP = 130        # re-detect when active tracks drop below this


class CamTracker:
    def __init__(self, tid0=0):
        self.prev = None
        self.pts = np.empty((0, 2), np.float32)
        self.ids = np.empty(0, np.int64)
        self.next_id = tid0
        self.tracks = {}

    def _record(self, fi):
        for tid, (u, v) in zip(self.ids, self.pts):
            self.tracks.setdefault(int(tid), []).append((fi, float(u), float(v)))

    def step(self, img, fi):
        if self.prev is not None and len(self.pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, img, self.pts.reshape(-1, 1, 2), None, **LK)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev, p1, None, **LK)
            fb = np.linalg.norm(p0b.reshape(-1, 2) - self.pts, axis=1)
            ok = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < FB_TOL)
            p1 = p1.reshape(-1, 2)
            inb = (p1[:, 0] > 4) & (p1[:, 0] < img.shape[1] - 4) & (p1[:, 1] > 4) & (p1[:, 1] < img.shape[0] - 4)
            ok &= inb
            self.pts, self.ids = p1[ok], self.ids[ok]
        if len(self.pts) < MIN_KEEP:
            mask = np.full(img.shape[:2], 255, np.uint8)
            for u, v in self.pts:
                cv2.circle(mask, (int(u), int(v)), FEAT["minDistance"], 0, -1)
            new = cv2.goodFeaturesToTrack(img, mask=mask, **FEAT)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                nid = np.arange(self.next_id, self.next_id + len(new))
                self.next_id += len(new)
                self.pts = np.vstack([self.pts, new]) if len(self.pts) else new
                self.ids = np.concatenate([self.ids, nid])
        self._record(fi)
        self.prev = img


def track_sequence(paths_by_cam, min_len=6):
    """paths_by_cam: {cam_index: [img_path per frame]} (same frame count).
    Returns {tid: (cam, [(frame_idx, u, v), ...])} with len >= min_len."""
    out = {}
    tid0 = 0
    for cam, paths in paths_by_cam.items():
        tr = CamTracker(tid0=tid0)
        for fi, p in enumerate(paths):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            tr.step(img, fi)
            if fi % 200 == 0:
                print(f"  [klt cam{cam}] frame {fi}/{len(paths)} active={len(tr.pts)}", flush=True)
        for tid, obs in tr.tracks.items():
            if len(obs) >= min_len:
                out[tid] = (cam, obs)
        tid0 = tr.next_id + 1
    return out
