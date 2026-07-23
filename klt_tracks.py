"""Dual-camera KLT feature tracks with forward-backward verification.

Sub-pixel measurement layer for the precision VIO graph: Shi-Tomasi corners
tracked with pyramidal Lucas-Kanade at full frame rate, persistent track IDs.
Output: dict tid -> list[(frame_idx, u, v)]; cam1 tids share the id space.
"""
import cv2
import numpy as np

ORB = cv2.ORB_create(nfeatures=1, scaleFactor=1.2, nlevels=4, patchSize=31)


def orb_at(img, pts):
    """ORB descriptors at given points; returns dict idx -> desc."""
    kps = [cv2.KeyPoint(float(u), float(v), 31) for u, v in pts]
    kps2, desc = ORB.compute(img, kps)
    out = {}
    if desc is None:
        return out
    for k, d in zip(kps2, desc):
        for j, (u, v) in enumerate(pts):
            if abs(k.pt[0] - u) < 0.6 and abs(k.pt[1] - v) < 0.6:
                out[j] = d
                break
    return out

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FEAT = dict(maxCorners=200, qualityLevel=0.01, minDistance=15, blockSize=7)
FB_TOL = 0.8          # forward-backward reprojection tolerance (px)
MIN_KEEP = 130        # re-detect when active tracks drop below this


class CamTracker:
    def __init__(self, tid0=0, reacq=False):
        self.prev = None
        self.pts = np.empty((0, 2), np.float32)
        self.ids = np.empty(0, np.int64)
        self.next_id = tid0
        self.tracks = {}
        self.reacq = reacq
        self.lost = {}        # tid -> (desc, last_uv, last_frame)
        self.birth_desc = {}  # tid -> desc at birth
        self.n_merged = 0
        self.merged_ids = set()
        self.cur_frame = 0

    def _record(self, fi):
        for tid, (u, v) in zip(self.ids, self.pts):
            self.tracks.setdefault(int(tid), []).append((fi, float(u), float(v)))

    def step(self, img, fi):
        self.cur_frame = fi
        if self.prev is not None and len(self.pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, img, self.pts.reshape(-1, 1, 2), None, **LK)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev, p1, None, **LK)
            fb = np.linalg.norm(p0b.reshape(-1, 2) - self.pts, axis=1)
            ok = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < FB_TOL)
            p1 = p1.reshape(-1, 2)
            inb = (p1[:, 0] > 4) & (p1[:, 0] < img.shape[1] - 4) & (p1[:, 1] > 4) & (p1[:, 1] < img.shape[0] - 4)
            ok &= inb
            if self.reacq:
                # archive dying tracks (birth descriptor) for re-acquisition
                for tid, uv in zip(self.ids[~ok], self.pts[~ok]):
                    d = self.birth_desc.get(int(tid))
                    if d is not None and len(self.tracks.get(int(tid), [])) >= 6:
                        self.lost[int(tid)] = (d, (float(uv[0]), float(uv[1])), self.cur_frame)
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
                if self.reacq:
                    descs = orb_at(img, new)
                    lost_items = [(t, d) for t, (d, _, df) in self.lost.items()
                                  if self.cur_frame - df > 40]
                    used = set()
                    for j in range(len(new)):
                        dj = descs.get(j)
                        if dj is None:
                            continue
                        best, second, best_t = 999, 999, None
                        for t, d in lost_items:
                            h = cv2.norm(dj, d, cv2.NORM_HAMMING)
                            if h < best:
                                second, best, best_t = best, h, t
                            elif h < second:
                                second = h
                        # strict distance + ratio; false merges are later rejected by
                        # the 3px activation / 8px attach reprojection gates
                        if best < 35 and best < 0.75 * second and best_t is not None and best_t not in used:
                            nid[j] = best_t
                            used.add(best_t)
                            self.lost.pop(best_t, None)
                            self.n_merged += 1
                            self.merged_ids.add(int(best_t))
                        else:
                            self.birth_desc[int(nid[j])] = dj
                self.pts = np.vstack([self.pts, new]) if len(self.pts) else new
                self.ids = np.concatenate([self.ids, nid])
        self._record(fi)
        self.prev = img


def track_sequence(paths_by_cam, min_len=6, reacq=False, merged_out=None):
    """paths_by_cam: {cam_index: [img_path per frame]} (same frame count).
    Returns {tid: (cam, [(frame_idx, u, v), ...])} with len >= min_len."""
    out = {}
    tid0 = 0
    for cam, paths in paths_by_cam.items():
        tr = CamTracker(tid0=tid0, reacq=reacq)
        for fi, p in enumerate(paths):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            tr.step(img, fi)
            if fi % 200 == 0:
                print(f"  [klt cam{cam}] frame {fi}/{len(paths)} active={len(tr.pts)}", flush=True)
        for tid, obs in tr.tracks.items():
            if len(obs) >= min_len:
                out[tid] = (cam, obs)
        if reacq:
            print(f"  [reacq cam{cam}] merged {tr.n_merged} revisit tracks", flush=True)
            if merged_out is not None:
                merged_out.update(tr.merged_ids)
        tid0 = tr.next_id + 1
    return out
