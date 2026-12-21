"""Upgraded FlexVIO v2 cold-start frontend & binary packet builder.

Fixes FlexVIO v1 frontend drawbacks:
  1. RootSIFT descriptors (L1-norm -> sqrt -> L2-norm) with adaptive CLAHE on dark frames.
  2. Full stereo matching WITHOUT the <5m depth gate (far stereo constrains chunked T_01 flex;
     near stereo constrains scale).
  3. Cross-camera temporal matching (cam0(i) <-> cam1(i+1) & reverse) bridging Aria's 75-deg rig.
  4. Direct spatial loop-closure matching merged into the E7 consistent landmark track graph
     (constraining landmarks, poses, and global sensor calibration jointly in VI-BA).
  5. Cold-start factory calibration only (zero training-pGT device calibration).
  6. Exports candidate observations alongside active tracks for Pass-3 track recovery.
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import eval_local
import place_rec_pgo


# Optional native C++ BLAS matcher (Apple AMX / OpenBLAS) -> 8-10x faster exact mutual+Lowe matching
def _load_fastmatch():
    here = Path(__file__).resolve().parent
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = here / f"libfastmatch.{ext}"
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.match_rootsift_mutual.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.match_rootsift_mutual.restype = ctypes.c_int
        return lib
    except Exception:
        return None


_FASTMATCH = _load_fastmatch()


# Cold-start factory IMU rectification parameters embedded in Aria VRS headers
# (matched by camera-slam-left focal length in aria_calibration.json when imu_rect.txt is absent).
_ARIA_FACTORY_IMU0 = {
    241.6049: {  # Serial 1WM093701G1276
        "gyro_M": [
            [1.002568640346408, 0.002229055865573348, 0.0001077184085640583],
            [-0.002417637985216425, 0.9990851113323502, -0.003094177378414468],
            [-0.004059048488483603, 0.003392040901256966, 0.9996897506314506],
        ],
        "gyro_b": [0.003759610104837347, 0.002057023972337579, -0.001416263215819273],
        "accel_M": [
            [0.9999731183126965, 0.0003685703297249958, -0.001430912516277431],
            [0.0, 0.9985897549341447, -0.002450098798247075],
            [0.0, 0.0, 1.001418353042131],
        ],
        "accel_b": [0.2465799209136697, 0.2121648986083798, 0.3942864267257962],
    },
    242.0631: {  # Serial 1WM09370081264
        "gyro_M": [
            [1.001505908714605, 0.0008367934882459739, -0.001323331328286769],
            [-0.00111201736084631, 0.9959940487077574, -0.003577951211835382],
            [0.002104199820662885, 0.003081217482394644, 1.001134003236542],
        ],
        "gyro_b": [0.001823165445668175, 0.004503520816164969, 4.371720261386011e-05],
        "accel_M": [
            [0.9999828035825303, -0.0005011630950832613, -0.002151538819380211],
            [0.0, 1.0014150483725, -0.003146448518694245],
            [0.0, 0.0, 1.000179756916838],
        ],
        "accel_b": [0.01051400559296473, -0.05884234226159894, 0.04757825403411606],
    },
}


def load_rectified_imu(seq_dir):
    """Load factory-rectified imu0 samples: uses imu_rect.txt if present, else applies
    Aria factory rectification to imu.txt (matched via aria_calibration.json or VRS header)."""
    seq_dir = Path(seq_dir)
    rect_path = seq_dir / "imu_rect.txt"
    if rect_path.is_file():
        return np.loadtxt(rect_path, dtype=np.float64)
    raw = np.loadtxt(seq_dir / "imu.txt", dtype=np.float64)
    cal = None
    aria_json = seq_dir / "aria_calibration.json"
    if aria_json.is_file():
        try:
            aj = json.loads(aria_json.read_text())
            fx0 = float(aj["cam0"]["params"][0])
            for k_fx, v in _ARIA_FACTORY_IMU0.items():
                if abs(fx0 - k_fx) < 0.02:
                    cal = v
                    break
        except Exception:
            cal = None
    if cal is None:
        # Check for a local *.vrs header file if an unseen device appears
        for vp in seq_dir.glob("*.vrs"):
            try:
                data = vp.read_bytes()
                idx = data.find(b'"ImuCalibrations"')
                if idx != -1:
                    start = data.rfind(b'{"AlgorithmName"', 0, idx)
                    if start == -1:
                        start = data.rfind(b'{"CameraCalibrations"', 0, idx)
                    obj, _ = json.JSONDecoder().raw_decode(
                        data[start:start + 200000].decode("utf-8", errors="ignore")
                    )
                    im = {c["Label"]: c for c in obj["ImuCalibrations"]}["imu-right"]
                    cal = {
                        "gyro_M": im["Gyroscope"]["Model"]["RectificationMatrix"],
                        "gyro_b": im["Gyroscope"]["Bias"]["Offset"],
                        "accel_M": im["Accelerometer"]["Model"]["RectificationMatrix"],
                        "accel_b": im["Accelerometer"]["Bias"]["Offset"],
                    }
                    break
            except Exception:
                pass
    if cal is not None:
        Mg_inv = np.linalg.inv(np.array(cal["gyro_M"], dtype=np.float64))
        bg = np.array(cal["gyro_b"], dtype=np.float64)
        Ma_inv = np.linalg.inv(np.array(cal["accel_M"], dtype=np.float64))
        ba = np.array(cal["accel_b"], dtype=np.float64)
        out = raw.copy()
        out[:, 1:4] = (raw[:, 1:4] - bg) @ Mg_inv.T
        out[:, 4:7] = (raw[:, 4:7] - ba) @ Ma_inv.T
        return out
    print(f"[{seq_dir.name}] Note: imu_rect.txt absent and factory IMU0 not matched; using raw imu.txt", flush=True)
    return raw


def load_rectified_imu_sd(sd_dir):
    """Load and factory-rectify imu0/data.csv from a native Aria sd/<seq>/ directory."""
    sd_dir = Path(sd_dir)
    raw = np.loadtxt(sd_dir / "imu0" / "data.csv", delimiter=",", dtype=np.float64)
    t_sec = raw[:, 0] * 1e-9
    fc_path = sd_dir / "factory_calibration.json"
    if fc_path.is_file():
        fc = json.loads(fc_path.read_text())
        imus = {c["Label"]: c for c in fc["ImuCalibrations"]}
        im = imus["imu-right"]
        Mg_inv = np.linalg.inv(np.array(im["Gyroscope"]["Model"]["RectificationMatrix"], dtype=np.float64))
        bg = np.array(im["Gyroscope"]["Bias"]["Offset"], dtype=np.float64)
        Ma_inv = np.linalg.inv(np.array(im["Accelerometer"]["Model"]["RectificationMatrix"], dtype=np.float64))
        ba = np.array(im["Accelerometer"]["Bias"]["Offset"], dtype=np.float64)
        w_rect = (raw[:, 1:4] - bg) @ Mg_inv.T
        a_rect = (raw[:, 4:7] - ba) @ Ma_inv.T
        return np.ascontiguousarray(np.column_stack([t_sec, w_rect, a_rect]), dtype=np.float64)
    print(f"[{sd_dir.name}] WARNING: factory_calibration.json missing; using unrectified imu0", flush=True)
    return np.ascontiguousarray(np.column_stack([t_sec, raw[:, 1:7]]), dtype=np.float64)


# Shared read-only globals for zero-copy COW multiprocessing during pair matching
_G_PTS = None
_G_RAYS = None
_G_DESC = None
_G_KINV = None
_G_E01 = None
_G_FX = 240.0
_G_CAM_MODEL = 0


def _spherical_epipolar_inliers(E_raw, r1, r2, fx, max_px):
    """Score unit-ray correspondences against OpenCV E (satisfying r2^T E r1 = 0) on the unit sphere."""
    if E_raw is None or E_raw.size < 9 or (E_raw.shape[0] % 3) != 0:
        return None
    best_inl = None
    best_cnt = -1
    for s in range(0, E_raw.shape[0], 3):
        E = E_raw[s:s + 3, :3]
        Er1 = r1 @ E.T
        Etr2 = r2 @ E
        num = np.abs(np.sum(r2 * Er1, axis=1))
        ang2 = num / np.maximum(np.linalg.norm(Er1, axis=1), 1e-12)
        ang1 = num / np.maximum(np.linalg.norm(Etr2, axis=1), 1e-12)
        inl = (0.5 * (ang1 + ang2) * fx) < max_px
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
    return best_inl


def _match_worker(item):
    _, k1, k2, kind = item
    c1, c2 = k1 & 1, k2 & 1
    if kind == 1:
        m = match_stereo_pair(
            _G_PTS[k1], _G_DESC[k1], _G_KINV[0],
            _G_PTS[k2], _G_DESC[k2], _G_KINV[1],
            _G_E01, _G_FX,
            r0=_G_RAYS[k1] if _G_CAM_MODEL != 0 else None,
            r1=_G_RAYS[k2] if _G_CAM_MODEL != 0 else None,
        )
    elif kind == 3:
        m = match_pair_rootsift(
            _G_PTS[k1], _G_DESC[k1], _G_KINV[c1],
            _G_PTS[k2], _G_DESC[k2], _G_KINV[c2],
            ratio=0.80, max_dist=0.70, ransac_px=1.5, min_inliers=25, is_loop=True,
            r1=_G_RAYS[k1] if _G_CAM_MODEL != 0 else None,
            r2=_G_RAYS[k2] if _G_CAM_MODEL != 0 else None,
        )
    else:
        m = match_pair_rootsift(
            _G_PTS[k1], _G_DESC[k1], _G_KINV[c1],
            _G_PTS[k2], _G_DESC[k2], _G_KINV[c2],
            ratio=0.80, max_dist=0.72, ransac_px=2.0, min_inliers=12, is_loop=False,
            r1=_G_RAYS[k1] if _G_CAM_MODEL != 0 else None,
            r2=_G_RAYS[k2] if _G_CAM_MODEL != 0 else None,
        )
    return k1, k2, kind, m


def load_tum_sec(path):
    """Load TUM trajectory (t_sec tx ty tz qx qy qz qw)."""
    d = np.loadtxt(path)
    if d.ndim == 1:
        d = d[None, :]
    t = d[:, 0].astype(np.float64)
    if t[0] > 1e12:
        t = t * 1e-9
    _, idx = np.unique(t, return_index=True)
    d, t = d[idx], t[idx]
    p = d[:, 1:4]
    q = d[:, 4:8]
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return t, p, Rot.from_quat(q)


def enhance_low_light(img, mu=None, thresh=90.0):
    """Noise-safe CLAHE local contrast normalization for low-light frames (avoids gamma CMOS noise)."""
    if mu is None:
        mu = float(img.mean())
    if mu < thresh:
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        return clahe.apply(img), True
    return img, False


def extract_rootsift_one(args):
    idx, img_path, nfeat, contrast, dark_clahe = args
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return idx, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), 128.0
    mu = float(img.mean())
    if dark_clahe:
        thresh = float(dark_clahe) if isinstance(dark_clahe, (int, float)) and not isinstance(dark_clahe, bool) else 90.0
        img, _ = enhance_low_light(img, mu=mu, thresh=thresh)
    sift = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=contrast, edgeThreshold=15)
    kps, desc = sift.detectAndCompute(img, None)
    if desc is None or len(kps) == 0:
        return idx, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), mu
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    # RootSIFT: L1 normalize -> sqrt -> L2 normalize
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-7)
    np.sqrt(desc, out=desc)
    desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-7)
    return idx, pts, desc, mu


def bridge_pair_klt(frame_paths, pts1_existing, K_inv, fx, ransac_px=2.0, min_inliers=12,
                    cam_params=None, cam_model=1):
    """20 Hz chained forward-backward pyramidal KLT optical-flow bridge across dark/shaky gaps."""
    if len(frame_paths) < 2:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    # Cap intermediate chain length at <= 12 steps (stride 2 if very long)
    if len(frame_paths) > 13:
        idxs = np.linspace(0, len(frame_paths) - 1, 12).round().astype(int)
        frame_paths = [frame_paths[j] for j in idxs]

    imgs = []
    for p in frame_paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        im, _ = enhance_low_light(im)
        imgs.append(im)

    # Seed from existing keypoints in frame 0 + Shi-Tomasi corners for starved dark frames
    seeds = []
    if len(pts1_existing) > 0:
        seeds.append(pts1_existing[:350].astype(np.float32))
    if len(pts1_existing) < 250:
        corners = cv2.goodFeaturesToTrack(
            imgs[0], maxCorners=300, qualityLevel=0.005, minDistance=12, blockSize=5
        )
        if corners is not None and len(corners) > 0:
            seeds.append(corners.reshape(-1, 2).astype(np.float32))
    if not seeds:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    p0 = np.vstack(seeds).reshape(-1, 1, 2).astype(np.float32)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )

    # Forward chain: 0 -> ... -> M-1
    cur = p0.copy()
    alive = np.ones(len(p0), dtype=bool)
    h, w = imgs[0].shape[:2]
    for k in range(len(imgs) - 1):
        if int(alive.sum()) < min_inliers:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(imgs[k], imgs[k + 1], cur[alive], None, **lk_params)
        if nxt is None or st is None:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        ok = (
            (st.ravel() == 1)
            & np.all(np.isfinite(nxt.reshape(-1, 2)), axis=1)
            & (nxt[:, 0, 0] >= 2) & (nxt[:, 0, 0] < w - 2)
            & (nxt[:, 0, 1] >= 2) & (nxt[:, 0, 1] < h - 2)
        )
        idx_a = np.nonzero(alive)[0]
        cur[idx_a[ok]] = nxt[ok]
        alive[idx_a[~ok]] = False

    if int(alive.sum()) < min_inliers:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

    p1_fwd = cur[alive].copy()
    p0_orig = p0[alive].copy()

    # Backward chain: M-1 -> ... -> 0 for strict forward-backward consistency (< 1.5 px)
    bcur = p1_fwd.copy()
    balive = np.ones(len(p1_fwd), dtype=bool)
    for k in range(len(imgs) - 1, 0, -1):
        if int(balive.sum()) < min_inliers:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        prv, st, _ = cv2.calcOpticalFlowPyrLK(imgs[k], imgs[k - 1], bcur[balive], None, **lk_params)
        if prv is None or st is None:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        ok = (st.ravel() == 1) & np.all(np.isfinite(prv.reshape(-1, 2)), axis=1)
        idx_b = np.nonzero(balive)[0]
        bcur[idx_b[ok]] = prv[ok]
        balive[idx_b[~ok]] = False

    fb_err = np.linalg.norm(bcur.reshape(-1, 2) - p0_orig.reshape(-1, 2), axis=1)
    good = balive & (fb_err < 1.0)
    if int(good.sum()) < min_inliers:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

    q1 = p0_orig[good].reshape(-1, 2)
    q2 = p1_fwd[good].reshape(-1, 2)

    # Geometric Essential Matrix USAC/RANSAC verification
    if cam_params is not None:
        _unp = eval_local.unproject_radtan if cam_model == 2 else eval_local.unproject_rttp
        r1 = _unp(q1.astype(np.float64), cam_params)
        r2 = _unp(q2.astype(np.float64), cam_params)
        z_ok = (r1[:, 2] > 0.15) & (r2[:, 2] > 0.15)
        if int(z_ok.sum()) < min_inliers:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        q1, q2, r1, r2 = q1[z_ok], q2[z_ok], r1[z_ok], r2[z_ok]
        x1 = (r1[:, :2] / r1[:, 2:3]).astype(np.float64)
        x2 = (r2[:, :2] / r2[:, 2:3]).astype(np.float64)
        try:
            E, mask = cv2.findEssentialMat(
                x1, x2, focal=1.0, pp=(0.0, 0.0),
                method=cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC,
                prob=0.999, threshold=3.0 * ransac_px / fx,
            )
        except cv2.error:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        inl = _spherical_epipolar_inliers(E, r1, r2, fx, ransac_px)
        if inl is None or int(inl.sum()) < min_inliers:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        return q1[inl].astype(np.float32), q2[inl].astype(np.float32)

    x1 = (np.c_[q1, np.ones(len(q1))] @ K_inv.T)[:, :2].astype(np.float64)
    x2 = (np.c_[q2, np.ones(len(q2))] @ K_inv.T)[:, :2].astype(np.float64)
    try:
        _, mask = cv2.findEssentialMat(
            x1, x2, focal=1.0, pp=(0.0, 0.0),
            method=cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC,
            prob=0.999, threshold=ransac_px / fx,
        )
    except cv2.error:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    if mask is None:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < min_inliers:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return q1[inl].astype(np.float32), q2[inl].astype(np.float32)


def _mutual_ratio_pairs(d1, d2, ratio, max_dist):
    """Exact mutual-best + max_dist + Lowe ratio descriptor matcher (uses C++ BLAS when available)."""
    if _FASTMATCH is not None and d1.shape[1] == 128 and d2.shape[1] == 128:
        a1 = np.ascontiguousarray(d1, dtype=np.float32)
        a2 = np.ascontiguousarray(d2, dtype=np.float32)
        out = np.empty((len(a1), 2), dtype=np.int32)
        cnt = _FASTMATCH.match_rootsift_mutual(
            a1.ctypes.data, len(a1), a2.ctypes.data, len(a2),
            float(ratio), float(max_dist), out.ctypes.data,
        )
        return out[:cnt, 0], out[:cnt, 1]
    sim = d1 @ d2.T
    if sim.shape[1] < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    row_idx = np.arange(len(d1))
    best_j = np.argmax(sim, axis=1)
    best_s = sim[row_idx, best_j]
    min_sim = 1.0 - 0.5 * (max_dist * max_dist)
    cand = best_s > min_sim
    if not np.any(cand):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    best_i_for_j = np.argmax(sim, axis=0)
    cand &= (best_i_for_j[best_j] == row_idx)
    ci = row_idx[cand]
    if len(ci) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    cj = best_j[ci]
    bs = best_s[ci]
    sub = sim[ci].copy()
    sub[np.arange(len(ci)), cj] = -2.0
    sec_s = np.max(sub, axis=1)
    d_best = np.sqrt(np.maximum(2.0 - 2.0 * bs, 0.0))
    d_sec = np.sqrt(np.maximum(2.0 - 2.0 * sec_s, 0.0))
    ok = d_best < ratio * np.maximum(d_sec, 1e-6)
    return ci[ok].astype(np.int32), cj[ok].astype(np.int32)


def match_pair_rootsift(pts1, d1, K1_inv, pts2, d2, K2_inv, ratio=0.80, max_dist=0.72,
                        ransac_px=2.0, min_inliers=15, is_loop=False, r1=None, r2=None):
    """Mutual-best + Lowe ratio RootSIFT matching + Essential Matrix USAC/RANSAC verification."""
    if len(d1) < min_inliers or len(d2) < min_inliers:
        return np.empty((0, 2), dtype=np.int32)
    ii, jj = _mutual_ratio_pairs(d1, d2, ratio, max_dist)
    if len(ii) < min_inliers:
        return np.empty((0, 2), dtype=np.int32)

    fx = 1.0 / K1_inv[0, 0]
    px_lim = ransac_px if not is_loop else 1.5
    if r1 is not None and r2 is not None:
        # Wide-angle fisheye path: estimate E via USAC_MAGSAC with generous tangent gate,
        # then score ALL putative matches with exact spherical angular epipolar distance.
        u1 = r1[ii]
        u2 = r2[jj]
        z_ok = (u1[:, 2] > 0.15) & (u2[:, 2] > 0.15)
        if int(z_ok.sum()) < min_inliers:
            return np.empty((0, 2), dtype=np.int32)
        x1 = (u1[z_ok, :2] / u1[z_ok, 2:3]).astype(np.float64)
        x2 = (u2[z_ok, :2] / u2[z_ok, 2:3]).astype(np.float64)
        try:
            E, _ = cv2.findEssentialMat(
                x1, x2, focal=1.0, pp=(0.0, 0.0),
                method=cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC,
                prob=0.999, threshold=3.0 * px_lim / fx,
            )
        except cv2.error:
            return np.empty((0, 2), dtype=np.int32)
        inl = _spherical_epipolar_inliers(E, u1, u2, fx, px_lim)
        if inl is None or int(inl.sum()) < min_inliers:
            return np.empty((0, 2), dtype=np.int32)
        return np.column_stack([ii[inl], jj[inl]]).astype(np.int32)

    # Normalized bearing coords (pinhole)
    x1 = (np.c_[pts1[ii], np.ones(len(ii))] @ K1_inv.T)[:, :2].astype(np.float64)
    x2 = (np.c_[pts2[jj], np.ones(len(jj))] @ K2_inv.T)[:, :2].astype(np.float64)
    thresh = px_lim / fx
    try:
        E, mask = cv2.findEssentialMat(
            x1, x2, focal=1.0, pp=(0.0, 0.0),
            method=cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC,
            prob=0.999, threshold=thresh,
        )
    except cv2.error:
        return np.empty((0, 2), dtype=np.int32)
    if mask is None:
        return np.empty((0, 2), dtype=np.int32)
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < min_inliers:
        return np.empty((0, 2), dtype=np.int32)
    return np.column_stack([ii[inl], jj[inl]]).astype(np.int32)


def match_stereo_pair(pts0, d0, K0_inv, pts1, d1, K1_inv, E01, fx,
                      sampson_px=4.0, ratio=0.82, max_dist=0.75, r0=None, r1=None):
    """Loose-epipolar stereo matching (allows up to ~0.8 deg glasses flex without rejecting far points)."""
    if len(d0) < 10 or len(d1) < 10:
        return np.empty((0, 2), dtype=np.int32)
    ii, jj = _mutual_ratio_pairs(d0, d1, ratio, max_dist)
    if len(ii) < 4:
        return np.empty((0, 2), dtype=np.int32)
    if r0 is not None and r1 is not None:
        u0 = r0[ii]
        u1 = r1[jj]
        Er1 = u1 @ E01.T
        Etr0 = u0 @ E01
        num = np.abs(np.sum(u0 * Er1, axis=1))
        ang0 = num / np.maximum(np.linalg.norm(Er1, axis=1), 1e-12)
        ang1 = num / np.maximum(np.linalg.norm(Etr0, axis=1), 1e-12)
        keep = (0.5 * (ang0 + ang1) * fx) < sampson_px
    else:
        x0 = np.c_[pts0[ii], np.ones(len(ii))] @ K0_inv.T
        x1 = np.c_[pts1[jj], np.ones(len(jj))] @ K1_inv.T
        Ex1 = x1 @ E01.T
        Etx0 = x0 @ E01
        num = np.sum(x0 * Ex1, axis=1)
        den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx0[:, 0] ** 2 + Etx0[:, 1] ** 2
        samp = np.abs(num) / np.sqrt(np.maximum(den, 1e-12)) * fx
        keep = samp < sampson_px
    if int(keep.sum()) < 4:
        return np.empty((0, 2), dtype=np.int32)
    return np.column_stack([ii[keep], jj[keep]]).astype(np.int32)


def triangulate_track_ls(R_wc, t_wc, rays_c):
    """Multi-view least-squares ray intersection for a single track."""
    origins = t_wc
    dirs = np.einsum("nij,nj->ni", R_wc, rays_c)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    # A = sum (I - d d^T), b = sum (I - d d^T) o
    M = len(dirs)
    A = M * np.eye(3) - dirs.T @ dirs
    dot_do = np.sum(dirs * origins, axis=1)
    b = origins.sum(axis=0) - dirs.T @ dot_do
    try:
        # Check conditioning (parallax)
        evals = np.linalg.eigvalsh(A)
        if evals[0] < 1e-5 * max(evals[2], 1e-9):
            return None
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def build_packet(seq_dir, vio_tum, out_packet, *, kf_step=0.5, max_kfs=5000,
                 nfeat=1200, contrast=0.008, threads=8, cache_dir=None,
                 lags=(1, 2, 4, 8, 16, 32, 64), min_obs=3, max_reproj=8.0,
                 loop_radius=25.0, loop_min_dt=25.0,
                 rot_kf_deg=15.0, lucky_window=2, klt_bridge_thresh=10,
                 save_cache=True, use_mp=True, sd_dir=None, enable_vlad_pgo=True,
                 enable_covis=False, hybrid_neural=False, neural_device="auto",
                 fisheye_max_kfs_per_track=18, fisheye_obs_budget=480,
                 return_slam_sift=False):
    t_start = time.time()
    seq_dir = Path(seq_dir)
    seq = seq_dir.name
    cv2.setNumThreads(1)

    # 1. Load factory calibrations (COLD-START ONLY: zero training-pGT files!)
    #    Supports both cropped ASL pinhole (seq_dir/calib_cam*.yaml) and native 150-deg Aria fisheye (sd_dir/calibration.json).
    sd_path = Path(sd_dir) if sd_dir is not None else None
    if sd_path is None and (seq_dir / "calibration.json").is_file() and not (seq_dir / "calib_cam0.yaml").is_file():
        sd_path = seq_dir

    cam_model = 0  # 0=PINHOLE, 1=RAD_TAN_THIN_PRISM_FISHEYE, 2=PINHOLE_RADTAN
    cam_dist = np.zeros((2, 12), dtype=np.float64)
    cam_params_full = [None, None]
    K = np.zeros((2, 4), dtype=np.float64)
    K_inv = []
    T_bc = []

    if sd_path is not None:
        cal = json.loads((sd_path / "calibration.json").read_text())
        for c in (0, 1):
            cc = cal[f"cam{c}"]
            params = np.array(cc["params"], dtype=np.float64)
            cam_params_full[c] = params
            fx, fy, cx, cy = params[:4]
            K[c] = [fx, fy, cx, cy]
            if cc.get("model", "") == "RAD_TAN_THIN_PRISM_FISHEYE":
                cam_model = 1
                cam_dist[c] = params[4:16]
            elif cc.get("model", "") == "PINHOLE_RADTAN":
                cam_model = 2
                cam_dist[c] = params[4:16]
            Km = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            K_inv.append(np.linalg.inv(Km))
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rot.from_quat(cc["T_b_s"]["qvec"]).as_matrix()
            T[:3, 3] = np.array(cc["T_b_s"]["tvec"], dtype=np.float64)
            T_bc.append(T)
    else:
        for c in (0, 1):
            y = yaml.safe_load(open(seq_dir / f"calib_cam{c}.yaml"))
            fx, fy, cx, cy = y["calibration"][:4]
            K[c] = [fx, fy, cx, cy]
            Km = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            K_inv.append(np.linalg.inv(Km))
            T_bc.append(np.array(y["Tic"], dtype=np.float64))

    T_01 = np.linalg.inv(T_bc[0]) @ T_bc[1]
    t01 = T_01[:3, 3]
    tx = np.array([[0, -t01[2], t01[1]], [t01[2], 0, -t01[0]], [-t01[1], t01[0], 0]], dtype=np.float64)
    E01 = tx @ T_01[:3, :3]

    # 2. Load timestamps and VIO trajectory
    stamps = {}
    if sd_path is not None:
        for c in (0, 1):
            rows = np.loadtxt(sd_path / f"cam{c}" / "data.csv", delimiter=",", dtype=str)
            stamps[c] = (rows[:, 0].astype(np.float64) * 1e-9, rows[:, 1])
        base_cam0 = sd_path / "cam0" / "data"
        base_cam1 = sd_path / "cam1" / "data"
    else:
        for c in (0, 1):
            rows = np.loadtxt(seq_dir / f"camstamp_cam{c}.txt", dtype=str)
            stamps[c] = (rows[:, 0].astype(np.float64), rows[:, 1])
        base_cam0 = seq_dir / seq / "aria" / "cam0" / "data"
        base_cam1 = seq_dir / seq / "aria" / "cam1" / "data"

    t_vio, p_vio, r_vio = load_tum_sec(vio_tum)
    # Match cam0 frames that lie within VIO span and have a matching cam1 frame (<5ms)
    t0_all, fn0_all = stamps[0]
    t1_all, fn1_all = stamps[1]
    idx1 = np.searchsorted(t1_all, t0_all)
    idx1 = np.clip(idx1, 0, len(t1_all) - 1)
    # Pick closer of idx1 and idx1-1
    prev1 = np.clip(idx1 - 1, 0, len(t1_all) - 1)
    use_prev = np.abs(t1_all[prev1] - t0_all) < np.abs(t1_all[idx1] - t0_all)
    idx1 = np.where(use_prev, prev1, idx1)
    avail0 = set(os.listdir(base_cam0)) if base_cam0.is_dir() else set()
    avail1 = set(os.listdir(base_cam1)) if base_cam1.is_dir() else set()
    has_img = np.fromiter(
        ((f0 in avail0) and (f1 in avail1) for f0, f1 in zip(fn0_all, fn1_all[idx1])),
        dtype=bool,
        count=len(fn0_all),
    )
    valid_frames = (
        (t0_all >= t_vio[0] + 1e-6)
        & (t0_all <= t_vio[-1] - 1e-6)
        & (np.abs(t1_all[idx1] - t0_all) < 0.005)
        & has_img
    )
    v_idx = np.nonzero(valid_frames)[0]
    if len(v_idx) < 20:
        raise RuntimeError(f"[{seq}] Too few valid stereo image frames ({len(v_idx)}) in {base_cam0}")
    duration = float(t0_all[v_idx[-1]] - t0_all[v_idx[0]])

    # Load rectified IMU early for rotation-adaptive + gyro-gated lucky-frame selection & blur weights
    imu_raw = load_rectified_imu_sd(sd_path) if sd_path is not None else load_rectified_imu(seq_dir)
    imu_t_all = imu_raw[:, 0]
    imu_w_norm = np.linalg.norm(imu_raw[:, 1:4], axis=1)
    # Smooth |omega| over ~30 ms exposure window (box filter of 31 samples at 1 kHz)
    if len(imu_w_norm) > 31:
        kern = np.ones(31, dtype=np.float64) / 31.0
        imu_w_smooth = np.convolve(imu_w_norm, kern, mode="same")
    else:
        imu_w_smooth = imu_w_norm
    frame_w = np.interp(t0_all[v_idx], imu_t_all, imu_w_smooth)

    # Rotation-adaptive nominal keyframe selection with STRICT dt_max cap:
    # Guarantees dense sharp frames on head turns on short/medium walks while NEVER
    # stretching straightaway dt_max into >0.8s track-breaking gaps on marathon walks.
    rot_rad = np.deg2rad(rot_kf_deg)
    dt_min = 0.20
    dt_max = max(kf_step, duration / float(max(max_kfs - 40, 100)))
    for rot_mult in (1.0, 1.35, 1.8, 2.5, 3.5, 5.0, 1e6):
        rot_eff = rot_rad * rot_mult
        dt_min_eff = dt_min * min(np.sqrt(rot_mult), 2.0)
        nom = [0]
        acc_rot = 0.0
        for pos in range(1, len(v_idx)):
            dt_f = t0_all[v_idx[pos]] - t0_all[v_idx[pos - 1]]
            acc_rot += 0.5 * (frame_w[pos - 1] + frame_w[pos]) * dt_f
            dt_since = t0_all[v_idx[pos]] - t0_all[v_idx[nom[-1]]]
            if dt_since >= dt_max - 0.005 or (acc_rot >= rot_eff and dt_since >= dt_min_eff):
                nom.append(pos)
                acc_rot = 0.0
        if nom[-1] != len(v_idx) - 1:
            nom.append(len(v_idx) - 1)
        if len(nom) <= max_kfs or rot_mult >= 1e5:
            break

    # Check if 10 Hz hardware-synced cam2 (camera-rgb) is available -> prefer RGB-synced KFs (100% RGB coverage!)
    rgb_synced_pos = None
    if sd_path is not None and (sd_path / "cam2" / "data.csv").is_file():
        try:
            r2 = np.loadtxt(sd_path / "cam2" / "data.csv", delimiter=",", dtype=str)
            if r2.ndim == 2 and len(r2) > 10:
                t2_all = r2[:, 0].astype(np.float64) * 1e-9
                tv = t0_all[v_idx]
                j2 = np.clip(np.searchsorted(t2_all, tv), 0, len(t2_all) - 1)
                j2 = np.where((j2 > 0) & (np.abs(t2_all[j2 - 1] - tv) < np.abs(t2_all[j2] - tv)), j2 - 1, j2)
                rgb_synced_pos = (np.abs(t2_all[j2] - tv) <= 0.004)
                if int(rgb_synced_pos.sum()) < 20:
                    rgb_synced_pos = None
        except Exception:
            rgb_synced_pos = None

    # Gyro-gated "lucky-frame" refinement (+-lucky_window frames in 20 Hz stream)
    # Picks sharpest / lowest-shake frame around each nominal trigger to defeat motion blur.
    # When 10 Hz cam2 (camera-rgb) is present, restricts candidate pool to RGB-synced frames so ~100% of KFs have RGB!
    if lucky_window > 0 and len(nom) > 2:
        cand_positions = set()
        for k in range(1, len(nom) - 1):
            c0 = nom[k]
            lo = max(nom[k - 1] + 2, c0 - lucky_window)
            hi = min(nom[k + 1] - 2, c0 + lucky_window)
            for p in range(lo, hi + 1):
                if rgb_synced_pos is None or rgb_synced_pos[p]:
                    cand_positions.add(p)
            if rgb_synced_pos is not None and not any(rgb_synced_pos[p] for p in range(lo, hi + 1)):
                for p in range(lo, hi + 1):
                    cand_positions.add(p)

        def score_lap(pos):
            im = cv2.imread(str(base_cam0 / fn0_all[v_idx[pos]]), cv2.IMREAD_GRAYSCALE)
            if im is None:
                return pos, 0.0
            lap = float(cv2.Laplacian(im, cv2.CV_64F).var())
            w_p = float(frame_w[pos])
            return pos, np.sqrt(max(lap, 1.0)) / (1.0 + (w_p / 0.40) ** 2)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            lap_scores = dict(pool.map(score_lap, sorted(cand_positions)))

        first_p = nom[0]
        if rgb_synced_pos is not None and not rgb_synced_pos[first_p] and first_p + 1 < len(v_idx) and rgb_synced_pos[first_p + 1]:
            first_p = first_p + 1
        refined = [first_p]
        n_shifted = 0
        for k in range(1, len(nom) - 1):
            c0 = nom[k]
            lo = max(refined[-1] + 2, c0 - lucky_window)
            hi = min(nom[k + 1] - 2, c0 + lucky_window)
            if hi < lo:
                refined.append(c0)
                continue
            pool_p = [p for p in range(lo, hi + 1) if (rgb_synced_pos is None or rgb_synced_pos[p])]
            if not pool_p:
                pool_p = list(range(lo, hi + 1))
            best_p = max(pool_p, key=lambda p: lap_scores.get(p, -1.0))
            if best_p != c0:
                n_shifted += 1
            refined.append(best_p)
        last_p = nom[-1]
        if rgb_synced_pos is not None and not rgb_synced_pos[last_p] and last_p - 1 > refined[-1] and rgb_synced_pos[last_p - 1]:
            last_p = last_p - 1
        refined.append(last_p)
        w_before = float(np.median(frame_w[nom]))
        w_after = float(np.median(frame_w[refined]))
        sel_pos = np.array(refined, dtype=np.int64)
        rgb_str = f", rgb_synced={int(rgb_synced_pos[sel_pos].sum())}/{len(sel_pos)}" if rgb_synced_pos is not None else ""
        print(
            f"[{seq}] Lucky-frame KFs: {len(sel_pos)} (shifted {n_shifted}, "
            f"med |w| {w_before:.2f}->{w_after:.2f} rad/s, dt_med={np.median(np.diff(t0_all[v_idx[sel_pos]])):.3f}s{rgb_str})",
            flush=True,
        )
    else:
        sel_pos = np.array(nom, dtype=np.int64)

    sel = v_idx[sel_pos]
    N = len(sel)
    kf_t = t0_all[sel]
    kf_fn0 = fn0_all[sel]
    kf_fn1 = fn1_all[idx1[sel]]
    kf_w_rate = frame_w[sel_pos]

    # Interpolate VIO poses & velocities at keyframes
    kf_p = np.column_stack([np.interp(kf_t, t_vio, p_vio[:, k]) for k in range(3)])
    kf_R = Slerp(t_vio, r_vio)(kf_t).as_matrix()
    kf_q_xyzw = Slerp(t_vio, r_vio)(kf_t).as_quat()
    # Store quaternion as [w, x, y, z] for Eigen
    kf_q_wxyz = np.column_stack([kf_q_xyzw[:, 3], kf_q_xyzw[:, 0:3]])
    # Velocities from finite differences of VIO around each keyframe (±0.1 s)
    kf_v = np.zeros((N, 3), dtype=np.float64)
    dt_v = 0.1
    t_lo = np.clip(kf_t - dt_v, t_vio[0], t_vio[-1])
    t_hi = np.clip(kf_t + dt_v, t_vio[0], t_vio[-1])
    for k in range(3):
        p_lo = np.interp(t_lo, t_vio, p_vio[:, k])
        p_hi = np.interp(t_hi, t_vio, p_vio[:, k])
        kf_v[:, k] = (p_hi - p_lo) / np.maximum(t_hi - t_lo, 1e-4)

    print(f"[{seq}] Keyframes: {N} (duration={duration:.1f}s, med_dt={np.median(np.diff(kf_t)):.3f}s)", flush=True)

    # 3. Extract or load cached RootSIFT features (with AGC+CLAHE low-light enhancement)
    img_paths = [None] * (2 * N)
    for i in range(N):
        img_paths[2 * i] = base_cam0 / kf_fn0[i]
        img_paths[2 * i + 1] = base_cam1 / kf_fn1[i]

    cdir = Path(cache_dir) if cache_dir else Path(out_packet).parent
    cm_tag = "_fish" if cam_model == 1 else ("_rt" if cam_model == 2 else "")
    feat_cache = cdir / f"{seq}_rsift23{cm_tag}_N{N}_f{nfeat}_c{contrast}.npz"
    if save_cache and feat_cache.is_file():
        z = np.load(feat_cache, allow_pickle=True)
        pts_list = list(z["pts"])
        desc_list = list(z["desc"])
        br_arr = z["br"].astype(np.float64) if "br" in z else np.full(2 * N, 128.0)
        print(f"[{seq}] Loaded cached RootSIFT ({time.time() - t_start:.1f}s)", flush=True)
    else:
        clahe_thr = 50.0 if cam_model == 1 else 90.0
        tasks = []
        for i in range(N):
            tasks.append((2 * i, base_cam0 / kf_fn0[i], nfeat, contrast, clahe_thr))
            tasks.append((2 * i + 1, base_cam1 / kf_fn1[i], nfeat, contrast, clahe_thr))
        pts_list = [None] * (2 * N)
        desc_list = [None] * (2 * N)
        br_arr = np.full(2 * N, 128.0, dtype=np.float64)
        # ThreadPoolExecutor releases the GIL inside OpenCV C++ SIFT & avoids fork copy overhead
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for idx, pts, desc, mu in pool.map(extract_rootsift_one, tasks):
                pts_list[idx] = pts
                desc_list[idx] = desc
                br_arr[idx] = mu
        if save_cache:
            cdir.mkdir(parents=True, exist_ok=True)
            # Save compressed float16 descriptors for small cache footprint
            np.savez(
                feat_cache,
                pts=np.array(pts_list, dtype=object),
                desc=np.array([d.astype(np.float16) for d in desc_list], dtype=object),
                br=br_arr,
            )
        print(
            f"[{seq}] Extracted RootSIFT ({np.mean([len(x) for x in pts_list]):.0f}/img, "
            f"dark<{clahe_thr:.0f}: {int(np.sum(br_arr < clahe_thr))}/{2*N}) in {time.time() - t_start:.1f}s",
            flush=True,
        )
    desc_list = [d.astype(np.float32, copy=False) for d in desc_list]

    # Precompute unit 3D bearing rays once per image (filters extreme corners > 78 deg on fisheye)
    rays_list = [None] * (2 * N)
    cos_max_th = float(np.cos(np.deg2rad(78.0)))
    for k_img in range(2 * N):
        c = k_img & 1
        pts_k = pts_list[k_img]
        if len(pts_k) == 0:
            rays_list[k_img] = np.zeros((0, 3), dtype=np.float64)
            continue
        if cam_model == 1:
            r_k = eval_local.unproject_rttp(pts_k.astype(np.float64), cam_params_full[c])
            keep = np.all(np.isfinite(r_k), axis=1) & (r_k[:, 2] >= cos_max_th)
            if not np.all(keep):
                pts_list[k_img] = pts_k[keep]
                desc_list[k_img] = desc_list[k_img][keep]
                r_k = r_k[keep]
            rays_list[k_img] = r_k
        elif cam_model == 2:
            r_k = eval_local.unproject_radtan(pts_k.astype(np.float64), cam_params_full[c])
            keep = np.all(np.isfinite(r_k), axis=1) & (r_k[:, 2] > 0.1)
            if not np.all(keep):
                pts_list[k_img] = pts_k[keep]
                desc_list[k_img] = desc_list[k_img][keep]
                r_k = r_k[keep]
            rays_list[k_img] = r_k
        else:
            r_k = np.c_[pts_k.astype(np.float64), np.ones(len(pts_k))] @ K_inv[c].T
            r_k /= np.maximum(np.linalg.norm(r_k, axis=1, keepdims=True), 1e-12)
            rays_list[k_img] = r_k

    # Blur-aware observation weights per (kf, cam): gently downweight only genuinely rapid head-shake
    # frames (|omega| > 1.3 rad/s) so normal dark walking keeps full visual stiffness.
    obs_w = np.ones((N, 2), dtype=np.float64)
    for i in range(N):
        wi = max(0.0, float(kf_w_rate[i]) - 1.3)
        if wi <= 0.0:
            continue
        for c in (0, 1):
            br = float(br_arr[2 * i + c])
            te_est = 0.002 + 0.010 * float(np.clip((60.0 - br) / 45.0, 0.0, 1.0))
            sig_blur = K[c, 0] * wi * te_est * 0.25
            obs_w[i, c] = float(np.clip(1.0 / (1.0 + sig_blur * sig_blur), 0.50, 1.0))

    # 4. Build matching pair list:
    #    Priority order for E7 consistent union-find:
    #    (a) Short temporal lags (1, 2) + stereo + cross-cam (t, t+1)
    #    (b) Medium/long temporal lags (4..64) + cross-cam (t, t+2)
    #    (c) Spatial loop-closure pairs (all 4 camera combos)
    cam_R = np.zeros((2 * N, 3, 3), dtype=np.float64)
    cam_t = np.zeros((2 * N, 3), dtype=np.float64)
    for i in range(N):
        for c in (0, 1):
            cam_R[2 * i + c] = kf_R[i] @ T_bc[c][:3, :3]
            cam_t[2 * i + c] = kf_p[i] + kf_R[i] @ T_bc[c][:3, 3]

    pairs = []  # (priority, k1, k2, kind)  kind: 0=temporal, 1=stereo, 2=cross, 3=loop
    fov_gate_deg = 80.0 if cam_model == 1 else 65.0
    loop_ang_deg = 65.0 if cam_model == 1 else 50.0
    cos_fov_gate = float(np.cos(np.deg2rad(fov_gate_deg)))
    n_gated = 0
    for lag in lags:
        prio = lag
        if lag < 8:
            for i in range(N - lag):
                pairs.append((prio, 2 * i, 2 * (i + lag), 0))
                pairs.append((prio, 2 * i + 1, 2 * (i + lag) + 1, 0))
        else:
            # Pose/FOV gate long-lag temporal pairs (lag >= 8) to skip futile non-overlapping views
            dp = np.linalg.norm(kf_p[lag:] - kf_p[:-lag], axis=1)
            for i in range(N - lag):
                if dp[i] >= 25.0:
                    n_gated += 2
                    continue
                for c in (0, 1):
                    k1, k2 = 2 * i + c, 2 * (i + lag) + c
                    cos_a = (float(np.einsum("ij,ij->", cam_R[k1], cam_R[k2])) - 1.0) * 0.5
                    if cos_a > cos_fov_gate:
                        pairs.append((prio, k1, k2, 0))
                    else:
                        n_gated += 1
    # Stereo (same timestamp, NO <5m gate!)
    for i in range(N):
        pairs.append((1.5, 2 * i, 2 * i + 1, 1))
    # Cross-camera temporal (cam0 <-> cam1 at +1 and +2)
    for step_x in (1, 2):
        for i in range(N - step_x):
            pairs.append((step_x + 0.5, 2 * i, 2 * (i + step_x) + 1, 2))
            pairs.append((step_x + 0.5, 2 * i + 1, 2 * (i + step_x), 2))

    # Spatial loop-closure candidates (require >= loop_min_dt AND >= 40 m walked so standing still
    # at start/traffic-lights never generates bogus stationary "loops"!)
    cum_dist = np.zeros(N, dtype=np.float64)
    if N > 1:
        cum_dist[1:] = np.cumsum(np.linalg.norm(np.diff(kf_p, axis=0), axis=1))
    min_loop_path = 40.0

    tree = cKDTree(kf_p)

    # Local-map covisibility track extension (v4.0): links head glances (dt = 3..40 s, < 6 m,
    # < 55 deg across all 4 stereo camera combos) into longer multi-view tracks.
    n_covis_pairs = 0
    if enable_covis:
        lag_set = set(lags)
        covis_seen = set()
        cos_covis = float(np.cos(np.deg2rad(55.0)))
        for i in range(4, N, 2):
            near_c = tree.query_ball_point(kf_p[i], 6.0)
            near_c = [
                j for j in near_c
                if j < i - 3 and (i - j) not in lag_set and 3.0 <= (kf_t[i] - kf_t[j]) <= 40.0
            ]
            near_c.sort(key=lambda j: float(np.linalg.norm(kf_p[i] - kf_p[j])))
            picked = []
            for j in near_c:
                if any(abs(kf_t[j] - kf_t[p_]) < 4.0 for p_ in picked):
                    continue
                added_j = False
                for c1 in (0, 1):
                    for c2 in (0, 1):
                        k1_c, k2_c = 2 * j + c1, 2 * i + c2
                        if (k1_c, k2_c) in covis_seen:
                            continue
                        cos_a = (float(np.einsum("ij,ij->", cam_R[k1_c], cam_R[k2_c])) - 1.0) * 0.5
                        if cos_a > cos_covis:
                            covis_seen.add((k1_c, k2_c))
                            pairs.append((80.0, k1_c, k2_c, 0))
                            n_covis_pairs += 1
                            added_j = True
                if added_j:
                    picked.append(j)
                if len(picked) >= 2:
                    break
        if n_covis_pairs > 0:
            print(f"[{seq}] [Covis-v4] Added {n_covis_pairs} local covisibility pairs (3..40s, <6m, <55deg)", flush=True)

    loop_pairs_set = set()
    for i in range(0, N, 2):
        near = tree.query_ball_point(kf_p[i], loop_radius)
        near = [
            j for j in near
            if j < i and (kf_t[i] - kf_t[j]) >= loop_min_dt and (cum_dist[i] - cum_dist[j]) >= min_loop_path
        ]
        near.sort(key=lambda j: float(np.linalg.norm(kf_p[i] - kf_p[j])))
        chosen = []
        for j in near:
            if any(abs(kf_t[j] - kf_t[c_]) < 8.0 for c_ in chosen):
                continue
            chosen.append(j)
            for c1 in (0, 1):
                for c2 in (0, 1):
                    r1 = cam_R[2 * j + c1]
                    r2 = cam_R[2 * i + c2]
                    cos_ang = np.clip((np.trace(r1.T @ r2) - 1.0) * 0.5, -1.0, 1.0)
                    if np.arccos(cos_ang) < np.deg2rad(loop_ang_deg):
                        key = (2 * j + c1, 2 * i + c2)
                        if key not in loop_pairs_set:
                            loop_pairs_set.add(key)
                            pairs.append((1000.0, key[0], key[1], 3))
            if len(chosen) >= 3:
                break

    # Global CPU RootSIFT-VLAD place recognition (catches >25 m drift revisits with zero GPU!)
    n_vlad_cand = 0
    if enable_vlad_pgo:
        vlad_pairs = place_rec_pgo.vlad_retrieve_loop_pairs(
            desc_list, kf_t, existing_loop_set=loop_pairs_set,
            loop_min_dt=loop_min_dt, stride=2, top_k=3,
            cum_dist=cum_dist, min_path_m=min_loop_path,
        )
        for k1_v, k2_v in vlad_pairs:
            loop_pairs_set.add((k1_v, k2_v))
            pairs.append((1000.0, k1_v, k2_v, 3))
        n_vlad_cand = len(vlad_pairs)

    pairs.sort(key=lambda x: x[0])
    n_loop_cand = sum(1 for x in pairs if x[3] == 3)
    print(
        f"[{seq}] Matching {len(pairs)} pairs ({n_loop_cand} loop cands [{n_vlad_cand} VLAD], "
        f"gated {n_gated} non-overlapping lag>=8)...",
        flush=True,
    )
    t_m = time.time()

    global _G_PTS, _G_RAYS, _G_DESC, _G_KINV, _G_E01, _G_FX, _G_CAM_MODEL
    _G_PTS = pts_list
    _G_RAYS = rays_list
    _G_DESC = desc_list
    _G_KINV = K_inv
    _G_E01 = E01
    _G_FX = float(K[0, 0])
    _G_CAM_MODEL = cam_model

    # When native C++ libfastmatch is loaded, ctypes releases the GIL so ThreadPoolExecutor
    # gets full multi-core speed with zero fork/pickle overhead.
    use_fork = (
        (_FASTMATCH is None) and use_mp and threads > 1
        and ("fork" in mp.get_all_start_methods())
    )
    if use_fork:
        try:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=threads, mp_context=ctx) as pool:
                results = list(pool.map(_match_worker, pairs, chunksize=64))
        except Exception as e:
            print(f"[{seq}] fork pool fallback to threads ({e})", flush=True)
            with ThreadPoolExecutor(max_workers=threads) as pool:
                results = list(pool.map(_match_worker, pairs))
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(_match_worker, pairs))

    n_stereo_m = sum(len(m) for _, _, kind, m in results if kind == 1)
    n_cross_m = sum(len(m) for _, _, kind, m in results if kind == 2)
    n_loop_p = sum(1 for _, _, kind, m in results if kind == 3 and len(m) > 0)
    n_loop_m = sum(len(m) for _, _, kind, m in results if kind == 3)
    print(
        f"[{seq}] Matched in {time.time() - t_m:.1f}s | stereo={n_stereo_m}, "
        f"cross={n_cross_m}, loop_pairs={n_loop_p} ({n_loop_m} matches)",
        flush=True,
    )

    # 4.0 Optional Hybrid Neural Augmentation (v4.0: MegaLoc + sparse SuperPoint/LightGlue ONLY on
    #     missed global loops and dark/starved adjacent/stereo pairs; preserves 0.32 px RootSIFT!)
    orig_sift_counts = [len(p) for p in pts_list]
    if hybrid_neural:
        import hybrid_neural as _hn
        extra_loops, extra_odom, _ = _hn.augment_tracks_hybrid_neural(
            img_paths, kf_t, cum_dist, pts_list, rays_list, results,
            K_inv, E01, float(K[0, 0]), cam_model, cam_params_full,
            cam_R=cam_R, cam_t=cam_t,
            loop_min_dt=loop_min_dt, min_loop_path=min_loop_path,
            device=neural_device, threads=threads,
        )
        if extra_odom:
            results = results + extra_odom
        if extra_loops:
            results = results + extra_loops
            n_loop_p += len(extra_loops)
    neural_end_counts = [len(p) for p in pts_list]

    # 4a. Non-Inertial Cabin-Motion Detection + Metric PnP / PCM Max-Clique / GNC SE(3) PGO
    # Detects sustained moving-vehicle cabin traps even when VIO tracks cabin walls (v_vio ~ 0),
    # strips false/cabin loops BEFORE union-find, and pre-aligns long-range loops before triangulation.
    cum_ni, cabin_mask, ni_episodes = place_rec_pgo.detect_non_inertial_episodes(
        kf_t, kf_p, kf_R, imu_raw[:, 0], imu_raw[:, 4:7],
    )
    if ni_episodes:
        ep_str = ", ".join(f"[{a:.0f}..{b:.0f}s, I={imp:.2f}m/s]" for a, b, imp in ni_episodes)
        print(
            f"[{seq}] [NI-CABIN] Detected {len(ni_episodes)} sustained moving-cabin episode(s) "
            f"({int(cabin_mask.sum())}/{N} KFs): {ep_str}",
            flush=True,
        )
    if enable_vlad_pgo and n_loop_p > 0:
        kf_p_pgo, kf_R_pgo, results, pgo_stats = place_rec_pgo.verify_loops_and_prealign_pgo(
            kf_t, kf_p, kf_R, T_bc, rays_list, results, float(K[0, 0]),
            cum_ni_impulse=cum_ni, cabin_mask=cabin_mask,
        )
        if pgo_stats["n_pgo_active"] > 0:
            # Rotate velocities with PGO pose deltas so body-frame velocity R^T v stays invariant!
            dR_pgo = np.einsum("nij,nkj->nik", kf_R_pgo, kf_R)
            kf_v = np.einsum("nij,nj->ni", dR_pgo, kf_v)
            kf_p = kf_p_pgo
            kf_R = kf_R_pgo
            tp_mask = pgo_stats.get("teleport_cabin_mask")
            if tp_mask is not None and np.any(tp_mask):
                cabin_mask = cabin_mask | tp_mask
                # Re-initialize velocity from PGO displacement inside stretched teleport cabin!
                for idx_c in np.nonzero(tp_mask)[0]:
                    i0 = max(0, int(idx_c) - 1)
                    i1 = min(N - 1, int(idx_c) + 1)
                    dt_c = float(kf_t[i1] - kf_t[i0])
                    if dt_c > 0.05:
                        kf_v[idx_c] = (kf_p[i1] - kf_p[i0]) / dt_c
                print(
                    f"[{seq}] [TP-CABIN] Activated closed-loop cabin attenuation on {int(tp_mask.sum())}/{N} KFs "
                    f"(total cabin KFs: {int(cabin_mask.sum())})",
                    flush=True,
                )
            kf_q_xyzw = Rot.from_matrix(kf_R).as_quat()
            kf_q_wxyz = np.column_stack([kf_q_xyzw[:, 3], kf_q_xyzw[:, 0:3]])
            for i in range(N):
                for c in (0, 1):
                    cam_R[2 * i + c] = kf_R[i] @ T_bc[c][:3, :3]
                    cam_t[2 * i + c] = kf_p[i] + kf_R[i] @ T_bc[c][:3, 3]

    # 4b. 20 Hz Chained Forward-Backward KLT Gap-Bridging for starved adjacent keyframe pairs
    # (dark corridors, tunnels, fast head turns, moving-platform transitions)
    if klt_bridge_thresh > 0:
        adj_counts = {}
        for k1, k2, kind, m in results:
            if kind == 0 and (k2 - k1) == 2:
                adj_counts[(k1, k2)] = len(m)
        klt_jobs = []
        for i in range(N - 1):
            for c in (0, 1):
                k1, k2 = 2 * i + c, 2 * (i + 1) + c
                if adj_counts.get((k1, k2), 0) < klt_bridge_thresh:
                    p_lo, p_hi = int(sel_pos[i]), int(sel_pos[i + 1])
                    if p_hi > p_lo:
                        if c == 0:
                            fpaths = [base_cam0 / fn0_all[v_idx[p]] for p in range(p_lo, p_hi + 1)]
                        else:
                            fpaths = [base_cam1 / fn1_all[idx1[v_idx[p]]] for p in range(p_lo, p_hi + 1)]
                        klt_jobs.append((k1, k2, c, fpaths))

        if klt_jobs:
            t_klt = time.time()
            def run_klt(job):
                k1, k2, c, fpaths = job
                q1, q2 = bridge_pair_klt(
                    fpaths, pts_list[k1], K_inv[c], K[c, 0], ransac_px=1.5,
                    cam_params=cam_params_full[c] if cam_model in (1, 2) else None,
                    cam_model=cam_model,
                )
                return k1, k2, q1, q2

            with ThreadPoolExecutor(max_workers=threads) as pool:
                klt_out = list(pool.map(run_klt, klt_jobs))

            # Snap KLT points to existing keypoints (within 2.5 px) or append new keypoints
            klt_results = []
            n_klt_pairs = 0
            n_klt_matches = 0
            for k1, k2, q1, q2 in klt_out:
                if len(q1) == 0:
                    continue
                n_klt_pairs += 1
                n_klt_matches += len(q1)
                def snap_or_add(k_img, q_pts):
                    ex = pts_list[k_img]
                    f_ids = np.empty(len(q_pts), dtype=np.int32)
                    to_add = []
                    if len(ex) > 0:
                        tr = cKDTree(ex)
                        dd, ii = tr.query(q_pts, distance_upper_bound=1.2)
                    else:
                        dd = np.full(len(q_pts), np.inf)
                        ii = np.zeros(len(q_pts), dtype=np.int64)
                    next_id = len(ex)
                    for r_i in range(len(q_pts)):
                        if dd[r_i] < 1.2:
                            f_ids[r_i] = int(ii[r_i])
                        else:
                            f_ids[r_i] = next_id
                            next_id += 1
                            to_add.append(q_pts[r_i])
                    if to_add:
                        add_arr = np.asarray(to_add, dtype=np.float32)
                        pts_list[k_img] = np.vstack([ex, add_arr]) if len(ex) else add_arr
                        c_k = k_img & 1
                        if cam_model == 1:
                            r_add = eval_local.unproject_rttp(add_arr.astype(np.float64), cam_params_full[c_k])
                        elif cam_model == 2:
                            r_add = eval_local.unproject_radtan(add_arr.astype(np.float64), cam_params_full[c_k])
                        else:
                            r_add = np.c_[add_arr.astype(np.float64), np.ones(len(add_arr))] @ K_inv[c_k].T
                            r_add /= np.maximum(np.linalg.norm(r_add, axis=1, keepdims=True), 1e-12)
                        rays_list[k_img] = np.vstack([rays_list[k_img], r_add]) if len(rays_list[k_img]) else r_add
                    return f_ids

                f1 = snap_or_add(k1, q1)
                f2 = snap_or_add(k2, q2)
                klt_results.append((k1, k2, 0, np.column_stack([f1, f2]).astype(np.int32)))

            # APPEND KLT bridges after RootSIFT so crisp RootSIFT tracks always win E7 union-find
            # and KLT only bridges genuine blackout gaps without hijacking existing tracks.
            results = results + klt_results
            print(
                f"[{seq}] 20Hz KLT bridged {n_klt_pairs}/{len(klt_jobs)} starved adj pairs "
                f"({n_klt_matches} verified matches) in {time.time() - t_klt:.1f}s",
                flush=True,
            )

    # 5. Consistent Track Union-Find (FlexVIO E7: never merge two obs from same image)
    parent = {}
    img_sets = {}

    def uf_find(x):
        r = x
        while parent.get(r, r) != r:
            r = parent[r]
        while parent.get(x, x) != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    def uf_union(a, b):
        ra, rb = uf_find(a), uf_find(b)
        if ra == rb:
            return
        ia = img_sets.get(ra, {ra[0]})
        ib = img_sets.get(rb, {rb[0]})
        if ia & ib:
            return
        if len(ia) < len(ib):
            ra, rb = rb, ra
            ia, ib = ib, ia
        parent[rb] = ra
        ia |= ib
        img_sets[ra] = ia
        img_sets.pop(rb, None)

    for k1, k2, kind, m in results:
        if len(m) == 0:
            continue
        # Cap redundant loop matches per revisited pair to keep Schur fill-in compact
        max_lp = 40 if cam_model == 1 else 60
        if kind == 3 and len(m) > max_lp:
            step = max(1, len(m) // max_lp)
            m = m[::step][:max_lp]
        for f1, f2 in m:
            uf_union((k1, int(f1)), (k2, int(f2)))

    groups = {}
    for node in set(parent.keys()) | set(parent.values()):
        groups.setdefault(uf_find(node), []).append(node)

    # 6. Triangulate tracks (keep active tracks >= min_obs, plus recovery candidates)
    active_pts = []
    active_obs = []   # (kf, cam, lm_id, u, v, weight)
    cand_obs = []     # (kf, cam, cand_track_id, u, v) for Pass 3 recovery
    n_stereo_lm = 0
    n_loop_lm = 0
    cand_tid = 0

    for nodes in groups.values():
        if len(nodes) < 2:
            continue
        # Sort by keyframe
        nodes.sort()
        ks = np.array([nd[0] for nd in nodes], dtype=np.int32)
        fs = np.array([nd[1] for nd in nodes], dtype=np.int32)
        kfs = ks >> 1
        cams = ks & 1
        uvs = np.array([pts_list[k][f] for k, f in zip(ks, fs)], dtype=np.float64)
        rays = np.array([rays_list[k][f] for k, f in zip(ks, fs)], dtype=np.float64)

        if len(nodes) < min_obs:
            # Save 2-view tracks (especially stereo/cross) as recovery candidates
            if len(nodes) == 2 and (cams[0] != cams[1] or abs(int(kfs[1]) - int(kfs[0])) >= 2):
                for kf_i, c_i, uv in zip(kfs, cams, uvs):
                    cand_obs.append((int(kf_i), int(c_i), cand_tid, float(uv[0]), float(uv[1])))
                cand_tid += 1
            continue

        R_wc_t = cam_R[ks]
        t_wc_t = cam_t[ks]
        X = triangulate_track_ls(R_wc_t, t_wc_t, rays)
        if X is None or not np.all(np.isfinite(X)):
            # Save for Pass-3 recovery
            for kf_i, c_i, uv in zip(kfs, cams, uvs):
                cand_obs.append((int(kf_i), int(c_i), cand_tid, float(uv[0]), float(uv[1])))
            cand_tid += 1
            continue

        def _proj_err(p_cam_arr):
            if cam_model in (1, 2):
                _pf = eval_local.project_rttp if cam_model == 1 else eval_local.project_radtan
                pu = np.empty(len(p_cam_arr), dtype=np.float64)
                pv = np.empty(len(p_cam_arr), dtype=np.float64)
                for c_u in (0, 1):
                    m_c = cams == c_u
                    if np.any(m_c):
                        pr = _pf(p_cam_arr[m_c], cam_params_full[c_u])
                        pu[m_c] = pr[:, 0]
                        pv[m_c] = pr[:, 1]
                zs_ = p_cam_arr[:, 2]
                r_norm = np.linalg.norm(p_cam_arr, axis=1)
                if cam_model == 1:
                    th = np.arctan2(np.hypot(p_cam_arr[:, 0], p_cam_arr[:, 1]), zs_)
                    valid_geom = (zs_ > 0.08) & (r_norm < 300.0) & (th < 1.48)
                else:
                    valid_geom = (zs_ > 0.15) & (zs_ < 300.0)
                return np.hypot(pu - uvs[:, 0], pv - uvs[:, 1]), valid_geom
            zs_ = p_cam_arr[:, 2]
            pu = K[cams, 0] * (p_cam_arr[:, 0] / np.maximum(zs_, 1e-6)) + K[cams, 2]
            pv = K[cams, 1] * (p_cam_arr[:, 1] / np.maximum(zs_, 1e-6)) + K[cams, 3]
            return np.hypot(pu - uvs[:, 0], pv - uvs[:, 1]), (zs_ > 0.15) & (zs_ < 300.0)

        _cos55 = float(np.cos(np.deg2rad(55.0)))
        def _fov_w(ray_z):
            if cam_model != 1:
                return 1.0
            return float(np.clip(ray_z / _cos55, 0.50, 1.0))

        # Check depth and reprojection residuals
        p_cam = np.einsum("nji,nj->ni", R_wc_t, X[None, :] - t_wc_t)
        err, valid_g = _proj_err(p_cam)

        inlier = valid_g & (err < max_reproj)
        if int(inlier.sum()) < min_obs:
            # Might be a long-span loop track whose VIO drift exceeds max_reproj!
            # Try triangulating from first 6 views; if good, save all views for Pass-3 recovery
            # OR keep if max span is huge (loop!) with looser initial gate (40 px)!
            span_s = float(kf_t[kfs[-1]] - kf_t[kfs[0]])
            if span_s > 25.0:
                # Re-triangulate from the temporally closest cluster (first 5 views)
                sub = np.arange(min(5, len(nodes)))
                X2 = triangulate_track_ls(R_wc_t[sub], t_wc_t[sub], rays[sub])
                if X2 is not None and np.all(np.isfinite(X2)):
                    p_cam2 = np.einsum("nji,nj->ni", R_wc_t, X2[None, :] - t_wc_t)
                    err2, valid_g2 = _proj_err(p_cam2)
                    inl2 = valid_g2 & (err2 < 40.0)
                    if int(inl2.sum()) >= min_obs:
                        lm_id = len(active_pts)
                        active_pts.append(X2)
                        kfs_in2, cams_in2, fs_in2, uvs_in2, rays_in2 = kfs[inl2], cams[inl2], fs[inl2], uvs[inl2], rays[inl2]
                        if cam_model == 1 and fisheye_max_kfs_per_track > 0:
                            u_kfs2 = np.unique(kfs_in2)
                            if len(u_kfs2) > fisheye_max_kfs_per_track:
                                pick2 = np.linspace(0, len(u_kfs2) - 1, fisheye_max_kfs_per_track).round().astype(int)
                                ks2 = set(u_kfs2[pick2].tolist())
                                m2 = np.fromiter((int(k) in ks2 for k in kfs_in2), dtype=bool, count=len(kfs_in2))
                                kfs_in2, cams_in2, fs_in2, uvs_in2, rays_in2 = kfs_in2[m2], cams_in2[m2], fs_in2[m2], uvs_in2[m2], rays_in2[m2]
                        n_loop_lm += 1
                        if len(set(cams_in2)) == 2:
                            n_stereo_lm += 1
                        for kf_i, c_i, f_i, uv, rz_i in zip(kfs_in2, cams_in2, fs_in2, uvs_in2, rays_in2[:, 2]):
                            w_obs = float(obs_w[kf_i, c_i]) * _fov_w(rz_i)
                            k_im = 2 * int(kf_i) + int(c_i)
                            if hybrid_neural and (orig_sift_counts[k_im] <= int(f_i) < neural_end_counts[k_im]):
                                w_obs *= 0.45
                            if cabin_mask[kf_i] and float(np.linalg.norm(X2 - kf_p[kf_i])) < 8.0:
                                w_obs *= 0.005
                            elif cabin_mask[kf_i] and float(np.linalg.norm(X2 - kf_p[kf_i])) < 12.0:
                                w_obs *= 0.03
                            active_obs.append((int(kf_i), int(c_i), lm_id, float(uv[0]), float(uv[1]), w_obs))
                        continue
            # Otherwise save as candidate
            for kf_i, c_i, uv in zip(kfs, cams, uvs):
                cand_obs.append((int(kf_i), int(c_i), cand_tid, float(uv[0]), float(uv[1])))
            cand_tid += 1
            continue

        # Re-triangulate cleanly on inliers
        if int(inlier.sum()) < len(nodes):
            X_ref = triangulate_track_ls(R_wc_t[inlier], t_wc_t[inlier], rays[inlier])
            if X_ref is not None and np.all(np.isfinite(X_ref)):
                X = X_ref

        lm_id = len(active_pts)
        active_pts.append(X)
        kfs_in = kfs[inlier]
        cams_in = cams[inlier]
        fs_in = fs[inlier]
        uvs_in = uvs[inlier]
        rays_in = rays[inlier]
        # On wide-FOV fisheye, cap unique KFs per track at <= 10 (evenly spaced, preserving
        # endpoints & stereo pairs) so super-long 100-KF tracks don't densify the Schur complement.
        if cam_model == 1 and fisheye_max_kfs_per_track > 0:
            u_kfs = np.unique(kfs_in)
            if len(u_kfs) > fisheye_max_kfs_per_track:
                pick_idx = np.linspace(0, len(u_kfs) - 1, fisheye_max_kfs_per_track).round().astype(int)
                keep_set = set(u_kfs[pick_idx].tolist())
                m_sub = np.fromiter((int(k) in keep_set for k in kfs_in), dtype=bool, count=len(kfs_in))
                kfs_in, cams_in, fs_in, uvs_in, rays_in = kfs_in[m_sub], cams_in[m_sub], fs_in[m_sub], uvs_in[m_sub], rays_in[m_sub]
        if len(set(cams_in)) == 2:
            n_stereo_lm += 1
        if float(kf_t[kfs_in[-1]] - kf_t[kfs_in[0]]) > 25.0:
            n_loop_lm += 1
        for kf_i, c_i, f_i, uv, rz_i in zip(kfs_in, cams_in, fs_in, uvs_in, rays_in[:, 2]):
            w_obs = float(obs_w[kf_i, c_i]) * _fov_w(rz_i)
            k_im = 2 * int(kf_i) + int(c_i)
            if hybrid_neural and (orig_sift_counts[k_im] <= int(f_i) < neural_end_counts[k_im]):
                w_obs *= 0.45
            if cabin_mask[kf_i] and float(np.linalg.norm(X - kf_p[kf_i])) < 8.0:
                w_obs *= 0.005
            elif cabin_mask[kf_i] and float(np.linalg.norm(X - kf_p[kf_i])) < 12.0:
                w_obs *= 0.03
            active_obs.append((int(kf_i), int(c_i), lm_id, float(uv[0]), float(uv[1]), w_obs))

    P = len(active_pts)
    O = len(active_obs)

    # Bound active observation density per keyframe (~320 obs/kf) on wide-FOV fisheye so Schur
    # Cholesky stays fast (~1s/iter), sparse/dark corridors NEVER drop tracks, and visual-to-IMU
    # weight balance stays well-conditioned (~10:1).
    if cam_model == 1 and fisheye_obs_budget > 0 and O > int(fisheye_obs_budget * N) and P > 0:
        lm_obs_map = [[] for _ in range(P)]
        for row in active_obs:
            lm_obs_map[row[2]].append(row)
        scores = np.empty(P, dtype=np.float64)
        for lm_i, rows in enumerate(lm_obs_map):
            kfs_i = [r[0] for r in rows]
            cams_i = {r[1] for r in rows}
            kf_lo, kf_hi = min(kfs_i), max(kfs_i)
            span_i = float(kf_t[kf_hi] - kf_t[kf_lo])
            path_i = float(cum_dist[kf_hi] - cum_dist[kf_lo])
            is_st = 1.0 if len(cams_i) == 2 else 0.0
            is_lp = 1.0 if (span_i > 25.0 and path_i >= min_loop_path) else 0.0
            mean_w = sum(r[5] for r in rows) / max(len(rows), 1)
            scores[lm_i] = mean_w * (len(rows) + 4.0 * is_st + 8.0 * is_lp + min(span_i, 20.0) * 0.2)
        order = np.argsort(-scores)
        kf_cnt = np.zeros(N, dtype=np.int32)
        new_pts = []
        new_obs = []
        kept_obs = 0
        for lm_i in order:
            rows = lm_obs_map[lm_i]
            kfs_r = [r[0] for r in rows]
            min_c = min(kf_cnt[k] for k in kfs_r)
            avg_c = sum(kf_cnt[k] for k in kfs_r) / len(kfs_r)
            if min_c < int(0.42 * fisheye_obs_budget) or avg_c < float(0.88 * fisheye_obs_budget):
                nid = len(new_pts)
                new_pts.append(active_pts[lm_i])
                for r in rows:
                    new_obs.append((r[0], r[1], nid, r[3], r[4], r[5]))
                    kf_cnt[r[0]] += 1
                kept_obs += len(rows)
            elif len(cand_obs) < 250000:
                for r in rows:
                    cand_obs.append((r[0], r[1], cand_tid, r[3], r[4]))
                cand_tid += 1
        print(
            f"[{seq}] Fisheye per-KF Schur budget: kept {len(new_pts)}/{P} landmarks ({kept_obs}/{O} obs, "
            f"{kept_obs / max(N, 1):.1f}/kf, min_kf={int(kf_cnt.min())})",
            flush=True,
        )
        active_pts = new_pts
        active_obs = new_obs
        P = len(active_pts)
        O = len(active_obs)

    C_obs = len(cand_obs)
    print(
        f"[{seq}] Active landmarks: {P} ({n_stereo_lm} stereo/cross, {n_loop_lm} >25s loop), "
        f"obs: {O} ({O / max(N, 1):.1f}/kf), recovery cands: {C_obs}",
        flush=True,
    )

    # 7. Slice rectified IMU samples covering [kf_t[0] - 0.15, kf_t[-1] + 0.15]
    imu_mask = (imu_raw[:, 0] >= kf_t[0] - 0.15) & (imu_raw[:, 0] <= kf_t[-1] + 0.15)
    imu_sub = np.ascontiguousarray(imu_raw[imu_mask, :7], dtype=np.float64)
    I_cnt = len(imu_sub)

    # 8. Write binary packet for C++ solver
    out_packet = Path(out_packet)
    out_packet.parent.mkdir(parents=True, exist_ok=True)
    with open(out_packet, "wb") as f:
        # Magic + header: N, P, O, I, C_obs
        f.write(b"FVBA0002" if cam_model != 0 else b"FVBA0001")
        f.write(struct.pack("<5q", N, P, O, I_cnt, C_obs))
        # K (2x4 float64)
        f.write(np.ascontiguousarray(K, dtype=np.float64).tobytes())
        # Factory T_bc[0], T_bc[1] (each 4x4 float64 row-major)
        f.write(np.ascontiguousarray(T_bc[0], dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(T_bc[1], dtype=np.float64).tobytes())
        if cam_model != 0:
            f.write(struct.pack("<q", cam_model))
            f.write(np.ascontiguousarray(cam_dist, dtype=np.float64).tobytes())
        # Keyframe times (N float64), q_wxyz (Nx4), p (Nx3), v (Nx3)
        f.write(np.ascontiguousarray(kf_t, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_q_wxyz, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_p, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(kf_v, dtype=np.float64).tobytes())
        # Landmarks (Px3 float64)
        pts_arr = np.ascontiguousarray(active_pts, dtype=np.float64) if P else np.zeros((0, 3), np.float64)
        f.write(pts_arr.tobytes())
        # Active obs: (O x 6 float64: kf, cam, lm_id, u, v, weight)
        obs_arr = np.ascontiguousarray(active_obs, dtype=np.float64) if O else np.zeros((0, 6), np.float64)
        f.write(obs_arr.tobytes())
        # Recovery candidate obs: (C_obs x 5 float64: kf, cam, cand_tid, u, v)
        cand_arr = np.ascontiguousarray(cand_obs, dtype=np.float64) if C_obs else np.zeros((0, 5), np.float64)
        f.write(cand_arr.tobytes())
        # IMU: (I x 7 float64: t, gx, gy, gz, ax, ay, az)
        f.write(imu_sub.tobytes())

    # Save optional cabin_mask sidecar for Moving-Platform accel decoupling in flex_viba (v4.6-MP)
    cabin_path = Path(str(out_packet) + ".cabin.bin")
    if np.any(cabin_mask):
        cabin_path.write_bytes(np.ascontiguousarray(cabin_mask, dtype=np.uint8).tobytes())
        print(f"[{seq}] Wrote cabin mask sidecar {cabin_path} ({int(cabin_mask.sum())}/{N} cabin KFs)", flush=True)
    elif cabin_path.is_file():
        cabin_path.unlink()

    # Also save ALL cam0 frame timestamps (for dense 20 Hz export covering 100% of frames)
    np.savez(
        str(out_packet) + ".meta.npz",
        frame_t=t0_all,
        kf_t=kf_t,
        vio_t=t_vio,
        vio_p=p_vio,
        vio_q_xyzw=r_vio.as_quat(),
    )
    print(f"[{seq}] Wrote packet {out_packet} ({out_packet.stat().st_size / 1e6:.1f} MB) in {time.time() - t_start:.1f}s", flush=True)
    if return_slam_sift:
        # Return original RootSIFT keypoints, descriptors & unit rays so augment_rgb.py
        # can reuse them in-memory without re-extracting 2*N cam0/cam1 images!
        sift_pts = [pts_list[i][:len(desc_list[i])] for i in range(2 * N)]
        sift_rays = [rays_list[i][:len(desc_list[i])] for i in range(2 * N)]
        return (sift_pts, desc_list, sift_rays)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dir")
    ap.add_argument("vio_tum")
    ap.add_argument("out_packet")
    ap.add_argument("--kf_step", type=float, default=0.5)
    ap.add_argument("--max_kfs", type=int, default=2200)
    ap.add_argument("--nfeat", type=int, default=1200)
    ap.add_argument("--contrast", type=float, default=0.008)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache_dir", default=None)
    args = ap.parse_args()
    build_packet(
        args.seq_dir, args.vio_tum, args.out_packet,
        kf_step=args.kf_step, max_kfs=args.max_kfs,
        nfeat=args.nfeat, contrast=args.contrast,
        threads=args.threads, cache_dir=args.cache_dir,
    )
