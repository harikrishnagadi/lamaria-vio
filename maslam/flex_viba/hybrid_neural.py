#!/usr/bin/env python3
"""Clean-room Hybrid Neural Augmentation for FlexVIO v4.0.

Preserves DoG RootSIFT (0.32 px) as the high-precision metric odometry backbone while using
lightweight neural models ONLY where classical features hit a physical wall:
  1. MegaLoc (CVPR 2025, Apache-2.0) global visual place recognition -> finds 180-deg opposite-
     direction, large-viewpoint, night/low-light, and post-transit global revisits.
  2. SuperPoint + LightGlue (Apache-2.0) run SPARSELY ONLY on:
       (a) MegaLoc global loop candidates + failed classical loop candidates, and
       (b) SNR-gated dark / feature-starved adjacent temporal & stereo pairs (< 35 SIFT matches).
  3. Exact spherical-ray 5-pt Essential RANSAC (or calibrated stereo E01 check) + snap-to-RootSIFT
     (<= 1.5 px) or covariance-weighted append (0.45x weight) so daylight precision is untouched.
  4. All neural loop candidates pass directly into v3.4's PnP + Gravity-Tilt + NI-CABIN +
     Exact PCM Maximum-Clique + GNC-Cauchy SE(3) PGO so hallucinated corridor loops are blocked!
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from lightglue import LightGlue, SuperPoint

import eval_local


def pick_device(req="auto"):
    if req and req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_gray_enhanced(path, clahe_thr=45.0):
    """Load grayscale image with gentle low-light AGC+CLAHE only for genuinely dark frames."""
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None, 128.0
    mu = float(im.mean())
    if mu < clahe_thr:
        im_f = im.astype(np.float32) * min(65.0 / max(mu, 4.0), 3.0)
        im = np.clip(im_f, 0, 255).astype(np.uint8)
        im = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
    return im, mu


def _load_rgb_tensor_np(path, resize_wh=None, clahe_thr=45.0):
    im, _ = _load_gray_enhanced(path, clahe_thr=clahe_thr)
    if im is None:
        if resize_wh is not None:
            return np.zeros((3, resize_wh[1], resize_wh[0]), dtype=np.float32)
        return None
    if resize_wh is not None:
        im = cv2.resize(im, resize_wh, interpolation=cv2.INTER_AREA)
    arr = np.repeat(im[None, :, :], 3, axis=0).astype(np.float32) * (1.0 / 255.0)
    return arr


def _load_gray_tensor_np(path, clahe_thr=45.0):
    im, _ = _load_gray_enhanced(path, clahe_thr=clahe_thr)
    if im is None:
        return None
    return im[None, :, :].astype(np.float32) * (1.0 / 255.0)


def retrieve_megaloc_loops(
    img_paths, kf_t, *, existing_loop_set=None, loop_min_dt=25.0,
    stride=3, top_k=4, min_sim=0.36, min_zscore=2.8, min_sep_s=6.0,
    cum_dist=None, min_path_m=40.0, device=None, batch_size=32, threads=8,
):
    """Retrieve global neural loop candidates via MegaLoc (DINOv2-SALAD) across all 4 stereo combos."""
    t0 = time.time()
    device = device or pick_device()
    N = len(kf_t)
    if N < 40:
        return []

    try:
        model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(device)
    except Exception as e:
        print(f"[Hybrid-MegaLoc] WARNING: failed to load MegaLoc ({e}); skipping neural retrieval", flush=True)
        return []

    if device.type == "cpu":
        torch.set_num_threads(max(1, int(threads)))
        stride = max(int(stride), 8)  # ~2.8s (~3.5m) spacing on CPU, both cams (native FP32, NO emulated bf16!)
        batch_size = min(int(batch_size), 16)

    sample_kfs = np.arange(0, N, max(1, stride), dtype=np.int32)
    sample_imgs = np.empty(2 * len(sample_kfs), dtype=np.int32)
    sample_imgs[0::2] = 2 * sample_kfs
    sample_imgs[1::2] = 2 * sample_kfs + 1

    mean_im = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_im = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _loader(idx):
        return _load_rgb_tensor_np(img_paths[int(idx)], resize_wh=(322, 238), clahe_thr=45.0)

    embs = []
    use_amp = (device.type == "cuda")
    with ThreadPoolExecutor(max_workers=threads) as pool, torch.inference_mode():
        for b0 in range(0, len(sample_imgs), batch_size):
            b1 = min(len(sample_imgs), b0 + batch_size)
            batch_np = np.stack(list(pool.map(_loader, sample_imgs[b0:b1])), axis=0)
            bt = torch.from_numpy(batch_np).to(device)
            bt = (bt - mean_im) / std_im
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    desc = model(bt)
            else:
                desc = model(bt)
            desc = F.normalize(desc.float(), dim=1).cpu().numpy()
            embs.append(desc)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    G = np.vstack(embs).astype(np.float32)
    S = G @ G.T
    row_mu = S.mean(axis=1)
    row_sd = np.maximum(S.std(axis=1), 1e-6)

    existing = set(existing_loop_set) if existing_loop_set else set()
    img_kf = sample_imgs >> 1
    img_t = kf_t[img_kf]
    out_pairs = []
    seen = set()

    for a in range(len(sample_imgs)):
        kf_a = int(img_kf[a])
        t_a = float(img_t[a])
        valid = (img_kf < kf_a) & ((t_a - img_t) >= loop_min_dt)
        if cum_dist is not None and min_path_m > 0.0:
            valid &= ((cum_dist[kf_a] - cum_dist[img_kf]) >= min_path_m)
        if not np.any(valid):
            continue
        sims = np.where(valid, S[a], -1.0)
        zscores = (sims - row_mu[a]) / row_sd[a]
        cand_idx = np.nonzero((sims >= min_sim) & (zscores >= min_zscore))[0]
        if len(cand_idx) == 0:
            continue
        order = cand_idx[np.argsort(-sims[cand_idx])]
        chosen_t = []
        for b in order:
            t_b = float(img_t[b])
            if any(abs(t_b - tc) < min_sep_s for tc in chosen_t):
                continue
            chosen_t.append(t_b)
            k1, k2 = int(sample_imgs[int(b)]), int(sample_imgs[a])
            if k1 > k2:
                k1, k2 = k2, k1
            key = (k1, k2)
            if key not in existing and key not in seen:
                seen.add(key)
                out_pairs.append(key)
            if len(chosen_t) >= top_k:
                break

    print(
        f"[Hybrid-MegaLoc] Retrieved {len(out_pairs)} global neural loop candidates "
        f"(stride={stride}, sim>={min_sim}, z>={min_zscore}, {len(sample_imgs)} imgs, dev={device}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return out_pairs


def _unproject_pts(pts_xy, cam_idx, K_inv, cam_model, cam_params_full):
    if len(pts_xy) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if cam_model == 1:
        return eval_local.unproject_rttp(pts_xy.astype(np.float64), cam_params_full[cam_idx])
    if cam_model == 2:
        return eval_local.unproject_radtan(pts_xy.astype(np.float64), cam_params_full[cam_idx])
    r = np.c_[pts_xy.astype(np.float64), np.ones(len(pts_xy))] @ K_inv[cam_idx].T
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    return r


def _verify_spherical_pair(r1, r2, kind, E01, fx, cam_model, min_inliers):
    """Exact spherical-ray epipolar verification (calibrated E01 for stereo, 5-pt Essential otherwise)."""
    if len(r1) < min_inliers:
        return np.zeros(len(r1), dtype=bool)
    ok_z = (r1[:, 2] > 0.12) & (r2[:, 2] > 0.12) & np.all(np.isfinite(r1), axis=1) & np.all(np.isfinite(r2), axis=1)
    if int(ok_z.sum()) < min_inliers:
        return np.zeros(len(r1), dtype=bool)

    if kind == 1:
        # Calibrated stereo epipolar geometry: exact Sampson angular error against E01
        Er1 = (E01 @ r1.T).T
        Etr2 = (E01.T @ r2.T).T
        num = np.sum(r2 * Er1, axis=1)
        denom = np.sqrt(np.maximum(Er1[:, 0] ** 2 + Er1[:, 1] ** 2 + Etr2[:, 0] ** 2 + Etr2[:, 1] ** 2, 1e-12))
        sampson_px = np.abs(num / denom) * fx
        mask = ok_z & (sampson_px < 2.5)
        return mask if int(mask.sum()) >= min_inliers else np.zeros(len(r1), dtype=bool)

    # 5-pt Essential RANSAC on tangent-plane projections of unit bearing rays
    idx_z = np.nonzero(ok_z)[0]
    p1_n = np.ascontiguousarray(r1[idx_z, :2] / r1[idx_z, 2:3], dtype=np.float64)
    p2_n = np.ascontiguousarray(r2[idx_z, :2] / r2[idx_z, 2:3], dtype=np.float64)
    thr_px = 3.0 if cam_model == 1 else 2.2
    try:
        E, inl = cv2.findEssentialMat(
            p1_n, p2_n, focal=1.0, pp=(0.0, 0.0),
            method=cv2.RANSAC, prob=0.999, threshold=thr_px / fx,
        )
    except cv2.error:
        return np.zeros(len(r1), dtype=bool)
    if E is None or inl is None or E.shape[0] < 3:
        return np.zeros(len(r1), dtype=bool)
    E3 = E[:3, :3]
    # Exact spherical Sampson score over ALL candidate matches (handles extreme 70-deg fisheye!)
    Er1 = (E3 @ r1.T).T
    Etr2 = (E3.T @ r2.T).T
    num = np.sum(r2 * Er1, axis=1)
    denom = np.sqrt(np.maximum(Er1[:, 0] ** 2 + Er1[:, 1] ** 2 + Etr2[:, 0] ** 2 + Etr2[:, 1] ** 2, 1e-12))
    ang_px = np.abs(num / denom) * fx
    mask = ok_z & (ang_px < (2.5 if cam_model == 1 else 2.0))
    return mask if int(mask.sum()) >= min_inliers else np.zeros(len(r1), dtype=bool)


def _triangulate_local_ok(R1, t1, r1, R2, t2, r2):
    """Exact 2-view midpoint triangulation validity check for local FB-KLT loop anchors."""
    d1 = np.einsum("ij,nj->ni", R1, r1)
    d2 = np.einsum("ij,nj->ni", R2, r2)
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-12)
    w0 = t1[None, :] - t2[None, :]
    b = np.sum(d1 * d2, axis=1)
    d = np.sum(d1 * w0, axis=1)
    e = np.sum(d2 * w0, axis=1)
    denom = 1.0 - b * b
    ok = denom > 1e-4
    denom_s = np.where(ok, denom, 1.0)
    s1 = (b * e - d) / denom_s
    s2 = (e - b * d) / denom_s
    p1 = t1[None, :] + s1[:, None] * d1
    p2 = t2[None, :] + s2[:, None] * d2
    ray_sep = np.linalg.norm(p1 - p2, axis=1)
    ok &= (s1 > 0.25) & (s1 < 80.0) & (s2 > 0.25) & (s2 < 80.0)
    ok &= ray_sep < 0.04 * np.minimum(s1, s2)
    return ok


def _load_gray_u8_clahe(path, clahe_thr=45.0):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if float(img.mean()) < clahe_thr:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
    return img


def augment_tracks_hybrid_neural(
    img_paths, kf_t, cum_dist, pts_list, rays_list, results,
    K_inv, E01, fx, cam_model, cam_params_full, *,
    cam_R=None, cam_t=None,
    loop_min_dt=25.0, min_loop_path=40.0,
    starved_adj_thresh=15, starved_stereo_thresh=10,
    max_kpts=1024, snap_px=1.5, device=None, threads=8,
):
    """Augment RootSIFT tracks with MegaLoc+SuperPoint+LightGlue global loops & dark/starved rescue.

    Mutates pts_list and rays_list in-place ONLY by appending un-snapped neural keypoints after
    each image's original RootSIFT keypoints, and returns:
      (extra_loop_results, extra_odom_results, orig_kpt_counts)
    so build_tracks.py can:
      1. Feed extra_loop_results through v3.4 PnP + NI-CABIN + PCM Max-Clique + GNC-PGO,
      2. Append extra_odom_results after RootSIFT so crisp RootSIFT wins E7 union-find,
      3. Weight any newly appended neural keypoint (fid >= orig_kpt_counts[k]) at 0.45x.
    """
    t0 = time.time()
    device = pick_device(device)
    N = len(kf_t)
    M = 2 * N
    orig_counts = [len(p) for p in pts_list]

    # 1. Inventory existing verified matches so we ONLY run neural on gaps & missed loops
    adj_cnt = {}
    stereo_cnt = {}
    good_loop_set = set()
    weak_loop_pairs = []
    for k1, k2, kind, m in results:
        nm = len(m)
        if kind == 0 and (k2 - k1) == 2:
            adj_cnt[(k1, k2)] = nm
        elif kind == 1:
            stereo_cnt[(k1, k2)] = nm
        elif kind == 3:
            key = (k1, k2) if k1 < k2 else (k2, k1)
            if nm >= 25:
                good_loop_set.add(key)
            elif nm >= 8:
                # Weak classical loop candidate (e.g. night/wide-angle) worth LightGlue rescue
                weak_loop_pairs.append(key)

    # 2. MegaLoc global neural loop retrieval (catches 180-deg / night / post-transit revisits!)
    ml_pairs = retrieve_megaloc_loops(
        img_paths, kf_t, existing_loop_set=good_loop_set,
        loop_min_dt=loop_min_dt, stride=3, top_k=4, min_sim=0.36, min_zscore=2.8,
        cum_dist=cum_dist, min_path_m=min_loop_path, device=device, threads=threads,
    )
    # Combine MegaLoc candidates + up to 400 weak classical loop candidates
    loop_set = set(ml_pairs)
    for key in weak_loop_pairs[:400]:
        if key not in good_loop_set:
            loop_set.add(key)
    neural_loop_jobs = [(k1, k2, 3) for (k1, k2) in sorted(loop_set)]

    # 3. SNR-gated dark/starved odometry rescue (ONLY where RootSIFT fell below threshold!)
    starved_jobs = []
    for i in range(N - 1):
        for c in (0, 1):
            k1, k2 = 2 * i + c, 2 * (i + 1) + c
            if adj_cnt.get((k1, k2), 0) < starved_adj_thresh:
                starved_jobs.append((k1, k2, 0))
    for i in range(N):
        k1, k2 = 2 * i, 2 * i + 1
        if stereo_cnt.get((k1, k2), 0) < starved_stereo_thresh:
            starved_jobs.append((k1, k2, 1))

    all_jobs = neural_loop_jobs + starved_jobs
    if not all_jobs:
        print(f"[Hybrid-v4] 0 MegaLoc loops & 0 starved pairs -> skipping SuperPoint/LightGlue", flush=True)
        return [], [], orig_counts

    needed_imgs = sorted({k for k1, k2, _ in all_jobs for k in (k1, k2)})
    print(
        f"[Hybrid-v4] Sparse SuperPoint+LightGlue on {len(needed_imgs)}/{M} imgs "
        f"({len(neural_loop_jobs)} loop cands [{len(ml_pairs)} MegaLoc], {len(starved_jobs)} starved odom/stereo)...",
        flush=True,
    )

    # 4. Sparse batched SuperPoint extraction ONLY on needed_imgs (true B=16 batched CNN, handles variable-length dark frames!)
    from lightglue.superpoint import simple_nms, top_k_keypoints, sample_descriptors
    t_sp = time.time()
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(threads)))
    sp = SuperPoint(max_num_keypoints=max_kpts).eval().to(device)
    sp_kp = {}
    sp_ds = {}
    img_wh = None
    batch_sp = 16 if device.type != "cpu" else 8
    use_amp = (device.type == "cuda")

    def _run_sp_batch(image):
        """Exact SuperPoint.forward without final torch.stack so variable-length dark frames batch cleanly!"""
        x = sp.relu(sp.conv1a(image))
        x = sp.relu(sp.conv1b(x))
        x = sp.pool(x)
        x = sp.relu(sp.conv2a(x))
        x = sp.relu(sp.conv2b(x))
        x = sp.pool(x)
        x = sp.relu(sp.conv3a(x))
        x = sp.relu(sp.conv3b(x))
        x = sp.pool(x)
        x = sp.relu(sp.conv4a(x))
        x = sp.relu(sp.conv4b(x))

        cPa = sp.relu(sp.convPa(x))
        scores = sp.convPb(cPa)
        scores = F.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        scores = simple_nms(scores, sp.conf.nms_radius)
        if sp.conf.remove_borders:
            pad = sp.conf.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1

        best_kp = torch.where(scores > sp.conf.detection_threshold)
        sc_flat = scores[best_kp]
        b_idx = best_kp[0]
        yx_all = torch.stack(best_kp[1:3], dim=-1)

        cDa = sp.relu(sp.convDa(x))
        dense_desc = F.normalize(sp.convDb(cDa), p=2, dim=1)

        out_kps, out_dsc = [], []
        for i in range(b):
            m = (b_idx == i)
            k_i = yx_all[m]
            s_i = sc_flat[m]
            if sp.conf.max_num_keypoints is not None and len(k_i) > 0:
                k_i, s_i = top_k_keypoints(k_i, s_i, sp.conf.max_num_keypoints)
            k_i = torch.flip(k_i, [1]).float()
            if len(k_i) >= 12:
                d_i = sample_descriptors(k_i[None], dense_desc[i:i + 1], 8)[0].transpose(-1, -2).contiguous()
                out_kps.append((k_i + sp.coords_offset).detach().float())
                out_dsc.append(d_i.detach().float())
            else:
                out_kps.append(None)
                out_dsc.append(None)
        return out_kps, out_dsc

    with ThreadPoolExecutor(max_workers=threads) as pool, torch.inference_mode():
        for b0 in range(0, len(needed_imgs), batch_sp):
            b1 = min(len(needed_imgs), b0 + batch_sp)
            b_ids = needed_imgs[b0:b1]
            arrs = list(pool.map(lambda idx: _load_gray_tensor_np(img_paths[idx], clahe_thr=45.0), b_ids))
            v_ids, v_arrs = [], []
            for idx, a in zip(b_ids, arrs):
                if a is not None:
                    if img_wh is None:
                        img_wh = (a.shape[2], a.shape[1])
                    v_ids.append(idx)
                    v_arrs.append(a)
            if not v_arrs:
                continue
            bt = torch.from_numpy(np.stack(v_arrs, axis=0)).to(device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    kps_list, dsc_list = _run_sp_batch(bt)
            else:
                kps_list, dsc_list = _run_sp_batch(bt)
            for idx, kps, dsc in zip(v_ids, kps_list, dsc_list):
                if kps is not None:
                    sp_kp[idx] = kps.unsqueeze(0)
                    sp_ds[idx] = dsc.unsqueeze(0)
    del sp
    if img_wh is None:
        return [], [], orig_counts
    print(f"[Hybrid-v4] Extracted SuperPoint on {len(sp_kp)}/{len(needed_imgs)} imgs in {time.time() - t_sp:.1f}s", flush=True)

    # 5. LightGlue matching (B=1 preserves width point-pruning & per-pair early exit; CUDA uses FP16 mp=True!)
    t_lg = time.time()
    matcher = LightGlue(
        features="superpoint",
        filter_threshold=0.15,
        mp=(device.type == "cuda"),
    ).eval().to(device)
    size_t = torch.tensor([[float(img_wh[0]), float(img_wh[1])]], dtype=torch.float32, device=device)
    sp_kp_cpu = {k: v[0].cpu().numpy().astype(np.float32) for k, v in sp_kp.items()}

    raw_pairs = []
    with torch.inference_mode():
        for k1, k2, kind in all_jobs:
            if k1 not in sp_kp or k2 not in sp_kp:
                continue
            inp = {
                "image0": {"keypoints": sp_kp[k1], "descriptors": sp_ds[k1], "image_size": size_t},
                "image1": {"keypoints": sp_kp[k2], "descriptors": sp_ds[k2], "image_size": size_t},
            }
            out = matcher(inp)
            row = out["matches0"][0].detach().cpu().numpy()
            ok = row >= 0
            n_m = int(ok.sum())
            min_req = 18 if kind == 3 else 12
            if n_m >= min_req:
                ii = np.nonzero(ok)[0].astype(np.int32)
                jj = row[ok].astype(np.int32)
                raw_pairs.append((k1, k2, kind, ii, jj))

    del matcher, sp_kp, sp_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    print(
        f"[Hybrid-v4] LightGlue matched {len(raw_pairs)}/{len(all_jobs)} candidate pairs "
        f"in {time.time() - t_lg:.1f}s",
        flush=True,
    )

    # 6. Spherical epipolar RANSAC verification + snap-to-RootSIFT or covariance-tagged append
    # Build cKDTree lazily only for images that actually receive verified neural matches
    kdt_cache = {}

    def snap_or_append(k_img, q_pts):
        ex = pts_list[k_img]
        if k_img not in kdt_cache:
            kdt_cache[k_img] = cKDTree(ex) if len(ex) > 0 else None
        tr = kdt_cache[k_img]
        f_ids = np.empty(len(q_pts), dtype=np.int32)
        to_add = []
        if tr is not None:
            dd, ii = tr.query(q_pts, distance_upper_bound=snap_px)
        else:
            dd = np.full(len(q_pts), np.inf)
            ii = np.zeros(len(q_pts), dtype=np.int64)
        next_id = len(ex)
        for r_i in range(len(q_pts)):
            if dd[r_i] < snap_px:
                f_ids[r_i] = int(ii[r_i])
            else:
                f_ids[r_i] = next_id
                next_id += 1
                to_add.append(q_pts[r_i])
        if to_add:
            add_arr = np.asarray(to_add, dtype=np.float32)
            pts_list[k_img] = np.vstack([ex, add_arr]) if len(ex) else add_arr
            r_add = _unproject_pts(add_arr, k_img & 1, K_inv, cam_model, cam_params_full)
            rays_list[k_img] = np.vstack([rays_list[k_img], r_add]) if len(rays_list[k_img]) else r_add
            # Rebuild tree so subsequent neural matches on the same image snap consistently!
            kdt_cache[k_img] = cKDTree(pts_list[k_img])
        return f_ids

    extra_loops = []
    extra_odom = []
    n_lp_m, n_od_m = 0, 0
    for k1, k2, kind, ii, jj in raw_pairs:
        p1 = sp_kp_cpu[k1][ii]
        p2 = sp_kp_cpu[k2][jj]
        r1 = _unproject_pts(p1, k1 & 1, K_inv, cam_model, cam_params_full)
        r2 = _unproject_pts(p2, k2 & 1, K_inv, cam_model, cam_params_full)
        min_req = 18 if kind == 3 else 12
        mask = _verify_spherical_pair(r1, r2, kind, E01, fx, cam_model, min_req)
        n_inl = int(mask.sum())
        if n_inl < min_req:
            continue
        f1 = snap_or_append(k1, p1[mask])
        f2 = snap_or_append(k2, p2[mask])
        m_arr = np.column_stack([f1, f2]).astype(np.int32)
        if kind == 3:
            extra_loops.append((k1, k2, 3, m_arr))
            n_lp_m += n_inl
        else:
            extra_odom.append((k1, k2, kind, m_arr))
            n_od_m += n_inl

    # 7. Local FB-KLT 3D Anchoring for Verified Neural Loop Keypoints (v4.1):
    # Appended SuperPoint loop keypoints (fid >= orig_counts[k]) don't have RootSIFT odometry
    # matches, so without local anchoring place_rec_pgo.py cannot triangulate them for metric PnP!
    # Forward-Backward KLT into up to 2 local same-camera neighbors (|dk|<=3, VIO-triangulation
    # verified) takes <1.5s on CPU, unlocks metric PnP on ALL MegaLoc+LightGlue loops, and turns
    # 2-view neural loops into rock-solid 4-to-6-view landmarks in VI-BA!
    n_anc_pairs, n_anc_m = 0, 0
    if extra_loops and cam_R is not None and cam_t is not None:
        t_anc = time.time()
        loop_fids_by_img = {}
        for k1, k2, _, m_arr in extra_loops:
            s1 = loop_fids_by_img.setdefault(k1, set())
            s2 = loop_fids_by_img.setdefault(k2, set())
            for f1, f2 in m_arr:
                s1.add(int(f1))
                s2.add(int(f2))

        anc_jobs = []  # (k_src, k_nbr, fids_arr, pts_arr, rays_arr)
        for k_src in sorted(loop_fids_by_img.keys()):
            kf = k_src >> 1
            c = k_src & 1
            fids = np.array(sorted(loop_fids_by_img[k_src]), dtype=np.int32)
            if len(fids) < 6:
                continue
            # Pick up to 2 local same-camera neighbors (1 forward, 1 backward) with crisp baseline
            nbrs = []
            for sign in (1, -1):
                best_kn = None
                best_b = -1.0
                for step in (1, 2, 3, 4, 5):
                    kf_n = kf + sign * step
                    if 0 <= kf_n < N:
                        kn = 2 * kf_n + c
                        b = float(np.linalg.norm(cam_t[kn] - cam_t[k_src]))
                        if b >= 0.15:
                            best_kn = kn
                            best_b = b
                            break
                        if b > best_b:
                            best_kn = kn
                            best_b = b
                if best_kn is not None and best_b >= 0.04:
                    nbrs.append(best_kn)
            if not nbrs:
                continue
            p_src = pts_list[k_src][fids].astype(np.float32)
            r_src = rays_list[k_src][fids]
            for kn in nbrs:
                anc_jobs.append((k_src, kn, fids, p_src, r_src))

        lk_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

        def _project_rays(rays, cam_idx):
            if cam_model == 1 and cam_params_full is not None:
                return eval_local.project_rttp(rays, cam_params_full[cam_idx]).astype(np.float32)
            if cam_model == 2 and cam_params_full is not None:
                return eval_local.project_radtan(rays, cam_params_full[cam_idx]).astype(np.float32)
            K = np.linalg.inv(K_inv[cam_idx])
            xy = rays[:, :2] / np.maximum(rays[:, 2:3], 1e-3)
            return np.column_stack([K[0, 0] * xy[:, 0] + K[0, 2], K[1, 1] * xy[:, 1] + K[1, 2]]).astype(np.float32)

        def _track_anchor(job):
            k_src, kn, fids, p_src, r_src = job
            g0 = _load_gray_u8_clahe(img_paths[k_src])
            g1 = _load_gray_u8_clahe(img_paths[kn])
            if g0 is None or g1 is None:
                return None
            H_im, W_im = g0.shape
            # VIO rotation-compensated initial pixel flow handles rapid 25-deg head turns!
            R_rel = cam_R[kn].T @ cam_R[k_src]
            r_pred = r_src @ R_rel.T
            p1_init = _project_rays(r_pred, kn & 1)
            bad_init = (
                (r_pred[:, 2] <= 0.05)
                | ~np.isfinite(p1_init[:, 0]) | ~np.isfinite(p1_init[:, 1])
                | (p1_init[:, 0] < 1.0) | (p1_init[:, 0] > W_im - 2.0)
                | (p1_init[:, 1] < 1.0) | (p1_init[:, 1] > H_im - 2.0)
            )
            p1_init[bad_init] = p_src[bad_init]
            p0 = p_src.reshape(-1, 1, 2).astype(np.float32)
            p1_guess = p1_init.reshape(-1, 1, 2).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                g0, g1, p0, p1_guess.copy(), winSize=(25, 25), maxLevel=4,
                criteria=lk_crit, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            if p1 is None or st1 is None:
                return None
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(
                g1, g0, p1, p0.copy(), winSize=(25, 25), maxLevel=4,
                criteria=lk_crit, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            if p0b is None or st2 is None:
                return None
            p1_2d = p1.reshape(-1, 2)
            p0b_2d = p0b.reshape(-1, 2)
            fb_err = np.linalg.norm(p0b_2d - p_src, axis=1)
            ok = (
                (st1.ravel() == 1) & (st2.ravel() == 1)
                & (fb_err < 1.25)
                & (p1_2d[:, 0] >= 2.0) & (p1_2d[:, 0] <= W_im - 3.0)
                & (p1_2d[:, 1] >= 2.0) & (p1_2d[:, 1] <= H_im - 3.0)
            )
            if int(ok.sum()) < 6:
                return None
            p1_ok = p1_2d[ok]
            r0_ok = r_src[ok]
            f_ok = fids[ok]
            r1_ok = _unproject_pts(p1_ok, kn & 1, K_inv, cam_model, cam_params_full)
            tri_ok = _triangulate_local_ok(cam_R[k_src], cam_t[k_src], r0_ok, cam_R[kn], cam_t[kn], r1_ok)
            if int(tri_ok.sum()) < 6:
                return None
            return (k_src, kn, f_ok[tri_ok], p1_ok[tri_ok])

        with ThreadPoolExecutor(max_workers=threads) as pool:
            anc_outs = list(pool.map(_track_anchor, anc_jobs))

        for out in anc_outs:
            if out is None:
                continue
            k_src, kn, f_src_ok, p_nbr_ok = out
            f_nbr_ok = snap_or_append(kn, p_nbr_ok)
            if k_src < kn:
                m_anc = np.column_stack([f_src_ok, f_nbr_ok]).astype(np.int32)
                extra_odom.append((k_src, kn, 0, m_anc))
            else:
                m_anc = np.column_stack([f_nbr_ok, f_src_ok]).astype(np.int32)
                extra_odom.append((kn, k_src, 0, m_anc))
            n_anc_pairs += 1
            n_anc_m += len(m_anc)
        print(
            f"[Hybrid-v4] FB-KLT anchored {n_anc_m} neural loop keypoints across {n_anc_pairs}/{len(anc_jobs)} "
            f"local neighbors ({len(loop_fids_by_img)} loop imgs) in {time.time() - t_anc:.1f}s",
            flush=True,
        )

    print(
        f"[Hybrid-v4] Verified {len(extra_loops)} neural loop pairs ({n_lp_m} matches) + "
        f"{len(extra_odom) - n_anc_pairs} dark/starved odom/stereo pairs ({n_od_m} matches) + "
        f"{n_anc_pairs} loop-3D anchors ({n_anc_m} matches) in {time.time() - t0:.1f}s total",
        flush=True,
    )
    return extra_loops, extra_odom, orig_counts
