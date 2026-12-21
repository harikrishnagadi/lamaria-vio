"""End-to-end FlexVIO v2 runner: cold-start RootSIFT+stereo+loop frontend -> C++ global VI-BA -> dense 20Hz export -> local eval."""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

# Keep BLAS single-threaded inside Python so fork-pool pair matching never oversubscribes cores
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_tracks
import augment_rgb
import eval_local


def export_dense_trajectory(kf_txt, vel_txt, meta_npz, out_txt):
    """Interpolate converged keyframe poses to all 20 Hz frame timestamps.

    Uses VIO-anchored relative motion blending (forward from kf[i] + backward from kf[i+1])
    with smooth cubic weight so high-frequency head motion between 0.5s keyframes is
    preserved while hitting every optimized keyframe pose exactly.
    """
    kf = np.loadtxt(kf_txt)
    kf_t = kf[:, 0] * 1e-9
    kf_p = kf[:, 1:4]
    kf_q = kf[:, 4:8]
    kf_q /= np.maximum(np.linalg.norm(kf_q, axis=1, keepdims=True), 1e-12)
    kf_R = Rot.from_quat(kf_q).as_matrix()

    meta = np.load(meta_npz)
    frame_t = meta["frame_t"]
    vio_t = meta["vio_t"]
    vio_p = meta["vio_p"]
    vio_R_obj = Rot.from_quat(meta["vio_q_xyzw"])

    # Interpolate VIO poses at all frame timestamps and at keyframe timestamps
    ft_clamped = np.clip(frame_t, vio_t[0], vio_t[-1])
    vp_f = np.column_stack([np.interp(ft_clamped, vio_t, vio_p[:, k]) for k in range(3)])
    vR_f = Slerp(vio_t, vio_R_obj)(ft_clamped).as_matrix()

    kt_clamped = np.clip(kf_t, vio_t[0], vio_t[-1])
    vp_k = np.column_stack([np.interp(kt_clamped, vio_t, vio_p[:, k]) for k in range(3)])
    vR_k = Slerp(vio_t, vio_R_obj)(kt_clamped).as_matrix()

    # For each keyframe k, correction transform T_corr[k] = T_opt[k] * inv(T_vio[k])
    R_corr = np.einsum("nij,nkj->nik", kf_R, vR_k)
    t_corr = kf_p - np.einsum("nij,nj->ni", R_corr, vp_k)

    # Blend correction smoothly between bracketing keyframes
    idx = np.searchsorted(kf_t, frame_t, side="right") - 1
    idx = np.clip(idx, 0, len(kf_t) - 2)
    i0 = idx
    i1 = idx + 1
    dt = np.maximum(kf_t[i1] - kf_t[i0], 1e-9)
    alpha = np.clip((frame_t - kf_t[i0]) / dt, 0.0, 1.0)

    # Forward pose via T_corr[i0] * T_vio[f] and backward pose via T_corr[i1] * T_vio[f]
    p0 = np.einsum("nij,nj->ni", R_corr[i0], vp_f) + t_corr[i0]
    p1 = np.einsum("nij,nj->ni", R_corr[i1], vp_f) + t_corr[i1]
    p_out = (1.0 - alpha[:, None]) * p0 + alpha[:, None] * p1

    R0 = np.einsum("nij,njk->nik", R_corr[i0], vR_f)
    R1 = np.einsum("nij,njk->nik", R_corr[i1], vR_f)
    # Geodesic interpolation R0 * exp(alpha * log(R0^T R1))
    dR = np.einsum("nji,njk->nik", R0, R1)
    rv = Rot.from_matrix(dR).as_rotvec() * alpha[:, None]
    R_out = np.einsum("nij,njk->nik", R0, Rot.from_rotvec(rv).as_matrix())
    q_out = Rot.from_matrix(R_out).as_quat()  # xyzw

    out_txt = Path(out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w") as f:
        for t_s, p, q in zip(frame_t, p_out, q_out):
            f.write(
                f"{int(round(t_s * 1e9))} "
                f"{p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
            )
    return out_txt


def build_imu1_sidecar(seq, imu1_root, out_path):
    """Build cold-start factory-rectified imu1 (Aria imu-left) binary sidecar ('FIMU0001')."""
    sd_dir = Path(imu1_root) / seq
    csv_path = sd_dir / "imu1" / "data.csv"
    fc_path = sd_dir / "factory_calibration.json"
    if not (csv_path.is_file() and fc_path.is_file()):
        return None
    fc = json.loads(fc_path.read_text())
    imus = {c["Label"]: c for c in fc["ImuCalibrations"]}
    if "imu-right" not in imus or "imu-left" not in imus:
        return None

    def parse_T(d):
        w, (x, y, z) = d["UnitQuaternion"]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rot.from_quat([x, y, z, w]).as_matrix()
        T[:3, 3] = d["Translation"]
        return T

    T_dev_I0 = parse_T(imus["imu-right"]["T_Device_Imu"])
    T_dev_I1 = parse_T(imus["imu-left"]["T_Device_Imu"])
    T_BL = np.linalg.inv(T_dev_I0) @ T_dev_I1

    c1 = imus["imu-left"]
    Mg1_inv = np.linalg.inv(np.array(c1["Gyroscope"]["Model"]["RectificationMatrix"], dtype=np.float64))
    bg1 = np.array(c1["Gyroscope"]["Bias"]["Offset"], dtype=np.float64)
    Ma1_inv = np.linalg.inv(np.array(c1["Accelerometer"]["Model"]["RectificationMatrix"], dtype=np.float64))
    ba1 = np.array(c1["Accelerometer"]["Bias"]["Offset"], dtype=np.float64)

    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    t_sec = raw[:, 0] * 1e-9
    w_rect = (raw[:, 1:4] - bg1) @ Mg1_inv.T
    a_rect = (raw[:, 4:7] - ba1) @ Ma1_inv.T
    arr = np.ascontiguousarray(np.column_stack([t_sec, w_rect, a_rect]), dtype=np.float64)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"FIMU0001")
        f.write(struct.pack("<q", len(arr)))
        f.write(np.ascontiguousarray(T_BL, dtype=np.float64).tobytes())
        f.write(arr.tobytes())
    print(f"[{seq}] Wrote imu1 sidecar {out_path} ({len(arr)} samples, |t_BL|={np.linalg.norm(T_BL[:3,3]):.4f}m)", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--data_root", default="/Volumes/SSD/paper/lamaria_data/training")
    ap.add_argument("--vio_dir", default="/Volumes/SSD/paper/lamaria_runs/visloc/vio_ref")
    ap.add_argument("--vio_tum", default=None, help="Explicit VIO .tum path (overrides --vio_dir)")
    ap.add_argument("--out_dir", default="/Volumes/SSD/paper/lamaria_runs/flex_viba")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--kf_step", type=float, default=0.5)
    ap.add_argument("--rot_kf_deg", type=float, default=15.0)
    ap.add_argument("--max_kfs", type=int, default=5000)
    ap.add_argument("--pkt_tag", default="", help="Optional packet suffix (e.g. v30 -> <seq>_v30.bin)")
    ap.add_argument("--nfeat", type=int, default=None, help="RootSIFT keypoints/img (default 800 fisheye, 1200 pinhole)")
    ap.add_argument("--chunk_dt", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rebuild_packet", action="store_true")
    ap.add_argument("--no_cache", action="store_true", help="Do not read/write RootSIFT .npz feature cache")
    ap.add_argument("--cleanup_packet", action="store_true", help="Delete .bin/.meta.npz after exporting dense trajectory")
    ap.add_argument("--no_mp", action="store_true", help="Use ThreadPoolExecutor instead of fork ProcessPoolExecutor")
    ap.add_argument("--fisheye", action="store_true", help="Use native 150-deg Aria fisheye (sd/<seq>/calibration.json + JPGs)")
    ap.add_argument("--sd_root", default="/Volumes/SSD/paper/lamaria_data/sd", help="Root dir for native fisheye + dual-IMU sequences")
    ap.add_argument("--dual_imu", action="store_true", help="Fuse Aria secondary IMU (imu-left) if available")
    ap.add_argument("--no_dual_imu", action="store_true", help="Disable auto dual-IMU when --fisheye is set")
    ap.add_argument("--no_vlad_pgo", action="store_true", help="Disable global RootSIFT-VLAD retrieval & SE(3) PGO pre-alignment")
    ap.add_argument("--covis", action="store_true", help="Enable v4.0 local-map covisibility track extension (3..40s, <6m, <55deg)")
    ap.add_argument("--hybrid_neural", action="store_true", help="Enable v4.0 Hybrid MegaLoc + sparse SuperPoint/LightGlue loops & dark rescue")
    ap.add_argument("--no_rgb", action="store_true", help="Disable v5.0 Tri-Camera RGB augmentation even when sd/<seq>/cam2 exists")
    ap.add_argument("--max_rgb_obs", type=int, default=200, help="Per-KF cam2 observation budget for v5.0 Tri-Camera RGB")
    ap.add_argument("--neural_device", default="auto", help="PyTorch device for --hybrid_neural (auto|cuda|mps|cpu)")
    ap.add_argument("--imu1_root", default="/Volumes/SSD/paper/lamaria_data/sd", help="Root dir containing <seq>/imu1/data.csv & factory_calibration.json")
    ap.add_argument("--build_only", action="store_true", help="Build FVBA packet + imu1 sidecar only (skip C++ VI-BA solve)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra flags passed to flex_viba binary")
    args = ap.parse_args()

    t0 = time.time()
    seq_dir = Path(args.data_root) / args.seq
    sd_dir = (Path(args.sd_root) / args.seq) if args.fisheye else None
    vio_tum = Path(args.vio_tum) if args.vio_tum else (Path(args.vio_dir) / f"{args.seq}.tum")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nfeat = args.nfeat if args.nfeat is not None else (1000 if args.fisheye else 1200)
    pkt = out_dir / f"{args.seq}{('_' + args.pkt_tag) if args.pkt_tag else ''}.bin"
    if args.rebuild_packet or not pkt.is_file():
        # Frames are only needed to build the packet; a cached Tier-1 packet solves without them.
        if sd_dir is not None and not sd_dir.is_dir():
            raise FileNotFoundError(f"--fisheye requested but {sd_dir} not found")
        will_aug_rgb = (sd_dir is not None and (not args.no_rgb) and (sd_dir / "cam2" / "data.csv").is_file())
        slam_sift = build_tracks.build_packet(
            seq_dir, vio_tum, pkt,
            kf_step=args.kf_step, rot_kf_deg=args.rot_kf_deg, max_kfs=args.max_kfs,
            nfeat=nfeat, threads=args.threads,
            cache_dir=out_dir / "cache",
            save_cache=not args.no_cache,
            use_mp=not args.no_mp,
            sd_dir=sd_dir,
            enable_vlad_pgo=not args.no_vlad_pgo,
            enable_covis=args.covis,
            hybrid_neural=args.hybrid_neural,
            neural_device=args.neural_device,
            return_slam_sift=will_aug_rgb,
        )
        # FlexVIO v5.0+: Auto-upgrade FVBA0002 -> FVBA0003 with forward 110-deg camera-rgb (cam2) when available
        if will_aug_rgb:
            augment_rgb.augment_packet_with_rgb(
                pkt, sd_dir, pkt,
                max_rgb_obs_per_kf=args.max_rgb_obs,
                threads=args.threads,
                precomputed_slam=slam_sift,
            )
            del slam_sift

    use_dual_imu = args.dual_imu or (args.fisheye and not args.no_dual_imu)
    imu1_root = args.sd_root if args.fisheye else args.imu1_root
    imu1_args = []
    if use_dual_imu:
        imu1_bin = out_dir / f"{args.seq}_imu1.bin"
        if not imu1_bin.is_file():
            res = build_imu1_sidecar(args.seq, imu1_root, imu1_bin)
            if res is None:
                print(f"[{args.seq}] WARNING: dual_imu requested but imu1 not found in {imu1_root}/{args.seq}; falling back to single IMU", flush=True)
        if imu1_bin.is_file():
            imu1_args = ["--imu1", str(imu1_bin)]

    cabin_bin = Path(str(pkt) + ".cabin.bin")
    cabin_args = ["--cabin_mask", str(cabin_bin)] if cabin_bin.is_file() else []

    if args.build_only:
        print(f"[{args.seq}] --build_only complete: {pkt} ({pkt.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        return

    prefix = out_dir / f"{args.seq}_{args.tag}"
    cmd = [
        str(HERE / "flex_viba"),
        str(pkt),
        str(prefix),
        "--chunk_dt", str(args.chunk_dt),
        "--threads", str(args.threads),
        *imu1_args,
        *cabin_args,
        *args.extra,
    ]
    print("Running:", " ".join(cmd), flush=True)
    # Restore default multi-threaded Accelerate/OpenMP for the C++ solver subprocess
    cpp_env = {k: v for k, v in os.environ.items() if k not in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    subprocess.run(cmd, check=True, env=cpp_env)

    dense_txt = out_dir / f"{args.seq}_{args.tag}.txt"
    export_dense_trajectory(
        str(prefix) + "_kf.txt",
        str(prefix) + "_vel.txt",
        str(pkt) + ".meta.npz",
        dense_txt,
    )
    print(f"[{args.seq}] Dense trajectory written: {dense_txt} (total {time.time() - t0:.1f}s)", flush=True)
    if args.cleanup_packet:
        for fp in (pkt, Path(str(pkt) + ".meta.npz"), Path(str(pkt) + ".cabin.bin")):
            if fp.is_file():
                fp.unlink()

    cp = eval_local.eval_cp(dense_txt, seq_dir)
    ate = eval_local.eval_ate(dense_txt, seq_dir)
    parts = [f"[{args.seq} {args.tag}]"]
    if cp:
        parts.append(f"CP={cp['cp_score']:.2f} (R@1m={cp['recall_1m']:.1f}%, med2D={cp['median_err']:.3f}m, s={cp['scale']:.4f})")
    if ate:
        parts.append(f"Sim3_ATE={ate['sim3_ate']:.4f}m SE3_ATE={ate['se3_ate']:.4f}m (s={ate['sim3_scale']:.4f})")
    print(" | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
