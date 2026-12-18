"""Clean-room Aria VRS extractor for FlexVIO v3 (native 150-deg fisheye + dual-IMU).

Uses Meta's public Apache-2.0 `projectaria_tools` Python API to extract ONLY the 4 SLAM streams:
  - camera-slam-left  (1201-1) -> cam0/data/<ts_ns>.jpg + cam0/data.csv
  - camera-slam-right (1201-2) -> cam1/data/<ts_ns>.jpg + cam1/data.csv
  - imu-right         (1202-1) -> imu0/data.csv (raw unrectified, 1 kHz)
  - imu-left          (1202-2) -> imu1/data.csv (raw unrectified, 800 Hz)
  - calibration.json           (16-param RAD_TAN_THIN_PRISM_FISHEYE + T_b_s wrt imu-right)
  - factory_calibration.json   (raw VRS calib_json tag for exact factory IMU rectification)
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core import data_provider
from scipy.spatial.transform import Rotation as Rot


def _write_jpg(item):
    path, img, quality = item
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def _write_rgb_jpg(item):
    path, img_rgb, size, quality = item
    if size > 0 and (img_rgb.shape[0] != size or img_rgb.shape[1] != size):
        img_rgb = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def extract_vrs(vrs_path, out_dir, *, jpeg_quality=95, threads=8, rgb_size=960, rgb_only=False):
    t0 = time.time()
    vrs_path = Path(vrs_path)
    out_dir = Path(out_dir)
    subs = ("cam2/data",) if rgb_only else ("cam0/data", "cam1/data", "imu0", "imu1")
    for sub in subs:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    if rgb_size > 0:
        (out_dir / "cam2/data").mkdir(parents=True, exist_ok=True)

    prov = data_provider.create_vrs_data_provider(str(vrs_path))
    if prov is None:
        raise RuntimeError(f"Failed to open VRS: {vrs_path}")

    # 1. Export raw VRS factory_calibration.json
    if not rgb_only:
        tags = prov.get_file_tags()
        calib_json_str = tags.get("calib_json", "")
        if calib_json_str:
            (out_dir / "factory_calibration.json").write_text(calib_json_str)

    # 2. Export calibration.json (16-param RAD_TAN_THIN_PRISM_FISHEYE + T_b_s in imu-right frame)
    dc = prov.get_device_calibration()
    T_d_i0 = dc.get_transform_device_sensor("imu-right").to_matrix()
    T_i0_d = np.linalg.inv(T_d_i0)

    cal_path = out_dir / "calibration.json"
    cal_out = json.loads(cal_path.read_text()) if (rgb_only and cal_path.is_file()) else {}
    if not rgb_only:
        for c_idx, lbl in ((0, "camera-slam-left"), (1, "camera-slam-right")):
            cc = dc.get_camera_calib(lbl)
            p15 = cc.get_projection_params().tolist()
            # Expand Aria 15-param [f, cx, cy, k0..k5, p0, p1, s0..s3] -> COLMAP 16-param [fx, fy, ...]
            p16 = [p15[0], p15[0]] + p15[1:]
            T_bs = T_i0_d @ dc.get_transform_device_sensor(lbl).to_matrix()
            q_xyzw = Rot.from_matrix(T_bs[:3, :3]).as_quat().tolist()
            t_vec = T_bs[:3, 3].tolist()
            w, h = [int(x) for x in cc.get_image_size()]
            cal_out[f"cam{c_idx}"] = {
                "model": "RAD_TAN_THIN_PRISM_FISHEYE",
                "resolution": {"width": w, "height": h},
                "params": p16,
                "T_b_s": {"qvec": q_xyzw, "tvec": t_vec},
            }
        cal_out["imu0"] = {
            "T_b_s": {"qvec": [0.0, 0.0, 0.0, 1.0], "tvec": [0.0, 0.0, 0.0]},
            "gravity_magnitude": 9.806,
            "imu_rate": 1000,
        }

    # Optional cam2 (forward-facing 110-deg camera-rgb, 10 Hz, hardware-synced to SLAM cameras)
    has_rgb = False
    if rgb_size > 0:
        try:
            sid_rgb = prov.get_stream_id_from_label("camera-rgb")
            if prov.check_stream_is_active(sid_rgb) and prov.get_num_data(sid_rgb) > 0:
                cc_rgb = dc.get_camera_calib("camera-rgb")
                orig_w, orig_h = [int(x) for x in cc_rgb.get_image_size()]
                if rgb_size != orig_w:
                    cc_rgb = cc_rgb.rescale([rgb_size, rgb_size], float(rgb_size) / float(orig_w))
                p15 = cc_rgb.get_projection_params().tolist()
                p16 = [p15[0], p15[0]] + p15[1:]
                T_bs = T_i0_d @ dc.get_transform_device_sensor("camera-rgb").to_matrix()
                q_xyzw = Rot.from_matrix(T_bs[:3, :3]).as_quat().tolist()
                t_vec = T_bs[:3, 3].tolist()
                w, h = [int(x) for x in cc_rgb.get_image_size()]
                # Aria 1408x1408 RGB rolling shutter readout is 5.0 ms (2880x2880 is 15.0 ms)
                readout_s = 0.005 if orig_w <= 1500 else 0.015
                cal_out["cam2"] = {
                    "model": "RAD_TAN_THIN_PRISM_FISHEYE",
                    "resolution": {"width": w, "height": h},
                    "params": p16,
                    "T_b_s": {"qvec": q_xyzw, "tvec": t_vec},
                    "readout_time_s": readout_s,
                }
                has_rgb = True
        except Exception as e:
            print(f"[extract_vrs] camera-rgb unavailable ({e}), skipping cam2", flush=True)

    cal_path.write_text(json.dumps(cal_out, indent=4))

    # 3. Extract raw IMU streams (imu-right -> imu0, imu-left -> imu1)
    if not rgb_only:
        for imu_idx, lbl in ((0, "imu-right"), (1, "imu-left")):
            sid = prov.get_stream_id_from_label(lbl)
            n_imu = prov.get_num_data(sid)
            csv_path = out_dir / f"imu{imu_idx}" / "data.csv"
            with open(csv_path, "w") as f:
                f.write("#timestamp [ns],gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n")
                buf = []
                for k in range(n_imu):
                    s = prov.get_imu_data_by_index(sid, k)
                    g = s.gyro_radsec
                    a = s.accel_msec2
                    buf.append(
                        f"{s.capture_timestamp_ns},{g[0]:.10g},{g[1]:.10g},{g[2]:.10g},"
                        f"{a[0]:.10g},{a[1]:.10g},{a[2]:.10g}\n"
                    )
                    if len(buf) >= 16384:
                        f.writelines(buf)
                        buf.clear()
                if buf:
                    f.writelines(buf)
            print(f"[extract_vrs] imu{imu_idx} ({lbl}): {n_imu} samples ({time.time() - t0:.1f}s)", flush=True)

        # 4. Extract native 640x480 SLAM fisheye images
        for c_idx, lbl in ((0, "camera-slam-left"), (1, "camera-slam-right")):
            sid = prov.get_stream_id_from_label(lbl)
            n_img = prov.get_num_data(sid)
            img_dir = out_dir / f"cam{c_idx}" / "data"
            csv_path = out_dir / f"cam{c_idx}" / "data.csv"
            rows = ["#timestamp [ns],filename\n"]
            batch = []
            with ThreadPoolExecutor(max_workers=threads) as pool:
                for k in range(n_img):
                    img_data, rec = prov.get_image_data_by_index(sid, k)
                    ts_ns = int(rec.capture_timestamp_ns)
                    fn = f"{ts_ns}.jpg"
                    rows.append(f"{ts_ns},{fn}\n")
                    arr = img_data.to_numpy_array()
                    batch.append((img_dir / fn, arr, jpeg_quality))
                    if len(batch) >= 256:
                        list(pool.map(_write_jpg, batch))
                        batch.clear()
                if batch:
                    list(pool.map(_write_jpg, batch))
            csv_path.write_text("".join(rows))
            print(f"[extract_vrs] cam{c_idx} ({lbl}): {n_img} frames ({time.time() - t0:.1f}s)", flush=True)

    # 5. Extract cam2 (camera-rgb) at rgb_size x rgb_size
    if has_rgb:
        sid = prov.get_stream_id_from_label("camera-rgb")
        n_img = prov.get_num_data(sid)
        img_dir = out_dir / "cam2" / "data"
        csv_path = out_dir / "cam2" / "data.csv"
        rows = ["#timestamp [ns],filename\n"]
        batch = []
        rgb_q = min(jpeg_quality, 92)
        # Subsample cam2 to <= 5 Hz (>=190ms spacing) so 20Hz-RGB walks don't waste 25 min JPEG-encoding
        # unused frames (build_tracks uses kf_step=0.35s, so 5Hz still yields 100% RGB-synced KFs!).
        last_rgb_ns = -1
        kept_rgb = 0
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for k in range(n_img):
                rec = prov.get_image_data_by_index(sid, k)
                img_data, meta = rec
                ts_ns = int(meta.capture_timestamp_ns)
                if last_rgb_ns >= 0 and (ts_ns - last_rgb_ns) < 190_000_000:
                    continue
                last_rgb_ns = ts_ns
                kept_rgb += 1
                fn = f"{ts_ns}.jpg"
                rows.append(f"{ts_ns},{fn}\n")
                arr = img_data.to_numpy_array()
                batch.append((img_dir / fn, arr, rgb_size, rgb_q))
                if len(batch) >= 128:
                    list(pool.map(_write_rgb_jpg, batch))
                    batch.clear()
            if batch:
                list(pool.map(_write_rgb_jpg, batch))
        csv_path.write_text("".join(rows))
        print(f"[extract_vrs] cam2 (camera-rgb {rgb_size}x{rgb_size}): {kept_rgb}/{n_img} frames ({time.time() - t0:.1f}s)", flush=True)

    print(f"[extract_vrs] Done -> {out_dir} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vrs_path")
    ap.add_argument("out_dir")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rgb_size", type=int, default=960)
    ap.add_argument("--rgb_only", action="store_true")
    args = ap.parse_args()
    extract_vrs(args.vrs_path, args.out_dir, jpeg_quality=args.quality, threads=args.threads,
                rgb_size=args.rgb_size, rgb_only=args.rgb_only)


if __name__ == "__main__":
    main()
