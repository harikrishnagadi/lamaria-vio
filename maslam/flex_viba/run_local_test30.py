#!/usr/bin/env python3
"""Resilient batch runner for the 30 locally unpacked LaMAria test_frames walks.

Features:
  - Skips already-completed slam/<seq>.txt trajectories (resumable).
  - Runs with --no_cache --cleanup_packet so /Volumes/SSD stays >18 GB free.
  - Automatically retries once on transient macOS SIGBUS (exit -10 / 138).
  - Logs live progress, per-walk runtime, disk free space, and ETA.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/Volumes/SSD/paper/lamaria_data/training")
    ap.add_argument("--vio_dir", default="/Volumes/SSD/paper/lamaria_runs/visloc/vio_test")
    ap.add_argument("--test_seqs", default="/Volumes/SSD/paper/lamaria_data/test_seqs.txt")
    ap.add_argument("--out_dir", default="/Volumes/SSD/paper/lamaria_runs/test_v23")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seqs", nargs="*", default=None, help="Optional subset of sequence names")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    vio_dir = Path(args.vio_dir)
    out_dir = Path(args.out_dir)
    slam_dir = out_dir / "slam"
    work_dir = out_dir / "work"
    log_dir = out_dir / "logs"
    for d in (slam_dir, work_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_seqs = [l.strip() for l in open(args.test_seqs) if l.strip()]
    # Only include sequences with full 20 Hz PNGs (>5000 frames) unpacked locally
    local_seqs = [
        s for s in all_seqs
        if (data_root / s / s / "aria" / "cam0" / "data").is_dir()
        and len(os.listdir(data_root / s / s / "aria" / "cam0" / "data")) > 5000
    ]
    if args.seqs:
        wanted = set(args.seqs)
        local_seqs = [s for s in local_seqs if s in wanted]

    colab_slam_dir = Path("/Volumes/SSD/paper/lamaria_runs/test_v23_colab/slam")
    def is_done(s):
        for d in (slam_dir, colab_slam_dir):
            p = d / f"{s}.txt"
            if p.is_file() and p.stat().st_size > 10000:
                return True
        return False

    pending = [s for s in local_seqs if not is_done(s)]
    print(f"=== FlexVIO v2.3 Local Test Runner: {len(local_seqs)} total, {len(local_seqs) - len(pending)} done, {len(pending)} pending ===", flush=True)

    t_batch = time.time()
    done_times = []
    failed = []

    for idx, seq in enumerate(pending, 1):
        vio_tum = vio_dir / f"{seq}.tum"
        if not vio_tum.is_file():
            print(f"[{idx}/{len(pending)}] SKIP {seq}: missing VIO seed {vio_tum}", flush=True)
            failed.append((seq, "missing vio"))
            continue

        free_gb = shutil.disk_usage(out_dir).free / 1e9
        print(f"\n[{idx}/{len(pending)}] START {seq} | {time.strftime('%H:%M:%S')} | SSD free={free_gb:.1f} GB", flush=True)
        t0 = time.time()
        ok = False
        log_path = log_dir / f"{seq}.log"

        for attempt in (1, 2):
            cmd = [
                sys.executable,
                str(HERE / "run_flex_viba.py"),
                seq,
                "--data_root", str(data_root),
                "--vio_tum", str(vio_tum),
                "--out_dir", str(work_dir),
                "--tag", "v23",
                "--pkt_tag", "test",
                "--threads", str(args.threads),
                "--no_cache",
                "--cleanup_packet",
            ]
            with open(log_path, "a" if attempt > 1 else "w") as lf:
                lf.write(f"=== Attempt {attempt} @ {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                lf.flush()
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)

            dense_src = work_dir / f"{seq}_v23.txt"
            if proc.returncode == 0 and dense_src.is_file() and dense_src.stat().st_size > 10000:
                shutil.move(str(dense_src), str(slam_dir / f"{seq}.txt"))
                ok = True
                break

            # Cleanup any leftover packet on failure
            for leftover in (work_dir / f"{seq}_test.bin", work_dir / f"{seq}_test.bin.meta.npz"):
                if leftover.is_file():
                    leftover.unlink()

            if proc.returncode in (-10, 138, -11, 139) and attempt == 1:
                print(f"  [WARN] {seq} exited {proc.returncode} (transient memory/SSD error); retrying after 5s...", flush=True)
                time.sleep(5)
                continue
            print(f"  [FAIL] {seq} exited {proc.returncode} (see {log_path})", flush=True)
            break

        dt = time.time() - t0
        if ok:
            done_times.append(dt)
            avg = sum(done_times) / len(done_times)
            rem = (len(pending) - idx) * avg
            eta_str = time.strftime("%H:%M", time.localtime(time.time() + rem))
            n_lines = sum(1 for _ in open(slam_dir / f"{seq}.txt"))
            free_gb = shutil.disk_usage(out_dir).free / 1e9
            print(
                f"[{idx}/{len(pending)}] DONE  {seq} in {dt/60:.1f} min ({n_lines} frames) | "
                f"avg={avg/60:.1f} min/walk | ETA {eta_str} | SSD free={free_gb:.1f} GB",
                flush=True,
            )
        else:
            failed.append((seq, f"rc={proc.returncode}"))

    tot_min = (time.time() - t_batch) / 60.0
    print(f"\n=== Batch Finished in {tot_min:.1f} min | Completed {len(done_times)}/{len(pending)} | Failed: {failed} ===", flush=True)


if __name__ == "__main__":
    main()
