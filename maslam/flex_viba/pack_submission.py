#!/usr/bin/env python3
"""Merge, validate, and package all 63 LaMAria test trajectories into an official submission zip.

Format: slam/<seq>.txt with lines: <ts_ns> <tx> <ty> <tz> <qx> <qy> <qz> <qw>
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np


def validate_traj(path, ref_path=None):
    """Validate a single TUM ns trajectory file. Returns (ok, n_rows, dur_s, msg)."""
    try:
        arr = np.loadtxt(path, dtype=np.float64)
    except Exception as e:
        return False, 0, 0.0, f"load error: {e}"
    if arr.ndim != 2 or arr.shape[1] != 8 or len(arr) < 10:
        return False, len(arr) if arr.ndim >= 1 else 0, 0.0, f"bad shape {arr.shape}"
    if not np.all(np.isfinite(arr)):
        return False, len(arr), 0.0, "NaN/Inf values"
    ts = arr[:, 0]
    if ts[0] < 1e9:
        return False, len(arr), 0.0, f"timestamps not in ns (t0={ts[0]})"
    if not np.all(np.diff(ts) > 0):
        return False, len(arr), 0.0, "timestamps not strictly monotonic"
    qn = np.linalg.norm(arr[:, 4:8], axis=1)
    if np.max(np.abs(qn - 1.0)) > 1e-2:
        return False, len(arr), 0.0, f"non-unit quaternions (max |norm-1|={np.max(np.abs(qn-1)):.4f})"
    dur = (ts[-1] - ts[0]) * 1e-9
    # Check against reference frame count if available
    note = ""
    if ref_path is not None and ref_path.is_file():
        n_ref = sum(1 for _ in open(ref_path))
        ratio = len(arr) / max(n_ref, 1)
        if ratio < 0.95 or ratio > 1.05:
            return False, len(arr), dur, f"frame count mismatch ({len(arr)} vs ref {n_ref})"
        note = f" (ref {n_ref})"
    return True, len(arr), dur, f"OK {len(arr)} frames, {dur/60:.1f} min{note}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_seqs", default="/Volumes/SSD/paper/lamaria_data/test_seqs.txt")
    ap.add_argument("--src_dirs", nargs="+", required=True,
                    help="Ordered search directories containing <seq>.txt (first match wins)")
    ap.add_argument("--ref_dir", default="/Volumes/SSD/paper/lamaria_runs/test_submission/final",
                    help="Optional reference submission dir for frame-count sanity checks")
    ap.add_argument("--out_zip", required=True, help="Output zip path (entries: slam/<seq>.txt)")
    ap.add_argument("--allow_partial", action="store_true",
                    help="Write zip even if <63 sequences are present (for testing only)")
    args = ap.parse_args()

    seqs = [l.strip() for l in open(args.test_seqs) if l.strip()]
    src_dirs = [Path(d) for d in args.src_dirs]
    ref_dir = Path(args.ref_dir) if args.ref_dir else None

    found = {}
    missing = []
    bad = []
    source_counts = {str(d): 0 for d in src_dirs}

    for s in seqs:
        chosen = None
        for d in src_dirs:
            for cand in (d / f"{s}.txt", d / "slam" / f"{s}.txt", d / f"{s}_v23.txt"):
                if cand.is_file() and cand.stat().st_size > 100:
                    chosen = (d, cand)
                    break
            if chosen:
                break
        if not chosen:
            missing.append(s)
            continue
        d, cand = chosen
        ref_p = (ref_dir / f"{s}.txt") if (ref_dir and ref_dir.is_dir()) else None
        ok, n_rows, dur, msg = validate_traj(cand, ref_p)
        if not ok:
            bad.append((s, str(cand), msg))
            print(f"  [BAD] {s}: {cand} -> {msg}")
        else:
            found[s] = cand
            source_counts[str(d)] += 1

    print(f"\n=== LaMAria 63-Walk Validation Summary ===")
    print(f"Valid: {len(found)}/{len(seqs)} | Missing: {len(missing)} | Invalid: {len(bad)}")
    for d, cnt in source_counts.items():
        print(f"  from {d}: {cnt}")
    if missing:
        print(f"Missing ({len(missing)}): {missing}")
    if bad:
        print(f"Invalid ({len(bad)}): {[x[0] for x in bad]}")

    if (missing or bad) and not args.allow_partial:
        print("\nAborting zip creation (fix missing/invalid walks or pass --allow_partial).")
        sys.exit(1)

    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for s in seqs:
            if s in found:
                zf.write(found[s], arcname=f"slam/{s}.txt")
    print(f"\nWrote {out_zip} ({len(found)} trajectories, {out_zip.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
