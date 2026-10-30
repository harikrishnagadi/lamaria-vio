"""toe_schedule.py <lo.out> <hi.out> <lo deg> <hi deg> <walk deg>: window_ba.py --toe_schedule rows from two stereo_depth.py
segment runs (TOE_FIX lo and hi): each segment's zero of the toe-in, relative to the walk's --toe, at the segment's middle (40 s segments)"""
import re, sys

lo_f, hi_f, lo, hi, w = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6])
pat = re.compile(r"^\s+(\d+)s n\s+(\d+) a ([\d.]+) c \S+ toe-in (\S+) deg")


def segs(f):   # segments whose depth fit is sane (slope near 1: a pure inverse-depth offset)
    return {int(m[1]): float(m[4]) for m in map(pat.match, open(f)) if m and int(m[2]) > 200 and abs(float(m[3]) - 1) < 0.3}


a, b = segs(lo_f), segs(hi_f)
for t in sorted(a.keys() & b.keys()):
    print(f"{t + 20:.0f} {lo + (hi - lo) * -a[t] / (b[t] - a[t]) - w:+.3f}")
