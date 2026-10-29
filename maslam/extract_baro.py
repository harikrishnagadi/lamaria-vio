"""Extract barometer stream from VRS -> per-sequence baro.txt (t_sec, rel_altitude_m).
Altitude from pressure via barometric formula; relative to sequence start."""
import sys

import numpy as np
from projectaria_tools.core import data_provider

seq = sys.argv[1]
vrs = f"/home/hari/lamaria/vrs/{seq}.vrs"
out = f"/home/hari/lamaria/data/training/{seq}/baro.txt"
p = data_provider.create_vrs_data_provider(vrs)
sid = next((s for s in p.get_all_streams() if "baro" in (p.get_label_from_stream_id(s) or "").lower()), None)
if sid is None:
    print(f"{seq}: NO_BARO")
    sys.exit(2)
rows = []
for i in range(p.get_num_data(sid)):
    b = p.get_barometer_data_by_index(sid, i)
    rows.append((b.capture_timestamp_ns / 1e9, b.pressure))
d = np.array(rows)
p0 = np.median(d[:200, 1])
alt = 44330.0 * (1.0 - (d[:, 1] / p0) ** (1 / 5.255))   # relative altitude, m
# light smoothing (baro noise ~0.5-1 m): 25-sample (~0.5 s) moving average
k = 25
alt_s = np.convolve(alt, np.ones(k) / k, mode="same")
np.savetxt(out, np.c_[d[:, 0], alt_s], fmt="%.6f")
print(f"{seq}: {len(d)} baro samples, alt range [{alt_s.min():.1f}, {alt_s.max():.1f}]m -> {out}")
