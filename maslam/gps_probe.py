"""GPS probe: does the LaMAria VRS contain usable GNSS fixes?"""
import sys

import numpy as np
from projectaria_tools.core import data_provider
from projectaria_tools.core.stream_id import StreamId

path = sys.argv[1]
p = data_provider.create_vrs_data_provider(path)
print(f"=== {path.split('/')[-1]} ===")
labels = [p.get_label_from_stream_id(sid) for sid in p.get_all_streams()]
print("streams:", labels)
gps_sid = None
for sid in p.get_all_streams():
    if "gps" in (p.get_label_from_stream_id(sid) or "").lower():
        gps_sid = sid
        break
if gps_sid is None:
    print("NO GPS STREAM")
    sys.exit(0)
n = p.get_num_data(gps_sid)
print(f"gps stream: {gps_sid}, {n} records")
fixes = []
for i in range(n):
    g = p.get_gps_data_by_index(gps_sid, i)
    if g.latitude != 0.0 or g.longitude != 0.0:
        fixes.append((g.capture_timestamp_ns, g.latitude, g.longitude, g.altitude, g.accuracy))
print(f"non-zero fixes: {len(fixes)} / {n}")
if fixes:
    f = np.array(fixes)
    print(f"lat range [{f[:,1].min():.6f}, {f[:,1].max():.6f}]  lon range [{f[:,2].min():.6f}, {f[:,2].max():.6f}]")
    print(f"accuracy: median {np.median(f[:,4]):.1f}m  p90 {np.percentile(f[:,4],90):.1f}m")
    print(f"duration covered: {(f[-1,0]-f[0,0])/1e9:.0f}s")
    print("GPS_PROBE_OK" if len(fixes) > 30 and np.median(f[:, 4]) < 25 else "GPS_PROBE_WEAK")
