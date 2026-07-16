"""ICP probe stage A (GPU): dump one MapAnything window's dense pointmaps."""
import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

SEQ = "sequence_1_19"
BASE = f"/home/hari/lamaria/data/training/{SEQ}"
KF_CENTER = 800  # mid-sequence keyframe

stamps = []
for line in open(f"{BASE}/camstamp_cam0.txt"):
    ts, name = line.split()
    stamps.append((float(ts), f"{BASE}/{SEQ}/aria/cam0/data/{name}"))
stamps = stamps[::2]
kf_idx = list(range(0, len(stamps), 5))
win = list(range(KF_CENTER - 7, KF_CENTER + 1))
paths = [stamps[kf_idx[k]][1] for k in win]

model = MapAnything.from_pretrained("facebook/map-anything").to("cuda").eval()
with torch.no_grad():
    outs = model.infer(load_images(paths), memory_efficient_inference=True)
np.savez_compressed(
    "/home/hari/lamaria/phase1/icp_window.npz",
    kfs=np.array(win),
    poses=np.stack([o["camera_poses"][0].cpu().numpy() for o in outs]),
    pts=np.stack([o["pts3d"][0].cpu().numpy() for o in outs]),
    mask=np.stack([o["mask"][0].cpu().numpy() for o in outs]),
    scale=float(outs[0]["metric_scaling_factor"].item()),
)
print("DUMP_OK", flush=True)
