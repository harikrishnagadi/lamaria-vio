"""Predictive spatial-memory loop closure (Stage 1: zero-shot instantiation).
Memory: per-keyframe (backend pose, DINOv2 descriptor). Detection: pose-gated
descriptor match (gate radius grows with keyframe gap to tolerate drift).
Verification: joint MapAnything inference on the candidate pair -> metric
relative pose -> loop factor for the VI factor graph."""
import numpy as np, torch
import torch.nn.functional as F
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd


class SpatialMemory:
    def __init__(self, device="cuda"):
        self.device = device
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg").to(device).eval()
        self.desc = {}   # kf index -> (D,) unit descriptor
        self.sp = SuperPoint(max_num_keypoints=1024).eval().to(device)
        self.lg = LightGlue(features="superpoint").eval().to(device)

    @torch.no_grad()
    def verify_pair(self, path_a, path_b):
        """Geometric verification: LightGlue match count. True revisits yield
        hundreds of matches; perceptually-aliased false places yield ~none."""
        fa = self.sp.extract(load_image(path_a).to(self.device))
        fb = self.sp.extract(load_image(path_b).to(self.device))
        out = rbd(self.lg({"image0": fa, "image1": fb}))
        m = out["matches0"]
        n = int((m > -1).sum())
        sc = out["matching_scores0"]
        ms = float(sc[sc > 0].mean()) if (sc > 0).any() else 0.0
        return n, ms

    @torch.no_grad()
    def describe(self, path):
        """Load image from path -> unit descriptor."""
        from PIL import Image
        im = Image.open(path).convert("RGB")
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
        H = (x.shape[-2] // 14) * 14; W = (x.shape[-1] // 14) * 14
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        x = (x - 0.449) / 0.226   # grayscale-appropriate ImageNet-ish norm
        feats = self.dino.forward_features(x)["x_norm_patchtokens"]  # (1,N,D)
        d = feats.mean(1).squeeze(0)          # GeM-lite: mean-pooled patch tokens
        return (d / d.norm()).cpu().numpy()

    def add(self, kf, path):
        self.desc[kf] = self.describe(path)

    def query(self, kf, pose_t, backend_poses, min_gap=150, base_r=7.0, drift_rate=0.02, sim_thresh=0.60):
        """Return best loop candidate (past kf index, cos sim) or None.
        Gate: spatial radius grows with kf gap (drift tolerance)."""
        if kf not in self.desc: return None
        d = self.desc[kf]; best = (None, -1.0)
        for j, dj in self.desc.items():
            gap = kf - j
            if gap < min_gap: continue
            if j not in backend_poses: continue
            r = base_r + drift_rate * gap
            if np.linalg.norm(backend_poses[j][:3, 3] - pose_t) > r: continue
            sim = float(np.dot(d, dj))
            if sim > best[1]: best = (j, sim)
        if best[0] is not None and best[1] >= sim_thresh:
            return best
        return None
