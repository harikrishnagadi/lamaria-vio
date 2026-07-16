"""MapAnything sliding-window front-end for VI-SLAM.
Produces metric cam2world poses per keyframe in each window's local metric frame,
from which the SLAM loop extracts gauge-invariant relative-pose constraints."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch, numpy as np
from mapanything.models import MapAnything
from mapanything.utils.image import load_images


class MapAnythingFrontend:
    def __init__(self, device="cuda", ckpt=None):
        self.device = device
        self.model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
        if ckpt:
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            self.model.load_state_dict(sd)
            print(f"[frontend] loaded fine-tuned checkpoint: {ckpt}", flush=True)

    @torch.no_grad()
    def infer_window(self, paths):
        """Return (poses (N,4,4) cam2world metric, conf (N,), scale float)."""
        views = load_images(paths)
        outs = self.model.infer(views, memory_efficient_inference=True)
        poses = np.stack([o["camera_poses"][0].detach().cpu().numpy().astype(np.float64) for o in outs])
        confs = []
        for o in outs:
            m = o.get("mask", None)
            confs.append(float(m.float().mean().item()) if m is not None else 1.0)
        scale = float(outs[0]["metric_scaling_factor"].item()) if "metric_scaling_factor" in outs[0] else float("nan")
        return poses, np.array(confs), scale

    @torch.no_grad()
    def infer_window_full(self, paths):
        """infer_window + full-res pts3d grids (camera frame) + masks, for
        pixel-level PnP refinement."""
        views = load_images(paths)
        outs = self.model.infer(views, memory_efficient_inference=True)
        poses = np.stack([o["camera_poses"][0].detach().cpu().numpy().astype(np.float64) for o in outs])
        scale = float(outs[0]["metric_scaling_factor"].item()) if "metric_scaling_factor" in outs[0] else float("nan")
        confs, grids, masks = [], [], []
        for v, o in enumerate(outs):
            mk = o["mask"][0].detach().cpu().numpy().squeeze() > 0.5
            confs.append(float(mk.mean()))
            P = o["pts3d"][0].detach().cpu().numpy()          # (H,W,3) window frame
            Ti = np.linalg.inv(poses[v])
            grids.append((P.reshape(-1, 3) @ Ti[:3, :3].T + Ti[:3, 3]).reshape(P.shape))
            masks.append(mk)
        return poses, np.array(confs), scale, grids, masks

    @torch.no_grad()
    def infer_window_dense(self, paths, thin=11):
        """infer_window + per-view dense clouds in each view's own camera frame
        (for point-to-plane refinement of relative poses)."""
        views = load_images(paths)
        outs = self.model.infer(views, memory_efficient_inference=True)
        poses = np.stack([o["camera_poses"][0].detach().cpu().numpy().astype(np.float64) for o in outs])
        scale = float(outs[0]["metric_scaling_factor"].item()) if "metric_scaling_factor" in outs[0] else float("nan")
        confs = []
        clouds = []
        for v, o in enumerate(outs):
            m = o.get("mask", None)
            confs.append(float(m.float().mean().item()) if m is not None else 1.0)
            P = o["pts3d"][0].detach().cpu().numpy().reshape(-1, 3)
            M = o["mask"][0].detach().cpu().numpy().reshape(-1) > 0.5
            Pw = P[M][::thin]
            Ti = np.linalg.inv(poses[v])
            clouds.append((Ti[:3, :3] @ Pw.T).T + Ti[:3, 3])   # camera frame
        return poses, np.array(confs), scale, clouds

    @torch.no_grad()
    def infer_window_with_points(self, paths, thin=7):
        """Like infer_window, but also returns the fused masked pointmap (window frame)."""
        views = load_images(paths)
        outs = self.model.infer(views, memory_efficient_inference=True)
        poses = np.stack([o["camera_poses"][0].detach().cpu().numpy().astype(np.float64) for o in outs])
        scale = float(outs[0]["metric_scaling_factor"].item()) if "metric_scaling_factor" in outs[0] else float("nan")
        pts, masks = [], []
        for o in outs:
            P = o["pts3d"][0].detach().cpu().numpy().reshape(-1, 3)
            M = o["mask"][0].detach().cpu().numpy().reshape(-1) > 0.5
            pts.append(P[M][::thin])
        return poses, scale, np.vstack(pts).astype(np.float64)


def rel_pose(Ti, Tj):
    """Relative pose T_ij = inv(Ti) @ Tj (pose of j expressed in frame i). Gauge-invariant."""
    return np.linalg.inv(Ti) @ Tj
