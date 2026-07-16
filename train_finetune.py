"""Phase B: fine-tune MapAnything on LaMAria training windows.

Freezes the encoder; trains decoder/head parameters. Loss per window (gauge
fixed to view 0): rotation geodesic + normalized metric translation endpoint
error — directly targeting the panel-confirmed per-step direction noise and
inter-window scale wobble.

Holdout validation: R_02_easy, R_06_medium, sequence_1_20, sequence_4_11,
sequence_5_12 (one per difficulty class / track).
"""
import glob
import json
import os
import random
import time

import numpy as np
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

MAN = "/home/hari/lamaria/ft/manifests"
CKPT_DIR = "/home/hari/lamaria/ft/ckpts"
os.makedirs(CKPT_DIR, exist_ok=True)
HOLDOUT = {"R_02_easy", "R_06_medium", "sequence_1_20", "sequence_4_11", "sequence_5_12"}
EPOCH_WINDOWS = 6000
VAL_WINDOWS = 250
LR = 1e-5
EPOCHS = 6
SEED = 7

random.seed(SEED)
torch.manual_seed(SEED)
dev = "cuda"
model = MapAnything.from_pretrained("facebook/map-anything").to(dev)

# freeze policy: encoder frozen; train everything else (decoder / heads)
n_train = n_frozen = 0
enc_keys = ("encoder", "backbone", "patch_embed", "dino")
for name, p in model.named_parameters():
    if any(k in name.lower() for k in enc_keys):
        p.requires_grad = False
        n_frozen += p.numel()
    else:
        p.requires_grad = True
        n_train += p.numel()
print(f"trainable {n_train/1e6:.1f}M / frozen {n_frozen/1e6:.1f}M params", flush=True)

train_windows, val_windows = [], []
for f in sorted(glob.glob(f"{MAN}/*.json")):
    seq = os.path.basename(f)[:-5]
    ws = json.load(open(f))
    (val_windows if seq in HOLDOUT else train_windows).extend(ws)
print(f"windows: {len(train_windows)} train / {len(val_windows)} val", flush=True)
random.shuffle(val_windows)
val_windows = val_windows[:VAL_WINDOWS]

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)


def quat_to_R(q, order):
    """q: (4,) -> (3,3). order: 'wxyz' or 'xyzw'."""
    if order == "wxyz":
        w, x, y, z = q[0], q[1], q[2], q[3]
    else:
        x, y, z, w = q[0], q[1], q[2], q[3]
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])


QUAT_ORDER = None
TRANS_USES_MSF = None


def calibrate_conventions(views):
    """One-time: match forward's quat/trans conventions against infer's 4x4 poses."""
    global QUAT_ORDER, TRANS_USES_MSF
    with torch.no_grad():
        ref = model.infer([{k: v for k, v in vv.items()} for vv in views], memory_efficient_inference=True)
        R_ref = ref[3]["camera_poses"][0][:3, :3].float().cpu()
        t_ref = ref[3]["camera_poses"][0][:3, 3].float().cpu()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs = model.forward(views)
    q = outs[3]["cam_quats"][0].float().cpu()
    t = outs[3]["cam_trans"][0].float().cpu()
    msf = outs[3]["metric_scaling_factor"].reshape(-1)[0].float().cpu()
    errs = {o: float((quat_to_R(q, o) - R_ref).norm()) for o in ("wxyz", "xyzw")}
    QUAT_ORDER = min(errs, key=errs.get)
    TRANS_USES_MSF = float((t * msf - t_ref).norm()) < float((t - t_ref).norm())
    print(f"[calib] quat_order={QUAT_ORDER} (errs {errs}) trans_uses_msf={TRANS_USES_MSF}", flush=True)


def window_loss(views, gt_poses):
    """Differentiable forward; loss on gauge-aligned relative poses (metric)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outs = model.forward(views)
    Ps = []
    for o in outs:
        R = quat_to_R(o["cam_quats"][0].float(), QUAT_ORDER)
        t = o["cam_trans"][0].float()
        if TRANS_USES_MSF:
            t = t * o["metric_scaling_factor"].reshape(-1)[0].float()
        T = torch.eye(4, device=R.device)
        T = T.clone()
        T[:3, :3] = R
        T[:3, 3] = t
        Ps.append(T)
    P = torch.stack(Ps)
    G = torch.tensor(np.array(gt_poses), dtype=P.dtype, device=P.device)
    # gauge: express all in view-0 frame
    Pr = torch.linalg.inv(P[0]).unsqueeze(0) @ P                    # pred rel
    Gr = torch.linalg.inv(G[0]).unsqueeze(0) @ G                    # gt rel
    # rotation geodesic
    RtR = Pr[1:, :3, :3].transpose(1, 2) @ Gr[1:, :3, :3]
    tr = RtR.diagonal(dim1=1, dim2=2).sum(-1)
    ang = torch.acos(torch.clamp((tr - 1) / 2, -0.999, 0.999))
    # metric translation endpoint error, normalized (captures direction AND scale)
    te = (Pr[1:, :3, 3] - Gr[1:, :3, 3]).norm(dim=-1)
    tn = Gr[1:, :3, 3].norm(dim=-1) + 0.05
    return ang.mean() + (te / tn).mean(), float(ang.mean()) , float((te / tn).mean())


def run_val():
    model.eval()
    tots = []
    with torch.no_grad():
        for w in val_windows:
            try:
                views = load_images(w["paths"])
                outs = model.infer(views, memory_efficient_inference=True)
                P = torch.stack([o["camera_poses"][0] for o in outs]).double().cpu()
                G = torch.tensor(np.array(w["gt"]))
                Pr = torch.linalg.inv(P[0]).unsqueeze(0) @ P
                Gr = torch.linalg.inv(G[0]).unsqueeze(0) @ G
                te = (Pr[1:, :3, 3] - Gr[1:, :3, 3]).norm(dim=-1)
                tn = Gr[1:, :3, 3].norm(dim=-1) + 0.05
                RtR = Pr[1:, :3, :3].transpose(1, 2) @ Gr[1:, :3, :3]
                tr = RtR.diagonal(dim1=1, dim2=2).sum(-1)
                ang = torch.acos(torch.clamp((tr - 1) / 2, -0.999, 0.999))
                tots.append((float(ang.mean()), float((te / tn).mean())))
            except Exception:
                continue
    model.train()
    a = np.array(tots)
    return a[:, 0].mean(), a[:, 1].mean()


va, vt = run_val()
print(f"[val:pre] rot={np.degrees(va):.2f}deg tnorm={vt:.3f}", flush=True)
best = va + vt
t0 = time.time()
step = 0
for ep in range(EPOCHS):
    random.shuffle(train_windows)
    for w in train_windows[:EPOCH_WINDOWS]:
        try:
            views = load_images(w["paths"])
            for vv in views:
                vv["img"] = vv["img"].to(dev)
            if QUAT_ORDER is None:
                calibrate_conventions(views)
            loss, la, lt = window_loss(views, w["gt"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"ep{ep} step{step} loss={float(loss):.4f} rot={np.degrees(la):.2f}deg "
                      f"tnorm={lt:.3f} {time.time()-t0:.0f}s", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        except Exception:
            continue
    va, vt = run_val()
    print(f"[val:ep{ep}] rot={np.degrees(va):.2f}deg tnorm={vt:.3f}", flush=True)
    torch.save({k: v for k, v in model.state_dict().items()}, f"{CKPT_DIR}/ep{ep}.pt")
    if va + vt < best:
        best = va + vt
        torch.save(model.state_dict(), f"{CKPT_DIR}/best.pt")
        print(f"[ckpt] best updated at ep{ep}", flush=True)
print("TRAIN_DONE", flush=True)
