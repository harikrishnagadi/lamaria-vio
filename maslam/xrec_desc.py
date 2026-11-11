# xrec_desc.py: MegaLoc descriptors (8448-d, fp16) of xrec_common's 1 Hz cam0 keyframes, on the Mac GPU
# usage: xrec_desc.py <out.npy> [walk spec, default the ten R_ training walks] [estimate suffix, default _4hzc]
import os, sys, time, numpy as np, cv2, torch
from safetensors.torch import load_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/paper/models/megaloc"))
from xrec_common import TRAIN, load_walks, keyframes
from megaloc_model import MegaLoc
out = sys.argv[1]; spec = sys.argv[2] if len(sys.argv) > 2 else TRAIN; suf = sys.argv[3] if len(sys.argv) > 3 else "_4hzc"
W, walks = load_walks(spec, suf); rows = keyframes(walks)
paths = [f"{walks[w]['dir']}/{walks[w]['names'][i, 1]}" for w, i in rows]
dev = torch.device("mps"); m = MegaLoc(); m.load_state_dict(load_file(os.path.expanduser("~/paper/models/megaloc/model.safetensors"))); m.eval().to(dev)
mean, std = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None], torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
D, t0 = [], time.time()
with torch.no_grad():
    for b in range(0, len(paths), 32):   # grayscale -> 3 channels, 322 x 322, ImageNet normalisation (as vpr_megaloc.py)
        x = torch.from_numpy(np.stack([cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (322, 322), interpolation=cv2.INTER_AREA) for p in paths[b:b + 32]]))
        x = (x.to(dev).float()[:, None].expand(-1, 3, -1, -1) / 255 - mean) / std
        D.append(m(x).cpu().numpy().astype(np.float16))
np.save(out, np.concatenate(D)); print(f"{len(paths)} keyframes over {len(W)} walks, {(time.time() - t0) / len(paths) * 1000:.1f} ms/img")
