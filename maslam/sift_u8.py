# sift_u8.py: rewrite a SIFT cache (<run>.sift1500c0.01.pkl) with its descriptors stored as uint8, a quarter of the size.
# OpenCV's SIFT descriptors are whole numbers 0..255 held in float32. Each is pickled as "this uint8 array, cast to float32 on
# load", so pickle.load gives every reader the same float32 arrays as before and no reader changes. The new file replaces the
# old one only after it loads back with the same hash.
# usage: sift_u8.py <cache.pkl> [out.pkl, default: in place]
import sys, os, pickle, hashlib, numpy as np

class U8:   # unpickles as d.astype(float32); the class itself is not needed to load
    def __init__(self, d): self.d = d
    def __reduce__(self): return np.ndarray.astype, (self.d, np.float32)

def conv(x):   # any (n, 128) float32 array that survives the round trip through uint8
    if isinstance(x, dict): return {k: conv(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return type(x)(conv(v) for v in x)
    if isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 128 and len(x):
        u = x.astype(np.uint8)
        if np.array_equal(x, u): return U8(u)
    if isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.ndim == 2 and x.shape[1] == 128 and len(x): return U8(x)   # window_ba's workers already send uint8
    return x

def digest(x, h):
    if isinstance(x, dict):
        for k in x: h.update(repr(k).encode()); digest(x[k], h)
    elif isinstance(x, (list, tuple)):
        for v in x: digest(v, h)
    elif isinstance(x, np.ndarray): h.update(f"{x.dtype}{x.shape}".encode()); h.update(np.ascontiguousarray(x).tobytes() if x.dtype != object else repr(x.tolist()).encode())
    else: h.update(repr(x).encode())
    return h

if __name__ == "__main__":
    src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else src; tmp = dst + ".u8tmp"
    feats = pickle.load(open(src, "rb")); h0 = digest(feats, hashlib.sha1()).hexdigest()
    pickle.dump(conv(feats), open(tmp, "wb")); del feats
    assert digest(pickle.load(open(tmp, "rb")), hashlib.sha1()).hexdigest() == h0, "reload differs: original kept"
    a, b = os.path.getsize(src), os.path.getsize(tmp); os.replace(tmp, dst)
    print(f"{os.path.basename(dst)}: {a / 1e9:.2f} -> {b / 1e9:.2f} GB, identical on load", flush=True)
