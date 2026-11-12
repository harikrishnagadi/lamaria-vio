# xrec_edges.py: cross-recording edges without GPS. Every 1 Hz cam0 keyframe (xrec_common's set, xrec_desc.py's MegaLoc)
# retrieves its top 5 keyframes from the other walks. Each candidate c gets a small map: its SIFT points triangulated against
# its own walk's frames 1 s before and after, with that walk's estimate (locally accurate). The query is PnP-localized in the
# map; an edge is the query's body pose relative to c's body pose, with the PnP inlier count. No GT is read.
# usage: xrec_edges.py <descriptors.npy (xrec_desc.py)> <out.pkl> [walk spec, default the ten R_ walks] [estimate suffix, default _4hzc]
#        [walk tags a,b,..: only their keyframes query, and ALIKED + LightGlue on the GPU verify instead of SIFT (night walks); "" = all, SIFT]
#        [graph label: candidates by position in that graph's output (off_<tag>_<label>.txt beside <out.pkl>) instead of by descriptor]
#        [with a graph label, "stride:walks": every stride-th keyframe queries its <walks> nearest walks, default 1:10]
#        [with a graph label, walk tags a,b,..: candidates only from these walks (night walks match night walks, not day walks)]
import os, sys, time, pickle, numpy as np, cv2, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xrec_common import TRAIN, load_walks, keyframes
dpath, out = sys.argv[1:3]; spec = sys.argv[3] if len(sys.argv) > 3 else TRAIN; suf = sys.argv[4] if len(sys.argv) > 4 else "_4hzc"
lgt = set(sys.argv[5].split(",")) - {""} if len(sys.argv) > 5 else set(); guide = sys.argv[6] if len(sys.argv) > 6 else ""
TOPK, NB, MIN_PNP = int(os.environ.get("XREC_TOPK", "5")), 20, 30   # retrieval depth, triangulation neighbour offset (20 frames = 1 s at 20 Hz), edge floor
OFFS = [s_ * m * NB for m in map(int, os.environ.get("XREC_NB", "1").split(",")) for s_ in (-1, 1)]   # map neighbours, in frames. XREC_NB=1,2,4 also takes the
# frames 2 s and 4 s away: of 400 night candidates of 4_11 without an edge 37 had >= 30 two-view inliers, but too few of them on points of the +-1 s map
WIN = os.environ.get("XREC_WIN") == "1"   # learned matcher: the query's keyframes before and after it are matched too and the three are localised as one rig
cls, up = lambda n: 1500 if n >= 1500 else max(64, n // 64 * 64), lambda n: 1500 if n > 1472 else -(-n // 64) * 64   # learned matcher's point-set size classes, down and up
W, walks = load_walks(spec, suf); rows = keyframes(walks)   # descriptor order = xrec_desc.py's
wk = np.array([r[0] for r in rows]); fi = np.array([r[1] for r in rows])
def tof(w, i): return float(walks[w]["names"][i, 0])
sel = np.nonzero([not lgt or W[w][1] in lgt for w in wk])[0]   # the querying keyframes: all, or the listed walks'
if os.environ.get("XREC_QSEL"): sel = np.load(os.environ["XREC_QSEL"])   # only these keyframes query (rows indices): the unlinked start of a moving-platform walk
GS, GK = (int(x) for x in (sys.argv[7] if len(sys.argv) > 7 else "1:10").split(":"))
cok = np.array([len(sys.argv) <= 8 or t in sys.argv[8].split(",") for _, t in W])   # walks candidates may come from
if guide:   # top-5 by descriptor links 1 of the ~6 walks that pass a keyframe (3_18: 24% of keyframes linked, 100% have a walk within 10 m)
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot
    TOPK, GR, GA = GK, 10.0, 60.0; sel = sel[::GS]; pos, Rb = np.zeros((len(rows), 3)), np.zeros((len(rows), 3, 3))
    for w, (seq, tag) in enumerate(W):   # walks the graph left unconnected sit in their own frame: their candidates are wrong and fail the pose check
        G = np.loadtxt(f"{os.path.dirname(os.path.abspath(out))}/off_{tag}_{guide}.txt"); k = np.nonzero(wk == w)[0]
        i = np.searchsorted(G[:, 0] / 1e9, [tof(w, fi[j]) for j in k]).clip(0, len(G) - 1); pos[k] = G[i, 1:4]; Rb[k] = Rot.from_quat(G[i, 4:8]).as_matrix()
    tree = cKDTree(pos)
    def top_rows(idx):   # per keyframe: of each other walk the nearest keyframe within GR m turned less than GA deg, the TOPK nearest walks
        res = np.full((len(idx), TOPK), -1)
        for r, j in enumerate(idx):
            nb = np.array(tree.query_ball_point(pos[j], GR)); nb = nb[(wk[nb] != wk[j]) & cok[wk[nb]]]
            nb = nb[np.einsum("nij,ij->n", Rb[nb], Rb[j]) > 1 + 2 * np.cos(np.radians(GA))]   # trace of the relative rotation
            nb = nb[np.argsort(np.linalg.norm(pos[nb] - pos[j], axis=1))]; pick = nb[np.sort(np.unique(wk[nb], return_index=True)[1])][:TOPK]; res[r, :len(pick)] = pick
        return res
else:
    D = np.load(dpath).astype(np.float32); assert len(D) == len(rows), (len(D), len(rows))
    def top_rows(idx):   # these keyframes' TOPK most similar keyframes from other walks
        s = D[idx] @ D.T; s[wk[idx, None] == wk[None]] = -9; s[:, ~cok[wk]] = -9; p = np.argpartition(-s, TOPK, 1)[:, :TOPK]
        return np.take_along_axis(p, np.argsort(-np.take_along_axis(s, p, 1), 1), 1)
top = np.full((len(rows), TOPK), -1)   # -1: not a querying keyframe, or no candidate
with mp.get_context("fork").Pool(8) as pool:   # in row blocks (the full matrix of 80+ walks does not fit in memory), 8 at once: one process needs ~55 min on 84 walks
    top[sel] = np.concatenate(pool.map(top_rows, [sel[b:b + 512] for b in range(0, len(sel), 512)]))
nret = int((top[sel] >= 0).sum())
if guide:   # self-check on the keyframe with most candidates
    q = sel[(top[sel] >= 0).sum(1).argmax()]; c = top[q][top[q] >= 0]
    assert len(c) and (wk[c] != wk[q]).all() and len(set(wk[c])) == len(c) and (np.linalg.norm(pos[c] - pos[q], axis=1) <= GR).all(), "guided candidates"
print(f"{len(rows)} keyframes over {len(W)} walks, " + (f"{nret} candidates by position in {guide} ({nret / len(sel):.1f} per keyframe, <= {TOPK})" if guide else f"top {TOPK} from other walks")
      + (f"; {len(sel)} query, from {sorted(lgt)}" if lgt else ""), flush=True)

def sift(wi_i):
    w, i = wi_i; p = f"{walks[w]['dir']}/{walks[w]['names'][i, 1]}"
    kp, d = cv2.SIFT_create(1500, contrastThreshold=0.01).detectAndCompute(cv2.imread(p, cv2.IMREAD_GRAYSCALE), None)
    return np.float32([k.pt for k in kp]), (np.zeros((0, 128), np.uint8) if d is None else np.clip(d, 0, 255).astype(np.uint8))
def match(pa, da, pb, db, *_):   # mutual nearest + ratio 0.8 -> (ia, ib); the points and the two walks are not used
    if len(da) < 10 or len(db) < 10: return np.zeros((0, 2), int)
    da, db = da.astype(np.float32), db.astype(np.float32); bf = cv2.BFMatcher(cv2.NORM_L2); best = np.full(len(db), -1)
    for m in bf.match(db, da): best[m.queryIdx] = m.trainIdx
    return np.array([(i, m0.trainIdx) for i, (m0, m1) in enumerate(bf.knnMatch(da, db, k=2))
                     if m0.distance < 0.8 * m1.distance and best[m0.trainIdx] == i], int).reshape(-1, 2)
if lgt:   # learned features and matcher, in this process on the GPU: SIFT keeps no links between night walks (4_10-4_11: 0 from 61 correct retrievals)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1"); import torch; sys.modules["pycolmap"] = None   # pycolmap's libomp clashes with torch's
    from lightglue import ALIKED, LightGlue
    ext, clahe = ALIKED(max_num_keypoints=1500).eval().to("mps"), cv2.createCLAHE(3.0, (8, 8))
    # point pruning reads back to the CPU every layer on MPS: off, and half precision, 96 -> 24 ms per match with 96.5% of the matches (scratchpad lgbench)
    lg = LightGlue(features="aliked", width_confidence=-1).eval().to("mps").half()
    lg.posenc.float(); lg.posenc.register_forward_hook(lambda m, i, o: o.half())   # positions stay float32 until encoded
    def sift(wi_i):   # ALIKED on the contrast-equalised image -> points, descriptors
        w, i = wi_i; im = clahe.apply(cv2.imread(f"{walks[w]['dir']}/{walks[w]['names'][i, 1]}", cv2.IMREAD_GRAYSCALE)); walks[w]["size"] = im.shape[::-1]   # differs between devices
        with torch.no_grad(): f = ext.extract(torch.from_numpy(im)[None].float().div(255).to("mps"), resize=None)
        return f["keypoints"][0].cpu().numpy(), f["descriptors"][0].cpu().numpy()
    # every match at one of ~24 x 24 tensor shapes: MPS compiles a graph per shape and never frees it (68 GB after 28,000 candidates matched against
    # map subsets of every size). A point set is cut to its size class (<= 63 points lost). Dummy points cost matches (-9 % edges on 1_19 when the 32 % of
    # images under 1,500 points were padded up), so they only fill a map subset that its image cannot fill.
    def tens(p, d, w, n):   # the first n points; dummies far outside the image with zero descriptors if there are fewer
        P_, D_ = np.full((n, 2), -1e4, np.float32), np.zeros((n, d.shape[1]), np.float16); k = min(n, len(p)); P_[:k] = p[:k]; D_[:k] = d[:k]
        return dict(keypoints=torch.from_numpy(P_)[None].to("mps"), descriptors=torch.from_numpy(D_)[None].to("mps"), image_size=torch.tensor([walks[w]["size"]], dtype=torch.float32, device="mps"))
    def match(pa, da, pb, db, wa, wb, nb=0):   # LightGlue -> (ia, ib); nb: b is a map subset filled up to this size class
        if len(da) < 10 or len(db) < 10: return np.zeros((0, 2), int)
        na, nb = cls(len(pa)), nb or cls(len(pb))
        with torch.no_grad(): m = lg({"image0": tens(pa, da, wa, na), "image1": tens(pb, db, wb, nb)})["matches"][0].cpu().numpy()
        return m[(m[:, 0] < min(len(pa), na)) & (m[:, 1] < min(len(pb), nb))]

cand = sorted(set(top[sel].ravel().tolist()) - {-1})
imgs = sorted({(wk[k], fi[k]) for k in sel} | {(wk[c], fi[c]) for c in cand} | {(wk[c], fi[c] + o) for c in cand for o in OFFS
               if 0 <= fi[c] + o < len(walks[wk[c]]["names"])})
t0 = time.time()
class Feats:   # every image's SIFT in two files on disk, memory-mapped: 80+ walks are ~30 GB, paged in as the workers need them
    CAP = 1600   # shortcut: features beyond CAP are dropped (SIFT_create(1500) exceeds 1500 only on response ties), raise if the count below is not 0
    def __init__(self, imgs, path, dt, reuse=False):
        self.k = {im: j for j, im in enumerate(imgs)}; self.n = np.zeros(len(imgs), int); self.files = [path + ".pts.npy", path + ".desc.npy"]
        # a stopped learned-matcher run leaves its features (an hour of GPU on 84 walks): taken again when the image list has the same length
        self.old = reuse and all(os.path.exists(f) for f in self.files) and np.load(self.files[0], mmap_mode="r").shape == (len(imgs), self.CAP, 2)
        self.p = np.lib.format.open_memmap(self.files[0], "r+" if self.old else "w+", np.float32, (len(imgs), self.CAP, 2))
        self.d = np.lib.format.open_memmap(self.files[1], "r+" if self.old else "w+", dt, (len(imgs), self.CAP, 128))
        if self.old: self.n = np.concatenate([(np.asarray(self.p[b:b + 4096]) != 0).any(2).sum(1) for b in range(0, len(imgs), 4096)])   # unwritten rows are zero
    def __contains__(self, im): return im in self.k
    def __getitem__(self, im): j = self.k[im]; return np.asarray(self.p[j, :self.n[j]]), np.asarray(self.d[j, :self.n[j]])
    def put(self, j, p, d): n = self.n[j] = min(len(p), self.CAP); self.p[j, :n] = p[:n]; self.d[j, :n] = d[:n]; return len(p) > self.CAP
F, over = Feats(imgs, out, np.float16 if lgt else np.uint8, bool(lgt)), 0
if lgt and F.old:   # the image sizes again, and one image extracted again as a check that the files belong to this image list
    for w, i in {w: i for w, i in imgs[::-1]}.items(): walks[w]["size"] = cv2.imread(f"{walks[w]['dir']}/{walks[w]['names'][i, 1]}", cv2.IMREAD_GRAYSCALE).shape[::-1]
    j = imgs[len(imgs) // 2]; p, d = sift(j); assert len(p) == len(F[j][0]) and np.abs(F[j][0] - p).max() < 0.5, "feature files of another run"
    print(f"  features of a stopped run reused, {len(imgs)} images", flush=True)
    j = imgs[F.n.argmax()]; m = match(*F[j], *F[j], j[0], j[0]); assert len(m) > 0.5 * F.n.max() and (m[:, 0] == m[:, 1]).mean() > 0.95, "self-check: an image must match itself"
elif lgt:
    for j, im in enumerate(imgs):
        over += F.put(j, *sift(im))
        if j % 2000 == 0: print(f"  features {j}/{len(imgs)} {time.time() - t0:.0f} s", flush=True)
    j = imgs[F.n.argmax()]; m = match(*F[j], *F[j], j[0], j[0]); assert len(m) > 0.5 * F.n.max() and (m[:, 0] == m[:, 1]).mean() > 0.95, "self-check: an image must match itself"
else:
    with mp.get_context("fork").Pool(10) as pool:
        for j, (p, d) in enumerate(pool.imap(sift, imgs, chunksize=32)): over += F.put(j, p, d)
        chk = imgs[::max(1, len(imgs) // 3)]   # self-check, in the pool: OpenCV run in this process would hang the next fork's workers
        for im, (p, d) in zip(chk, pool.map(sift, chk)): assert np.array_equal(F[im][0], p[:F.CAP]) and np.array_equal(F[im][1], d[:F.CAP]), im
print(f"{'ALIKED' if lgt else 'SIFT'} on {len(imgs)} images {time.time() - t0:.0f} s, {over} over {F.CAP} features", flush=True)

def cam(w, i):   # world-from-cam0 at frame i, and the 3x4 projection (world -> pixels)
    T = walks[w]["pose"](tof(w, i)) @ walks[w]["Tbc"]; Ti = np.linalg.inv(T); return T, walks[w]["K"] @ Ti[:3]
def cmap(c):   # candidate keyframe -> {keypoint index: world point (its walk's frame)}
    w, i = wk[c], fi[c]; pc, dc = F[(w, i)]; Tc, Pc = cam(w, i); best = {}
    for o in OFFS:
        if (w, i + o) not in F: continue
        pn, dn = F[(w, i + o)]; m = match(pc, dc, pn, dn, w, w)
        if len(m) < 8: continue
        Tn, Pn = cam(w, i + o); X = cv2.triangulatePoints(Pc, Pn, pc[m[:, 0]].T.astype(np.float64), pn[m[:, 1]].T.astype(np.float64))
        X = (X[:3] / X[3]).T
        for P_, pp in ((Pc, pc[m[:, 0]]), (Pn, pn[m[:, 1]])):
            x = (P_ @ np.c_[X, np.ones(len(X))].T).T; ok_ = (x[:, 2] > 0) & (np.linalg.norm(x[:, :2] / np.maximum(x[:, 2:], 1e-9) - pp, axis=1) < 2)
            X = np.where(ok_[:, None], X, np.nan)
        rc, rn = X - Tc[:3, 3], X - Tn[:3, 3]; dep = rc @ Tc[:3, 2]
        par = np.degrees(np.arccos(np.clip((rc * rn).sum(1) / np.linalg.norm(rc, axis=1) / np.linalg.norm(rn, axis=1), -1, 1)))
        for j in np.nonzero(np.isfinite(X[:, 0]) & (dep > 0.5) & (dep < 60) & (par > 1))[0]:
            if m[j, 0] not in best or par[j] > best[m[j, 0]][1]: best[m[j, 0]] = (X[j], par[j])
    return {k: v[0] for k, v in best.items()}
def pnp(q, c, X, pq, nmap):   # query q's matched points against candidate c's map points -> edge, or None
    ok, rv, tv, inl = cv2.solvePnPRansac(X, pq, walks[wk[q]]["K"], None, reprojectionError=2.5, iterationsCount=1000, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < MIN_PNP: return None
    inl = inl[:, 0]; rv, tv = cv2.solvePnPRefineLM(X[inl], pq[inl], walks[wk[q]]["K"], None, rv, tv)
    Tcw = np.eye(4); Tcw[:3, :3] = cv2.Rodrigues(rv)[0]; Tcw[:3, 3] = tv[:, 0]; return edge(q, c, Tcw, len(inl), nmap)
def edge(q, c, Tcw, n, nmap):   # Tcw: c's walk frame -> query camera
    Tq = np.linalg.inv(Tcw) @ np.linalg.inv(walks[wk[q]]["Tbc"])   # query body in c's walk frame
    Tc_body = walks[wk[c]]["pose"](tof(wk[c], fi[c]))
    return dict(q=int(q), c=int(c), wq=int(wk[q]), wc=int(wk[c]), tq=tof(wk[q], fi[q]), tc=tof(wk[c], fi[c]),
                inl=int(n), Z=np.linalg.inv(Tc_body) @ Tq, nmap=nmap)
def pnp_win(q, c, fr, nmap):   # fr: [(keyframe, its matched map points, its pixels)], the query first, then its neighbours. One pose for all: their relative
    # poses come from the query walk's own estimate (cm over 1 s). A dark frame matches 15-25 map points, three frames reach the floor together.
    from scipy.optimize import least_squares
    K = walks[wk[q]]["K"]; Tq = cam(wk[q], fi[q])[0]; rel = [np.linalg.inv(cam(wk[k], fi[k])[0]) @ Tq for k, _, _ in fr]   # query camera -> frame k's camera
    def proj(T, X, Rl): x = (Rl @ T @ np.c_[X, np.ones(len(X))].T)[:3]; return (K @ x)[:2] / np.maximum(x[2], 1e-9), x[2]
    def count(T): return [(z > 0) & (np.linalg.norm(u - p.T, axis=0) < 2.5) for (k, X, p), Rl in zip(fr, rel) for u, z in [proj(T, X, Rl)]]
    best, bn = None, 0
    for (k, X, p), Rl in zip(fr, rel):   # a hypothesis from each frame alone, scored on all
        if len(X) < 8: continue
        ok, rv, tv, inl = cv2.solvePnPRansac(X, p, K, None, reprojectionError=2.5, iterationsCount=1000, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 6: continue
        T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv[:, 0]; T = np.linalg.inv(Rl) @ T; n = sum(m.sum() for m in count(T))
        if n > bn: best, bn = T, n
    if bn < MIN_PNP: return None
    ms = count(best); mk = lambda x: np.block([[cv2.Rodrigues(x[:3])[0], x[3:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    res = lambda x: np.concatenate([(proj(mk(x), X[m], Rl)[0] - p[m].T).ravel() for (k, X, p), Rl, m in zip(fr, rel, ms)])
    Tcw = mk(least_squares(res, np.r_[cv2.Rodrigues(best[:3, :3])[0][:, 0], best[:3, 3]], loss="soft_l1").x); ms = count(Tcw); n = sum(m.sum() for m in ms)
    if n < MIN_PNP or (sum(m.sum() >= 6 for m in ms) < 2 and ms[0].sum() < MIN_PNP): return None   # the floor, from at least two frames or the query alone
    return edge(q, c, Tcw, n, nmap)
def jobs_for(c):   # all queries that retrieved candidate c, matched against its map: pnp()'s arguments
    M = cmap(c); qs = np.nonzero((top == c).any(1))[0]; res = []
    if len(M) < MIN_PNP: return res
    ids = np.array(list(M)); X = np.array([M[k] for k in ids]); pc, dc = F[(wk[c], fi[c])]
    if lgt:   # the map points, filled up to their bucket with other points of c (real points, not dummies); matches to the fill are dropped
        ids = np.r_[ids, np.setdiff1d(np.arange(len(pc)), ids)[:up(len(ids)) - len(ids)]]
    pc, dc = pc[ids], dc[ids]
    for q in qs:
        fr = []
        for k in [q] + [k for k in (q - 1, q + 1) if WIN and 0 <= k < len(rows) and wk[k] == wk[q] and (wk[k], fi[k]) in F]:
            pq, dq = F[(wk[k], fi[k])]; m = match(pq, dq, pc, dc, wk[k], wk[c], up(len(X)))
            m = m[m[:, 1] < len(X)]; fr.append((k, X[m[:, 1]], pq[m[:, 0]].astype(np.float64)))
        if WIN and sum(len(x) for _, x, _ in fr) >= MIN_PNP: res.append((q, c, fr, len(M)))
        if not WIN and len(fr[0][1]) >= MIN_PNP: res.append((q, c, fr[0][1], fr[0][2], len(M)))
    return res
def edges_for(c): return [e for e in (pnp(*j) for j in jobs_for(c)) if e]
t0 = time.time()
if lgt:   # matching here on the GPU, the pose checks in threads beside it (OpenCV releases the GIL): they were half the time
    from concurrent.futures import ThreadPoolExecutor
    E, start = [], 0
    if os.path.exists(out + ".partial"):   # a stopped run's edges: go on after its last checkpoint
        E, start, nc = pickle.load(open(out + ".partial", "rb")); assert nc == len(cand), "the .partial file belongs to another candidate list"
    with ThreadPoolExecutor(8) as tp:
        fut = []
        for n in range(start, len(cand)):
            fut += [tp.submit(pnp_win if WIN else pnp, *j) for j in jobs_for(cand[n])]
            if n % 2000 == 0 or n == len(cand) - 1:   # checkpoint: a 4 h run was lost without one
                E += [e for e in (f.result() for f in fut) if e is not None]; fut = []
                pickle.dump((E, n + 1, len(cand)), open(out + ".partial.tmp", "wb")); os.replace(out + ".partial.tmp", out + ".partial")
                print(f"  candidates {n}/{len(cand)}, {len(E)} edges, {time.time() - t0:.0f} s, MPS {torch.mps.driver_allocated_memory() / 2 ** 30:.1f} GB", flush=True)
else:
    with mp.get_context("fork").Pool(10) as pool: E = [e for r in pool.map(edges_for, cand, chunksize=8) for e in r]
print(f"PnP {time.time() - t0:.0f} s: {len(E)} edges with >= {MIN_PNP} inliers from {nret} retrievals", flush=True)
for th in (30, 50, 100): print(f"  >= {th:3d} inliers: {sum(e['inl'] >= th for e in E)}")
pickle.dump(dict(edges=E, rows=rows, W=W, suf=suf), open(out, "wb"))
for f in F.files + [out + ".partial"] * bool(lgt): os.remove(f)
