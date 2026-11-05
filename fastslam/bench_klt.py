# bench_klt.py [n_frames]: GPU vs CPU (maslam/klt_tracks) KLT on R_01 cam0+cam1, every frame: ms/frame (image read apart),
# tracks, mean track length, active points per frame
import sys, time, numpy as np, cv2
sys.path.insert(0, "../maslam"); import klt_tracks, gpu_klt
B = "/Users/hari/paper/lamaria_data/training/R_01_easy"; n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
imgs = {c: [cv2.imread(f"{B}/R_01_easy/aria/cam{c}/data/{l.split()[1]}", 0) for l in open(f"{B}/camstamp_cam{c}.txt")][:n] for c in (0, 1)}
def stats(tr): L = [len(o) for o in tr.values()]; return f"{len(L)} tracks, mean length {np.mean(L):.1f} frames, {sum(L) / n / 2:.0f} obs/frame/cam"
for name, mk in (("CPU", lambda: klt_tracks.CamTracker()), ("GPU", lambda: gpu_klt.GpuTracker())):
    trk = {}; t0 = time.perf_counter()
    for c in (0, 1):
        tr = mk()
        for fi, im in enumerate(imgs[c]): tr.step(im, fi)
        if name == "GPU": gpu_klt.torch.mps.synchronize()
        trk.update({(c, k): v for k, v in tr.tracks.items()})
    dt = time.perf_counter() - t0
    print(f"{name}: {dt / n * 1e3:.1f} ms per frame (both cams) = {n / dt:.0f} FPS; {stats(trk)}")
