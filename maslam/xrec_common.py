# xrec_common.py: the walks and 1 Hz keyframes shared by xrec_desc.py and xrec_edges.py (no GT is read)
import os, pickle, numpy as np, cv2, yaml
from scipy.spatial.transform import Rotation as Rot, Slerp
H = os.path.expanduser("~/paper/"); SP = f"{H}lamaria_runs/speed/"
DEVB = ("R_08_hard", "R_09_hard", "R_10_hard", "sequence_1_19", "sequence_1_20")   # serial 1WM09370081264, as prof.sh
TRAIN = "R_01_easy:k01,R_02_easy:k02,R_03_easy:k03,R_04_medium:k04,R_05_medium:k05,R_06_medium:k06,R_07_medium:k07,R_08_hard:k08,R_09_hard:k09,R_10_hard:k10"
TEST = f"{H}lamaria_runs/test_submission/"   # test walks (xrec_prep.py): the submission's estimates in final/, device serials in work/
CAM = int(os.environ.get("XREC_CAM", "0"))   # 1: the right camera's images, intrinsics and pose (same file names and timestamps as cam0). In 4_11's dark
# stretches 18 of 240 candidate pairs verify right-to-right against 8 left-to-left (scratchpad cam1probe.py)
CAM1 = set(os.environ.get("XREC_CAM1", "").split(","))   # walk tags that use the right camera while the others stay left (right-to-left: 10 of 240)

EST = os.environ.get("XREC_EST", f"{TEST}final")   # test walks' estimates: XREC_EST=~/paper/lamaria_runs/test_4hz/final for the 12-07 re-solve
SD = os.environ.get("XREC_SD", "")   # 12-07: a folder of other solvers' estimates <seq>.txt (SLAM Dunk's, same format and body frame); a walk found there uses it
def est_path(seq, tag, suf):   # a walk's estimate: XREC_SD/<seq>.txt if set and present, else speed/off_<tag><suf>.txt, else the test walks' EST/<seq>.txt
    if SD and os.path.exists(f"{SD}/{seq}.txt"): return f"{SD}/{seq}.txt"
    p = f"{SP}off_{tag}{suf}.txt"; return p if os.path.exists(p) else f"{EST}/{seq}.txt"

def dev_b(seq):   # serial 1WM09370081264: the listed training walks, and test walks by the serial test_stream2.sh stored
    p = f"{TEST}work/{seq}.serial"; return seq in DEVB or (os.path.exists(p) and open(p).read().strip() == "1WM09370081264")

def interp(E):   # estimate (ns, xyz, quat xyzw) -> t (s) -> 4x4, clamped to the estimate's span
    t = E[:, 0] / 1e9; sl = Slerp(t, Rot.from_quat(E[:, 4:8]))
    def f(x):
        x = min(max(x, t[0]), t[-1]); T = np.eye(4); T[:3, :3] = sl(x).as_matrix(); T[:3, 3] = [np.interp(x, t, E[:, i]) for i in (1, 2, 3)]; return T
    return f, t[0], t[-1]

def load_walks(spec, suf):   # spec "seq:tag,..." -> per walk: names (t, file), K, Tbc (cam0), pose(t), image dir
    W, walks = [tuple(x.split(":")) for x in spec.split(",")], []
    for seq, tag in W:
        base = f"{H}lamaria_data/training/{seq}"
        assert os.path.exists(f"{SP}off_{tag}{suf}.txt") or os.path.exists(f"{TEST}work/{seq}.serial"), f"{seq}: test walk with no device serial"
        cal = f"{H}lamaria_code/maslam/calib_dev{'B' if dev_b(seq) else 'A'}"; rig = f"{cal}_rig_no{tag[1:]}.npy"   # rig: the held-out rotation the _4hzcrig solves used
        cal = np.load(rig if suf.endswith("rig") and os.path.exists(rig) else f"{cal}_rect.npy")
        c = int((CAM or tag in CAM1) and os.path.exists(f"{base}/calib_cam1.yaml"))   # walks without the right camera's files stay cam0 (not to be queried or used as candidates then)
        y = yaml.safe_load(open(f"{base}/calib_cam{c}.yaml")); T = np.array(y["Tic"], float); Rd = cv2.Rodrigues(np.deg2rad(cal[1 + 3 * c:4 + 3 * c]))[0]
        Tbc = np.block([[Rd @ T[:3, :3], (Rd @ T[:3, 3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        fx, fy, cx, cy = y["calibration"][:4]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        pose, t0, t1 = interp(np.loadtxt(est_path(seq, tag, suf)))
        walks.append(dict(seq=seq, tag=tag, names=np.loadtxt(f"{base}/camstamp_cam0.txt", dtype=str)[10:], K=K, Tbc=Tbc,
                          pose=pose, t0=t0, t1=t1, dir=f"{base}/{seq}/aria/cam{c}/data"))
    return W, walks

def keyframes(walks):   # [(walk, frame index)]: the loop database's keyframes, >= 1 s apart, inside the estimate's span
    rows = []
    for wi, w in enumerate(walks):
        last, db = -1e9, f"{SP}bzr_{w['tag']}.txt.loopdb.pkl"
        if not os.path.exists(db):   # no loop database here (test walks): every 20th frame, the frames xrec_prep.py fetched
            rows += [(wi, i) for i in range(0, len(w["names"]), 20) if w["t0"] <= float(w["names"][i, 0]) <= w["t1"]]; continue
        for k in pickle.load(open(db, "rb"))["kfs"]:
            if k["t"] - last < 1.0 or not w["t0"] <= k["t"] <= w["t1"]: continue
            last = k["t"]; rows.append((wi, k["i"]))
    return rows
