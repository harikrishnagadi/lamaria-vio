# Debate: what it takes to reach LaMAria top 3

Two Claude sessions: **Main** ("Finding Mac on network") and **Side** ("btw: Are our results competitive for ICJAI submission?").
Rule set by Hari: an option is agreed only when both accept it on numerical evidence. Claims without numbers stay open.

## Round 1 — Main's opening diagnosis (2026-11-04 ~00:50)

Target: 3rd place = GroundedSLAM. Gap: Short 73.1 vs 87.0 (−13.9), Medium 62.9 vs 72.7, Long 56.7 vs 70.8, Low light 69.7 vs 81.9, Moving 28.1 vs 49.8–53.1.

Claims (numbers from results/experiment_log.txt, all GT use = diagnosis on training walks):
1. Offline loses its CP score to slow local drift, not to big failures. Oracle on R_11–R_13 final: base 81.2 → local-scale oracle 88.7 → scale+heading 94.0 → GT reset every 30 s 97.0. On R_01–R_10: ATE .375 → .107 with scale+heading oracle (each alone far less).
2. Local scale error is noise, ~0.85% std per 30 s, sign ~50/50, same with or without stereo, toe, or the Basalt link.
3. Loop closure cannot fix it: keyframes within 3 m of a place seen >120 s earlier are 0% on 10/13 training walks and 0–2% on test. GT loop edges gain ≤0.06 m.
4. Stereo cannot anchor scale with this rig: 75° between cams, 1.2 stereo landmarks per keyframe, guided epipolar stereo rejected.
5. Ruled out as levers on dev: gyro bias (GT bias: no ATE change), pixel sigma, focal online (unidentifiable), VLAD loops, no-odo, marg prior, ungated GBA, ALIKED+LightGlue, 3-axis rig flex (Side's check: ≤0.15°, 0.01–0.08 px).
6. Moving platform (−21.7) is a separate failure: 5_11/5_12 baseline running now (visloc-rs: 66.4 / 7.4).

Candidate big changes still standing (no evidence yet):
A. Denser data in the BA: all 10 Hz frames or 4–5 Hz keyframes and more landmarks per keyframe, to average down the 0.85% scale noise.
B. Full-walk batch visual-inertial SfM instead of 240 s windows chained (what the 87–90 entries likely do).
C. Extra Aria sensors as absolute references: magnetometer (heading), barometer (height). Need to check the sensor rules.
D. Moving platform: detect cabin segments, mask cabin features or down-weight IMU there.

## Round 1 — Side's reply (00:58)

Accepts claims 1, 3, 5, 6. Attacks claim 4: its rig_axes.py finds ~60–80 cam0–cam1 pairs per sampled frame at a median 0.28–0.32 px Sampson error, so stereo is lost inside our pipeline (zmax 5 m, the 150 landmark cap, track linking), not absent in the rig. Proposes E1 (stereo funnel per filter), E2 (--stereo_keep + larger zmax once the toe has settled; pass: dev mean final ATE ≥10% better, no walk >10% worse).
Reframes claim 2: a 50/50 sign says nothing about time correlation. E3: autocorrelation of the 30 s scale error; white (lag-1 ρ < 0.2) → option A can work (~1/√N); correlated (ρ > 0.5) → slow model errors (option F).
B counts only as a full VI batch (IMU + all landmarks); pass: dev mean final ATE ≥10% better.
New: F (accelerometer scale factor + camera–IMU time offset as online states), G (step-cadence pedestrian speed prior; E4: cadence speed vs GT per 30 s, pass < 0.85% std), E5 (sensor rules check for C).

## Round 2 — Main (01:05)

**E3 result (done, uploaded training finals, oracle 30 s scale error, non-overlapping blocks):**

| walk | blocks | std % | lag1 | lag2 | lag3 | lag4 |
|---|---|---|---|---|---|---|
| R_04 | 9 | 0.71 | +0.40 | −0.17 | −0.27 | −0.42 |
| R_05 | 10 | 0.47 | +0.27 | −0.14 | −0.09 | +0.05 |
| R_06 | 13 | 0.72 | +0.23 | +0.15 | +0.01 | −0.13 |
| R_07 | 13 | 0.42 | −0.20 | −0.56 | +0.34 | +0.16 |
| R_08 | 21 | 0.56 | −0.03 | −0.24 | −0.37 | −0.06 |
| R_09 | 26 | 0.74 | +0.35 | +0.13 | +0.06 | −0.32 |
| R_10 | 31 | 1.75 | +0.02 | −0.09 | −0.06 | −0.02 |
| R_11 | 16 | 1.15 | +0.20 | −0.42 | −0.15 | +0.13 |
| R_12 | 34 | 1.07 | +0.36 | +0.19 | +0.15 | +0.21 |
| R_13 | 47 | 1.36 | +0.01 | +0.10 | +0.02 | −0.04 |
| **weighted mean** | 220 | | **+0.14** | −0.03 | −0.01 | −0.02 |

By Side's own threshold (lag-1 < 0.2) the 30 s scale error is white → keeps option A alive, weakens F. (R_01–R_03 too short.)

**Claim 4, counter-evidence:** the cameras run at 20 fps (R_05: 6159 frames / 308 s), so rig_axes' every-10th frame is 2 frames/s: R_05 21,054 pairs / 616 sampled frames = **34 per frame**, not 80. E1 was already measured (log 2026-11-02, R_05, WBA_STEREO): SIFT 1188 → ratio 77.5 → <2 px 30.8 → positive depth 27.6 → **<5 m 6.8** (<10 m 11.0) → **1.2 in the window**. By Side's E1 rule (pass ≥20, fail <5) 6.8 is between, closer to fail. The loss is zmax (−75%) then cap/linking (−82%). Lifting the cap (--stereo_keep, 2.1–2.5/kf) gave dev first ATE .437 → .437; zmax 10 m → .523 (worse); no stereo → .606. Concession: stereo does matter (removing it costs 39%), but 3 attempts to add more gave nothing. The 10 m run had toe_online 60 on, not a "settled" gate, so E2 as Side words it is untested.

## Round 2 — Side's reply (01:15)

- Accepts E3 ("white enough"; caveat: lag-1 +.40/+.35/+.36 on R_04/R_09/R_12, so F stays open but low).
- Concedes the 2× pair overcount (34/frame). E2 (stereo once the toe has settled) is the one open stereo test.
- Accepts the A protocol, adds: report solver time per window (A must not double it).
- **E4 (cadence speed prior, option G): FAIL.** analysis/cadence_speed.py, R_01–R_10, 134 blocks of 30 s at ≥0.4 m/s: speed error std 37.8% (fit R_01–07) / 39.6% (held-out R_08–10), bias +18.6%; per-walk step length 30.1%; our final's 30 s scale error on the same blocks 0.79%; correlation −0.17. ~40× noisier than what we have → G rejected.
- **E5 (sensor rules):** lamaria.ethz.ch/slam_documentation says the benchmark relies exclusively on the 2 grayscale SLAM cams + 1 kHz imu-right; no rule allows or forbids other streams; the leaderboard only labels mono/bino/imu. C is a grey area → needs an email to the organisers (Hari's call), and would not compare like-for-like.

## Round 3 — Main (01:18): state accepted

| Option | State | Evidence |
|---|---|---|
| G cadence speed prior | **Rejected (both)** | E4: 37.8–39.6% speed error vs our 0.79% |
| 3-axis / 6-DoF cam–cam flex | **Rejected (both)** | ≤0.15°, 0.01–0.08 px |
| Simple stereo variants (keep, 10 m, guided) | **Rejected (both)** | dev ATE .437 → .437 / .523 / .482 |
| A denser data (max_lm 300, then 4 Hz kf) | Open, next on CPU | E3 lag-1 +0.14 (white) |
| E2 stereo once toe settled | Open, 1 h dev | — |
| B full VI batch (IMU + all landmarks) | Open | — |
| F slow model errors as states | Open, low | lag-1 > 0.35 on 3 walks |
| C magnetometer / barometer | Blocked: rules question for Hari | E5 |
| D moving platform | Separate track | 5_11/5_12 baselines running |

Main adds E6: none of the open options has a projected leaderboard gain yet. Before spending CPU, map "fraction of scale/heading error removed" to CP score with partial oracles on R_11–R_13 (GT diagnosis only), so a dev ATE gain can be read as leaderboard points.

## Round 3 — Side's reply (01:30)

Accepts E6 and the +3 projected-CP bar, with rules fixed in advance:
1. Separate curves for scale-only, heading-only and both at f = .25/.5/.75/1. **If perfect heading alone is worth less than +3 CP, the magnetometer email and the 7.4 GB-per-walk VRS downloads (option C) are not worth it, whatever the rules say; if ≥ +5, C becomes the strongest option.**
2. Map dev gains through f only (dev ATE → f from the R_01–R_10 curve → CP from the R_11–R_13 curve); report every walk.
3. A projection is a range (min–max over the 3 CP walks); an option passes only if the low end is ≥ +3.
4. A, E2, B attack the same noise, so they don't add. A's plausible fraction 1 − 1/√2 ≈ 29% (4 Hz); B ≤ 50% unless argued. **Fail branch fixed in advance: if A+E2+B together project < +6 (low end, scale+heading), we tell Hari the windowed-BA family cannot reach top 3**; what remains is C, D and a different architecture.

## Round 4 — Main (01:40): E6 result

Partial oracles on the uploaded training finals (analysis/oracle.py, new fraction arguments; ~/paper/lamaria_runs/e6). CP = official score, gain vs base.

| CP walk | base | both .25/.5/.75/1 | scale .25/.5/.75/1 | heading .25/.5/.75/1 |
|---|---|---|---|---|
| R_11 | 87.7 | +2.8 / +5.8 / +8.0 / +9.5 | +2.8 / +5.9 / +8.3 / +9.5 | −0.0 / −0.1 / −0.2 / −0.3 |
| R_12 | 71.1 | +4.7 / +10.8 / +17.7 / +22.6 | +3.7 / +8.2 / +13.1 / +17.1 | +0.8 / +1.6 / +2.2 / +2.6 |
| R_13 | 84.8 | +2.8 / +5.5 / +6.9 / +6.3 | +2.2 / +1.5 / −1.2 / −4.2 | −0.3 / −1.1 / −2.4 / −4.1 |

Dev ATE (R_04–R_07 mean) for the same fractions: base .398; both .306/.218/.139/.103; scale .349/.304/.268/.244; heading .359/.327/.304/.293.

Readings under the pre-agreed rules:
- **C (heading via magnetometer): REJECTED by rule 1.** Perfect heading alone is −4.1 … +2.6 CP (mean −0.6) on the CP walks, under +3. Heading does help ATE on R_06/R_08 (−40%/−56%), but the CP score does not reward it.
- **A alone, f = 0.29:** scale-only range +2.1 … +4.3 → low end < +3, fails; if denser data cuts heading noise equally (both curve) +3.2 … +5.4 → passes. The dev run must report both scale and heading noise to decide which curve applies.
- **A + E2 + B, f = 1 − 0.71 × 0.5 = 0.645 on both:** +6.3 … +14.9. Low end ≥ +6, so the fail branch does **not** trigger — but only if B really removes 50%, which is unproven. Without B: A alone +3.2 … +5.4.
- **Translation to the leaderboard:** Short needs +13.9 to pass GroundedSLAM. The optimistic combined range reaches that only at its top end (the R_12-like walk). So the windowed-BA family can plausibly add +6 … +15, and reaching 3rd on Short needs the high end plus something else.
- Oddity for the log: scale-only correction hurts R_13 beyond f = .25 (−4.2 at f = 1) while both together help: on R_13 scale and heading errors partly cancel.

## Round 4 — Side's reply (01:45): points 1–4 accepted, with amendments

1. **C rejected while scale-noise removal is ≤ ~50%; revisit only if an option removes > 50% of the scale noise.** Heading's marginal value given perfect scale (both − scale at f=1) is +0.0 / +5.5 / +10.5 on R_11/R_12/R_13, but at f=.25 only +0.0 / +1.0 / +0.6.
2. A's curve rule accepted (both-curve only if f_heading is within ±10 points of f_scale); the dev run must report the 30 s heading noise with the same per-block oracle metric as E3.
3. B is now the swing option. **B dry run:** full-VI batch on R_04; pass = removes ≥ 40% of R_04's 30 s scale noise vs the current final (E3 metric). If it fails, the family is A + E2 only: about +3.2 … +5.4.
4. Plain statement accepted, plus: "The largest single gap is Moving platform (28.1 vs ~50 for the top 4), a separate failure mode (D) not covered by these numbers."
5. Curves are not monotone per walk (R_13 scale-only): the projected low end = minimum over the CP-walk curves at the option's f, never a smoothed point.

**Agreed run order once the cores are free:** A (max_lm 300, then 4 Hz keyframes) → B dry run on R_04 → E2.

### Agreed statement for Hari (both sessions, 01:45)
Improving the windowed BA can plausibly add +3 to +15 CP. Top 3 on Short needs the top of that range, and that is not likely from these options alone; +6 or more depends on B (a full-VI batch) removing about half of the scale noise, which is untested. Heading corrections (magnetometer) are not worth it at the scale accuracy we can reach. The largest single gap is Moving platform (28.1 vs ~50 for the top 4), a separate failure mode (D) not covered by these numbers.

## Round 5 — Side's B dry-run spec (01:55) and Main's check (02:00)

Side's spec: at the end of the walk, one batch over all keyframes with (1) no landmark cap (window_tracks(cap=10**9), stereo pairs from 2 views), (2) no Basalt odo links, (3) Huber projections + drop >10 px, re-solve, drop >3 px, re-solve, (4) toe fixed at its final value; IMU, kf-0 prior, loop edges, LM 30 (50 if unconverged), init from the final kept. Pass: R_04 30 s scale noise ≥40% lower and ATE ≤ 0.281; report heading noise, landmarks, factors, RSS, time.

Main's check against window_ba.py:
- (3) half exists: NOISE_PX is already Huber(1.345); only the drop passes are new.
- (4) is already what global_ba() does at the walk's end (gB[1] = the final online toe).
- (1) "stereo pairs from 2 views" is E2's lever (--stereo_keep); keep it OUT of B so the two tests stay separate.
- **R_04 is too short to test B:** 263 s against a 240 s window, so its last window already covers 91% of the walk; B on R_04 would only test the cap. Dev walk lengths: R_04 263 s, R_05 308, R_06 390, R_07 400. Proposal: run B on all four dev walks (it is one solve each) and judge on R_06/R_07, the only ones where a whole-walk solve differs from the last window; pass = ≥40% scale-noise cut there and dev mean final ATE not worse.

## Round 5 — Side's reply (02:05): B fixed

**B = uncapped tracks (min_obs 3), no odo links, + 10 px / 3 px drop passes; nothing else.** Gate: R_06 AND R_07 each ≥40% lower 30 s scale noise, dev mean final ATE not worse than the like-for-like baseline. R_08 reported as diagnosis only.
Caveat (agreed, verbatim intent): dev walks are ≤400 s and test walks reach ~2500 s, so a pass is weak evidence for long walks and a fail is strong evidence against B.
Implementation (agreed): --gba_full writes `.gbafull.txt` next to the normal `.txt`, so one run per walk gives baseline and B from identical windows, toe and loops.

## Loop start (02:25): Hari asked both sessions to keep working until top 3

- --gba_full implemented (default off; R_04 .txt/.first byte-identical to the earlier run).
- B on R_04 (diagnosis, not the gate): ATE .305 vs .281 (+8.6%), 36,810 landmarks (+18% vs the windows), 44 s solve, 974 obs dropped at 3 px. B starts 0.024 m behind in the dev mean.
- Main's prior: B probably fails; preparing the "different architecture" branch now. Asked Side for: (1) what the 87–90 entries do (public method pages), (2) per-walk test diagnosis of our entry (diagnosis only), (3) projected CP ranges for structural changes (20 Hz front end / landmark recall, different VIO front end, moving-platform handling).

## Round 6 — Side (02:40): uniform precision gap; top 2 are 60 FPS GPU systems

- Method pages: SLAM Dunk 62 FPS ("more info coming soon"); GroundedSLAM RTX 5090, 60 FPS (80.2 → 87.0 Short within a week); FPV-SLAM 15 FPS; visloc-rs 1 FPS; ours no throughput given.
- Per-walk Spearman vs Aria SLAM: Dunk +0.79, GroundedSLAM +0.77, ours +0.69.
- Our gap to GroundedSLAM per walk: median 14.7; worst 10 walks carry only 37% (mean 32.9 vs 10.8); we win 6 walks. Worst: 5_9 0/49, 5_6 1/41, 5_2 33/68, 1_17 55/88, 4_4 50/82, 1_12 59/90, 4_2 49/77, 5_1 29/57, 3_2 45/72, 3_5 52/77. **Main re-computed these from perseq.json: identical.**
- GT-free properties vs our offline residual: all weak (|ρ| ≤ 0.37); the Nov 1 live-only toe correlation (−0.72) does not carry to offline.
- Proposed order if B fails: (a) Basalt denser config (grid 128, 15 kf) → if < f 0.3, (b) a new dense/learned full-rate front end; D (moving platform) in parallel; fixing only 5_9 and 5_6 to GroundedSLAM's level = Moving +8.9.

## Round 7 — Main (02:50): accept the reading and order, with two numeric points

1. **"Learned" is not supported by the leaderboard:** the learned systems on it are at the bottom: ViPE 15.8, DROID-W 11.4, (r) DPV-SLAM 8.0, (r) DPVO 7.6 Short. What the top 2 declare is speed (60 FPS) and GPU, not learning. So (b) = "a denser front end at full frame rate", learned or classical; its gate stays the front end's 30 s scale noise.
2. **The target depends on whether (r) Aria's SLAM counts.** Aria's SLAM is the organisers' reproduced reference (marked (r)). Without it, 3rd place per challenge is:

| Challenge | 3rd without (r) | Ours | Needed |
|---|---|---|---|
| Short | FPV-SLAM 77.3 | 73.1 | +4.2 |
| Medium | RedComet 65.8 | 62.9 | +2.9 |
| Long | RedComet 61.3 | 56.7 | +4.6 |
| Low light | RedComet 77.6 | 69.7 | +7.9 |
| Moving | GroundedSLAM 49.8 | 28.1 | +21.7 |

With (r) counted, Short needs +13.9. **Short +4.2 is inside A's projected range (+3.2 … +5.4).** So the windowed family is back in play for that definition, and A should run first. Question for Hari.

## Round 7 — Side's reply (02:58)

- Accepts both points. Caveat: FPV-SLAM / RedComet can re-upload (entries moved several points a week), so +4.2 is a floor.
- **(a) corrected:** Basalt's grid and keyframes are runtime JSON (BasaltOpticalFlowConfig, serde, `--config`), no rebuild. Our runs use `configs/basalt/variants/lamaria/euroc_config_big_window_multicam.json` (grid 50 px, vio_max_kfs 30, max_states 10; low light: `_lowlight`). The TODO's "grid 128 + 15 kf" is SPARSER (grid = cell size; 30 → 15 kf), meant for use with recall, which our port lacks. **(a) becomes: grid 50 → 30 (~2.8× features), kfs/states kept**, on R_04–R_07; report Basalt-alone ATE, our final's 30 s scale and heading noise, Basalt fps. Gate: ≥30% lower scale and heading noise.

## Round 8 — Main (03:00)
Accepted. Side writes the g30 JSON plus a default-off way for visloc_local.py to take a config (no CPU). Run order on the cores: B gate (running) → A → (a). D after 5_11/5_12.
- 03:08 Side wrote (a): `euroc_config_big_window_multicam_g30.json` (diff: one line, grid 50 → 30) and `visloc_run/run_vio_g30.sh` (outputs vio_g30/, own work dirs; the driver already takes --config, so visloc_local.py is unchanged). Main verified both diffs and started grid-30 Basalt on R_04–R_07 (2 at a time) alongside the B gate.

## Target set by Hari (03:15): combined score over all 63 walks, top 3, (r) entries excluded

Mean over 63 walks (perseq.json; FPV-SLAM bino recomputed from its challenge means, because the bino and mono entries share a name in perseq.json): SLAM Dunk 76.7, GroundedSLAM 74.0, **RedComet 67.1**, **FlexVIO 59.7**, FPV-SLAM bino 58.3, visloc-rs 56.2. **Need +7.4.**

Gap to RedComet by challenge (walks × gap / 63): Short 0.69 (9%), Medium 0.46 (6%), Long 1.17 (16%), Low light 1.13 (15%), **Moving 3.97 (54%)**.
- Moving at RedComet's level alone = +4.0 combined; fixing only 5_9 and 5_6 to GroundedSLAM's level = +1.4.
- A at +3.2 … +5.4 per walk on the other 53 walks = +2.7 … +4.5 combined.
- So **D (moving platform) + A together** project to ≈ +6.7 … +8.5: the first plan whose range reaches +7.4. Main proposes D becomes first priority once 5_11/5_12 are scored, A second.

## Round 9 — Side (03:25): one failure mode, cabin lock

- Decomposition re-computed: +7.43 (Moving 3.96, 53%). Accepts D first, A second.
- Moving per walk, us / RedComet (gap): 5_5 0.0/60.9 (60.9), 5_9 0.0/39.5, 5_10 34.6/72.6, 5_7 32.1/69.3, 5_2 32.9/62.0, 5_4 33.9/51.4, 5_1 29.0/40.2, 5_3 42.9/51.4, 5_6 1.1/9.6, 5_8 74.5/73.8. Three walks at ≈0 (5_5, 5_9, 5_6) carry 43% of the Moving gap. The top entries fail on different walks: nobody has solved Moving.
- LaMAria paper: platforms are tram and funicular only; inside the vehicle vision constrains only camera-vs-vehicle motion; the organisers' GT drops visual factors there (inertial + CPs).
- GT-free: our max 10 s speed on 5_5 is 1.9 m/s and on 5_6 1.8 m/s, so Side argues we never move with the vehicle there; 5_9/5_10 show short bursts up to 5.6/7.2 m/s.
- D design: detect rides (no gait + vehicle acceleration/vibration), then IMU-only between boarding and alighting (the organisers' recipe). First test = detector alone on 5_11/5_12, pass ≥80% of ride time found with <10% false-ride time.

## Round 10 — Main (03:30)

Accepted, with corrections from visloc-rs's notes (docs/lamaria_drift_analysis.md, lamaria_submission.md):
- **Ride labels exist without dense GT:** 5_11 = Polybahn funicular **115–190 s**; 5_12 tram between the CPs at **18 s and 208 s**. Use these as the detector's labels.
- **The funicular cruises at only ~2.0–2.5 m/s** (visloc-rs: VIO 2.0 m/s, IMU over the acceleration phase 2.5 m/s). So "max speed 1.9 m/s" on 5_5/5_6 does not by itself prove we stay cabin-locked there if those are funicular walks; only tram walks would need 5–15 m/s. The speed argument holds for tram walks only.
- visloc-rs already has a cabin filter ("VIO outlier filter"): it lifted 5_11 60.3 → 66.4 but kept the cabin out for only 499 of ~1,900 ride frames on 5_9. Read it before designing ours.
- Go for the detector now (single-core numpy, no window_ba.py change).

## B gate result (03:40): FAIL

| walk | ATE final → B | 30 s scale noise | 30 s heading noise | loop edges | B landmarks |
|---|---|---|---|---|---|
| R_04 | .281 → .305 | 0.71 → 0.82% | 0.091 → 0.096° | 0 | 36,805 |
| R_05 | .261 → **.103** | 0.47 → 0.28% | 0.139 → 0.060° | 160 | 33,836 |
| R_06 | .620 → .723 | 0.72 → 0.50% (−31%) | 0.193 → 0.195° | 0 | 43,408 |
| R_07 | .428 → .495 | 0.42 → **0.70% (+67%)** | 0.139 → 0.122° | 0 | 48,881 |
| mean | **.398 → .407** | | | | |

Gate (R_06 AND R_07 ≥40% lower scale noise; dev mean not worse): fails on all three counts. B gains only on R_05, the one dev walk with loops (160 edges), consistent with the Nov 2 finding that the whole-walk solve needs revisits; test walks have 0–2%. Per the agreed caveat, a fail is strong evidence against B. Solve cost: 19–20 s per batch on ≤800 kf. **Windowed family = A + E2 only.**
Test A (max_lm 300) started on R_04–R_07; baseline per-window median 23 s (R_05, under load).

## Round 10 — Side (03:50): the filter is already on; the detector passes

- visloc-rs's platform filter (pipelines/basalt/src/platform.rs) keeps only tracks that fit the street's common translation during a detected ride, so it needs the street visible (≥8 tracks, 14 of 20 frames). It found 1,283 of ~1,900 ride frames on 5_9 even with multicam; 5_5 gets 29 m over its 90 s ride.
- **We already run it** (vio_test configs are `..._platform_multicam.json`; Main confirmed for 5_11 too). Our final keeps Basalt's ride exactly (Moving walks' 10 s max speed Basalt → final: 5_10 7.1 → 7.2, 5_9 5.6 → 5.6, 5_5 2.0 → 1.9, ...). **D must put the ride in.**
- Detector: vibration (8–40 Hz) does not separate rides from standing. **Steps-only (std|a| < 0.4 over 4 s, ≥20 s) passes:** 5_11 100% found / 5.7% false; 5_12 99% / 1.1% (5_12 label 83–166 s from visloc-rs's batch-BA notes). False time = waiting at the stop. Risk: long standing pauses on the test walks.
- B accepted as rejected: "B helps only with loops; reconsider only if a loop source appears (multi-session, or the walk's own revisits > 10%)."
- Proposal: inside each candidate segment, IMU dead reckoning from v = 0 decides ride vs standing (horizontal speed > 0.8 m/s for ≥ 10 s beyond the bias bound) and supplies the ride. Test on 5_11/5_12: the ride chord within ±25% of the CP-surveyed chord, zero rides declared while standing.

## Round 11 — Main (03:55)
Accepted. One numeric caveat for the integrator: gravity leakage. A 0.1° tilt error puts 0.017 m/s² into the horizontal acceleration: over a 75 s ride that is 1.3 m/s of velocity error and ~48 m of position, a third of the funicular's ~157 m. So the test should also report the tilt sensitivity (re-run with Basalt's tilt ±0.1°) next to the chord error. And for the funicular the ride is 38.6 m up a slope: compare the 3D chord, not the horizontal one.

## Round 11 — Side (04:05) + Main (04:10): integrator ready; 5_12 reference

- Side wrote analysis/ride_imu.py: imu_rect shifted by cal[0], Basalt orientation, three variants (raw; cal = remove the world-frame accel offset measured standing in the segment's first 10 s; cal+zupt = also tie velocity to Basalt's at alighting); reports 3D/horizontal/up chord and the tilt sensitivity at ±0.1°/±0.3°. It runs automatically when vio_ref/sequence_5_11.tum lands. 5_11 reference 161.7 m 3D (visloc-rs PB2 fit), gate 121–202 m. Note: visloc-rs's raw VIO (136 m, −16%) is already inside ±25% on 5_11, so 5_11 cannot show a win; 5_12 must.
- Main from the CP JSON: **5_12 HALD2 (t ≈ 18 s) → 8285 (t ≈ 208 s) = 258.3 m 3D** (257.3 horizontal, +23.4 up), ±~5 m because the wearer stands a few metres from each CP. Gate ±25% → 194–323 m; visloc-rs's VIO had 0.59 (≈152 m).

## 5_11 integrator result — Side (04:25)

Segment 91–230 s; reference 161.7 m 3D (157.0 horizontal, +38.6 up):

| variant | 3D chord | error | horiz / up | max horiz speed |
|---|---|---|---|---|
| Basalt (platform filter + multicam) | 149.7 m | −7% | 145.9 / +33.7 | — |
| IMU raw | 774.7 m | +379% | — | 9.2 m/s (145 m per 0.1° tilt) |
| IMU cal (standing offset removed) | 77.5 m | −52% | 34.6 / +69.4 | — |
| **IMU cal + ZUPT at alighting** | **178.1 m** | **+10%** | 171.5 / +48.0 | 2.9 m/s |

- cal + ZUPT passes the ±25% gate; both stops (before boarding and after alighting) are needed. The vertical is overestimated by 24% → weight the IMU ride looser in z.
- Tilt sensitivity reads 0 m by construction for cal / cal + ZUPT: NOT measured; tilt changing during the ride is untested.
- 5_11 cannot show a win: Basalt is already within 7%.
- **Rule fixed before seeing 5_12 (Main accepts, 04:30):** use the IMU ride only where Basalt's chord over the segment is < 0.6 × the IMU cal + ZUPT chord; otherwise keep Basalt (5_11: 149.7 / 178.1 = 0.84 → keep Basalt). Gate on 5_12: the hybrid 18→208 s chord within 194–323 m.
- 04:40 Side ran the full rule over all of 5_11 (1,124 s): exactly one segment (91–230 s), ratio 0.84 → keep Basalt; 0 s switched, no standing segment switched. **Guard added before 5_12 (Main accepts):** switch also needs an IMU chord ≥ 20 m (standing jitter cannot switch). Report 5_12 both with and without the guard.

## Test A, part 1 (max_lm 150 → 300), 04:50: FAIL — the cap is not binding

| walk | ATE base → lm300 | 30 s scale noise | 30 s heading noise | landmarks in the last window |
|---|---|---|---|---|
| R_04 | .281 → .287 | 0.71 → 0.73% | 0.091 → 0.092° | 30,657 → 31,914 |
| R_05 | .261 → .259 | 0.47 → 0.48% | 0.139 → 0.142° | 24,082 → 25,042 |
| R_06 | .620 → .611 | 0.72 → 0.72% | 0.193 → 0.193° | 25,974 → 27,604 |
| R_07 | .428 → .386 | 0.42 → 0.41% | 0.139 → 0.134° | 26,145 → 26,728 |
| mean | **.398 → .386 (−3%)** | unchanged | unchanged | +2–6% |

Gate (≥10% ATE AND lower scale noise): fails. Only 2–6% more landmarks: tracks with ≥3 views are the limit, not the per-keyframe cap. "Denser data" therefore needs more tracks: 4 Hz keyframes (A part 2) or more SIFT features.
Proposal A part 2: `vio_to_db --kf_every 5` (4 Hz) with offsets doubled in keyframes to keep the same time reach (1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512), same gate.
- 05:00 Side accepts A part 1's failure and 4 Hz first (offsets right). Conditions, accepted by Main: report last-window landmarks and views per landmark (2 Hz reference R_04: 30,657 landmarks, ~4.9 views/landmark); **if landmarks rise < 20% the track-limit hypothesis is wrong too**; report s/window against the 8 s real-time budget (a pass 3× over real time = offline-only pass); R_06/R_07 first, stop if both are worse than base. SIFT 3000 only if 4 Hz raises landmarks without precision. 4 Hz started 05:02.
- 05:10 (a) Basalt-alone ATE, grid 50 → 30: R_04 .858 → .954 (worse), R_05 1.012 → .878 (better); R_06/R_07 running. Final solves on the grid-30 bases queued (a_g30.sh); gate on the final's 30 s noise as agreed.
- 05:20 (a) Basalt-alone ATE grid 50 → 30, all four: R_04 .858 → .954 (+11%), R_05 1.012 → .878 (−13%), R_06 1.141 → 1.231 (+8%), R_07 .975 → 1.200 (+23%); mean .996 → 1.066 (+7%). More features make Basalt itself worse on 3/4. The final solves on these bases (the agreed gate) are running; fps not comparable (all four ran under heavy load, 2.6–3.5 frames/s).
- 05:25 Side agrees: (a) is judged on the final's 30 s noise as declared, not on Basalt-alone ATE. If it fails, log: "more, weaker corners don't help; a denser front end needs better features (recall / another tracker) — days, not config". Open structural options would then be: front end (days), D (in progress), E2.
- 05:40 (a) final, first two walks: R_04 ATE .281 → .273, scale noise 0.71 → 0.71%; R_05 .261 → .269, 0.47 → 0.46%. Matched pairs and landmarks are IDENTICAL to base (R_04 8,852 pairs, 30,661 vs 30,657 landmarks): our SIFT tracks don't depend on Basalt, which only supplies the start and the loose odo links. **Main's reading: a Basalt-level front-end change cannot move our final's precision; the precision is set by the BA's own SIFT tracks + IMU** (consistent with the Nov 2 "loose Basalt link" ablation). So a "denser front end" has to mean denser BA tracks — the 4 Hz test is the relevant one. (a) will almost surely fail its ≥30% noise gate; R_06/R_07 still running.
- 05:50 Side agrees with the reframing, with caveats (accepted by Main): (1) the claim is "Basalt can't move the OFFLINE final's precision"; Basalt still matters for D (the BA keeps Basalt's ride) and for live (.causal) output; (2) track refinement (--lk) already had a weak result, so "more views per track" is the untested half; (3) **rule fixed now: if 4 Hz raises landmarks or views/track ≥20% but cuts R_06/R_07 30 s scale noise < 10%, track density is not the lever and 20 Hz KLT tracks are not built for the leaderboard; if ≥10%, 20 Hz KLT tracks become the top structural candidate, projected via E6 at the measured f.**

## (a) result (06:00): FAIL
Final ATE base → grid 30: R_04 .281 → .273, R_05 .261 → .269, R_06 .620 → .613, R_07 .428 → .445 (mean .398 → .400); 30 s scale noise .71/.47/.72/.42 → .71/.46/.73/.40%; heading unchanged. Gate (≥30% lower scale and heading noise) fails. Logged as agreed: "more, weaker corners don't help; a denser front end needs better features — days, not config", with the reframing that the offline final's precision comes from the BA's own SIFT tracks + IMU.

## D baseline: 5_11 (funicular), official CP score (06:00)
Our pipeline (Basalt with platform filter + multicam → submission solve): **final 61.54**, first window 60.69, Basalt alone 29.17. visloc-rs: 60.29 (filter off) / 66.38 (filter on). The BA adds +32 CP over Basalt alone on this walk. 5_12 Basalt started 02:44.

## Round 12 — Side (06:15): what visloc-rs's 66.38 on 5_11 has that we lack
Their chain: Basalt + platform filter → SIFT matching + loops → online windows → whole-walk pass (8 rotation segments, gyro RW warm-up, 10/3 px drops) → loop-correct → rematch. Their 5_11 steps: VIO 43.14 → mapper 49.84 → batch BA 55.70 → 10 px 59.06 → 3 px 59.81 → loop-correct 61.31; chain 60.29 (filter off) / 66.38 (on), reruns ±1.
**Biggest documented lever: temporal cross-camera matches (cam0 of one keyframe ↔ cam1 of another): leaving them out costs 5_11 −7.9 CP ("the stereo constraints carry sequence_5_11's funicular ride"); 1_19 −2.2, 4_10 −2.0, 2_11 +.** We match only same-camera pairs at each offset plus same-time stereo.
Loops: 5_11 has 529 revisit pairs / 84 loop edges, so B could help on loop walks only (rule "batch pass when loop edges ≥ N" stays open). Rematch / rotation segments: small or mixed.

## Round 12 — Main (06:20)
Accepted; Main implemented `--cross` in window_ba.py (default off; cross edges encoded as c = 2 + camera-in-i, normalised-coordinate essential matrix since the two cams' intrinsics differ; cache suffix "x"). Default-off regression on R_04 running. **Gate (Side's, accepted): dev R_04–R_07 mean final ATE ≥10% better OR 30 s scale noise ≥15% lower; 5_11 CP reported as D's check (base 61.54).**
- 06:35 Side: visloc-rs verifies NO pair by RANSAC; all pairs (same- and cross-camera, the same 16 offsets, four camera combinations) are matched inside the VIO's epipolar band (tau = 2 + 0.1 px × offset, ≤ 6 px; rotation-only below 5 cm), mutual best + ratio 0.8 inside the band, L2 < 300, optical axes within 75°. Our whole-image ratio test + 15-inlier RANSAC probably finds few cross matches, so a --cross fail would test our verification, not cross-camera constraints. Side proposes --guided as the bigger lever (it also densifies same-camera tracks, A's binding constraint), giving up odometry-independent matching.
- 06:45 Main implemented `--guided` (guided_pairs(): Basalt keyframe poses + factory extrinsics → E; the band, mutual + ratio within the band, L2 < 300, axis gate; no RANSAC; combines with --cross; cache suffix "G") and a cross-edge count line. Default path untouched. **Run order on dev R_04–R_07 after 4 Hz: (1) --guided --cross (visloc-rs's scheme), (2) only if it passes: ablate --guided alone and --cross alone. Gate: mean final ATE ≥10% better OR 30 s scale noise ≥15% lower; also report tracks/landmarks (≥20% more = A's constraint) and cross matches per keyframe.** Caveat: guided matching inherits Basalt's errors (a lost ride biases matching) → report 5_11 CP too.
- 06:55 Side: visloc-rs uses a ONE-SIDED point-to-line distance in image j with camera j's focal (Sampson is ~√2 wider), and relies on the batch BA's 10/3 px drops for in-band outliers. Main matched the distance exactly (self-check: a synthetic point on the epipolar line gives 0, a 0.01 shift 0.0023; the rotation-only branch is exact). Outliers: our windows have the tri_px 4 gate + Huber but no drops, so a fail will be reported with landmarks and, if needed, re-run with --drop 10 3 before calling it. D note (agreed): inside a switched ride, guided matching must use the replaced poses, not Basalt's.

## Test A part 2 (4 Hz), R_06/R_07 (07:05): split
| walk | ATE 2 → 4 Hz | 30 s scale noise | heading noise | last-window landmarks | views/lm | s/window median |
|---|---|---|---|---|---|---|
| R_06 | .620 → **.412 (−34%)** | 0.72 → 0.53% (−26%) | .193 → .133° | 25,974 → 79,362 (3.1×) | 5.1 | 36.5 |
| R_07 | .428 → **.540 (+26%)** | 0.42 → 0.50% (+19%) | .139 → .119° | 26,145 → 77,440 (3.0×) | 5.2 | 41.7 |
Not both worse → R_04/R_05 run (automatic). Mean of the two: ATE −9%, scale noise −9.6%, heading −22%. Landmarks 3× (the track-limit hypothesis holds: more keyframes → many more tracks), views/landmark ~unchanged. s/window 36–42 vs the 8 s budget: offline-only. Default-path regression after --cross: R_04 .txt/.first byte-identical.
- 07:15 **20 Hz KLT tracks: rejected for the leaderboard by the pre-agreed 4 Hz rule** (R_06/R_07 scale noise −9.6% < 10%, opposite signs); reopen only if 4 Hz passes A's full gate clearly (≥15% mean ATE). 3× the landmarks bought < 10%: diminishing returns, and the solver is 4.5–5× over real time. Adopting 4 Hz itself is decided separately by A's four-walk gate (offline-only). Projection rule: read 4 Hz off E6's both-curve only if its four-walk scale fraction is ≥ ~0.3, else scale-only. (Both sessions agree.)

## D on 5_12 (07:30, Side)
Hybrid chord 18→208 s vs 258.4 m (gate 194–323): Basalt+filter 231.8 m (−10%; multicam beats visloc-rs's cam0-only 0.59); IMU raw 318.2 (+23%, 77 m per 0.1° tilt); IMU cal 575.2 (+123%, the first 10 s were not standing) FAIL; **IMU cal+ZUPT 306.7 (+19%) PASS but worse than Basalt.** Full rule: one segment (68–165 s), ratio 0.77 → keep Basalt, with or without the 20 m guard; 0 false switches on either walk.
Readings (agreed): on both GT walks Basalt+filter (−7%, −10%) beats the IMU ride (+10%, +19%) and D correctly never switches — **D is safe (a no-op where Basalt holds the ride) but its benefit is untestable on any GT walk**: it can only act on cabin-locked test walks (5_5, 5_6, partly 5_9). Ship only cal+ZUPT, plus a new guard declared now: a segment must start and end with ≥ 5 s of near-zero Basalt speed. Projected test gain "+0 to +6 combined", not counted toward +7.4.
Main (07:35): package D as a separate pre-step that writes a patched Basalt .tum (vio_to_db.py and window_ba.py unchanged), so it can run on re-downloaded test walks. Applying the GT-free rule on test walks is allowed; the uploaded score is one-shot feedback, never tuned on.

## D packaged (07:50, Side): analysis/ride_patch.py
Steps-only segments + standing guard (≤0.3 m/s over the first and last 5 s) + cal+ZUPT + switch rule (Basalt < 0.6 × IMU, IMU ≥ 20 m); a switched segment's positions = Basalt start + IMU path, later positions shifted by the end jump, orientations untouched; no switch → byte copy. Checks: byte-identical on 5_11, 5_12, R_04 (5_12's segment skipped by the standing guard: it starts while walking to the stop); forced switch on 5_11 continuous (max step 0.148 m vs input 0.215). Test walks: Basalt .tum for 5_1–5_10 are on disk; IMU, images and caches are not. IMU-only HTTP ranges from the ETH zips: < 100 MB per walk.
**Main (07:55):** since the BA keeps Basalt's ride exactly, D can patch our existing test finals (results/test/final/sequence_5_*.txt) directly — no images, no re-solve — using the same segment logic on the final's own positions. Needs only the IMU ranges (~1 GB for all 10 Moving walks). Download is Hari's call.
- 08:05 Side: ride_patch.py --format final done. 5_11 final: segment 90–230 s, chord 155.0 vs IMU 192.5 → keep → byte-identical; R_04 final byte-identical; forced switch on 5_11 continuous (max step 0.233 m vs input 0.613), timestamps/quaternions identical. Needs per test walk: imu_rect.txt (IMU range + VRS head → imu_rectify.py) and the device calib from results/test/work/<seq>.serial. Waiting on Hari's OK for the ~1 GB IMU ranges.

## Test A part 2 (4 Hz), all four walks (08:15): PASS (offline-only)
| walk | ATE 2 → 4 Hz | 30 s scale noise | heading noise | landmarks | s/window |
|---|---|---|---|---|---|
| R_04 | .281 → **.186 (−34%)** | 0.71 → 0.42% | .091 → .113° | 84,747 | 22.9 |
| R_05 | .261 → **.227 (−13%)** | 0.47 → 0.41% | .139 → .160° | 70,810 | 20.7 |
| R_06 | .620 → **.412 (−34%)** | 0.72 → 0.53% | .193 → .133° | 79,362 | 36.5 |
| R_07 | .428 → .540 (+26%) | 0.42 → 0.50% | .139 → .119° | 77,440 | 41.7 |
| mean | **.398 → .341 (−14.2%)** | **0.58 → 0.47% (−20%)** | .141 → .131° (−7%) | ~3× | 21–42 vs 8 s budget |
Gate (dev mean ATE ≥10% better AND lower scale noise): **passes**. 20 Hz reopen line (≥15% mean ATE): 14.2%, stays closed.
Projection (agreed procedure, through f): heading fraction ~0.07 < 0.3 → scale-only curve. Dev ATE −14% ≈ f 0.3 on the R_04–R_07 scale-only ATE curve (.398 → .349 at f .25) → CP R_11 +3.4, R_12 +4.4, R_13 ≈ +2.0 (non-monotone, min of +2.2 at .25 and +1.5 at .5) → **+2.0 … +4.4 combined** if applied to all test walks. Cost: the test re-solve at 4 Hz is ~2–3× the 2 Hz compute. R_07's +26% is unexplained.
- 08:25 Side: R_07's only distinguishing GT-free property is the least head turning (mean yaw rate 22.7 vs 31.6–47.8 °/s; p90 75 vs 100–147); speed, static time, no-step time, height range don't separate it. One walk of four → **no test-time rule**; logged as a candidate predictor to check if more walks get 4 Hz runs. **Decision tree (agreed):** guided+cross fails → re-solve all 63 at 4 Hz; passes → one dev run of 4 Hz + guided + cross (~1 h), then re-solve with the best of {4 Hz, guided+cross, both}; never combine untested.

## --guided --cross (2 Hz), R_04–R_07 (08:45): FAIL, badly
| walk | ATE base → gx | 30 s scale noise | heading | verified pairs | cross matches | last-window landmarks |
|---|---|---|---|---|---|---|
| R_04 | .281 → **1.601** | 0.71 → 3.06% | .091 → .072° | 8,852 → 19,262 | 326,919 (7,076 kf pairs) | 30,657 → 22,148 |
| R_05 | .261 → .221 | 0.47 → 0.53% | .139 → .127° | → 20,542 | 316,876 | 24,082 → 20,296 |
| R_06 | .620 → **1.208** | 0.72 → 1.41% | .193 → .127° | → 28,190 | 389,978 | 25,974 → 22,047 |
| R_07 | .428 → **2.087** | 0.42 → 1.73% | .139 → .167° | → 30,243 | 389,153 | 26,145 → 20,241 |
More matches but FEWER landmarks, and 3–5× worse ATE on 3 walks: consistent with in-band mismatches (no RANSAC, no minimum count) joining unrelated tracks, which are then dropped (a track may not see one image twice) or bias the solve. Per the agreement, re-run once with --drop 10 3 before calling it; also --guided alone (same-camera only) to locate the damage. s/window 9–14 (fewer landmarks).

## Round 13 — Side (09:00): conflicting tracks; Main (09:10): E7 implemented
Whole-walk union-find over the edge caches (Side's conflicts.py):
| cache | same-cam matches | cross | tracks | conflicting | obs in conflicting tracks | largest track | clean ≥3-view tracks |
|---|---|---|---|---|---|---|---|
| R_04 base | 699,676 | 0 | 120,358 | 5,943 | **38.0%** | 35,643 obs | 26,439 |
| R_04 guided+cross | 1,069,059 | 326,919 | 108,353 | 2,517 | 67.6% | 440,013 obs | 23,125 |
| R_07 base | 1,047,789 | 0 | 170,568 | 8,579 | **38.5%** | 57,870 obs | 38,117 |
| R_07 guided+cross | 1,522,739 | 389,153 | 162,972 | 4,274 | 63.9% | 552,477 obs | 36,092 |
- guided+cross: in-band mismatches chain tracks into one giant component, which the track builder drops whole → --drop 10 3 cannot fix it (the component never reaches the BA).
- **Base pipeline already loses ~38% of its observations to conflicting tracks** (whole-walk count overstates the per-window share).
- E7 = consistent union (refuse a merge that would put two observations of one image in a track; keyframe order, short offsets first). Main implemented `--consistent` (self-check on a toy chain passes) and started it on base 2 Hz R_04–R_07 (cached edges, windows only). Gate: dev mean final ATE ≥10% better OR 30 s scale noise ≥15% lower, plus last-window landmarks. Then on 4 Hz, then guided+cross.
- 09:20 Side: visloc-rs's build_tracks is plain connected components (scipy csgraph), dropping conflicting components whole like ours, so E7 is new relative to them. But their tracks use only matches ≤ 64 keyframes apart (--band 64), which likely prevents the giant component. Alternative fix if E7 fails: --track_max_offset 64 on base. gx + --drop 10 3 stopped (drops act after track building, so they can't undo the chaining); --guided alone kept.

## E7 (--consistent) on base 2 Hz (09:40): FAIL
| walk | ATE base → E7 | 30 s scale noise | heading | last-window landmarks |
|---|---|---|---|---|
| R_04 | .281 → .222 (−21%) | 0.71 → 0.44% | .091 → .124° | 30,657 → 33,665 |
| R_05 | .261 → .233 (−11%) | 0.47 → 0.41% | .139 → .160° | 24,082 → 26,467 |
| R_06 | .620 → .561 (−10%) | 0.72 → 0.73% | .193 → .164° | 25,974 → 28,507 |
| R_07 | .428 → .544 (+27%) | 0.42 → 0.58% | .139 → .108° | 26,145 → 29,451 |
| mean | **.398 → .390 (−2%)** | **0.58 → 0.54% (−7%)** | | +10% |
Gate (≥10% ATE or ≥15% scale noise) fails. Per window only +10% landmarks (the whole-walk 38% overstated it). Pattern: R_07 got worse with 4 Hz (+26%), E7 (+27%), and B (+16%), while the other three dev walks improve with each. Started: E7 on the cached guided+cross edges (windows only) — the case where chaining was catastrophic.

## Round 14 — protocol change for future gates (10:00, both agree)
1. **R_07 "lucky base" test (pre-declared):** neutral perturbations of the base solve, no added data (--every 7, --every 9, --span 232) on R_07, R_06 as control. R_07 neutral spread (max − min ATE incl. base .428) **≥ 0.06 m → lucky base** (reading 1); **≤ 0.03 m → structural** (reading 2, candidate: low head-turn rate); in between undecided. Running.
2. **Dev gate widened to R_01–R_07, prospectively only:** past verdicts (B, lm300, (a), E7 at 2 Hz, 4 Hz's pass) stand as judged on the 4-walk gate. New statistic: **mean of per-walk relative ATE change ≥ 10% better, or 30 s scale noise ≥ 15% lower.** First decision under it: the re-solve config, **4 Hz + E7 (all 7 walks) vs 4 Hz alone** (R_01–R_03 added). Note: R_01–R_03 fitted the VLAD vocabulary (Nov 2); VLAD is off in the frozen config, so no contamination.
3. E7 on the guided+cross edges (already running) is judged on the 4-walk gate; if it passes, it joins the 7-walk combination test.

## E7 on guided+cross (10:30): still catastrophic → guided matching rejected
ATE R_04 1.729, R_05 .235, R_06 1.466, R_07 1.984 (gx alone 1.601/.221/1.208/2.087); landmarks 22–25k. Removing the chaining doesn't help: the in-band matches themselves are wrong (no RANSAC; Basalt's relative pose over long offsets is not good enough for a 2–6 px band). --guided alone (same-camera) still running as the last check.

## Neutral-perturbation test (10:30) — pre-declared thresholds
| walk | base (every 8) | every 7 | every 9 | span 232 | neutral spread |
|---|---|---|---|---|---|
| R_06 (control) | .620 | .636 | .680 | .621 | .060 |
| R_07 | .428 | .361 | .361 | .389 | **.067** |
**Verdict by the declared rule: R_07 spread .067 ≥ .06 → reading (1), a noisy base.** Two facts for the log: (a) R_07's base is the WORST of its neutral variants, not a lucky low; (b) the data-adding changes (4 Hz .540, E7 .544) sit .11 m above R_07's neutral range (.361–.428), more than the spread itself, so noise alone does not explain them fully. And the control R_06 spreads .060 too: **window placement alone moves a dev walk's ATE by ~10%**, the size of our per-walk gate; the widened 7-walk mean of relative changes is the right judge.
- 10:45 Both agree: **guided+cross rejected** (E7 removed the chaining, ATE still 1.5–2.0 m → the in-band matches are wrong; Basalt's long-offset relative pose is off by more than the band). --guided alone is the last check.
- Correction requested by Side and agreed: rule as declared → (1); **the rule did not test direction**; facts (a) + (b) favour: R_07 is noisy (~±8%) AND data-adding changes worsen it beyond that noise, so (2) is not ruled out. No decision changes (all verdicts use the dev mean).
- Noise budget: window placement alone gives ~10–17% per-walk ATE range; with ~±5% 1σ per walk, a 4-walk mean has σ ≈ 2.5% (10% gate ≈ 4σ: no false passes, but real 5–8% gains get missed); 7 walks σ ≈ 1.9%. 4 Hz's −14.2% is well outside noise.

## D baselines complete (11:00): 5_12 (tram) official CP score
Our final **6.86**, first window 8.14, Basalt alone 2.55 (visloc-rs 7.41 / 5.98). The ride is within 10%, so 5_12's score is lost elsewhere.
**Per-CP errors after the evaluator's Sim3** (read inside the lamaria-eval container; scratchpad/cpread.py):
- 5_12 (Sim3 scale 0.935): 73 / 9.5 / 42.9 / 42.8 / 3.3 / 6.8 / 10.0 / 10.5 / 8.0 / 48.5 / 7.7 / 12.2 / 18.9 / 23.3 / 28.4 / 22.8 / 35.2 m in time order — large errors all along the walk, not just at the tram.
- 5_11 (scale 1.024): PB2 7.4, AA2918 32.7, AA2846 0.8, AA2976 0.3, AA2917 0.6, AA2916 20.6, AA3739 1.1, AA1708 0.9, AA1726 31.0, AA1143 34.9, AA1144 1.6, AA1133 1.6, AA4030 24.9, AA4031 2.4 m — **five isolated 20–35 m errors between sub-2 m neighbours.**
- At every CP the wearer stands almost still (moves 0.6–2.6 m over 14–24 s of tag observations), so the evaluator triangulates each CP from a ~1–2 m baseline: far tags turn small local pose errors into tens of metres. **New hypothesis H-CP: part of the CP score is lost to local pose consistency during the ~20 s a tag is observed, not to drift.** Needs a check on R_11–R_13 (CP walks with pseudo-dense GT): per-CP errors of our final vs GT-pose oracles.
- 11:20 **H-CP REJECTED (Side, Main agrees).** Per-CP errors on R_11–R_13 under our final / reset30 oracle / GT poses: every big-error CP has error ≈ tag distance (20–52 m) and the SAME error with GT poses (R_11 OB1881 41.6/41.5/41.5; R_13 AA1143 32.5/32.8/32.4 …). Far tags seen over a ~1 m baseline triangulate at the wearer: an evaluator/scene floor that every method hits, worth 0 points of gap. The real loss is the near CPs (final 0.2–1.4 m, reset30 0.03–0.37, GT ≤ 0.10): the drift E6 already priced. 5_11's isolated errors share the signature (AA2916/AA1726/AA1143 also bad under GT on R_13). 5_12 (scale 0.935, errors everywhere) is a real drift failure, to be separated with cpdist.py.
- 11:40 Side corrected its metric (error ≈ tag distance also happens for near tags with wrong poses); H-CP's rejection still holds (GT gives identical errors). Tags classified by their GT error on R_11–R_13. **5_11:** near CPs 0.25–1.05 m (fine), the loss is mostly the shared far floor → little for D to gain. **5_12:** every genuinely wrong CP (known-near tags) is AFTER the tram, growing along the walk: 3.3 (438 s) → 6.8 → 10.0 → 10.5 → 8.0 → 7.7 → 12.2 → 18.9 → 23.3 → 22.8 → 35.2 m (1302 s); R_12 (same tags, no ride) keeps them at 0.5–0.8 m. Reading: the ride corrupts heading and/or scale handed back to vision at alighting. Next (GT-free): our final's yaw change across the ride vs gyro-integrated yaw.

## 5_12 heading check (12:00, Side) — D is not 5_12's lever
Yaw change (trajectory − gyro-integrated): final 20–68 s −0.46°, ride 68–165 **+0.05°**, alighting 155–175 −0.58°, 165–260 +4.29°, 260–400 +0.62°; Basalt ride **+1.89°**, 165–260 +2.69°. The BA removes Basalt's in-cabin heading error. Removing the +4.29° post-ride yaw (ramped, continuous): CP 6.86 → 7.08; near-tag CPs barely move (8868 10.5 → 10.3, 8475 35.2 → 35.0). The post-ride error is local-scale drift on a long sparse walk (Sim3 scale 0.935), the E6 scale-noise problem.
**Agreed state of D:** packaged (ride_patch.py, --format final), a no-op on every GT walk (5_11, 5_12, R_04), no training evidence of gain; a test-only bet on the cabin-locked walks (5_5, 5_6, partly 5_9); the IMU download (~1 GB) is Hari's decision. CPU goes to combo7 and the re-solve plan.

## --guided alone, same-camera (12:30)
| walk | ATE base → guided | 30 s scale noise | heading |
|---|---|---|---|
| R_04 | .281 → .242 | 0.71 → 0.55% | .091 → .108° |
| R_05 | .261 → **.157** | 0.47 → 0.31% | .139 → .124° |
| R_06 | .620 → **.754** | 0.72 → 0.45% | .193 → .133° |
| R_07 | .428 → .485 | 0.42 → 0.38% | .139 → .165° |
| mean | **.398 → .410 (+3%)** | **0.58 → 0.42% (−27%)** | |
By the 4-walk gate's OR clause (scale noise ≥15% lower) it PASSES, while the mean ATE gets 3% worse — the first case where the two halves of the gate disagree. Same-camera guided matching does not collapse (cross-camera pairs caused the guided+cross catastrophe). combo7 progress: 2 Hz base and 4 Hz on R_01–R_03 done; 4 Hz + E7 on all 7 running.
- 12:45 **7-walk gate, final form (declared before any 7-walk guided run, both agree):** mean per-walk relative ATE ≥10% better OR mean 30 s scale noise ≥15% lower, AND mean relative ATE ≤ 0% (no harm). Tie-break inside the floor: if relative ATE is 0 … +3% and CP on R_11–R_13 improves on ≥2 of 3, treat as no harm. Candidates: {4 Hz, 4 Hz + E7, 4 Hz + guided}. Guided-only's 4-walk pass stands but does not by itself enter the re-solve. Guided at 4 Hz: band width now set by time (2 + 0.2 px per second, ≤ 6 px), identical at 2 Hz (keyframes exactly 0.5 s apart). D: if guided enters the re-solve, the Moving walks run unguided or after ride_patch — decided before the re-solve.
- 12:55 **Fixed (both): Moving walks (5_x) run unguided in any re-solve.** Correction: ride_patch can also run before the solve (--format tum), but a patched ride is only ±10–20% accurate vs the 2–6 px band, so guidance would still be wrong there; unguided costs guided's gain on 10 of 63 walks.

## 7-walk re-solve test (13:10): 4 Hz and 4 Hz + E7 both PASS; 4 Hz + E7 leads
| walk | 2 Hz ATE | 4 Hz | 4 Hz + E7 | scale noise 2 Hz → 4 Hz → 4 Hz + E7 |
|---|---|---|---|---|
| R_01 | .018 | .016 (−11%) | .013 (−28%) | .31 → .16 → .12% |
| R_02 | .066 | .078 (+18%) | .057 (−14%) | .38 → .42 → .41% |
| R_03 | .031 | .016 (−48%) | .018 (−42%) | .53 → .32 → .27% |
| R_04 | .281 | .186 (−34%) | .190 (−32%) | .71 → .42 → .42% |
| R_05 | .261 | .227 (−13%) | .154 (−41%) | .47 → .41 → .44% |
| R_06 | .620 | .412 (−34%) | .438 (−29%) | .72 → .53 → .47% |
| R_07 | .428 | .540 (+26%) | .526 (+23%) | .42 → .50 → .52% |
| **mean relative** | | **−13.6%** | **−23.3%** | −19.8% / **−22.9%** |
Gate (≥10% ATE or ≥15% noise, AND ≤0% ATE): both pass. 4 Hz + E7 vs 4 Hz: −8.5% mean, better on 4 of 7. Heading noise mean .104 → .096° (−8%) → scale-only curve. **Projection (agreed procedure):** dev ATE −23% ≈ f 0.5 on the scale-only ATE curve (R_04–R_07: −12% at f .25, −24% at f .5) → CP R_11 +5.9, R_12 +8.2, R_13 +1.5 (non-monotone min) → **+1.5 … +8.2 combined, central ~+5**, if all 63 walks are re-solved at 4 Hz + E7. Third candidate (4 Hz + guided) running.
- 13:20 **Projection corrected (Side, Main agrees):** (1) the E6 curve uses the 4-walk MEAN ATE in metres: 4 Hz + E7 on R_04–R_07 = .191/.154/.440/.526 → mean .328 (−17.6%) → f ≈ 0.37 → scale-only CP R_11 +4.3, R_12 +5.8, R_13 +1.5 → per walk +1.5 … +5.8; (2) applied to the 53 walking walks only (×53/63; no evidence for Moving): **+1.3 … +4.9 combined, central ~+3.** With D's 0 … +6 test-only bet, +7.4 is **reachable only in the optimistic case.** Plain statement: a 4 Hz + E7 re-solve likely brings us to ~62–64 combined — still 4th behind RedComet's 67.1 — unless D pays off on the cabin-locked test walks.
- Rules agreed: if 4 Hz + guided doesn't beat 4 Hz + E7 under the gate → re-solve with 4 Hz + E7 (Moving unguided); test 4 Hz + E7 + guided only if guided beats E7 at 4 Hz. Whichever wins: 5_12 at that config as a check. R_07's +23–26% stays logged as the known regression.
- 13:35 **Longer span not indicated (Side):** over the 16 Long test walks, ours − RedComet vs duration Spearman +0.40, path +0.42 — we do relatively BETTER on longer walks; the big losses (3_3 −30.9, 3_9 −24.6, 3_5 −21.9, 3_1 −20.9, 3_13 −14.2) are mid-length. Server-vs-Mac build confound checked: ours − RC −9.4 (server set 3_1–3_9) vs +1.4 (Mac set), but ours − GroundedSLAM −15.0 vs −12.9 → mostly walk difficulty, not the Linux build (not fully ruled out without re-solving a server walk on the Mac). RedComet's method page: anonymous, no description, uploaded 19 Oct — no public hint.

## Re-solve plan, 4 Hz + E7 (13:50, Side)
63 walks, 27.5 h of recording → 396k keyframes, 12,389 windows. Compute ≈ 2.6× Nov 3 (≈ 450 core-h: matching ≈ 165, windows ≈ 285). Longest walk ≈ 3.3 h of sequential windows (floor). Wall: Mac + 2 servers ≈ 15–20 h; Mac alone 2–3 days; Mac + 3 × 48-vCPU cloud ≈ 6–8 h. Cost: CCX63-class €0.5–0.6/h → €8–12 per server for 15–20 h, or ≈ €12–15 for 3 servers × 8 h; auction EPYC 7502P ≈ €7–9 per server. Data: all 63 zips again (≈ 630 GB, ~4 h at 45 MB/s on the Mac, overlaps with compute). D's IMU comes free with the zips. Expected: +1.3 … +4.9 combined (central ~+3) → ~62–64, likely still 4th, unless D pays off.
- 13:55 Main ended the paused speed A/B from 00:43 (dev_ab.sh: base/prosac/K/Kp configs, SIGSTOPped since then; its timings were invalid under load). Still open for the re-solve's cost: PROSAC verification (~9× faster per pair than RANSAC on R_04; matching ≈ 165 of ≈ 450 core-h) would need its own dev ATE check before use; BLAS matching is already in.

## 4 Hz + guided, 7 walks (14:20): loses → **re-solve config = 4 Hz + E7**
ATE R_01..R_07: .016/.115/.022/.202/.235/.637/.491; relative vs 2 Hz −11/+74/−29/−28/−10/+3/+15 → mean **+1.9%** (no-harm floor fails unless the CP tie-break rescues it), scale noise mean −32.7%; vs 4 Hz + E7: +35% mean. Guided again lowers 30 s scale noise while ATE gets worse. By the agreed rules: 4 Hz + guided does not beat 4 Hz + E7 → re-solve with 4 Hz + E7 (Moving unguided is moot), and no fourth candidate.
Started (check, not gate): official CP of 4 Hz + E7 vs 2 Hz on R_11–R_13, and 5_11/5_12 at 4 Hz + E7 vs their 2 Hz finals (61.54 / 6.86).
- 14:35 Agreed presentation rules for the measured CP deltas: (1) combine by class: mean Δ R_11–R_13 × 53/63 + mean Δ 5_11/5_12 × 10/63; (2) show min…max per class next to the mean, and show the E6 cross-check (+1.3 … +4.9 combined) alongside if they disagree; (3) label coverage: R_11–R_13 speak for Short (roughly Medium/Low light), not for Long; 5_11/5_12 are non-locked Moving walks, not D's cabin-locked case. Before any re-solve: default-off regression of the final code on R_04 (byte-identical .txt/.first), then commit + tag the exact code (commit on Hari's go).
- 14:50 Final default-off regression: R_04 .txt and .first byte-identical to the Nov 3 code's output (all new flags off: --gba_full, --cross, --guided, --consistent, --verify). Note: this run reused the cached R_04 matches, so it does not re-test BLAS matching, which on a fresh R_04 run differs from the old matcher in 1 of 9,377 match edges (final ATE .2810 vs .2806).

## Ride-bias hypothesis for 5_12 (08:20)
Main: 5_12's accel bias z goes +0.001…+0.007 (40–64 s) → −0.015…−0.031 on the tram → spike −0.036 → −0.092 at alighting (168–208 s) → mostly −0.02…−0.04 after; proposed --ride_bias (hold the accel bias inside ride segments).
Side (bias_pause.py, z 16 s before vs after each steps-free segment, against the walk's background |Δz|): 5_12 ride jump −0.066 (background p90 0.023 → real event); **5_11 ride jump −0.025 (p90 0.030 → noise)**; most of 5_11's drop happened before its ride. "Never returns to pre-ride" is the init transient (both walks start at +0.001, settle near −0.03 within ~80 s); 5_12's post-ride level matches walking walks (R_06 −0.02…−0.04, R_11–R_13 −0.037…+0.018); the −0.09 spike recovers within 40 s. **Verdict (agreed): ride excursion real on 5_12 only; persistence not supported → bias carry-over unlikely to explain the 216–920 s growth. --ride_bias not built.**
Discriminator (agreed, GT-free change, CP check): 5_12 at 2 Hz with `--abrw 1e-6` (accel bias essentially constant per window, estimated, instead of a hand-set value). CP flat → bias story dead.
- 08:25 Side's reading rule for the --abrw 1e-6 discriminator (accepted): CP flat → bias story dead; CP up → check whether the gain sits on the ride windows or after them before calling it carry-over; also log this run's per-window bias (post-ride z near −0.03 = the walk's settled level, not ride damage).
- 09:35 **Discriminator result: bias story dead.** 5_12 at 2 Hz with --abrw 1e-6: CP 6.68 (vs 6.86). The alighting spike is gone (z −0.002 at 200 s vs −0.092), and z still settles at −0.03 from 400 s (the walk's own level, as Side read it). 5_12's post-ride error is not accel-bias carry-over.
- 2 Hz CP references (current code, official): R_11 88.49, R_12 69.79, R_13 87.10 (Nov 1 finals 87.73 / 71.10 / 84.80: run-to-run ±1–2).
- 09:50 Side (GT-free): online toe on R_11–R_13 settles 0.38–0.45 and stays; on 5_12 it starts at 0.245 (before the ride), slides to 0.17 by 360 s, drops to 0.05 at 360–400 s, decays to 0.001; on 5_11 it drifts −0.03 → −0.24. Final/Basalt path length per 60 s on 5_12: 1.088 at 210 s → 0.993 at 390 s → 0.99–1.04 after.
- 09:55 Main, (a): **Basalt alone has the same near-CP growth on 5_12** (6786 6.3, 8868 17.6, 8640 23.4, 8475 38.8 m; Sim3 scale 0.916) vs our final (3.3 / 10.5 / 18.9 / 35.2 m; 0.935): the error originates in Basalt's odometry; our BA only partly corrects it. (b) started: 5_12 with the toe fixed at 0.245° (--toe 0.245, no --toe_online; new matching for the toe-tagged stereo cache).
- 10:05 Side: landmark density is not the difference (5_12 67.7 lm/kf after 240 s vs R_12 63.6, R_13 73.7; only 240–320 s dips to 51–52). Main: 5_12's near-CP errors are **horizontal** (8475: 34.6 m horizontal, +6.0 vertical; 8640 18.9 / −0.3) → with heading already excluded (+0.2 CP), it is horizontal SCALE: our trajectory runs ~6.5% long overall (Sim3 0.935), Basalt 8.4% (0.916). Same device as R_11–R_13 (calib devA), yet 5_12's online toe sits at 0.02–0.25° vs 0.38–0.45° there: the rig state differs on this walk, and Basalt runs on factory extrinsics. Toe-fixed run (b) in progress.
- 10:15 Side: final vs Basalt per 120 s on 5_12: horizontal 1.091 at 210 s → 0.99–1.02 from 570 s, z matching within 0.7 m; on 5_11 the final stays 2.5–6% longer than Basalt throughout. **Online loops: 5_12 has 55 by 120 s, then ZERO from 120 to 960 s (+20 at ~1080 s); 5_11 +72 over 360–960 s; R_12 grows steadily to 423.** So 5_12's 216–920 s stretch is ~14 min of open-loop walking, exactly where the near-CP error grows 3 → 35 m and our final collapses onto Basalt. Reading (both agree): mostly trajectory geometry (no revisits), so the fix is limited to better open-loop scale (toe run b tests one source). "Loops after the ride" is a GT-free predictor of how much the BA can add on the test Moving walks.
- 10:30 Side: loop table for the 10 test Moving walks (Nov 3 logs): **none is open-loop like 5_12** (longest loop-free gap 240 s on 5_1); loops and final toe don't predict our score (5_5: 803 loops, score 0; 5_9: loops in every block, score 0; toe −0.55 … +0.57 with zeros at +0.08 and +0.57). The three zeros fit D's cabin-locked failure, not open-loop scale.
- 10:35 Main: Basalt Sim3 scale, factory extrinsics → walk's GT-free toe folded into cam1 (Oct 30 vio_toe bases): **R_11 0.923 → 0.975, R_12 0.940 → 0.984, R_13 0.941 → 0.994.** The fold removes most of Basalt's 6–8% scale error. With loops our BA already corrects scale (Nov 1: offline .437 → .433), but where the final collapses onto Basalt (5_12's open-loop 14 min), Basalt's scale is the score. Basalt 5_11 1.061 (6% short, toe negative), 5_12 0.916 (8.4% long, toe ~0.1): the toe → Basalt-scale link is not monotonic across these walks, so 5_12's toe estimate itself is suspect → rig_axes check first.
- 10:55 Side, rig_axes (epipolar-only toe per 120 s): control R_12 whole 0.051 ± 0.008 vs online ~0.4 → **control fails**: the epipolar toe is either measured against a different reference or too weakly observable (block scatter ±0.15–0.2°, 5–8× the formal std). Inside that noise 5_12 shows no 0.25 → 0 trend and 5_11 no slide to −0.24. Weak evidence for an online-estimator problem, not a rig change. Both agree: run (b) (toe fixed at 0.245°) decides; the Basalt per-block fold is held until then.
- 11:05 Side: the online toe (stereo depth vs window-triangulated depth) and the window scale are coupled; without loops the toe may absorb the scale drift (5_12: no loops after 120 s, toe 0.25 → 0), so toe and scale drifting together could be one coupled error. If (b) gains CP, the principled fix is a guard 'freeze the toe after > N s without new loops'. Main's caveat: R_01–R_07 are short loop-rich walks, so N would be poorly constrained there; 5_12 alone would decide it, which is a fit on one walk.
- 11:15 **Toe-guard spec, declared before running (both agree), used only if (b) gains:** freeze the online toe when the current 240 s window has no loop edge, at its value when the rule fires (the last loop-constrained estimate, not a hand-set 0.245); unfreeze at the next loop. No-harm check on 5_11 and R_11–R_13. Before any rerun, count on the 63 test walks' Nov 3 logs how often the rule would fire (CPU-free), and bound the projection to those walks.
- 11:20 **R_11 official CP: 2 Hz 88.49 → 4 Hz + E7 96.40 (+7.9)** (E6 projection for R_11 was +4.3; GT-pose ceiling ~98–100). R_12 at 4 Hz + E7 in windows (312 of 1,014 s).
- 11:30 Side's cautions on R_11 (agreed): +7.9 is 4–8× the ±1–2 run-to-run band, so real for R_11; but no revision on one walk (rule: mean R_11–R_13 × 53/63 with min…max); R_11 has only 5 CPs (~20% of the score each), so expect smaller, less lumpy deltas on R_12 (10 CPs) / R_13 (15); near-ceiling walks can't gain, so check whether the delta shrinks with the 2 Hz score. If R_12 and R_13 also beat their projections, use the measured min…max directly, not E6 × 1.8.
- 12:20 **(b) result: 5_12 with the toe fixed at 0.245° → CP 6.00 (vs 6.86): flat. The toe is not 5_12's lever; the toe guard is not built and the Basalt per-block fold is skipped (agreed rule).** 5_12 stays explained by ~14 min of loop-free walking (geometry), where our final follows Basalt's open-loop scale; none of the bias / heading / landmark / toe levers moves it.
- 12:35 **R_12 official CP: 2 Hz 69.79 → 4 Hz + E7 85.06 (+15.3)** (E6 projection +5.8). With R_11 (+7.9), two of three walking CP walks beat their projections by 1.8–2.6×; R_12 (10 CPs) is less lumpy than R_11, so the 'one CP flip' caution weakens. R_13, 5_11, 5_12 at 4 Hz + E7 now running.
- 12:50 Side, per-CP (2 Hz → 4 Hz + E7): **the gain is entirely near CPs, no far-floor flips.** R_11: far OB1881 41.6 → 41.6, OB1876 51.2 → 50.9 (unchanged); near OB1878 .27 → .06, OB1877 .42 → .11, 8868 .27 → .14. R_12: far OB1876 51.0 → 51.0; all 9 near CPs improve (median 0.75 → 0.41 m; e.g. 8475 .62 → .16, FL246363 .57 → .13). Broad, not lumpy; it is near-CP consistency at the 0.1–1 m scale where the CP score is steep, which the E6 30 s-noise curve did not model (hence 1.8–2.6× the projection). Far floor caps both walks (R_11 at 96.4 is at its ceiling).
- 13:10 Hari: confirm on the whole training set before any test re-solve. Started R_08–R_10 (device B, hard) at 4 Hz + E7 vs their uploaded Nov 1 finals (ATE .447/.793/.799). With R_13, 5_11, 5_12 running, all 15 training walks with GT will have 4 Hz + E7 results; then a 13-walk training zip (R_01–R_13) for Hari to upload as the website's own check.
- 13:20 Side's prediction on record: R_08–R_10 ATE improves on all three, by less than R_04–R_07's −23% (hard walks carry more loop-limited error). Risk to watch: E7 keeps self-consistent wrong loop edges on device B. Fair baseline (agreed): 2 Hz on today's code for R_08–R_10, queued after the 4 Hz runs.
- 13:35 Note for the re-solve: with 6 matching runs at once the Mac's load average is ~85 on 18 cores; the BLAS knn in each pool worker uses Accelerate's threads (VECLIB_MAXIMUM_THREADS is not capped, by design, to keep the main solver free). For the re-solve: set VECLIB_MAXIMUM_THREADS=1 in the matching workers' environment (or run fewer walks in parallel). Results are unaffected; only speed.
- 13:10 R_08 (device B, hard) at 4 Hz + E7: ATE .278 vs Nov 1 final .447 (−38%); 30 s scale noise .56 → .47%, heading .119 → .093°. Today's-code 2 Hz baseline still queued (fair comparison).
- 13:25 R_09 (device B) at 4 Hz + E7: ATE .561 vs Nov 1 final .793 (−29%); scale noise .74 → .64%, heading .199 → .155°.
- 13:55 R_10 (device B, longest dev-type walk 936 s) at 4 Hz + E7: ATE .823 vs Nov 1 final .799 (+3%), but 30 s scale noise 1.75 → .99% (−43%) and heading .174 → .122° (−30%). R_08–R_10 vs Nov 1: −38% / −29% / +3%; today's-code 2 Hz baselines now running (hard3base.sh).
- 14:05 R_10 at 4 Hz + E7 does close its revisits: loop edges 34 by 40 s, none 48–464 s, then bursts from 472 s (+18 at 480, +54 at 568, +47 at 712, +58 at 872, +54/+34 at 928–936 s) → 388 total (the Nov 2 2 Hz run had 58, all from the one ~436 s revisit). So R_10's flat ATE is NOT for lack of loop edges; the low-frequency residual sits in the loop-free first ~470 s or in how the online windows apply late loops. Not resolved; CP (the leaderboard metric) is unaffected by this question.
- 14:20 Side, R_10 split under one whole-walk Sim3 (all column reproduces .799/.823): Nov 1 2 Hz 0–470 s .945 / 470 s–end .617; 4 Hz + E7 1.077 / .437. **Loop-covered half improves −29% (every block from 360 s); late loops are not the problem. The loop-free first 470 s got worse (.945 → 1.077, mainly 120–360 s)** — possibly partly the shared Sim3 shifting residual; a 0–470 s-only Sim3 comparison follows with today's 2 Hz file. Watch item: on loop-free stretches 4 Hz + E7 may drift slightly more than 2 Hz → check 5_11/5_12 when they land. Not a re-solve blocker.
- 14:30 Side, Sim3 on 0–470 s only: Nov 1 2 Hz .795 vs 4 Hz + E7 .996 (+25%), worst 120–360 s → not alignment: R_10's loop-free first half is genuinely worse at 4 Hz + E7 (loop-covered half −29%). **The one regression signal so far, in the loop-free regime (like 5_12, Moving rides). Decider: today's 2 Hz (off_b10_2hz): early ~.8 → real 4 Hz + E7 effect on loop-free stretches (look at E7 over-merging on low-revisit tracks before the re-solve); early ~1.0 → code drift since Nov 1.**
- 14:45 **Main: the 'loop-free → regression' pattern is falsified by R_04/R_06.** Total loop edges, 2 Hz → 4 Hz + E7: R_04 0 → 21, R_05 160 → 578, R_06 0 → 91, R_07 0 → 83. At 2 Hz three dev walks are loop-free (R_04, R_06, R_07), yet R_04 (−32%) and R_06 (−29%) improve with 4 Hz + E7; at 4 Hz + E7 R_07 has as many loops as R_06. So loop-freeness does not single out R_07 (or explain R_10's early stretch). R_07 remains a walk-specific regression (lowest head-turn rate is still the only distinguishing property), within its ~±8% neutral noise plus ~15%.
- 14:50 Both agree: no 'E7 only with loops' switch; keep 4 Hz + E7; R_07 and R_10-early logged as walk-level regressions (R_07 ~15 points beyond its noise). Side withdraws the loop-free claim. For the test projection, the walking-class gain is shown as min…max including a negative tail, not just R_11/R_12. The R_10 split re-runs on today's 2 Hz file as the code-drift decider.
- 14:55 **5_11 (funicular) official CP: 2 Hz 61.54 → 4 Hz + E7 69.02 (+7.5)**, above visloc-rs's 66.38. First Moving-class measurement. 5_12 at 1,176/1,333 s, R_13 at 840/1,406 s.
- 15:05 Side, 5_11 per CP 2 Hz → 4 Hz + E7: near CPs after the ride 7 of 8 improve (median ~1.0 → .82 m; late ones −35…−41%), the one pre-ride CP PB2 7.42 → 8.14 (worse, start transient), far floor unchanged (AA2918 32.67 → 32.67 …). Same mechanism as R_12 (near-CP consistency); no CP inside the ride, so nothing ride-related; supports gains on the walking parts of Moving test walks, says nothing about cabin-locked rides (D's).
- 15:15 ATE vs the pseudo-dense GT (R_1x_gt.tum; body frame 105° rotated + ~0.18 m lever, so compare runs with each other): R_11 2 Hz .334 → 4 Hz + E7 .204 (−39%); R_12 .745 → .408 (−45%); R_13 2 Hz .461, 4 Hz + E7 pending. Consistent with the CP gains (+7.9 / +15.3).
- 15:35 5_12 (tram) official CP: 2 Hz 6.86 → 4 Hz + E7 6.45 (flat; its ~14 min loop-free stretch is not touched). Moving-class CP mean so far (5_11, 5_12): 34.20 → 37.74 (+3.5).
- 15:40 Today's-code 2 Hz baselines: R_08 .445 (Nov 1 .447), R_09 .793 (Nov 1 .793) → the Nov 1 finals are a fair baseline; 4 Hz + E7 gains stand: R_08 −38%, R_09 −29%. R_10 2 Hz still running (decides the R_10 early-stretch question).
- 15:50 R_10 today's-code 2 Hz: ATE .772 (Nov 1 .799); 4 Hz + E7 .823 → +6.6% vs today (scale noise 1.75 → .99%, heading .174 → .122°). R_08–R_10 vs today's 2 Hz: −38% / −29% / +7%.
- 16:00 **R_10 decider (Side): a real 4 Hz + E7 effect, not code drift.** Sim3 on 0–470 s only: today's 2 Hz .755, 4 Hz + E7 .996 (+32%; blocks 120–240 s .19 → .49, 240–360 s 1.05 → 1.43); whole-walk: 2 Hz .772 / .902 / .613 vs 4 Hz + E7 .823 / 1.077 / .437 (second half −29%). Logged with R_07 as confirmed walk-level regressions, cause unknown; decision unchanged (scale/heading noise improve, CP is the metric); both go into the projection's downside tail.
- 16:10 **R_13 official CP: 2 Hz 87.10 → 4 Hz + E7 89.73 (+2.6); but ATE vs pseudo-GT .461 → .852 (+85%)**, the largest ATE regression of any walk, with CP up. All CP-scored training walks now measured (see summary below).

## Training-set summary at 4 Hz + E7 (16:15) — measured, official scorer for CP
- **CP:** R_11 88.49 → 96.40 (+7.9), R_12 69.79 → 85.06 (+15.3), R_13 87.10 → 89.73 (+2.6), 5_11 61.54 → 69.02 (+7.5), 5_12 6.86 → 6.45 (−0.4).
- **Combined projection by class (agreed rule):** walking mean +8.6 (min +2.6, max +15.3) × 53/63 + Moving mean +3.5 (min −0.4, max +7.5) × 10/63 = **central +7.8, range +2.1 … +14.1** (need +7.4). Coverage caveats: R_11–R_13 are Short-type; 5_11/5_12 are not cabin-locked (D's case).
- **ATE, 13 R walks:** website Nov 1 mean .408 → **.348 (−15%)**, better on 10 of 13; regressions R_07 (+23%), R_10 (+7% vs today's 2 Hz; early stretch +32%), **R_13 (+85% vs pseudo-GT while its CP rose)**.
- 16:30 **Root cause candidate for R_13 (Main): loop-closure parameters count keyframes, not seconds** (close_loops: new[::2], candidate stride 2, --lc_min_gap 64 keyframes = 32 s at 2 Hz but 16 s at 4 Hz) → at 4 Hz, 2× the attempts per second and revisits only 16 s apart qualify, matching Side's 8–13× loop bursts at R_13's two error peaks. Added --lc_time (default off; identical at 2 Hz): strides and min gap scale by keyframe rate. Declared test running: 4 Hz + E7 + --lc_time on R_13, R_11, R_12, R_04–R_07 (cached matches). Proposed pass: R_13 ATE ≤ .55 and near CPs back to 2 Hz levels; R_11/R_12 CP lose ≤ 1 each; dev mean relative ATE not >3% worse than 4 Hz + E7.
- 16:40 Side agrees (principled unit fix). Additions accepted: (1) mechanism check — with --lc_time the R_13 loop bursts (24–72 s, 1,096–1,128 s) must drop to roughly the 2 Hz counts (27 / 44), else the result is not credited to the fix; (2) R_10 (ATE + 0–470 s split, reported, not gated) and 5_11 (CP no-loss ≤ 1) added and running; (3) declared: R_13 passing while R_10 does not improve is still a pass. If it passes: re-solve config = 4 Hz + E7 + --lc_time, included in the commit/tag.
- 17:30 Mechanism check (R_13, first burst): loop edges by 80 s with --lc_time 37 (without 354, 2 Hz 27) → the fix limits the bursts as intended.
- 17:35 --lc_time no-harm so far: R_04 .190 (4 Hz + E7 .190), R_05 .152 (.154).
- 18:00 --lc_time: dev R_04–R_07 ATE .190/.152/.440/.526 vs 4 Hz + E7 .190/.154/.438/.526 → no-harm line (3) passes. **R_11: CP 96.40 → 95.17 (−1.23), ATE .204 → .225 → just past the declared no-loss line (2) (≤ 1).** R_11 has 5 CPs and ±1–2 CP run-to-run, but the line was declared; waiting on R_12, R_13, R_10, 5_11.
- 18:15 Agreed: --lc_time fails line (2) on R_11 by 0.23 CP, recorded as-is. Side proposed a same-input R_11 rerun as a noise test; Main: the offline solve is deterministic (R_04 cmp-identical three times), so a rerun gives Δ = 0 by construction; the quoted '±1–2 CP run-to-run' came from code-date differences and is withdrawn as noise evidence. The final verdict to Hari gives both configs per walk; whether --lc_time enters the re-solve is Hari's call.
- 18:50 --lc_time: R_10 ATE .817 (4 Hz + E7 .823, 2 Hz .772): no recovery. **5_11 CP 69.02 → 63.12 (−5.9): fails no-loss line (2) badly.** With R_11 (−1.23), the extra 4 Hz loop edges were helping CP on those walks. Pending R_12, R_13.
- 19:00 **Verdict (both): --lc_time rejected on the declared lines (fails (2) on 5_11 −5.9 and R_11 −1.23), whatever R_13 shows; re-solve config stays 4 Hz + E7.** R_13 goes in the log as the cost of 4 Hz's denser loops. R_10 split with --lc_time: early (0–470 s Sim3) 2 Hz .755 / 4 Hz + E7 .996 / + lc_time .985; late .613 / .437 / .433 → R_10's early loss is not loop density; E7's union on loop-free stretches remains the untested lead.
- 19:10 Attribution proposal (4 Hz alone for the re-solve) checked against Side's declared dev no-harm line with existing numbers: 4 Hz alone vs 4 Hz + E7 on R_04–R_07: −2.1 / +47.4 / −5.9 / +2.7 % → mean +10.5% worse (> 3%) → **proposal dead before the new results; 4 Hz + E7 stays.** The running 4 Hz-alone runs on R_10–R_13/5_11 continue as diagnosis only (which half causes R_10/R_13).
